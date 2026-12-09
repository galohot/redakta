//! Redakta Core — Air-gapped Indonesian UU PDP (UU No. 27/2022) PII detection & PDF redaction.

pub mod engine;
pub mod ocr;
pub mod pdf;
pub mod profile;
pub mod vision;

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::sync::OnceLock;

static SHARED_ORT_ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();

/// Process-wide singleton ONNX Runtime environment shared by Redakta Text and Redakta Vision.
/// ONNX Runtime forbids creating more than one Environment per process.
pub fn shared_ort_env() -> anyhow::Result<&'static ort::environment::Environment> {
    let res = SHARED_ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("nusaterra-redakta")
            .build()
            .map_err(|e| format!("Failed to initialize ONNX Runtime: {}", e))
    });
    match res {
        Ok(env) => Ok(env),
        Err(msg) => anyhow::bail!("{}", msg),
    }
}

#[cfg(test)]
mod ort_env_tests {
    use super::*;

    #[test]
    fn shared_ort_env_initializes_once_across_threads() {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| {
                    let env = shared_ort_env().expect("shared_ort_env should succeed");
                    env as *const ort::environment::Environment as usize
                })
            })
            .collect();
        let ptrs: Vec<usize> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(ptrs.windows(2).all(|w| w[0] == w[1]));
    }

    #[test]
    fn text_and_vision_load_together_in_same_process() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let text_dir = root.join("resources").join("model");
        let vision_onnx = root.join("resources").join("vision").join("yolo11s_v2_1_9m_1024.onnx");
        if text_dir.join("model_int8.onnx").exists() && vision_onnx.exists() {
            let t1 = std::thread::spawn(move || engine::RedaktaEngine::load(&text_dir, 1));
            let t2 = std::thread::spawn(move || vision::RedaktaVisionEngine::load(&vision_onnx, 1));
            let e1 = t1.join().unwrap();
            let e2 = t2.join().unwrap();
            assert!(e1.is_ok(), "RedaktaEngine::load failed: {:?}", e1.err());
            assert!(e2.is_ok(), "RedaktaVisionEngine::load failed: {:?}", e2.err());
        }
    }
}

pub const ENTITY_LABELS: [&str; 11] = [
    "NAMA",
    "NIK",
    "NO_KK",
    "NIP",
    "NPWP",
    "PASPOR",
    "TTL",
    "ALAMAT",
    "NO_HP",
    "EMAIL",
    "REKENING",
];

pub const BIO_LABELS: [&str; 23] = [
    "O",
    "B-NAMA",
    "I-NAMA",
    "B-NIK",
    "I-NIK",
    "B-NO_KK",
    "I-NO_KK",
    "B-NIP",
    "I-NIP",
    "B-NPWP",
    "I-NPWP",
    "B-PASPOR",
    "I-PASPOR",
    "B-TTL",
    "I-TTL",
    "B-ALAMAT",
    "I-ALAMAT",
    "B-NO_HP",
    "I-NO_HP",
    "B-EMAIL",
    "I-EMAIL",
    "B-REKENING",
    "I-REKENING",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedSpan {
    /// UTF-8 byte start offset in the input string.
    pub start: usize,
    /// UTF-8 byte end offset in the input string.
    pub end: usize,
    pub label: String,
    pub text: String,
    pub score: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OcrMode {
    Auto,
    Always,
    Never,
    /// Zero-OCR pixel-native visual PII redaction (`nusaterra/redakta-vision-9m`).
    Vision,
}

impl Default for OcrMode {
    fn default() -> Self {
        Self::Auto
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RedactOptions {
    pub min_score: f32,
    pub ocr_mode: OcrMode,
    pub dpi: u16,
    pub include_raw_in_audit: bool,
    /// Empty means redact all 11 UU PDP entity classes.
    pub enabled_labels: Vec<String>,
    /// Optional path to tesseract binary (defaults to "tesseract").
    pub tesseract_bin: Option<String>,
    /// Optional path to tessdata directory containing ind.traineddata & eng.traineddata.
    pub tessdata_dir: Option<String>,
    /// Return base64 PNG previews of page 1 (before & after) for desktop UI display.
    pub include_preview: bool,
}

impl Default for RedactOptions {
    fn default() -> Self {
        Self {
            min_score: 0.50,
            ocr_mode: OcrMode::Auto,
            dpi: 250,
            include_raw_in_audit: false,
            enabled_labels: Vec::new(),
            tesseract_bin: None,
            tessdata_dir: None,
            include_preview: false,
        }
    }
}

impl RedactOptions {
    pub fn label_enabled(&self, label: &str) -> bool {
        if self.enabled_labels.is_empty() {
            return true;
        }
        let set: HashSet<&str> = self.enabled_labels.iter().map(String::as_str).collect();
        set.contains(label)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEntity {
    pub page: usize,
    pub mode: String,
    pub label: String,
    pub score: f32,
    pub char_len: usize,
    pub sha256_prefix: String,
    pub n_rects: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RedactReport {
    pub tool: String,
    pub model: String,
    pub regulation: String,
    pub input_pdf: String,
    pub output_pdf: String,
    pub pages: usize,
    pub ocr_pages: Vec<usize>,
    pub total_redactions: usize,
    pub counts_by_label: BTreeMap<String, usize>,
    pub elapsed_ms: f64,
    pub ms_per_page: f64,
    pub entities: Vec<AuditEntity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview_before_b64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview_after_b64: Option<String>,
}

/// Combined UU PDP compliance manifest emitted by batch redaction runs (Desktop & CLI).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchAuditReport {
    pub tool: String,
    pub regulation: String,
    pub profile_id: String,
    pub profile_name: String,
    pub output_dir: String,
    pub total_files: usize,
    pub succeeded_files: usize,
    pub failed_files: usize,
    pub total_redactions: usize,
    pub counts_by_label: BTreeMap<String, usize>,
    pub elapsed_ms: f64,
    pub files: Vec<BatchFileAuditEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchFileAuditEntry {
    pub input: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    pub status: String,
    pub total_redactions: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub report: Option<RedactReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}
