//! Redakta Core — Air-gapped Indonesian UU PDP (UU No. 27/2022) PII detection & PDF redaction.

pub mod engine;
pub mod ocr;
pub mod pdf;
pub mod vision;

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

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
