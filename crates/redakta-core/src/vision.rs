//! OCR-free pixel-native Indonesian UU PDP visual PII redaction engine (Redakta Vision NT-005).
//!
//! Runs `nusaterra/redakta-vision-9m` (`yolo11s_v2_1_9m_1024.onnx`, 36.4 MB FP32 ONNX)
//! completely offline on CPU with zero PyTorch and zero Tesseract OCR.

use crate::pdf::{burn_rects_on_image, ScannedDocument, ScannedFinding, ScannedPage};
use crate::{AuditEntity, RedactOptions, RedactReport};
use anyhow::{Context, Result};
use image::imageops::FilterType;
use image::{ImageFormat, Rgb, RgbImage};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const VISION_LABELS: [&str; 10] = [
    "FOTO_WAJAH",
    "TANDA_TANGAN",
    "QR_CODE",
    "NIK",
    "ID_RESMI",
    "NAMA",
    "TTL",
    "ALAMAT",
    "KONTAK",
    "FINANSIAL",
];

#[derive(Debug, Clone)]
pub struct VisualBox {
    pub label: String,
    pub score: f32,
    pub bbox: [i32; 4],
}

pub struct RedaktaVisionEngine {
    session: Session,
    model_path: PathBuf,
    input_name: String,
    imgsz: u32,
}

impl RedaktaVisionEngine {
    pub fn load(onnx_path: impl AsRef<Path>, intra_threads: usize) -> Result<Self> {
        let path = onnx_path.as_ref();
        if !path.exists() {
            anyhow::bail!("Redakta Vision ONNX model not found at {}", path.display());
        }

        let threads = if intra_threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 8))
                .unwrap_or(4)
        } else {
            intra_threads
        };

        let env = crate::shared_ort_env()?;

        let session = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("Failed to create ONNX session builder: {}", e))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("Failed to set optimization level: {}", e))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("Failed to set intra-op threads: {}", e))?
            .commit_from_file(path)
            .map_err(|e| anyhow::anyhow!("Failed to load Vision ONNX {}: {}", path.display(), e))?;

        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "images".to_string());

        Ok(Self {
            session,
            model_path: path.to_path_buf(),
            input_name,
            imgsz: 1024,
        })
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    /// Run OCR-free YOLO11s ONNX inference on an RGB image and return un-letterboxed pixel detections.
    pub fn predict_image(
        &mut self,
        img: &RgbImage,
        conf_thr: f32,
        iou_thr: f32,
    ) -> Result<Vec<VisualBox>> {
        let orig_w = img.width() as f32;
        let orig_h = img.height() as f32;
        let sz = self.imgsz;

        let scale = (sz as f32 / orig_w).min(sz as f32 / orig_h);
        let new_w = (orig_w * scale).round().max(1.0) as u32;
        let new_h = (orig_h * scale).round().max(1.0) as u32;
        let pad_x = (sz - new_w) / 2;
        let pad_y = (sz - new_h) / 2;

        let resized = image::imageops::resize(img, new_w, new_h, FilterType::Triangle);
        let mut canvas = RgbImage::from_pixel(sz, sz, Rgb([114, 114, 114]));
        image::imageops::overlay(&mut canvas, &resized, pad_x as i64, pad_y as i64);

        let hw = (sz * sz) as usize;
        let mut nchw = vec![0.0f32; 3 * hw];
        let raw = canvas.as_raw();
        for idx in 0..hw {
            let p = idx * 3;
            nchw[idx] = raw[p] as f32 / 255.0;
            nchw[hw + idx] = raw[p + 1] as f32 / 255.0;
            nchw[2 * hw + idx] = raw[p + 2] as f32 / 255.0;
        }

        let input_tensor = Tensor::from_array(([1usize, 3, sz as usize, sz as usize], nchw))?;
        let outputs = self.session.run(ort::inputs![
            self.input_name.as_str() => input_tensor
        ])?;

        let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        if shape.len() != 3 {
            anyhow::bail!("Unexpected YOLO ONNX output shape: {:?}", shape);
        }

        // Standard Ultralytics ONNX layout: (1, 4 + num_classes, num_anchors)
        let dim1 = shape[1] as usize;
        let dim2 = shape[2] as usize;
        let num_classes = VISION_LABELS.len();
        let channels_first = dim1 == 4 + num_classes;
        let n_anchors = if channels_first { dim2 } else { dim1 };
        let stride = if channels_first { dim2 } else { dim1 };

        let mut candidates: Vec<(usize, f32, [f32; 4])> = Vec::new();
        for a in 0..n_anchors {
            let (cx, cy, bw, bh) = if channels_first {
                (
                    data[0 * stride + a],
                    data[1 * stride + a],
                    data[2 * stride + a],
                    data[3 * stride + a],
                )
            } else {
                let base = a * stride;
                (data[base], data[base + 1], data[base + 2], data[base + 3])
            };

            let mut best_cls = 0usize;
            let mut best_score = 0.0f32;
            for c in 0..num_classes {
                let s = if channels_first {
                    data[(4 + c) * stride + a]
                } else {
                    data[a * stride + 4 + c]
                };
                if s > best_score {
                    best_score = s;
                    best_cls = c;
                }
            }

            if best_score < conf_thr {
                continue;
            }

            let x1 = ((cx - bw * 0.5 - pad_x as f32) / scale).clamp(0.0, orig_w);
            let y1 = ((cy - bh * 0.5 - pad_y as f32) / scale).clamp(0.0, orig_h);
            let x2 = ((cx + bw * 0.5 - pad_x as f32) / scale).clamp(0.0, orig_w);
            let y2 = ((cy + bh * 0.5 - pad_y as f32) / scale).clamp(0.0, orig_h);
            if x2 - x1 >= 2.0 && y2 - y1 >= 2.0 {
                candidates.push((best_cls, best_score, [x1, y1, x2, y2]));
            }
        }

        let kept = greedy_nms(candidates, iou_thr);
        Ok(kept
            .into_iter()
            .map(|(cls, score, b)| VisualBox {
                label: VISION_LABELS[cls].to_string(),
                score,
                bbox: [
                    b[0].round() as i32,
                    b[1].round() as i32,
                    b[2].round() as i32,
                    b[3].round() as i32,
                ],
            })
            .collect())
    }
}

fn box_iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    inter / (area_a + area_b - inter).max(1e-6)
}

fn greedy_nms(
    mut candidates: Vec<(usize, f32, [f32; 4])>,
    iou_thr: f32,
) -> Vec<(usize, f32, [f32; 4])> {
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut kept: Vec<(usize, f32, [f32; 4])> = Vec::new();
    for cand in candidates {
        let suppressed = kept
            .iter()
            .any(|k| k.0 == cand.0 && box_iou(&k.2, &cand.2) > iou_thr);
        if !suppressed {
            kept.push(cand);
        }
    }
    kept
}

fn sha256_box_tag(label: &str, b: &[i32; 4]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(format!("{}:{},{},{},{}", label, b[0], b[1], b[2], b[3]).as_bytes());
    let digest = hasher.finalize();
    digest.iter().take(6).map(|byte| format!("{:02x}", byte)).collect()
}

/// Scan a standalone image (JPG/PNG phone photo of KTP, KK, SIM, form) into a `ScannedDocument`
/// compatible with both the GPUI interactive reviewer and forensic burning.
pub fn scan_image_with_vision(
    vision: &mut RedaktaVisionEngine,
    input_image: impl AsRef<Path>,
    opts: &RedactOptions,
) -> Result<ScannedDocument> {
    let input_path = input_image.as_ref();
    let t0 = Instant::now();
    let rgb = image::open(input_path)
        .with_context(|| format!("Failed to open image {}", input_path.display()))?
        .to_rgb8();

    let conf = opts.min_score.clamp(0.10, 0.99);
    let boxes = vision.predict_image(&rgb, conf, 0.45)?;
    let mut findings = Vec::new();
    for (idx, vb) in boxes.into_iter().enumerate() {
        if !opts.label_enabled(&vb.label) {
            continue;
        }
        let b = vb.bbox;
        let pad = 3;
        let padded = [
            (b[0] - pad).max(0),
            (b[1] - pad).max(0),
            (b[2] + pad).min(rgb.width() as i32),
            (b[3] + pad).min(rgb.height() as i32),
        ];
        findings.push(ScannedFinding {
            id: idx,
            page: 1,
            mode: "vision_pixel_burn".to_string(),
            sha256_prefix: sha256_box_tag(&vb.label, &padded),
            text: format!(
                "[visual box {}x{} @ {},{}]",
                padded[2] - padded[0],
                padded[3] - padded[1],
                padded[0],
                padded[1]
            ),
            label: vb.label,
            score: vb.score,
            rects: vec![padded],
        });
    }

    let width_pt = rgb.width() as f32 * 72.0 / 150.0;
    let height_pt = rgb.height() as f32 * 72.0 / 150.0;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(ScannedDocument {
        input_pdf: input_path.to_path_buf(),
        pages: vec![ScannedPage {
            page_num: 1,
            width_pt,
            height_pt,
            image: rgb,
            used_ocr: false,
            used_vision: true,
            findings,
        }],
        ocr_pages: Vec::new(),
        scan_elapsed_ms: (elapsed_ms * 100.0).round() / 100.0,
    })
}

/// Permanently burn approved findings onto a clean EXIF-stripped PNG image.
pub fn burn_scanned_image(
    scanned: &ScannedDocument,
    active_ids: &HashSet<usize>,
    output_image: impl AsRef<Path>,
) -> Result<RedactReport> {
    let output_path = output_image.as_ref();
    let t0 = Instant::now();
    let page = scanned
        .pages
        .first()
        .context("ScannedDocument has no pages")?;

    let mut burned = page.image.clone();
    let mut labeled_rects: Vec<(String, Vec<[i32; 4]>)> = Vec::new();
    let mut audit_entities: Vec<AuditEntity> = Vec::new();
    let mut counts_by_label: BTreeMap<String, usize> = BTreeMap::new();

    for f in &page.findings {
        if !active_ids.contains(&f.id) {
            continue;
        }
        *counts_by_label.entry(f.label.clone()).or_insert(0) += 1;
        audit_entities.push(AuditEntity {
            page: f.page,
            mode: f.mode.clone(),
            label: f.label.clone(),
            score: f.score,
            char_len: 0,
            sha256_prefix: f.sha256_prefix.clone(),
            n_rects: f.rects.len(),
            text: None,
        });
        labeled_rects.push((f.label.clone(), f.rects.clone()));
    }

    burn_rects_on_image(&mut burned, &labeled_rects);
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    burned
        .save_with_format(output_path, ImageFormat::Png)
        .with_context(|| format!("Failed to save redacted PNG to {}", output_path.display()))?;

    let total_ms = scanned.scan_elapsed_ms + t0.elapsed().as_secs_f64() * 1000.0;
    Ok(RedactReport {
        tool: "redakta-vision-rust-onnx".to_string(),
        model: "nusaterra/redakta-vision-9m (YOLO11s v2.1 ONNX)".to_string(),
        regulation: "UU No. 27 Tahun 2022 (UU PDP)".to_string(),
        input_pdf: scanned.input_pdf.display().to_string(),
        output_pdf: output_path.display().to_string(),
        pages: 1,
        ocr_pages: Vec::new(),
        total_redactions: audit_entities.len(),
        counts_by_label,
        elapsed_ms: (total_ms * 100.0).round() / 100.0,
        ms_per_page: (total_ms * 100.0).round() / 100.0,
        entities: audit_entities,
        preview_before_b64: None,
        preview_after_b64: None,
    })
}

/// Detect whether a file path is an image format handled directly by Redakta Vision.
pub fn is_image_path(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("png" | "jpg" | "jpeg" | "webp")
    )
}

/// Detect whether a file path is a supported PDF or image input for Redakta Workbench.
pub fn is_supported_document_path(path: &Path) -> bool {
    is_image_path(path)
        || matches!(
            path.extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase())
                .as_deref(),
            Some("pdf")
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_image_extension_detection() {
        assert!(is_image_path(Path::new("ktp_whatsapp.JPG")));
        assert!(is_image_path(Path::new("/tmp/scan.png")));
        assert!(is_image_path(Path::new("/tmp/wa_ktp.webp")));
        assert!(!is_image_path(Path::new("surat_kuasa.pdf")));
        assert!(is_supported_document_path(Path::new("surat_kuasa.pdf")));
        assert!(is_supported_document_path(Path::new("photo.WEBP")));
        assert!(!is_supported_document_path(Path::new("notes.txt")));
    }

    #[test]
    fn test_iou_and_greedy_nms() {
        let a = [10.0, 10.0, 50.0, 50.0];
        let b = [12.0, 12.0, 50.0, 50.0];
        let c = [200.0, 200.0, 240.0, 240.0];
        assert!(box_iou(&a, &b) > 0.80);
        assert_eq!(box_iou(&a, &c), 0.0);
        let kept = greedy_nms(vec![(0, 0.7, b), (0, 0.95, a), (0, 0.8, c)], 0.45);
        assert_eq!(kept.len(), 2);
        assert!((kept[0].1 - 0.95).abs() < 1e-5);
    }
}
