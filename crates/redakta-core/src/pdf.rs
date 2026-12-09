//! PDF extraction (PDFium), irreversible pixel-burn redaction, and clean zero-PII PDF writer.

use crate::engine::RedaktaEngine;
use crate::ocr::{run_tesseract_tsv, span_to_ocr_pixel_boxes};
use crate::{AuditEntity, DetectedSpan, OcrMode, RedactOptions, RedactReport};
use ab_glyph::{FontRef, PxScale};
use anyhow::{Context, Result};
use base64::Engine as _;
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use imageproc::drawing::{draw_filled_rect_mut, draw_text_mut, text_size};
use imageproc::rect::Rect;
use pdfium_render::prelude::*;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

static LABEL_FONT_BYTES: &[u8] = include_bytes!("../assets/label-bold.ttf");

#[derive(Debug, Clone)]
struct CharBox {
    byte_start: usize,
    byte_end: usize,
    /// Bounding box in PDF points (left, bottom, right, top — origin bottom-left).
    rect: [f32; 4],
    line_id: usize,
}

fn sha256_prefix_12(s: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(s.as_bytes());
    let digest = hasher.finalize();
    digest.iter().take(6).map(|b| format!("{:02x}", b)).collect()
}

pub fn has_pdfium_library(dir: &Path) -> bool {
    Pdfium::pdfium_platform_library_name_at_path(dir).exists()
}

pub fn bind_pdfium(pdfium_lib_dir: Option<&Path>) -> Result<Pdfium> {
    if let Some(dir) = pdfium_lib_dir {
        let lib_path = Pdfium::pdfium_platform_library_name_at_path(dir);
        if lib_path.exists() {
            let bindings = Pdfium::bind_to_library(&lib_path).with_context(|| {
                format!("Failed to bind PDFium library at {}", lib_path.display())
            })?;
            return Ok(Pdfium::new(bindings));
        }
    }

    // Try alongside the executable, current working dir, then system paths.
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.to_path_buf());
            candidates.push(parent.join("libs"));
            candidates.push(parent.join("resources").join("libs"));
            if let Some(grand) = parent.parent() {
                candidates.push(grand.join("Resources").join("libs"));
                candidates.push(grand.join("lib"));
            }
        }
    }
    if let Ok(env_dir) = std::env::var("REDAKTA_PDFIUM_DIR") {
        candidates.push(PathBuf::from(env_dir));
    }
    candidates.push(PathBuf::from("."));

    for dir in candidates {
        let lib_path = Pdfium::pdfium_platform_library_name_at_path(&dir);
        if lib_path.exists() {
            if let Ok(bindings) = Pdfium::bind_to_library(&lib_path) {
                return Ok(Pdfium::new(bindings));
            }
        }
    }

    let bindings = Pdfium::bind_to_system_library().context(
        "Could not locate libpdfium (set REDAKTA_PDFIUM_DIR or bundle pdfium next to the binary)",
    )?;
    Ok(Pdfium::new(bindings))
}

fn extract_digital_page_text(page: &PdfPage) -> Result<(String, Vec<CharBox>)> {
    let text_obj = page.text().context("Failed to read PDF text layer")?;
    let mut linear = String::new();
    let mut boxes: Vec<CharBox> = Vec::new();

    let mut line_id: usize = 0;
    let mut prev_line_y: Option<f32> = None;
    let mut prev_right: Option<f32> = None;
    let mut prev_font_size: f32 = 10.0;

    for ch in text_obj.chars().iter() {
        let Some(c) = ch.unicode_char() else {
            continue;
        };
        if c == '\r' {
            continue;
        }
        if c == '\n' {
            if !linear.ends_with('\n') && !linear.is_empty() {
                linear.push('\n');
            }
            line_id += 1;
            prev_line_y = None;
            prev_right = None;
            continue;
        }
        if c.is_control() && c != '\t' {
            continue;
        }

        // Use loose_bounds (font ascent/descent cell) for consistent line height & baseline tracking,
        // so punctuation like '.', '-', ',' stays on the exact same line as digits and letters.
        let bounds = ch.loose_bounds().or_else(|_| ch.tight_bounds());
        let Ok(rect) = bounds else {
            if c.is_whitespace() && !linear.ends_with(' ') && !linear.ends_with('\n') {
                linear.push(' ');
            }
            continue;
        };

        let left = rect.left().value;
        let bottom = rect.bottom().value;
        let right = rect.right().value;
        let top = rect.top().value;
        let font_sz = ch.unscaled_font_size().value.max((top - bottom).abs()).max(6.0);
        let line_y = ch.origin_y().map(|p| p.value).unwrap_or(bottom);

        if let Some(py) = prev_line_y {
            let y_diff = (line_y - py).abs();
            let line_thresh = prev_font_size.max(font_sz) * 0.60;
            if y_diff > line_thresh {
                if !linear.ends_with('\n') && !linear.is_empty() {
                    linear.push('\n');
                }
                line_id += 1;
                prev_right = None;
            } else if let Some(pr) = prev_right {
                let x_gap = left - pr;
                if x_gap < -(prev_font_size * 1.5) {
                    if !linear.ends_with('\n') && !linear.is_empty() {
                        linear.push('\n');
                    }
                    line_id += 1;
                } else if x_gap > (prev_font_size * 0.22).max(1.8)
                    && !c.is_whitespace()
                    && !linear.ends_with(' ')
                    && !linear.ends_with('\n')
                    && !linear.is_empty()
                {
                    linear.push(' ');
                }
            }
        }

        let byte_start = linear.len();
        linear.push(c);
        let byte_end = linear.len();

        if !c.is_whitespace() && (right - left) > 0.05 && (top - bottom) > 0.05 {
            boxes.push(CharBox {
                byte_start,
                byte_end,
                rect: [left, bottom, right, top],
                line_id,
            });
            prev_line_y = Some(line_y);
            prev_right = Some(right);
            prev_font_size = font_sz;
        }
    }

    Ok((linear, boxes))
}

fn digital_span_to_pixel_boxes(
    span_start: usize,
    span_end: usize,
    boxes: &[CharBox],
    page_w: f32,
    page_h: f32,
    img_w: u32,
    img_h: u32,
    pad_px: i32,
) -> Vec<[i32; 4]> {
    let mut by_line: HashMap<usize, Vec<[f32; 4]>> = HashMap::new();
    let mut order: Vec<usize> = Vec::new();

    for cb in boxes {
        if cb.byte_end <= span_start {
            continue;
        }
        if cb.byte_start >= span_end {
            break;
        }
        if !by_line.contains_key(&cb.line_id) {
            order.push(cb.line_id);
        }
        by_line.entry(cb.line_id).or_default().push(cb.rect);
    }

    let sx = img_w as f32 / page_w.max(1.0);
    let sy = img_h as f32 / page_h.max(1.0);

    let mut rects = Vec::with_capacity(order.len());
    for lid in order {
        let pts = &by_line[&lid];
        let min_l = pts.iter().map(|r| r[0]).fold(f32::INFINITY, f32::min);
        let min_b = pts.iter().map(|r| r[1]).fold(f32::INFINITY, f32::min);
        let max_r = pts.iter().map(|r| r[2]).fold(f32::NEG_INFINITY, f32::max);
        let max_t = pts.iter().map(|r| r[3]).fold(f32::NEG_INFINITY, f32::max);

        let x0 = ((min_l * sx).floor() as i32 - pad_px).clamp(0, img_w as i32 - 1);
        let x1 = ((max_r * sx).ceil() as i32 + pad_px).clamp(x0 + 1, img_w as i32);
        let y0 = (((page_h - max_t) * sy).floor() as i32 - (pad_px / 2).max(2))
            .clamp(0, img_h as i32 - 1);
        let y1 = (((page_h - min_b) * sy).ceil() as i32 + (pad_px / 2).max(2))
            .clamp(y0 + 1, img_h as i32);
        rects.push([x0, y0, x1, y1]);
    }
    rects
}

pub(crate) fn burn_rects_on_image(
    img: &mut RgbImage,
    labeled_rects: &[(String, Vec<[i32; 4]>)],
) {
    let font = FontRef::try_from_slice(LABEL_FONT_BYTES).ok();
    let fill = Rgb([22, 21, 19]); // NusaTerra archival ink (#161513)
    let text_col = Rgb([245, 242, 235]); // NusaTerra warm paper (#f5f2eb)
    let img_w = img.width() as i32;
    let img_h = img.height() as i32;

    for (label, rects) in labeled_rects {
        for (idx, &[x0, y0, x1, y1]) in rects.iter().enumerate() {
            let rx0 = x0.clamp(0, img_w - 1);
            let ry0 = y0.clamp(0, img_h - 1);
            let rw = (x1.clamp(rx0 + 1, img_w) - rx0) as u32;
            let rh = (y1.clamp(ry0 + 1, img_h) - ry0) as u32;
            if rw == 0 || rh == 0 {
                continue;
            }
            draw_filled_rect_mut(img, Rect::at(rx0, ry0).of_size(rw, rh), fill);

            if idx == 0 {
                if let Some(ref f) = font {
                    let tag = format!("[{}]", label);
                    let font_px = ((rh as f32) * 0.64).clamp(11.0, 24.0);
                    let scale = PxScale::from(font_px);
                    let (tw, th) = text_size(scale, f, &tag);
                    if tw + 6 <= rw {
                        let tx = rx0 + ((rw - tw) / 2) as i32;
                        let ty = ry0 + ((rh.saturating_sub(th)) / 2) as i32;
                        draw_text_mut(img, text_col, tx, ty, scale, f, &tag);
                    }
                }
            }
        }
    }
}

fn encode_jpeg(img: &RgbImage, quality: u8) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut buf, quality);
    enc.encode(img.as_raw(), img.width(), img.height(), image::ExtendedColorType::Rgb8)?;
    Ok(buf)
}

fn encode_preview_png_b64(img: &RgbImage, max_width: u32) -> Result<String> {
    let dyn_img = DynamicImage::ImageRgb8(img.clone());
    let resized = if img.width() > max_width {
        let new_h = ((img.height() as f64) * (max_width as f64 / img.width() as f64)).round() as u32;
        dyn_img.resize(max_width, new_h.max(1), image::imageops::FilterType::Triangle)
    } else {
        dyn_img
    };
    let mut png_bytes = Vec::new();
    resized.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)?;
    Ok(base64::engine::general_purpose::STANDARD.encode(png_bytes))
}

struct PdfJpegPage {
    width_pt: f32,
    height_pt: f32,
    img_w: u32,
    img_h: u32,
    jpeg: Vec<u8>,
}

/// Write a clean, minimal, spec-compliant PDF 1.4 containing only redacted JPEG pages
/// and zero original text streams or document metadata.
fn write_clean_jpeg_pdf(output_path: &Path, pages: &[PdfJpegPage]) -> Result<()> {
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");

    // Object numbering:
    // 1 = Catalog, 2 = Pages, 3 = Info
    // For page i (0..N): img = 4 + 3*i, content = 5 + 3*i, page = 6 + 3*i
    let n = pages.len();
    let total_objs = 3 + 3 * n;
    let mut offsets: Vec<usize> = vec![0; total_objs + 1];

    // Obj 1: Catalog
    offsets[1] = out.len();
    out.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    // Obj 2: Pages
    offsets[2] = out.len();
    let kids: Vec<String> = (0..n).map(|i| format!("{} 0 R", 6 + 3 * i)).collect();
    let pages_dict = format!(
        "2 0 obj\n<< /Type /Pages /Kids [{}] /Count {} >>\nendobj\n",
        kids.join(" "),
        n
    );
    out.extend_from_slice(pages_dict.as_bytes());

    // Obj 3: Clean metadata (zero original author/title/keywords)
    offsets[3] = out.len();
    out.extend_from_slice(
        b"3 0 obj\n<< /Producer (Redakta by NusaTerra - Offline UU PDP 27/2022 Redactor) /Creator (Redakta) >>\nendobj\n",
    );

    for (i, p) in pages.iter().enumerate() {
        let img_id = 4 + 3 * i;
        let content_id = 5 + 3 * i;
        let page_id = 6 + 3 * i;

        // Image XObject
        offsets[img_id] = out.len();
        let img_hdr = format!(
            "{} 0 obj\n<< /Type /XObject /Subtype /Image /Width {} /Height {} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {} >>\nstream\n",
            img_id, p.img_w, p.img_h, p.jpeg.len()
        );
        out.extend_from_slice(img_hdr.as_bytes());
        out.extend_from_slice(&p.jpeg);
        out.extend_from_slice(b"\nendstream\nendobj\n");

        // Content stream
        let content_stream = format!(
            "q\n{:.2} 0 0 {:.2} 0 0 cm\n/Im0 Do\nQ\n",
            p.width_pt, p.height_pt
        );
        offsets[content_id] = out.len();
        let content_obj = format!(
            "{} 0 obj\n<< /Length {} >>\nstream\n{}endstream\nendobj\n",
            content_id,
            content_stream.len(),
            content_stream
        );
        out.extend_from_slice(content_obj.as_bytes());

        // Page object
        offsets[page_id] = out.len();
        let page_obj = format!(
            "{} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {:.2} {:.2}] /Resources << /XObject << /Im0 {} 0 R >> >> /Contents {} 0 R >>\nendobj\n",
            page_id, p.width_pt, p.height_pt, img_id, content_id
        );
        out.extend_from_slice(page_obj.as_bytes());
    }

    let xref_offset = out.len();
    let xref_hdr = format!("xref\n0 {}\n0000000000 65535 f \n", total_objs + 1);
    out.extend_from_slice(xref_hdr.as_bytes());
    for off in offsets.iter().skip(1) {
        let line = format!("{:010} 00000 n \n", off);
        out.extend_from_slice(line.as_bytes());
    }

    let trailer = format!(
        "trailer\n<< /Size {} /Root 1 0 R /Info 3 0 R >>\nstartxref\n{}\n%%EOF\n",
        total_objs + 1,
        xref_offset
    );
    out.extend_from_slice(trailer.as_bytes());

    let mut f = File::create(output_path)
        .with_context(|| format!("Failed to create output PDF {}", output_path.display()))?;
    f.write_all(&out)?;
    Ok(())
}

/// Redact a digital or scanned PDF end-to-end and return a structured UU PDP audit report.
pub fn redact_pdf(
    engine: &mut RedaktaEngine,
    pdfium: &Pdfium,
    input_pdf: impl AsRef<Path>,
    output_pdf: impl AsRef<Path>,
    opts: &RedactOptions,
) -> Result<RedactReport> {
    let input_path = input_pdf.as_ref();
    let output_path = output_pdf.as_ref();
    let t0 = Instant::now();

    let doc = pdfium
        .load_pdf_from_file(input_path, None)
        .with_context(|| format!("Failed to open PDF {}", input_path.display()))?;

    let n_pages = doc.pages().len() as usize;
    let mut out_pages: Vec<PdfJpegPage> = Vec::with_capacity(n_pages);
    let mut audit_entities: Vec<AuditEntity> = Vec::new();
    let mut counts_by_label: BTreeMap<String, usize> = BTreeMap::new();
    let mut ocr_pages: Vec<usize> = Vec::new();
    let mut preview_before_b64: Option<String> = None;
    let mut preview_after_b64: Option<String> = None;

    for p_idx in 0..n_pages {
        let page = doc
            .pages()
            .get(p_idx as u16)
            .with_context(|| format!("Failed to load page {}", p_idx + 1))?;
        let page_w = page.width().value;
        let page_h = page.height().value;

        let target_w = ((page_w / 72.0) * opts.dpi as f32).round().max(100.0) as i32;
        let render_cfg = PdfRenderConfig::new()
            .set_target_width(target_w)
            .render_form_data(true)
            .render_annotations(true);

        let rendered: DynamicImage = page
            .render_with_config(&render_cfg)
            .context("Failed to rasterize PDF page")?
            .as_image();
        let mut rgb_img = rendered.to_rgb8();
        let img_w = rgb_img.width();
        let img_h = rgb_img.height();

        if opts.include_preview && p_idx == 0 {
            preview_before_b64 = Some(encode_preview_png_b64(&rgb_img, 960)?);
        }

        let (digital_text, digital_boxes) = extract_digital_page_text(&page)?;
        let use_ocr = match opts.ocr_mode {
            OcrMode::Always => true,
            OcrMode::Never | OcrMode::Vision => false,
            OcrMode::Auto => digital_text.trim().chars().count() < 25,
        };

        let mut labeled_rects: Vec<(String, Vec<[i32; 4]>)> = Vec::new();
        let mode_str: &str;

        if use_ocr {
            ocr_pages.push(p_idx + 1);
            mode_str = "ocr_pixel_burn";
            let tessdata = opts.tessdata_dir.as_deref().map(Path::new);
            let (ocr_text, ocr_words) = run_tesseract_tsv(
                &rendered,
                "ind+eng",
                6,
                opts.tesseract_bin.as_deref(),
                tessdata,
            )?;
            let spans: Vec<DetectedSpan> = engine.predict_text(&ocr_text)?;
            for sp in spans {
                if sp.score < opts.min_score || !opts.label_enabled(&sp.label) {
                    continue;
                }
                let rects = span_to_ocr_pixel_boxes(sp.start, sp.end, &ocr_words, 4);
                if rects.is_empty() {
                    continue;
                }
                *counts_by_label.entry(sp.label.clone()).or_insert(0) += 1;
                audit_entities.push(AuditEntity {
                    page: p_idx + 1,
                    mode: mode_str.to_string(),
                    label: sp.label.clone(),
                    score: sp.score,
                    char_len: sp.text.chars().count(),
                    sha256_prefix: sha256_prefix_12(&sp.text),
                    n_rects: rects.len(),
                    text: if opts.include_raw_in_audit {
                        Some(sp.text)
                    } else {
                        None
                    },
                });
                labeled_rects.push((sp.label, rects));
            }
        } else {
            mode_str = "forensic_pixel_burn";
            let spans: Vec<DetectedSpan> = engine.predict_text(&digital_text)?;
            for sp in spans {
                if sp.score < opts.min_score || !opts.label_enabled(&sp.label) {
                    continue;
                }
                let rects = digital_span_to_pixel_boxes(
                    sp.start,
                    sp.end,
                    &digital_boxes,
                    page_w,
                    page_h,
                    img_w,
                    img_h,
                    4,
                );
                if rects.is_empty() {
                    continue;
                }
                *counts_by_label.entry(sp.label.clone()).or_insert(0) += 1;
                audit_entities.push(AuditEntity {
                    page: p_idx + 1,
                    mode: mode_str.to_string(),
                    label: sp.label.clone(),
                    score: sp.score,
                    char_len: sp.text.chars().count(),
                    sha256_prefix: sha256_prefix_12(&sp.text),
                    n_rects: rects.len(),
                    text: if opts.include_raw_in_audit {
                        Some(sp.text)
                    } else {
                        None
                    },
                });
                labeled_rects.push((sp.label, rects));
            }
        }

        burn_rects_on_image(&mut rgb_img, &labeled_rects);

        if opts.include_preview && p_idx == 0 {
            preview_after_b64 = Some(encode_preview_png_b64(&rgb_img, 960)?);
        }

        let jpeg = encode_jpeg(&rgb_img, 92)?;
        out_pages.push(PdfJpegPage {
            width_pt: page_w,
            height_pt: page_h,
            img_w,
            img_h,
            jpeg,
        });
    }

    write_clean_jpeg_pdf(output_path, &out_pages)?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(RedactReport {
        tool: "redakta-rust-onnx-int8".to_string(),
        model: "nusaterra/redakta-pdp-278m (INT8 ONNX)".to_string(),
        regulation: "UU No. 27 Tahun 2022 (UU PDP)".to_string(),
        input_pdf: input_path.display().to_string(),
        output_pdf: output_path.display().to_string(),
        pages: n_pages,
        ocr_pages,
        total_redactions: audit_entities.len(),
        counts_by_label,
        elapsed_ms: (elapsed_ms * 100.0).round() / 100.0,
        ms_per_page: ((elapsed_ms / n_pages.max(1) as f64) * 100.0).round() / 100.0,
        entities: audit_entities,
        preview_before_b64,
        preview_after_b64,
    })
}

/// Interactive review finding returned by `scan_pdf` before irreversible burn.
#[derive(Debug, Clone)]
pub struct ScannedFinding {
    pub id: usize,
    pub page: usize,
    pub mode: String,
    pub label: String,
    pub score: f32,
    pub text: String,
    pub sha256_prefix: String,
    pub rects: Vec<[i32; 4]>,
}

#[derive(Debug, Clone)]
pub struct ScannedPage {
    pub page_num: usize,
    pub width_pt: f32,
    pub height_pt: f32,
    pub image: RgbImage,
    pub used_ocr: bool,
    pub used_vision: bool,
    pub findings: Vec<ScannedFinding>,
}

#[derive(Debug, Clone)]
pub struct ScannedDocument {
    pub input_pdf: PathBuf,
    pub pages: Vec<ScannedPage>,
    pub ocr_pages: Vec<usize>,
    pub scan_elapsed_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewStyle {
    Original,
    ReviewOverlay,
    Burned,
}

fn draw_review_overlay_on_image(
    img: &mut RgbImage,
    findings: &[ScannedFinding],
    active_ids: &HashSet<usize>,
) {
    let img_w = img.width() as i32;
    let img_h = img.height() as i32;
    let font = FontRef::try_from_slice(LABEL_FONT_BYTES).ok();

    for f in findings {
        let is_active = active_ids.contains(&f.id);
        let (tint, border, alpha): ([u8; 3], [u8; 3], f32) = if is_active {
            ([239, 68, 68], [220, 38, 38], 0.24) // Razor crimson review highlight
        } else {
            ([148, 163, 184], [148, 163, 184], 0.12) // Muted excluded finding
        };

        for (idx, &[x0, y0, x1, y1]) in f.rects.iter().enumerate() {
            let rx0 = x0.clamp(0, img_w - 1);
            let ry0 = y0.clamp(0, img_h - 1);
            let rx1 = x1.clamp(rx0 + 1, img_w);
            let ry1 = y1.clamp(ry0 + 1, img_h);

            // Alpha-blend highlight fill so underlying text stays readable during review
            for y in ry0..ry1 {
                for x in rx0..rx1 {
                    let is_border = x < rx0 + 2 || x >= rx1 - 2 || y < ry0 + 2 || y >= ry1 - 2;
                    let px = img.get_pixel_mut(x as u32, y as u32);
                    if is_border {
                        if is_active || ((x + y) / 4) % 2 == 0 {
                            px.0 = border;
                        }
                    } else {
                        for c in 0..3 {
                            let orig = px.0[c] as f32;
                            px.0[c] = (orig * (1.0 - alpha) + tint[c] as f32 * alpha).round() as u8;
                        }
                    }
                }
            }

            // Draw compact floating entity tag above the first rect when active
            if idx == 0 && is_active {
                if let Some(ref font_ref) = font {
                    let tag = format!(" {} ", f.label);
                    let scale = PxScale::from(14.0);
                    let (tw, th) = text_size(scale, font_ref, &tag);
                    let badge_w = (tw + 6).min((img_w - rx0).max(1) as u32);
                    let badge_h = th + 4;
                    let by = (ry0 - badge_h as i32).max(0);
                    draw_filled_rect_mut(
                        img,
                        Rect::at(rx0, by).of_size(badge_w, badge_h),
                        Rgb(border),
                    );
                    draw_text_mut(
                        img,
                        Rgb([255, 255, 255]),
                        rx0 + 3,
                        by + 2,
                        scale,
                        font_ref,
                        &tag,
                    );
                }
            }
        }
    }
}

/// Non-destructively scan a PDF (digital or scanned OCR) for interactive review before burning.
pub fn scan_pdf(
    engine: &mut RedaktaEngine,
    pdfium: &Pdfium,
    input_pdf: impl AsRef<Path>,
    opts: &RedactOptions,
) -> Result<ScannedDocument> {
    let input_path = input_pdf.as_ref();
    let t0 = Instant::now();

    let doc = pdfium
        .load_pdf_from_file(input_path, None)
        .with_context(|| format!("Failed to open PDF {}", input_path.display()))?;

    let n_pages = doc.pages().len() as usize;
    let mut pages: Vec<ScannedPage> = Vec::with_capacity(n_pages);
    let mut ocr_pages: Vec<usize> = Vec::new();
    let mut next_id: usize = 0;

    for p_idx in 0..n_pages {
        let page = doc
            .pages()
            .get(p_idx as u16)
            .with_context(|| format!("Failed to load page {}", p_idx + 1))?;
        let page_w = page.width().value;
        let page_h = page.height().value;

        let target_w = ((page_w / 72.0) * opts.dpi as f32).round().max(100.0) as i32;
        let render_cfg = PdfRenderConfig::new()
            .set_target_width(target_w)
            .render_form_data(true)
            .render_annotations(true);

        let rendered: DynamicImage = page
            .render_with_config(&render_cfg)
            .context("Failed to rasterize PDF page")?
            .as_image();
        let rgb_img = rendered.to_rgb8();
        let img_w = rgb_img.width();
        let img_h = rgb_img.height();

        let (digital_text, digital_boxes) = extract_digital_page_text(&page)?;
        let use_ocr = match opts.ocr_mode {
            OcrMode::Always => true,
            OcrMode::Never | OcrMode::Vision => false,
            OcrMode::Auto => digital_text.trim().chars().count() < 25,
        };

        let mut findings: Vec<ScannedFinding> = Vec::new();

        if use_ocr {
            ocr_pages.push(p_idx + 1);
            let tessdata = opts.tessdata_dir.as_deref().map(Path::new);
            let (ocr_text, ocr_words) = run_tesseract_tsv(
                &rendered,
                "ind+eng",
                6,
                opts.tesseract_bin.as_deref(),
                tessdata,
            )?;
            let spans: Vec<DetectedSpan> = engine.predict_text(&ocr_text)?;
            for sp in spans {
                if sp.score < opts.min_score || !opts.label_enabled(&sp.label) {
                    continue;
                }
                let rects = span_to_ocr_pixel_boxes(sp.start, sp.end, &ocr_words, 4);
                if rects.is_empty() {
                    continue;
                }
                let id = next_id;
                next_id += 1;
                findings.push(ScannedFinding {
                    id,
                    page: p_idx + 1,
                    mode: "ocr_pixel_burn".to_string(),
                    label: sp.label,
                    score: sp.score,
                    sha256_prefix: sha256_prefix_12(&sp.text),
                    text: sp.text,
                    rects,
                });
            }
        } else {
            let spans: Vec<DetectedSpan> = engine.predict_text(&digital_text)?;
            for sp in spans {
                if sp.score < opts.min_score || !opts.label_enabled(&sp.label) {
                    continue;
                }
                let rects = digital_span_to_pixel_boxes(
                    sp.start,
                    sp.end,
                    &digital_boxes,
                    page_w,
                    page_h,
                    img_w,
                    img_h,
                    4,
                );
                if rects.is_empty() {
                    continue;
                }
                let id = next_id;
                next_id += 1;
                findings.push(ScannedFinding {
                    id,
                    page: p_idx + 1,
                    mode: "forensic_pixel_burn".to_string(),
                    label: sp.label,
                    score: sp.score,
                    sha256_prefix: sha256_prefix_12(&sp.text),
                    text: sp.text,
                    rects,
                });
            }
        }

        pages.push(ScannedPage {
            page_num: p_idx + 1,
            width_pt: page_w,
            height_pt: page_h,
            image: rgb_img,
            used_ocr: use_ocr,
            used_vision: false,
            findings,
        });
    }

    let scan_elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(ScannedDocument {
        input_pdf: input_path.to_path_buf(),
        pages,
        ocr_pages,
        scan_elapsed_ms: (scan_elapsed_ms * 100.0).round() / 100.0,
    })
}

/// Render a single scanned page as PNG bytes for the desktop viewport in Original, ReviewOverlay, or Burned style.
pub fn render_page_preview_png(
    page: &ScannedPage,
    active_ids: &HashSet<usize>,
    style: PreviewStyle,
    max_width: u32,
) -> Result<Vec<u8>> {
    let mut canvas = page.image.clone();
    match style {
        PreviewStyle::Original => {}
        PreviewStyle::ReviewOverlay => {
            draw_review_overlay_on_image(&mut canvas, &page.findings, active_ids);
        }
        PreviewStyle::Burned => {
            let labeled_rects: Vec<(String, Vec<[i32; 4]>)> = page
                .findings
                .iter()
                .filter(|f| active_ids.contains(&f.id))
                .map(|f| (f.label.clone(), f.rects.clone()))
                .collect();
            burn_rects_on_image(&mut canvas, &labeled_rects);
        }
    }

    let dyn_img = DynamicImage::ImageRgb8(canvas);
    let resized = if page.image.width() > max_width {
        let new_h = ((page.image.height() as f64) * (max_width as f64 / page.image.width() as f64))
            .round() as u32;
        dyn_img.resize(max_width, new_h.max(1), image::imageops::FilterType::Triangle)
    } else {
        dyn_img
    };
    let mut png_bytes = Vec::new();
    resized.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)?;
    Ok(png_bytes)
}

/// Permanently burn only the approved `active_ids` findings from a `ScannedDocument` to a clean zero-text PDF.
pub fn burn_scanned_pdf(
    scanned: &ScannedDocument,
    active_ids: &HashSet<usize>,
    output_pdf: impl AsRef<Path>,
    include_raw_in_audit: bool,
) -> Result<RedactReport> {
    let output_path = output_pdf.as_ref();
    let t0 = Instant::now();
    let n_pages = scanned.pages.len();
    let mut out_pages: Vec<PdfJpegPage> = Vec::with_capacity(n_pages);
    let mut audit_entities: Vec<AuditEntity> = Vec::new();
    let mut counts_by_label: BTreeMap<String, usize> = BTreeMap::new();

    for page in &scanned.pages {
        let mut burned = page.image.clone();
        let mut labeled_rects: Vec<(String, Vec<[i32; 4]>)> = Vec::new();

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
                char_len: f.text.chars().count(),
                sha256_prefix: f.sha256_prefix.clone(),
                n_rects: f.rects.len(),
                text: if include_raw_in_audit {
                    Some(f.text.clone())
                } else {
                    None
                },
            });
            labeled_rects.push((f.label.clone(), f.rects.clone()));
        }

        burn_rects_on_image(&mut burned, &labeled_rects);
        let jpeg = encode_jpeg(&burned, 92)?;
        out_pages.push(PdfJpegPage {
            width_pt: page.width_pt,
            height_pt: page.height_pt,
            img_w: burned.width(),
            img_h: burned.height(),
            jpeg,
        });
    }

    write_clean_jpeg_pdf(output_path, &out_pages)?;

    let burn_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total_ms = scanned.scan_elapsed_ms + burn_ms;
    let is_vision = scanned.pages.iter().any(|p| p.used_vision);
    Ok(RedactReport {
        tool: if is_vision {
            "redakta-vision-rust-onnx".to_string()
        } else {
            "redakta-rust-onnx-int8".to_string()
        },
        model: if is_vision {
            "nusaterra/redakta-vision-9m (YOLO11s v2.1 ONNX)".to_string()
        } else {
            "nusaterra/redakta-pdp-278m (INT8 ONNX)".to_string()
        },
        regulation: "UU No. 27 Tahun 2022 (UU PDP)".to_string(),
        input_pdf: scanned.input_pdf.display().to_string(),
        output_pdf: output_path.display().to_string(),
        pages: n_pages,
        ocr_pages: scanned.ocr_pages.clone(),
        total_redactions: audit_entities.len(),
        counts_by_label,
        elapsed_ms: (total_ms * 100.0).round() / 100.0,
        ms_per_page: ((total_ms / n_pages.max(1) as f64) * 100.0).round() / 100.0,
        entities: audit_entities,
        preview_before_b64: None,
        preview_after_b64: None,
    })
}

/// Scan every page of a PDF using the OCR-free pixel-native `RedaktaVisionEngine` (`NT-005`).
pub fn scan_pdf_with_vision(
    vision: &mut crate::vision::RedaktaVisionEngine,
    pdfium: &Pdfium,
    input_pdf: impl AsRef<Path>,
    opts: &RedactOptions,
) -> Result<ScannedDocument> {
    let input_path = input_pdf.as_ref();
    let t0 = Instant::now();

    let doc = pdfium
        .load_pdf_from_file(input_path, None)
        .with_context(|| format!("Failed to open PDF {}", input_path.display()))?;

    let n_pages = doc.pages().len() as usize;
    let mut pages: Vec<ScannedPage> = Vec::with_capacity(n_pages);
    let mut next_id: usize = 0;
    let conf = opts.min_score.clamp(0.10, 0.99);

    for p_idx in 0..n_pages {
        let page = doc
            .pages()
            .get(p_idx as u16)
            .with_context(|| format!("Failed to load page {}", p_idx + 1))?;
        let page_w = page.width().value;
        let page_h = page.height().value;

        let target_w = ((page_w / 72.0) * opts.dpi.min(180) as f32).round().max(100.0) as i32;
        let render_cfg = PdfRenderConfig::new()
            .set_target_width(target_w)
            .render_form_data(true)
            .render_annotations(true);

        let rgb_img = page
            .render_with_config(&render_cfg)
            .context("Failed to rasterize PDF page")?
            .as_image()
            .to_rgb8();

        let boxes = vision.predict_image(&rgb_img, conf, 0.45)?;
        let mut findings: Vec<ScannedFinding> = Vec::new();
        for vb in boxes {
            if !opts.label_enabled(&vb.label) {
                continue;
            }
            let pad = 3;
            let b = vb.bbox;
            let padded = [
                (b[0] - pad).max(0),
                (b[1] - pad).max(0),
                (b[2] + pad).min(rgb_img.width() as i32),
                (b[3] + pad).min(rgb_img.height() as i32),
            ];
            let id = next_id;
            next_id += 1;
            let tag = format!("{}:{},{},{},{}", vb.label, padded[0], padded[1], padded[2], padded[3]);
            findings.push(ScannedFinding {
                id,
                page: p_idx + 1,
                mode: "vision_pixel_burn".to_string(),
                sha256_prefix: sha256_prefix_12(&tag),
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

        pages.push(ScannedPage {
            page_num: p_idx + 1,
            width_pt: page_w,
            height_pt: page_h,
            image: rgb_img,
            used_ocr: false,
            used_vision: true,
            findings,
        });
    }

    let scan_elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(ScannedDocument {
        input_pdf: input_path.to_path_buf(),
        pages,
        ocr_pages: Vec::new(),
        scan_elapsed_ms: (scan_elapsed_ms * 100.0).round() / 100.0,
    })
}
