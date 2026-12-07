//! Offline Tesseract TSV OCR word extraction and pixel bounding-box mapping.

use anyhow::{Context, Result};
use image::{DynamicImage, ImageFormat};
use std::collections::HashMap;
use std::io::{Cursor, Write};
use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Debug, Clone)]
pub struct OcrWord {
    /// UTF-8 byte start offset in the reconstructed page text.
    pub start: usize,
    /// UTF-8 byte end offset in the reconstructed page text.
    pub end: usize,
    pub text: String,
    pub bbox: [i32; 4], // [x0, y0, x1, y1]
    pub line_key: (i32, i32, i32),
    pub conf: f32,
}

pub fn run_tesseract_tsv(
    img: &DynamicImage,
    lang: &str,
    psm: u8,
    tesseract_bin: Option<&str>,
    tessdata_dir: Option<&Path>,
) -> Result<(String, Vec<OcrWord>)> {
    let mut png_bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
        .context("Failed to encode page image to PNG for OCR")?;

    let bin = tesseract_bin.unwrap_or("tesseract");
    let mut cmd = Command::new(bin);
    cmd.args(["stdin", "stdout", "-l", lang, "--psm", &psm.to_string(), "tsv"]);
    if let Some(dir) = tessdata_dir {
        cmd.arg("--tessdata-dir").arg(dir);
    }
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().with_context(|| {
        format!(
            "Failed to launch Tesseract OCR (`{}`). Install Tesseract + `ind` language pack for scanned PDFs.",
            bin
        )
    })?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&png_bytes)?;
    }

    let output = child.wait_with_output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("Tesseract OCR failed ({}): {}", output.status, stderr.trim());
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut lines_iter = stdout.lines();
    let _header = lines_iter.next();

    let mut words = Vec::new();
    let mut linear = String::new();
    let mut prev_line: Option<(i32, i32, i32)> = None;

    for row in lines_iter {
        let cols: Vec<&str> = row.split('\t').collect();
        if cols.len() < 12 {
            continue;
        }
        let level: i32 = cols[0].parse().unwrap_or(0);
        if level != 5 {
            continue;
        }
        let wtext = cols[11].trim();
        if wtext.is_empty() {
            continue;
        }
        let left: i32 = cols[6].parse().unwrap_or(0);
        let top: i32 = cols[7].parse().unwrap_or(0);
        let width: i32 = cols[8].parse().unwrap_or(0);
        let height: i32 = cols[9].parse().unwrap_or(0);
        if width <= 0 || height <= 0 {
            continue;
        }
        let conf: f32 = cols[10].parse().unwrap_or(0.0);
        let line_key = (
            cols[2].parse().unwrap_or(0),
            cols[3].parse().unwrap_or(0),
            cols[4].parse().unwrap_or(0),
        );

        if let Some(prev) = prev_line {
            if prev == line_key {
                linear.push(' ');
            } else {
                linear.push('\n');
            }
        }

        let start = linear.len();
        linear.push_str(wtext);
        let end = linear.len();

        words.push(OcrWord {
            start,
            end,
            text: wtext.to_string(),
            bbox: [left, top, left + width, top + height],
            line_key,
            conf,
        });
        prev_line = Some(line_key);
    }

    Ok((linear, words))
}

pub fn span_to_ocr_pixel_boxes(
    span_start: usize,
    span_end: usize,
    words: &[OcrWord],
    pad_px: i32,
) -> Vec<[i32; 4]> {
    let mut by_line: HashMap<(i32, i32, i32), Vec<[i32; 4]>> = HashMap::new();
    let mut order: Vec<(i32, i32, i32)> = Vec::new();

    for w in words {
        if w.end <= span_start {
            continue;
        }
        if w.start >= span_end {
            break;
        }
        if !by_line.contains_key(&w.line_key) {
            order.push(w.line_key);
        }
        by_line.entry(w.line_key).or_default().push(w.bbox);
    }

    let mut rects = Vec::with_capacity(order.len());
    for lk in order {
        let pts = &by_line[&lk];
        let x0 = (pts.iter().map(|p| p[0]).min().unwrap_or(0) - pad_px).max(0);
        let y0 = (pts.iter().map(|p| p[1]).min().unwrap_or(0) - (pad_px / 2).max(2)).max(0);
        let x1 = pts.iter().map(|p| p[2]).max().unwrap_or(0) + pad_px;
        let y1 = pts.iter().map(|p| p[3]).max().unwrap_or(0) + (pad_px / 2).max(2);
        rects.push([x0, y0, x1, y1]);
    }
    rects
}
