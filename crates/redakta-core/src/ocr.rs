//! Offline Tesseract TSV OCR word extraction and pixel bounding-box mapping.

use anyhow::{Context, Result};
use image::{DynamicImage, ImageFormat};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Resolve the offline Tesseract binary path:
/// 1. Explicit override (e.g. from `RedactOptions`)
/// 2. `REDAKTA_TESSERACT_BIN` env var
/// 3. Bundled beside the executable (`resources/tesseract/tesseract(.exe)`, macOS `../Resources/tesseract/tesseract`)
/// 4. Common Windows system install paths (`C:\Program Files\Tesseract-OCR\tesseract.exe`, etc.)
/// 5. Fallback to `"tesseract"` on `PATH`
pub fn resolve_tesseract_bin(explicit: Option<&str>) -> PathBuf {
    if let Some(b) = explicit {
        if !b.trim().is_empty() {
            return PathBuf::from(b);
        }
    }

    if let Ok(env_bin) = std::env::var("REDAKTA_TESSERACT_BIN") {
        let p = PathBuf::from(env_bin);
        if p.exists() {
            return p;
        }
    }

    let exe_name = if cfg!(windows) {
        "tesseract.exe"
    } else {
        "tesseract"
    };

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.join("resources").join("tesseract").join(exe_name));
            candidates.push(parent.join("tesseract").join(exe_name));
            candidates.push(parent.join(exe_name));
            if let Some(contents) = parent.parent() {
                candidates.push(contents.join("Resources").join("tesseract").join(exe_name));
            }
        }
    }

    if cfg!(windows) {
        candidates.push(PathBuf::from(r"C:\Program Files\Tesseract-OCR\tesseract.exe"));
        candidates.push(PathBuf::from(
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ));
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            candidates.push(
                PathBuf::from(local_app)
                    .join("Programs")
                    .join("Tesseract-OCR")
                    .join("tesseract.exe"),
            );
        }
    }

    for c in candidates {
        if c.exists() {
            return c;
        }
    }

    PathBuf::from(exe_name)
}

/// Check whether Tesseract (bundled or on `PATH`) is runnable.
pub fn check_tesseract_available(explicit: Option<&str>) -> (bool, PathBuf) {
    let bin = resolve_tesseract_bin(explicit);
    let mut cmd = Command::new(&bin);
    cmd.arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let ok = cmd
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    (ok, bin)
}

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
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = std::env::temp_dir().join(format!(
        "redakta_ocr_{}_{}.png",
        std::process::id(),
        seq
    ));
    img.save_with_format(&tmp_path, ImageFormat::Png)
        .context("Failed to write temporary page PNG for OCR")?;
    let _cleanup = TempFileGuard(tmp_path.clone());

    let bin = resolve_tesseract_bin(tesseract_bin);
    let mut cmd = Command::new(&bin);
    cmd.arg(&tmp_path)
        .arg("stdout")
        .args(["-l", lang, "--psm", &psm.to_string(), "tsv"]);
    if let Some(dir) = tessdata_dir {
        cmd.arg("--tessdata-dir").arg(dir);
        cmd.env("TESSDATA_PREFIX", dir);
    }
    if let Some(bin_dir) = bin.parent() {
        if bin_dir.is_dir() {
            // Ensure bundled DLLs/shared libs beside tesseract are found cleanly.
            if let Ok(cur_path) = std::env::var("PATH") {
                let sep = if cfg!(windows) { ";" } else { ":" };
                cmd.env("PATH", format!("{}{}{}", bin_dir.display(), sep, cur_path));
            }
        }
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let output = cmd.output().with_context(|| {
        format!(
            "Failed to launch Tesseract OCR (`{}`). Reinstall the full Redakta installer or install Tesseract + `ind` language pack for scanned PDFs.",
            bin.display()
        )
    })?;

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
