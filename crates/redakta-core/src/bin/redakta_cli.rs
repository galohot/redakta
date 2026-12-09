//! Standalone zero-Python Rust CLI for Redakta (NusaTerra) — Text (`NT-004`) + Vision (`NT-005`).

use anyhow::Result;
use redakta_core::engine::RedaktaEngine;
use redakta_core::pdf::{bind_pdfium, burn_scanned_pdf, redact_pdf, scan_pdf_with_vision};
use redakta_core::vision::{burn_scanned_image, is_image_path, scan_image_with_vision, RedaktaVisionEngine};
use redakta_core::{OcrMode, RedactOptions};
use std::collections::HashSet;
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!(
            "Usage:\n  redakta-cli <input.pdf|jpg|png> <output.pdf|png> <model_dir> [--vision path/to/yolo11s.onnx] [--ocr auto|always|never|vision] [--min-score 0.50] [--audit report.json] [--pdfium-dir DIR] [--tessdata-dir DIR]"
        );
        std::process::exit(1);
    }

    let input_path = PathBuf::from(&args[1]);
    let output_path = PathBuf::from(&args[2]);
    let model_dir = PathBuf::from(&args[3]);

    let mut opts = RedactOptions::default();
    let mut audit_path: Option<PathBuf> = None;
    let mut pdfium_dir: Option<PathBuf> = None;
    let mut vision_model: Option<PathBuf> = None;
    let mut custom_score = false;

    let mut i = 4;
    while i < args.len() {
        match args[i].as_str() {
            "--ocr" if i + 1 < args.len() => {
                opts.ocr_mode = match args[i + 1].as_str() {
                    "always" => OcrMode::Always,
                    "never" => OcrMode::Never,
                    "vision" => OcrMode::Vision,
                    _ => OcrMode::Auto,
                };
                i += 2;
            }
            "--vision" if i + 1 < args.len() => {
                vision_model = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--min-score" if i + 1 < args.len() => {
                opts.min_score = args[i + 1].parse().unwrap_or(0.50);
                custom_score = true;
                i += 2;
            }
            "--audit" if i + 1 < args.len() => {
                audit_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--pdfium-dir" if i + 1 < args.len() => {
                pdfium_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--tessdata-dir" if i + 1 < args.len() => {
                opts.tessdata_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--include-raw-audit" => {
                opts.include_raw_in_audit = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    // Auto-discover bundled tessdata alongside executable when not explicitly provided
    if opts.tessdata_dir.is_none() {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                let mut cand = vec![
                    parent.join("resources").join("tessdata"),
                    parent.join("tessdata"),
                ];
                if let Some(contents) = parent.parent() {
                    cand.push(contents.join("Resources").join("tessdata"));
                }
                if let Some(found) = cand.into_iter().find(|p| p.join("ind.traineddata").exists()) {
                    opts.tessdata_dir = Some(found.display().to_string());
                }
            }
        }
    }

    // Auto-discover vision ONNX when model_dir itself is a .onnx file or contains yolo11s_v2_1_9m_1024.onnx
    if vision_model.is_none() {
        if model_dir.extension().and_then(|e| e.to_str()) == Some("onnx") {
            vision_model = Some(model_dir.clone());
        } else {
            let candidate = model_dir.join("yolo11s_v2_1_9m_1024.onnx");
            if candidate.exists() {
                vision_model = Some(candidate);
            }
        }
    }

    let report = if is_image_path(&input_path) {
        let vpath = vision_model.ok_or_else(|| {
            anyhow::anyhow!("Image input requires --vision <path/to/yolo11s_v2_1_9m_1024.onnx>")
        })?;
        if !custom_score {
            opts.min_score = 0.35;
        }
        let mut vision = RedaktaVisionEngine::load(&vpath, 0)?;
        let scanned = scan_image_with_vision(&mut vision, &input_path, &opts)?;
        let all_ids: HashSet<usize> = scanned.pages[0].findings.iter().map(|f| f.id).collect();
        burn_scanned_image(&scanned, &all_ids, &output_path)?
    } else if opts.ocr_mode == OcrMode::Vision {
        let vpath = vision_model.ok_or_else(|| {
            anyhow::anyhow!("--ocr vision requires --vision <path/to/yolo11s_v2_1_9m_1024.onnx>")
        })?;
        if !custom_score {
            opts.min_score = 0.35;
        }
        let mut vision = RedaktaVisionEngine::load(&vpath, 0)?;
        let pdfium = bind_pdfium(pdfium_dir.as_deref())?;
        let scanned = scan_pdf_with_vision(&mut vision, &pdfium, &input_path, &opts)?;
        let all_ids: HashSet<usize> = scanned
            .pages
            .iter()
            .flat_map(|p| p.findings.iter().map(|f| f.id))
            .collect();
        burn_scanned_pdf(&scanned, &all_ids, &output_path, opts.include_raw_in_audit)?
    } else {
        let mut engine = RedaktaEngine::load(&model_dir, 0)?;
        let pdfium = bind_pdfium(pdfium_dir.as_deref())?;
        redact_pdf(&mut engine, &pdfium, &input_path, &output_path, &opts)?
    };

    if let Some(ap) = audit_path {
        std::fs::write(&ap, serde_json::to_string_pretty(&report)?)?;
    }

    println!(
        "[redakta] {} -> {} | {} page(s) | {} redactions | {:.1} ms",
        report.input_pdf, report.output_pdf, report.pages, report.total_redactions, report.elapsed_ms
    );
    for (lbl, cnt) in &report.counts_by_label {
        println!("  {:12}: {}", lbl, cnt);
    }
    Ok(())
}
