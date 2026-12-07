//! Standalone zero-Python Rust CLI for Redakta (NusaTerra).

use anyhow::Result;
use redakta_core::engine::RedaktaEngine;
use redakta_core::pdf::{bind_pdfium, redact_pdf};
use redakta_core::{OcrMode, RedactOptions};
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!(
            "Usage:\n  redakta-cli <input.pdf> <output.pdf> <model_dir> [--ocr auto|always|never] [--min-score 0.50] [--audit report.json] [--pdfium-dir DIR]"
        );
        std::process::exit(1);
    }

    let input_pdf = PathBuf::from(&args[1]);
    let output_pdf = PathBuf::from(&args[2]);
    let model_dir = PathBuf::from(&args[3]);

    let mut opts = RedactOptions::default();
    let mut audit_path: Option<PathBuf> = None;
    let mut pdfium_dir: Option<PathBuf> = None;

    let mut i = 4;
    while i < args.len() {
        match args[i].as_str() {
            "--ocr" if i + 1 < args.len() => {
                opts.ocr_mode = match args[i + 1].as_str() {
                    "always" => OcrMode::Always,
                    "never" => OcrMode::Never,
                    _ => OcrMode::Auto,
                };
                i += 2;
            }
            "--min-score" if i + 1 < args.len() => {
                opts.min_score = args[i + 1].parse().unwrap_or(0.50);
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
            "--include-raw-audit" => {
                opts.include_raw_in_audit = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    let mut engine = RedaktaEngine::load(&model_dir, 0)?;
    let pdfium = bind_pdfium(pdfium_dir.as_deref())?;
    let report = redact_pdf(&mut engine, &pdfium, &input_pdf, &output_pdf, &opts)?;

    if let Some(ap) = audit_path {
        std::fs::write(&ap, serde_json::to_string_pretty(&report)?)?;
    }

    println!(
        "[redakta] {} -> {} | {} page(s) | {} redactions | {:.1} ms",
        report.input_pdf, report.output_pdf, report.pages, report.total_redactions, report.elapsed_ms
    );
    for (lbl, cnt) in &report.counts_by_label {
        println!("  {:10}: {}", lbl, cnt);
    }
    Ok(())
}
