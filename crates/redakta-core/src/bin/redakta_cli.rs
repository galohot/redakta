//! Standalone zero-Python Rust CLI for Redakta (NusaTerra) — Text (`NT-004`) + Vision (`NT-005`).
//! Supports single-file redaction, mixed PDF+image `--batch` folder mode, and saved `--profile` presets.

use anyhow::{bail, Result};
use redakta_core::engine::RedaktaEngine;
use redakta_core::pdf::{bind_pdfium, burn_scanned_pdf, redact_pdf, scan_pdf_with_vision};
use redakta_core::profile::{
    discover_batch_files, resolve_profile_arg, ProfileStore, RedactionProfile,
};
use redakta_core::vision::{
    burn_scanned_image, is_image_path, scan_image_with_vision, RedaktaVisionEngine,
};
use redakta_core::{
    BatchAuditReport, BatchFileAuditEntry, OcrMode, RedactOptions, RedactReport,
};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn print_usage() {
    eprintln!(
        "Usage:\n  \
         Single file:\n    \
           redakta-cli <input.pdf|png|jpg|webp> <output.pdf|png> <model_dir> [--vision <yolo.onnx>] [--ocr auto|always|never|vision] [--min-score 0.50] [--profile <id|name|file.json>] [--audit report.json] [--pdfium-dir DIR] [--tessdata-dir DIR]\n  \
         Batch folder (mixed PDFs & images):\n    \
           redakta-cli --batch <input_dir> <output_dir> <model_dir> [--vision <yolo.onnx>] [--ocr auto|always|never|vision] [--profile <id|name|file.json>] [--audit batch_audit.json] [--pdfium-dir DIR] [--tessdata-dir DIR]\n  \
         List saved & built-in profiles:\n    \
           redakta-cli --list-profiles"
    );
}

fn auto_discover_tessdata() -> Option<String> {
    let exe = std::env::current_exe().ok()?;
    let parent = exe.parent()?;
    let mut cand = vec![
        parent.join("resources").join("tessdata"),
        parent.join("tessdata"),
    ];
    if let Some(contents) = parent.parent() {
        cand.push(contents.join("Resources").join("tessdata"));
    }
    cand.into_iter()
        .find(|p| p.join("ind.traineddata").exists())
        .map(|p| p.display().to_string())
}

fn auto_discover_vision(model_dir: &Path) -> Option<PathBuf> {
    if model_dir.extension().and_then(|e| e.to_str()) == Some("onnx") {
        return Some(model_dir.to_path_buf());
    }
    let direct = model_dir.join("yolo11s_v2_1_9m_1024.onnx");
    if direct.exists() {
        return Some(direct);
    }
    if let Some(parent) = model_dir.parent() {
        let sibling = parent.join("vision").join("yolo11s_v2_1_9m_1024.onnx");
        if sibling.exists() {
            return Some(sibling);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            let bundled = p.join("resources").join("vision").join("yolo11s_v2_1_9m_1024.onnx");
            if bundled.exists() {
                return Some(bundled);
            }
        }
    }
    None
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--list-profiles") {
        let store = ProfileStore::load_default();
        println!("Active profile: {}", store.active().id);
        for p in &store.profiles {
            let tag = if p.builtin { "built-in" } else { "custom" };
            println!(
                "  {:24} | {:8} | thr={:.2} | ocr={:?} | classes={} | suffix={} | {}",
                p.id,
                tag,
                p.min_score,
                p.ocr_mode,
                p.enabled_labels.len(),
                p.sanitized_suffix(),
                p.name
            );
        }
        return Ok(());
    }

    let is_batch = args.get(1).map(String::as_str) == Some("--batch");
    let min_pos = if is_batch { 5 } else { 4 };
    if args.len() < min_pos {
        print_usage();
        std::process::exit(1);
    }

    let (input_path, output_path, model_dir, flag_start) = if is_batch {
        (
            PathBuf::from(&args[2]),
            PathBuf::from(&args[3]),
            PathBuf::from(&args[4]),
            5usize,
        )
    } else {
        (
            PathBuf::from(&args[1]),
            PathBuf::from(&args[2]),
            PathBuf::from(&args[3]),
            4usize,
        )
    };

    let mut opts = RedactOptions::default();
    let mut audit_path: Option<PathBuf> = None;
    let mut pdfium_dir: Option<PathBuf> = None;
    let mut vision_model: Option<PathBuf> = None;
    let mut profile_arg: Option<String> = None;
    let mut custom_score = false;
    let mut custom_ocr = false;

    let mut i = flag_start;
    while i < args.len() {
        match args[i].as_str() {
            "--ocr" if i + 1 < args.len() => {
                opts.ocr_mode = match args[i + 1].as_str() {
                    "always" => OcrMode::Always,
                    "never" => OcrMode::Never,
                    "vision" => OcrMode::Vision,
                    _ => OcrMode::Auto,
                };
                custom_ocr = true;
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
            "--profile" if i + 1 < args.len() => {
                profile_arg = Some(args[i + 1].clone());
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

    if opts.tessdata_dir.is_none() {
        opts.tessdata_dir = auto_discover_tessdata();
    }
    if vision_model.is_none() {
        vision_model = auto_discover_vision(&model_dir);
    }

    let active_profile: Option<RedactionProfile> = match profile_arg {
        Some(ref spec) => Some(resolve_profile_arg(spec)?),
        None => None,
    };

    if let Some(ref prof) = active_profile {
        if !custom_ocr {
            opts.ocr_mode = prof.ocr_mode;
        }
        if !custom_score {
            opts.min_score = prof.min_score;
        }
        opts.enabled_labels = prof.enabled_labels.clone();
    }

    if is_batch {
        run_batch(
            &input_path,
            &output_path,
            &model_dir,
            vision_model.as_deref(),
            pdfium_dir.as_deref(),
            &opts,
            active_profile.as_ref(),
            audit_path.as_deref(),
            custom_score,
        )
    } else {
        run_single(
            &input_path,
            &output_path,
            &model_dir,
            vision_model.as_deref(),
            pdfium_dir.as_deref(),
            opts,
            audit_path.as_deref(),
            custom_score,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn run_single(
    input_path: &Path,
    output_path: &Path,
    model_dir: &Path,
    vision_model: Option<&Path>,
    pdfium_dir: Option<&Path>,
    mut opts: RedactOptions,
    audit_path: Option<&Path>,
    custom_score: bool,
) -> Result<()> {
    let report = if is_image_path(input_path) {
        let vpath = vision_model.ok_or_else(|| {
            anyhow::anyhow!("Image input requires --vision <path/to/yolo11s_v2_1_9m_1024.onnx>")
        })?;
        if !custom_score {
            opts.min_score = (opts.min_score - 0.15).clamp(0.25, 0.85);
        }
        opts.enabled_labels.clear();
        let mut vision = RedaktaVisionEngine::load(vpath, 0)?;
        let scanned = scan_image_with_vision(&mut vision, input_path, &opts)?;
        let all_ids: HashSet<usize> = scanned.pages[0].findings.iter().map(|f| f.id).collect();
        burn_scanned_image(&scanned, &all_ids, output_path)?
    } else if opts.ocr_mode == OcrMode::Vision {
        let vpath = vision_model.ok_or_else(|| {
            anyhow::anyhow!("--ocr vision requires --vision <path/to/yolo11s_v2_1_9m_1024.onnx>")
        })?;
        if !custom_score {
            opts.min_score = (opts.min_score - 0.15).clamp(0.25, 0.85);
        }
        opts.enabled_labels.clear();
        let mut vision = RedaktaVisionEngine::load(vpath, 0)?;
        let pdfium = bind_pdfium(pdfium_dir)?;
        let scanned = scan_pdf_with_vision(&mut vision, &pdfium, input_path, &opts)?;
        let all_ids: HashSet<usize> = scanned
            .pages
            .iter()
            .flat_map(|p| p.findings.iter().map(|f| f.id))
            .collect();
        burn_scanned_pdf(&scanned, &all_ids, output_path, opts.include_raw_in_audit)?
    } else {
        let mut engine = RedaktaEngine::load(model_dir, 0)?;
        let pdfium = bind_pdfium(pdfium_dir)?;
        redact_pdf(&mut engine, &pdfium, input_path, output_path, &opts)?
    };

    if let Some(ap) = audit_path {
        std::fs::write(ap, serde_json::to_string_pretty(&report)?)?;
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

#[allow(clippy::too_many_arguments)]
fn run_batch(
    input_dir: &Path,
    output_dir: &Path,
    model_dir: &Path,
    vision_model: Option<&Path>,
    pdfium_dir: Option<&Path>,
    base_opts: &RedactOptions,
    profile: Option<&RedactionProfile>,
    audit_path: Option<&Path>,
    custom_score: bool,
) -> Result<()> {
    let t0 = Instant::now();
    let files = discover_batch_files(input_dir)?;
    if files.is_empty() {
        bail!(
            "No supported PDF/PNG/JPG/WEBP files found in {}",
            input_dir.display()
        );
    }
    std::fs::create_dir_all(output_dir)?;

    let needs_vision = files
        .iter()
        .any(|p| is_image_path(p) || base_opts.ocr_mode == OcrMode::Vision);
    let needs_text = files
        .iter()
        .any(|p| !is_image_path(p) && base_opts.ocr_mode != OcrMode::Vision);
    let needs_pdfium = files.iter().any(|p| !is_image_path(p));

    let mut text_engine = if needs_text && model_dir.join("model_int8.onnx").exists() {
        Some(RedaktaEngine::load(model_dir, 0)?)
    } else {
        None
    };
    let mut vision_engine = if needs_vision {
        match vision_model {
            Some(vp) => Some(RedaktaVisionEngine::load(vp, 0)?),
            None => None,
        }
    } else {
        None
    };
    let pdfium = if needs_pdfium {
        Some(bind_pdfium(pdfium_dir)?)
    } else {
        None
    };

    let fallback_profile = ProfileStore::default().active().clone();
    let prof = profile.unwrap_or(&fallback_profile);

    let mut entries: Vec<BatchFileAuditEntry> = Vec::with_capacity(files.len());
    let mut totals_by_label: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_redactions = 0usize;
    let mut succeeded = 0usize;
    let mut failed = 0usize;

    for (idx, file) in files.iter().enumerate() {
        let is_img = is_image_path(file);
        let out_file = prof.output_path_for(file, Some(output_dir));
        let mut opts = base_opts.clone();

        let res: Result<RedactReport> = (|| {
            if is_img {
                let veng = vision_engine.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("Image requires --vision <yolo11s_v2_1_9m_1024.onnx>")
                })?;
                if !custom_score {
                    opts.min_score = (opts.min_score - 0.15).clamp(0.25, 0.85);
                }
                opts.enabled_labels.clear();
                let scanned = scan_image_with_vision(veng, file, &opts)?;
                let all_ids: HashSet<usize> =
                    scanned.pages[0].findings.iter().map(|f| f.id).collect();
                burn_scanned_image(&scanned, &all_ids, &out_file)
            } else if opts.ocr_mode == OcrMode::Vision {
                let veng = vision_engine.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("--ocr vision requires --vision <yolo11s_v2_1_9m_1024.onnx>")
                })?;
                let pdf = pdfium.as_ref().unwrap();
                if !custom_score {
                    opts.min_score = (opts.min_score - 0.15).clamp(0.25, 0.85);
                }
                opts.enabled_labels.clear();
                let scanned = scan_pdf_with_vision(veng, pdf, file, &opts)?;
                let all_ids: HashSet<usize> = scanned
                    .pages
                    .iter()
                    .flat_map(|p| p.findings.iter().map(|f| f.id))
                    .collect();
                burn_scanned_pdf(&scanned, &all_ids, &out_file, opts.include_raw_in_audit)
            } else {
                let eng = text_engine.as_mut().ok_or_else(|| {
                    anyhow::anyhow!(
                        "PDF requires Redakta Text model at {}",
                        model_dir.display()
                    )
                })?;
                let pdf = pdfium.as_ref().unwrap();
                redact_pdf(eng, pdf, file, &out_file, &opts)
            }
        })();

        match res {
            Ok(report) => {
                succeeded += 1;
                total_redactions += report.total_redactions;
                for (k, v) in &report.counts_by_label {
                    *totals_by_label.entry(k.clone()).or_insert(0) += v;
                }
                println!(
                    "[batch {}/{}] OK  {} -> {} ({} redactions, {:.0} ms)",
                    idx + 1,
                    files.len(),
                    file.file_name().unwrap_or_default().to_string_lossy(),
                    out_file.file_name().unwrap_or_default().to_string_lossy(),
                    report.total_redactions,
                    report.elapsed_ms
                );
                entries.push(BatchFileAuditEntry {
                    input: file.display().to_string(),
                    output: Some(out_file.display().to_string()),
                    status: "ok".to_string(),
                    total_redactions: report.total_redactions,
                    report: Some(report),
                    error: None,
                });
            }
            Err(e) => {
                failed += 1;
                eprintln!(
                    "[batch {}/{}] ERR {}: {}",
                    idx + 1,
                    files.len(),
                    file.display(),
                    e
                );
                entries.push(BatchFileAuditEntry {
                    input: file.display().to_string(),
                    output: None,
                    status: "error".to_string(),
                    total_redactions: 0,
                    report: None,
                    error: Some(e.to_string()),
                });
            }
        }
    }

    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    let batch_report = BatchAuditReport {
        tool: "redakta-cli-batch".to_string(),
        regulation: "UU No. 27 Tahun 2022 (UU PDP)".to_string(),
        profile_id: prof.id.clone(),
        profile_name: prof.name.clone(),
        output_dir: output_dir.display().to_string(),
        total_files: files.len(),
        succeeded_files: succeeded,
        failed_files: failed,
        total_redactions,
        counts_by_label: totals_by_label,
        elapsed_ms,
        files: entries,
    };

    let manifest_path = audit_path
        .map(Path::to_path_buf)
        .unwrap_or_else(|| output_dir.join("batch_audit.json"));
    std::fs::write(&manifest_path, serde_json::to_string_pretty(&batch_report)?)?;

    println!(
        "[batch done] {}/{} succeeded ({} failed) | {} total redactions | {:.0} ms | audit: {}",
        succeeded,
        files.len(),
        failed,
        total_redactions,
        elapsed_ms,
        manifest_path.display()
    );

    if failed > 0 {
        bail!("Batch finished with {} failed file(s)", failed);
    }
    Ok(())
}
