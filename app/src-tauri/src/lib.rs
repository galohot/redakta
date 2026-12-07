use redakta_core::engine::RedaktaEngine;
use redakta_core::pdf::{bind_pdfium, redact_pdf};
use redakta_core::{DetectedSpan, OcrMode, RedactOptions, RedactReport, ENTITY_LABELS};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Mutex;
use tauri::{AppHandle, Manager, State};

struct AppState {
    engine: Mutex<Option<RedaktaEngine>>,
    model_dir: PathBuf,
    pdfium_dir: Option<PathBuf>,
    tessdata_dir: Option<PathBuf>,
}

#[derive(Debug, Serialize)]
struct EngineStatus {
    ready: bool,
    model_name: String,
    model_path: String,
    pdfium_ready: bool,
    tesseract_ready: bool,
    entity_labels: Vec<String>,
    error: Option<String>,
}

#[derive(Debug, Deserialize)]
struct TextTestRequest {
    text: String,
    min_score: f32,
    enabled_labels: Vec<String>,
}

#[derive(Debug, Serialize)]
struct TextTestResponse {
    spans: Vec<DetectedSpan>,
    redacted_text: String,
    elapsed_ms: f64,
}

#[derive(Debug, Deserialize)]
struct PdfRedactRequest {
    input_pdf: String,
    output_pdf: Option<String>,
    min_score: f32,
    ocr_mode: String,
    enabled_labels: Vec<String>,
    include_raw_in_audit: bool,
}

fn resolve_resource_paths(app: &AppHandle) -> (PathBuf, Option<PathBuf>, Option<PathBuf>) {
    let mut model_candidates: Vec<PathBuf> = Vec::new();
    let mut pdfium_candidates: Vec<PathBuf> = Vec::new();
    let mut tess_candidates: Vec<PathBuf> = Vec::new();

    if let Ok(env_model) = std::env::var("REDAKTA_MODEL_DIR") {
        model_candidates.push(PathBuf::from(env_model));
    }
    if let Ok(env_pdfium) = std::env::var("REDAKTA_PDFIUM_DIR") {
        pdfium_candidates.push(PathBuf::from(env_pdfium));
    }

    if let Ok(res_dir) = app.path().resource_dir() {
        model_candidates.push(res_dir.join("resources").join("model"));
        model_candidates.push(res_dir.join("model"));
        pdfium_candidates.push(res_dir.join("resources").join("libs"));
        pdfium_candidates.push(res_dir.join("libs"));
        tess_candidates.push(res_dir.join("resources").join("tessdata"));
        tess_candidates.push(res_dir.join("tessdata"));
    }

    // Dev workspace fallbacks
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    model_candidates.push(manifest_dir.join("resources").join("model"));
    pdfium_candidates.push(manifest_dir.join("resources").join("libs"));
    if let Some(root) = manifest_dir.parent().and_then(|p| p.parent()) {
        pdfium_candidates.push(root.join("vendor").join("pdfium-linux-x64").join("lib"));
    }
    tess_candidates.push(manifest_dir.join("resources").join("tessdata"));

    let model_dir = model_candidates
        .into_iter()
        .find(|p| p.join("model_int8.onnx").exists())
        .unwrap_or_else(|| manifest_dir.join("resources").join("model"));

    let pdfium_dir = pdfium_candidates.into_iter().find(|p| p.exists());
    let tessdata_dir = tess_candidates
        .into_iter()
        .find(|p| p.join("ind.traineddata").exists());

    (model_dir, pdfium_dir, tessdata_dir)
}

fn check_tesseract_available() -> bool {
    std::process::Command::new("tesseract")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[tauri::command]
fn get_engine_status(state: State<'_, AppState>) -> EngineStatus {
    let mut guard = state.engine.lock().unwrap();
    let mut err_msg = None;

    if guard.is_none() {
        match RedaktaEngine::load(&state.model_dir, 0) {
            Ok(eng) => *guard = Some(eng),
            Err(e) => err_msg = Some(e.to_string()),
        }
    }

    let pdfium_ready = bind_pdfium(state.pdfium_dir.as_deref()).is_ok();
    let tesseract_ready = check_tesseract_available();

    EngineStatus {
        ready: guard.is_some(),
        model_name: "nusaterra/redakta-pdp-278m (INT8 ONNX)".to_string(),
        model_path: state.model_dir.display().to_string(),
        pdfium_ready,
        tesseract_ready,
        entity_labels: ENTITY_LABELS.iter().map(|s| s.to_string()).collect(),
        error: err_msg,
    }
}

#[tauri::command]
fn predict_text_cmd(
    req: TextTestRequest,
    state: State<'_, AppState>,
) -> Result<TextTestResponse, String> {
    let mut guard = state.engine.lock().map_err(|e| e.to_string())?;
    if guard.is_none() {
        let eng = RedaktaEngine::load(&state.model_dir, 0).map_err(|e| e.to_string())?;
        *guard = Some(eng);
    }
    let engine = guard.as_mut().unwrap();

    let t0 = std::time::Instant::now();
    let all_spans = engine.predict_text(&req.text).map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let spans: Vec<DetectedSpan> = all_spans
        .into_iter()
        .filter(|s| {
            s.score >= req.min_score
                && (req.enabled_labels.is_empty() || req.enabled_labels.contains(&s.label))
        })
        .collect();

    // Build redacted string from byte spans
    let mut redacted = String::with_capacity(req.text.len());
    let mut cursor = 0usize;
    for sp in &spans {
        if sp.start >= cursor && sp.end <= req.text.len() {
            redacted.push_str(&req.text[cursor..sp.start]);
            redacted.push_str(&format!("[{}]", sp.label));
            cursor = sp.end;
        }
    }
    if cursor <= req.text.len() {
        redacted.push_str(&req.text[cursor..]);
    }

    Ok(TextTestResponse {
        spans,
        redacted_text: redacted,
        elapsed_ms: (elapsed_ms * 100.0).round() / 100.0,
    })
}

#[tauri::command]
fn redact_pdf_cmd(
    req: PdfRedactRequest,
    state: State<'_, AppState>,
) -> Result<RedactReport, String> {
    let mut guard = state.engine.lock().map_err(|e| e.to_string())?;
    if guard.is_none() {
        let eng = RedaktaEngine::load(&state.model_dir, 0).map_err(|e| e.to_string())?;
        *guard = Some(eng);
    }
    let engine = guard.as_mut().unwrap();
    let pdfium = bind_pdfium(state.pdfium_dir.as_deref()).map_err(|e| e.to_string())?;

    let input_path = PathBuf::from(&req.input_pdf);
    let output_path = match req.output_pdf {
        Some(p) if !p.trim().is_empty() => PathBuf::from(p),
        _ => {
            let stem = input_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("document");
            let parent = input_path.parent().unwrap_or_else(|| std::path::Path::new("."));
            parent.join(format!("{}_REDACTED.pdf", stem))
        }
    };

    let ocr_mode = match req.ocr_mode.as_str() {
        "always" => OcrMode::Always,
        "never" => OcrMode::Never,
        _ => OcrMode::Auto,
    };

    let opts = RedactOptions {
        min_score: req.min_score,
        ocr_mode,
        dpi: 250,
        include_raw_in_audit: req.include_raw_in_audit,
        enabled_labels: req.enabled_labels,
        tesseract_bin: None,
        tessdata_dir: state
            .tessdata_dir
            .as_ref()
            .map(|p| p.display().to_string()),
        include_preview: true,
    };

    redact_pdf(engine, &pdfium, &input_path, &output_path, &opts).map_err(|e| e.to_string())
}

#[tauri::command]
fn save_audit_json(path: String, content: String) -> Result<(), String> {
    std::fs::write(&path, content).map_err(|e| e.to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let (model_dir, pdfium_dir, tessdata_dir) = resolve_resource_paths(app.handle());
            app.manage(AppState {
                engine: Mutex::new(None),
                model_dir,
                pdfium_dir,
                tessdata_dir,
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_engine_status,
            predict_text_cmd,
            redact_pdf_cmd,
            save_audit_json
        ])
        .run(tauri::generate_context!())
        .expect("error while running Redakta");
}
