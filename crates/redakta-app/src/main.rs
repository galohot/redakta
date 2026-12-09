#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod models;

use gpui_kit::component::input::{Textarea, TextareaState};
use gpui_kit::component::Root;
use gpui_kit::prelude::FluentBuilder;
use gpui_kit::*;
use models::{DownloadProgress, ModelId};
use redakta_core::engine::RedaktaEngine;
use redakta_core::ocr::check_tesseract_available;
use redakta_core::pdf::{
    bind_pdfium, burn_scanned_pdf, has_pdfium_library, render_page_preview_png, scan_pdf,
    scan_pdf_with_vision, PreviewStyle, ScannedDocument,
};
use redakta_core::vision::{
    burn_scanned_image, is_image_path, scan_image_with_vision, RedaktaVisionEngine,
};
use redakta_core::{DetectedSpan, OcrMode, RedactOptions, RedactReport, ENTITY_LABELS};
use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

// Obsidian Precision palette (Zed x Linear x Ghostty) — shared with nusaterra.site & redakta.nusaterra.site
const BG_VOID: u32 = 0x090a0d;
const BG_CHROME: u32 = 0x111318;
const BG_ELEVATED: u32 = 0x171a21;
const BG_HOVER: u32 = 0x1f242e;
const BORDER_SUBTLE: u32 = 0x222631;
const BORDER_STRONG: u32 = 0x323846;

const TEXT_PRIMARY: u32 = 0xf2f4f8;
const TEXT_SECONDARY: u32 = 0x9aa2b1;
const TEXT_MUTED: u32 = 0x646c7a;

const CRIMSON: u32 = 0xef4444;
const CRIMSON_SOFT: u32 = 0x281317;
const CRIMSON_BORDER: u32 = 0x5c222a;

const EMERALD: u32 = 0x10b981;
const EMERALD_SOFT: u32 = 0x0d231c;
const EMERALD_BORDER: u32 = 0x1b4d3c;

const AMBER: u32 = 0xf59e0b;
const AMBER_SOFT: u32 = 0x251d0e;
const AMBER_BORDER: u32 = 0x523f18;

const CYAN: u32 = 0x06b6d4;
const CYAN_SOFT: u32 = 0x0b2229;
const CYAN_BORDER: u32 = 0x164e63;

const SAMPLE_ID_LETTER: &str = "\
Kepada Yth.,
Bpk / Ibu Personalia — PT. Samudera Pasifik
Jl. Merdeka Selatan No. 99, Jakarta Barat

Berikut ini adalah data singkat saya:
Nama                : Dr. Hj. Siti Aminah, M.Si.
NIK / No. KTP       : 3174051204850002
No. KK              : 3273012405090011
Tempat / Tgl. Lahir : Bandung, 12 Mei 1995
Alamat              : Jl. Merdeka dalam no 77
No. HP / WA         : 0812-3456-7890 | Email: siti.aminah87@gmail.com
Rekening BRI        : 0458-01-019922-53-6

Rujukan RSUD Dr. Soetomo · DIPA 023.01.2.419283/2026 · UU No. 27 Tahun 2022.
Jakarta, 20 Agustus 2014.";

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Pdf,
    Sandbox,
    Models,
}

#[derive(Clone)]
struct ResourcePaths {
    model_dir: PathBuf,
    vision_model: Option<PathBuf>,
    pdfium_dir: Option<PathBuf>,
    tessdata_dir: Option<PathBuf>,
}

fn resolve_resource_paths() -> ResourcePaths {
    let mut model_candidates: Vec<PathBuf> = Vec::new();
    let mut vision_candidates: Vec<PathBuf> = Vec::new();
    let mut pdfium_candidates: Vec<PathBuf> = Vec::new();
    let mut tess_candidates: Vec<PathBuf> = Vec::new();

    if let Ok(env_model) = std::env::var("REDAKTA_MODEL_DIR") {
        model_candidates.push(PathBuf::from(env_model));
    }
    if let Ok(env_vision) = std::env::var("REDAKTA_VISION_MODEL") {
        vision_candidates.push(PathBuf::from(env_vision));
    }
    if let Ok(env_pdfium) = std::env::var("REDAKTA_PDFIUM_DIR") {
        pdfium_candidates.push(PathBuf::from(env_pdfium));
    }

    // Writable per-user model store (used by Lite downloads and USB local imports;
    // checked before bundled resources so user updates persist across restarts).
    model_candidates.push(models::user_text_model_dir());
    vision_candidates.push(models::user_vision_model_path());

    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            model_candidates.push(parent.join("resources").join("model"));
            model_candidates.push(parent.join("model"));
            vision_candidates.push(parent.join("resources").join("vision").join("yolo11s_v2_1_9m_1024.onnx"));
            vision_candidates.push(parent.join("vision").join("yolo11s_v2_1_9m_1024.onnx"));
            pdfium_candidates.push(parent.join("resources").join("libs"));
            pdfium_candidates.push(parent.join("libs"));
            pdfium_candidates.push(parent.to_path_buf());
            tess_candidates.push(parent.join("resources").join("tessdata"));
            tess_candidates.push(parent.join("tessdata"));

            if let Some(contents) = parent.parent() {
                model_candidates.push(contents.join("Resources").join("model"));
                vision_candidates.push(contents.join("Resources").join("vision").join("yolo11s_v2_1_9m_1024.onnx"));
                pdfium_candidates.push(contents.join("Resources").join("libs"));
                pdfium_candidates.push(contents.join("Frameworks"));
                tess_candidates.push(contents.join("Resources").join("tessdata"));
            }
        }
    }

    #[cfg(debug_assertions)]
    {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        if let Some(root) = manifest_dir.parent().and_then(|p| p.parent()) {
            model_candidates.push(root.join("resources").join("model"));
            vision_candidates.push(root.join("resources").join("vision").join("yolo11s_v2_1_9m_1024.onnx"));
            pdfium_candidates.push(root.join("resources").join("libs"));
            pdfium_candidates.push(root.join("vendor").join("pdfium-linux-x64").join("lib"));
            tess_candidates.push(root.join("resources").join("tessdata"));
        }
    }

    let model_dir = model_candidates
        .into_iter()
        .find(|p| p.join("model_int8.onnx").exists())
        .unwrap_or_else(models::user_text_model_dir);

    let vision_model = vision_candidates.into_iter().find(|p| p.exists());
    let pdfium_dir = pdfium_candidates
        .into_iter()
        .find(|p| has_pdfium_library(p));
    let tessdata_dir = tess_candidates
        .into_iter()
        .find(|p| p.join("ind.traineddata").exists());

    ResourcePaths {
        model_dir,
        vision_model,
        pdfium_dir,
        tessdata_dir,
    }
}

fn truncate_snippet(s: &str, max_chars: usize) -> String {
    let clean: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let count = clean.chars().count();
    if count <= max_chars {
        clean
    } else {
        let head: String = clean.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{}…", head)
    }
}

struct RedaktaApp {
    paths: ResourcePaths,
    engine: Arc<Mutex<Option<RedaktaEngine>>>,
    vision_engine: Arc<Mutex<Option<RedaktaVisionEngine>>>,
    vision_ready: bool,
    vision_error: Option<String>,
    engine_ready: bool,
    text_model_installed: bool,
    engine_error: Option<String>,
    tesseract_ready: bool,
    tesseract_bin: Option<String>,

    active_tab: ActiveTab,
    min_score: f32,
    ocr_mode: OcrMode,
    enabled_labels: BTreeSet<String>,

    // PDF Workbench state (Scan -> Review -> Burn)
    selected_pdf: Option<PathBuf>,
    scanned_doc: Option<Arc<ScannedDocument>>,
    active_finding_ids: HashSet<usize>,
    current_page: usize, // 0-based index into scanned_doc.pages
    preview_style: PreviewStyle,
    page_preview: Option<Arc<gpui_kit::Image>>,
    needs_rescan: bool,

    pdf_scanning: bool,
    pdf_burning: bool,
    pdf_error: Option<String>,
    burn_report: Option<RedactReport>,
    audit_saved_notice: Option<String>,

    // Text Sandbox state
    textarea: Entity<TextareaState>,
    text_busy: bool,
    text_spans: Vec<DetectedSpan>,
    text_redacted: String,
    text_elapsed_ms: Option<f64>,
    text_error: Option<String>,

    // Model Manager state (Lite HF downloader + Offline USB import)
    model_busy: Option<ModelId>,
    download_progress: Arc<Mutex<Option<DownloadProgress>>>,
    model_notice: Option<String>,
    model_error: Option<String>,
}

impl RedaktaApp {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let paths = resolve_resource_paths();
        let engine = Arc::new(Mutex::new(None));
        let vision_engine = Arc::new(Mutex::new(None));
        let (tesseract_ready, tesseract_path) = check_tesseract_available(None);
        let tesseract_bin = tesseract_ready.then(|| tesseract_path.display().to_string());

        let textarea = cx.new(|cx| {
            let mut st = TextareaState::new(window, cx);
            st.set_value(SAMPLE_ID_LETTER, window, cx);
            st
        });

        let enabled_labels: BTreeSet<String> =
            ENTITY_LABELS.iter().map(|s| (*s).to_string()).collect();

        let has_initial_text_model = paths.model_dir.join("model_int8.onnx").exists();
        let initial_tab = if has_initial_text_model {
            ActiveTab::Pdf
        } else {
            ActiveTab::Models
        };

        if has_initial_text_model {
            let engine_arc = Arc::clone(&engine);
            let model_dir = paths.model_dir.clone();
            cx.spawn(async move |this, cx| {
                let res = cx
                    .background_executor()
                    .spawn(async move { RedaktaEngine::load(&model_dir, 0) })
                    .await;

                let _ = this.update(cx, |app, cx| {
                    match res {
                        Ok(eng) => {
                            *engine_arc.lock().unwrap() = Some(eng);
                            app.engine_ready = true;
                            app.text_model_installed = true;
                            app.engine_error = None;
                            if app.selected_pdf.is_some()
                                && app.scanned_doc.is_none()
                                && !app.pdf_scanning
                            {
                                app.run_pdf_scan(cx);
                            }
                        }
                        Err(e) => {
                            app.engine_ready = false;
                            app.engine_error = Some(e.to_string());
                        }
                    }
                    cx.notify();
                });
            })
            .detach();
        }

        if let Some(vpath) = paths.vision_model.clone() {
            let vision_arc = Arc::clone(&vision_engine);
            cx.spawn(async move |this, cx| {
                let res = cx
                    .background_executor()
                    .spawn(async move { RedaktaVisionEngine::load(&vpath, 0) })
                    .await;
                let _ = this.update(cx, |app, cx| {
                    match res {
                        Ok(veng) => {
                            *vision_arc.lock().unwrap() = Some(veng);
                            app.vision_ready = true;
                            app.vision_error = None;
                            if app
                                .selected_pdf
                                .as_deref()
                                .map(is_image_path)
                                .unwrap_or(false)
                                && app.scanned_doc.is_none()
                                && !app.pdf_scanning
                            {
                                app.run_pdf_scan(cx);
                            }
                        }
                        Err(e) => {
                            app.vision_ready = false;
                            app.vision_error = Some(e.to_string());
                        }
                    }
                    cx.notify();
                });
            })
            .detach();
        }

        Self {
            paths,
            engine,
            vision_engine,
            vision_ready: false,
            vision_error: None,
            engine_ready: false,
            text_model_installed: has_initial_text_model,
            engine_error: None,
            tesseract_ready,
            tesseract_bin,
            active_tab: initial_tab,
            min_score: 0.50,
            ocr_mode: OcrMode::Auto,
            enabled_labels,
            selected_pdf: None,
            scanned_doc: None,
            active_finding_ids: HashSet::new(),
            current_page: 0,
            preview_style: PreviewStyle::ReviewOverlay,
            page_preview: None,
            needs_rescan: false,
            pdf_scanning: false,
            pdf_burning: false,
            pdf_error: None,
            burn_report: None,
            audit_saved_notice: None,
            textarea,
            text_busy: false,
            text_spans: Vec::new(),
            text_redacted: String::new(),
            text_elapsed_ms: None,
            text_error: None,
            model_busy: None,
            download_progress: Arc::new(Mutex::new(None)),
            model_notice: None,
            model_error: None,
        }
    }

    fn reload_text_engine(&mut self, model_dir: PathBuf, cx: &mut Context<Self>) {
        self.paths.model_dir = model_dir.clone();
        self.engine_ready = false;
        self.engine_error = None;
        let engine_arc = Arc::clone(&self.engine);
        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { RedaktaEngine::load(&model_dir, 0) })
                .await;
            let _ = this.update(cx, |app, cx| {
                match res {
                    Ok(eng) => {
                        *engine_arc.lock().unwrap() = Some(eng);
                        app.engine_ready = true;
                        app.text_model_installed = true;
                        app.engine_error = None;
                        app.pdf_error = None;
                        app.model_notice = Some(
                            "Redakta Text (278M INT8) loaded and ready — you can unplug Wi-Fi now."
                                .to_string(),
                        );
                    }
                    Err(e) => {
                        app.engine_ready = false;
                        app.engine_error = Some(e.to_string());
                        app.model_error = Some(format!("Failed to load Redakta Text: {}", e));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn reload_vision_engine(&mut self, vpath: PathBuf, cx: &mut Context<Self>) {
        self.paths.vision_model = Some(vpath.clone());
        self.vision_ready = false;
        let vision_arc = Arc::clone(&self.vision_engine);
        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { RedaktaVisionEngine::load(&vpath, 0) })
                .await;
            let _ = this.update(cx, |app, cx| {
                match res {
                    Ok(veng) => {
                        *vision_arc.lock().unwrap() = Some(veng);
                        app.vision_ready = true;
                        app.vision_error = None;
                        app.pdf_error = None;
                        app.model_notice = Some(
                            "Redakta Vision (9.4M OCR-Free) loaded — phone photo & biometric redaction is ready offline."
                                .to_string(),
                        );
                    }
                    Err(e) => {
                        app.vision_ready = false;
                        app.vision_error = Some(e.to_string());
                        app.model_error = Some(format!("Failed to load Redakta Vision: {}", e));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn import_text_folder(&mut self, cx: &mut Context<Self>) {
        if self.model_busy.is_some() {
            return;
        }
        self.model_error = None;
        self.model_notice = None;
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async {
                    rfd::FileDialog::new()
                        .set_title("Select folder containing model_int8.onnx & tokenizer.json")
                        .pick_folder()
                })
                .await;

            if let Some(folder) = picked {
                let res = cx
                    .background_executor()
                    .spawn(async move { models::import_local_text_dir(&folder) })
                    .await;
                let _ = this.update(cx, |app, cx| {
                    match res {
                        Ok(dest_dir) => app.reload_text_engine(dest_dir, cx),
                        Err(e) => app.model_error = Some(e.to_string()),
                    }
                    cx.notify();
                });
            }
        })
        .detach();
    }

    fn import_vision_file(&mut self, cx: &mut Context<Self>) {
        if self.model_busy.is_some() {
            return;
        }
        self.model_error = None;
        self.model_notice = None;
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async {
                    rfd::FileDialog::new()
                        .set_title("Select yolo11s_v2_1_9m_1024.onnx (Redakta Vision)")
                        .add_filter("ONNX Model", &["onnx"])
                        .pick_file()
                })
                .await;

            if let Some(file) = picked {
                let res = cx
                    .background_executor()
                    .spawn(async move { models::import_local_vision_file(&file) })
                    .await;
                let _ = this.update(cx, |app, cx| {
                    match res {
                        Ok(dest_path) => app.reload_vision_engine(dest_path, cx),
                        Err(e) => app.model_error = Some(e.to_string()),
                    }
                    cx.notify();
                });
            }
        })
        .detach();
    }

    #[cfg(feature = "model-downloader")]
    fn start_model_download(&mut self, model: ModelId, cx: &mut Context<Self>) {
        if self.model_busy.is_some() {
            return;
        }
        self.model_busy = Some(model);
        self.model_error = None;
        self.model_notice = None;
        *self.download_progress.lock().unwrap() = Some(DownloadProgress {
            model,
            current_file: "Connecting to huggingface.co/nusaterra...".to_string(),
            bytes_done: 0,
            bytes_total: model.total_bytes(),
            verifying: false,
        });
        cx.notify();

        // Lightweight UI ticker while download is active
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(std::time::Duration::from_millis(200))
                    .await;
                let keep_going = this
                    .update(cx, |app, cx| {
                        cx.notify();
                        app.model_busy.is_some()
                    })
                    .unwrap_or(false);
                if !keep_going {
                    break;
                }
            }
        })
        .detach();

        let prog_arc = Arc::clone(&self.download_progress);
        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    models::download_model_pack(model, |p| {
                        *prog_arc.lock().unwrap() = Some(p);
                    })
                })
                .await;

            let _ = this.update(cx, |app, cx| {
                app.model_busy = None;
                *app.download_progress.lock().unwrap() = None;
                match res {
                    Ok(path) => match model {
                        ModelId::RedaktaText => app.reload_text_engine(path, cx),
                        ModelId::RedaktaVision => app.reload_vision_engine(path, cx),
                    },
                    Err(e) => {
                        app.model_error = Some(e.to_string());
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    #[cfg(not(feature = "model-downloader"))]
    fn start_model_download(&mut self, _model: ModelId, cx: &mut Context<Self>) {
        self.model_error = Some(
            "This All-in-One Offline build compiles with zero HTTP code. Use Import Local (USB) to load external ONNX files."
                .to_string(),
        );
        cx.notify();
    }

    fn pick_pdf(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async {
                    rfd::FileDialog::new()
                        .add_filter("PDF & Photos (KTP/KK/Scan)", &["pdf", "png", "jpg", "jpeg"])
                        .pick_file()
                })
                .await;

            if let Some(path) = picked {
                let _ = this.update(cx, |app, cx| {
                    let is_img = is_image_path(&path);
                    app.selected_pdf = Some(path);
                    app.pdf_error = None;
                    app.burn_report = None;
                    app.audit_saved_notice = None;
                    app.active_tab = ActiveTab::Pdf;
                    if is_img {
                        app.ocr_mode = OcrMode::Vision;
                    }
                    app.run_pdf_scan(cx);
                });
            }
        })
        .detach();
    }

    fn run_pdf_scan(&mut self, cx: &mut Context<Self>) {
        let Some(input_path) = self.selected_pdf.clone() else {
            return;
        };
        let use_vision = is_image_path(&input_path) || self.ocr_mode == OcrMode::Vision;
        if self.pdf_scanning || self.pdf_burning {
            return;
        }
        if use_vision && !self.vision_ready {
            self.pdf_error = Some(
                "Redakta Vision (9.4M OCR-Free) is not installed yet. Open the Models tab to download the optional 36.4 MB Vision model or import a local .onnx file."
                    .to_string(),
            );
            cx.notify();
            return;
        }
        if !use_vision && !self.engine_ready {
            self.pdf_error = Some(if !self.text_model_installed {
                "Redakta Text (278M INT8) is not installed yet. Open the Models tab to download from Hugging Face or import a local folder."
                    .to_string()
            } else {
                "Redakta Text model is still loading — scanning will start automatically in a moment."
                    .to_string()
            });
            cx.notify();
            return;
        }

        let opts = RedactOptions {
            min_score: if use_vision {
                (self.min_score - 0.15).clamp(0.25, 0.85)
            } else {
                self.min_score
            },
            ocr_mode: self.ocr_mode,
            dpi: 250,
            include_raw_in_audit: false,
            enabled_labels: if use_vision {
                Vec::new()
            } else {
                self.enabled_labels.iter().cloned().collect()
            },
            tesseract_bin: self.tesseract_bin.clone(),
            tessdata_dir: self
                .paths
                .tessdata_dir
                .as_ref()
                .map(|p| p.display().to_string()),
            include_preview: false,
        };

        self.pdf_scanning = true;
        self.pdf_error = None;
        self.burn_report = None;
        self.audit_saved_notice = None;
        self.needs_rescan = false;
        cx.notify();

        let engine_arc = Arc::clone(&self.engine);
        let vision_arc = Arc::clone(&self.vision_engine);
        let pdfium_dir = self.paths.pdfium_dir.clone();

        cx.spawn(async move |this, cx| {
            let res: Result<(ScannedDocument, Vec<u8>), String> = cx
                .background_executor()
                .spawn(async move {
                    let scanned = if is_image_path(&input_path) {
                        let mut vguard = vision_arc.lock().unwrap();
                        let veng = vguard
                            .as_mut()
                            .ok_or_else(|| "Vision model is still loading.".to_string())?;
                        scan_image_with_vision(veng, &input_path, &opts).map_err(|e| e.to_string())?
                    } else if opts.ocr_mode == OcrMode::Vision {
                        let pdfium = bind_pdfium(pdfium_dir.as_deref()).map_err(|e| e.to_string())?;
                        let mut vguard = vision_arc.lock().unwrap();
                        let veng = vguard
                            .as_mut()
                            .ok_or_else(|| "Vision model is still loading.".to_string())?;
                        scan_pdf_with_vision(veng, &pdfium, &input_path, &opts).map_err(|e| e.to_string())?
                    } else {
                        let pdfium = bind_pdfium(pdfium_dir.as_deref()).map_err(|e| e.to_string())?;
                        let mut guard = engine_arc.lock().unwrap();
                        let eng = guard
                            .as_mut()
                            .ok_or_else(|| "Model is still loading.".to_string())?;
                        scan_pdf(eng, &pdfium, &input_path, &opts).map_err(|e| e.to_string())?
                    };

                    let all_ids: HashSet<usize> = scanned
                        .pages
                        .iter()
                        .flat_map(|p| p.findings.iter().map(|f| f.id))
                        .collect();

                    let first_png = if let Some(first_page) = scanned.pages.first() {
                        render_page_preview_png(
                            first_page,
                            &all_ids,
                            PreviewStyle::ReviewOverlay,
                            1100,
                        )
                        .map_err(|e| e.to_string())?
                    } else {
                        Vec::new()
                    };

                    Ok((scanned, first_png))
                })
                .await;

            let _ = this.update(cx, |app, cx| {
                app.pdf_scanning = false;
                match res {
                    Ok((scanned, png_bytes)) => {
                        let all_ids: HashSet<usize> = scanned
                            .pages
                            .iter()
                            .flat_map(|p| p.findings.iter().map(|f| f.id))
                            .collect();
                        app.active_finding_ids = all_ids;
                        app.current_page = 0;
                        app.preview_style = PreviewStyle::ReviewOverlay;
                        app.page_preview = if png_bytes.is_empty() {
                            None
                        } else {
                            Some(Arc::new(gpui_kit::Image::from_bytes(
                                gpui_kit::ImageFormat::Png,
                                png_bytes,
                            )))
                        };
                        app.scanned_doc = Some(Arc::new(scanned));
                        app.pdf_error = None;
                    }
                    Err(e) => {
                        app.pdf_error = Some(e);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn refresh_current_preview(&mut self, cx: &mut Context<Self>) {
        let Some(scanned) = self.scanned_doc.clone() else {
            return;
        };
        let page_idx = self
            .current_page
            .min(scanned.pages.len().saturating_sub(1));
        let active_ids = self.active_finding_ids.clone();
        let style = self.preview_style;

        cx.spawn(async move |this, cx| {
            let res: Result<Vec<u8>, String> = cx
                .background_executor()
                .spawn(async move {
                    let Some(page) = scanned.pages.get(page_idx) else {
                        return Ok(Vec::new());
                    };
                    render_page_preview_png(page, &active_ids, style, 1100)
                        .map_err(|e| e.to_string())
                })
                .await;

            let _ = this.update(cx, |app, cx| {
                if let Ok(bytes) = res {
                    if !bytes.is_empty() {
                        app.page_preview = Some(Arc::new(gpui_kit::Image::from_bytes(
                            gpui_kit::ImageFormat::Png,
                            bytes,
                        )));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn run_burn_export(&mut self, cx: &mut Context<Self>) {
        let Some(scanned) = self.scanned_doc.clone() else {
            return;
        };
        if self.pdf_burning || self.pdf_scanning {
            return;
        }

        let input_path = scanned.input_pdf.clone();
        let stem = input_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("document");
        let parent = input_path.parent().unwrap_or_else(|| Path::new("."));
        let is_img = is_image_path(&input_path);
        let output_path = if is_img {
            parent.join(format!("{}_REDACTED.png", stem))
        } else {
            parent.join(format!("{}_REDACTED.pdf", stem))
        };

        let active_ids = self.active_finding_ids.clone();
        let page_idx = self
            .current_page
            .min(scanned.pages.len().saturating_sub(1));

        self.pdf_burning = true;
        self.pdf_error = None;
        self.audit_saved_notice = None;
        cx.notify();

        cx.spawn(async move |this, cx| {
            let res: Result<(RedactReport, Vec<u8>), String> = cx
                .background_executor()
                .spawn(async move {
                    let report = if is_img {
                        burn_scanned_image(&scanned, &active_ids, &output_path)
                            .map_err(|e| e.to_string())?
                    } else {
                        burn_scanned_pdf(&scanned, &active_ids, &output_path, false)
                            .map_err(|e| e.to_string())?
                    };
                    let burned_png = if let Some(page) = scanned.pages.get(page_idx) {
                        render_page_preview_png(page, &active_ids, PreviewStyle::Burned, 1100)
                            .map_err(|e| e.to_string())?
                    } else {
                        Vec::new()
                    };
                    Ok((report, burned_png))
                })
                .await;

            let _ = this.update(cx, |app, cx| {
                app.pdf_burning = false;
                match res {
                    Ok((report, burned_png)) => {
                        app.burn_report = Some(report);
                        app.preview_style = PreviewStyle::Burned;
                        if !burned_png.is_empty() {
                            app.page_preview = Some(Arc::new(gpui_kit::Image::from_bytes(
                                gpui_kit::ImageFormat::Png,
                                burned_png,
                            )));
                        }
                        app.pdf_error = None;
                    }
                    Err(e) => {
                        app.pdf_error = Some(e);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn save_audit_json(&mut self, cx: &mut Context<Self>) {
        let Some(report) = self.burn_report.clone() else {
            return;
        };
        let default_name = format!(
            "{}_audit.json",
            Path::new(&report.output_pdf)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("redakta")
        );

        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    let save_path = rfd::FileDialog::new()
                        .set_file_name(&default_name)
                        .add_filter("JSON Audit Log", &["json"])
                        .save_file();
                    if let Some(p) = save_path {
                        let json = serde_json::to_string_pretty(&report)
                            .map_err(|e| e.to_string())?;
                        std::fs::write(&p, json).map_err(|e| e.to_string())?;
                        Ok(Some(p.display().to_string()))
                    } else {
                        Ok(None)
                    }
                })
                .await;

            let _ = this.update(cx, |app, cx| {
                match res {
                    Ok(Some(p)) => app.audit_saved_notice = Some(format!("Audit saved: {}", p)),
                    Ok(None) => {}
                    Err(e) => app.pdf_error = Some(e),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn run_text_redaction(&mut self, cx: &mut Context<Self>) {
        if self.text_busy || !self.engine_ready {
            return;
        }
        let text = self.textarea.read(cx).value().to_string();
        let min_score = self.min_score;
        let enabled = self.enabled_labels.clone();
        let engine_arc = Arc::clone(&self.engine);

        self.text_busy = true;
        self.text_error = None;
        cx.notify();

        cx.spawn(async move |this, cx| {
            let res: Result<(Vec<DetectedSpan>, String, f64), String> = cx
                .background_executor()
                .spawn(async move {
                    let t0 = std::time::Instant::now();
                    let mut guard = engine_arc.lock().unwrap();
                    let eng = guard
                        .as_mut()
                        .ok_or_else(|| "Model is still loading.".to_string())?;
                    let mut spans = eng.predict_text(&text).map_err(|e| e.to_string())?;
                    spans.retain(|s| s.score >= min_score && enabled.contains(&s.label));

                    let mut out = String::with_capacity(text.len());
                    let mut cursor = 0usize;
                    for sp in &spans {
                        if sp.start >= cursor && sp.end <= text.len() {
                            out.push_str(&text[cursor..sp.start]);
                            out.push('[');
                            out.push_str(&sp.label);
                            out.push(']');
                            cursor = sp.end;
                        }
                    }
                    if cursor < text.len() {
                        out.push_str(&text[cursor..]);
                    }
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    Ok((spans, out, ms))
                })
                .await;

            let _ = this.update(cx, |app, cx| {
                app.text_busy = false;
                match res {
                    Ok((spans, redacted, ms)) => {
                        app.text_spans = spans;
                        app.text_redacted = redacted;
                        app.text_elapsed_ms = Some(ms);
                        app.text_error = None;
                    }
                    Err(e) => {
                        app.text_error = Some(e);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn toggle_label(&mut self, label: &str, cx: &mut Context<Self>) {
        let now_enabled = if self.enabled_labels.contains(label) {
            self.enabled_labels.remove(label);
            false
        } else {
            self.enabled_labels.insert(label.to_string());
            true
        };

        if let Some(scanned) = self.scanned_doc.clone() {
            for p in &scanned.pages {
                for f in &p.findings {
                    if f.label == label {
                        if now_enabled {
                            self.active_finding_ids.insert(f.id);
                        } else {
                            self.active_finding_ids.remove(&f.id);
                        }
                    }
                }
            }
            self.burn_report = None;
            self.refresh_current_preview(cx);
        } else {
            cx.notify();
        }
    }

    fn total_findings_count(&self) -> usize {
        self.scanned_doc
            .as_ref()
            .map(|d| d.pages.iter().map(|p| p.findings.len()).sum())
            .unwrap_or(0)
    }

    fn armed_findings_count(&self) -> usize {
        self.active_finding_ids.len()
    }

    fn render_toolbar(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let doc_filename = self
            .selected_pdf
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .map(|s| s.to_string());

        let page_count = self.scanned_doc.as_ref().map(|d| d.pages.len()).unwrap_or(0);
        let cur_page = self.current_page;
        let armed_count = self.armed_findings_count();
        let has_scanned = self.scanned_doc.is_some();

        div()
            .w_full()
            .h(px(48.0))
            .px(px(14.0))
            .bg(rgb(BG_CHROME))
            .border_b_1()
            .border_color(rgb(BORDER_SUBTLE))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(12.0))
            // Left: Brand monogram + Mode Switcher
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(12.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .w(px(24.0))
                                    .h(px(24.0))
                                    .rounded(px(5.0))
                                    .bg(rgb(BG_ELEVATED))
                                    .border_1()
                                    .border_color(rgb(BORDER_STRONG))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child("NT"),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_baseline()
                                    .gap(px(6.0))
                                    .child(
                                        div()
                                            .text_size(px(13.5))
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(rgb(TEXT_PRIMARY))
                                            .child("NusaTerra Workbench"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .text_color(rgb(TEXT_MUTED))
                                            .child(if models::is_lite_downloader_enabled() {
                                                concat!("v", env!("CARGO_PKG_VERSION"), " · Lite")
                                            } else {
                                                concat!("v", env!("CARGO_PKG_VERSION"), " · Offline")
                                            }),
                                    ),
                            ),
                    )
                    .child(div().w(px(1.0)).h(px(18.0)).bg(rgb(BORDER_SUBTLE)))
                    .child(
                        div()
                            .p(px(2.0))
                            .rounded(px(6.0))
                            .bg(rgb(BG_VOID))
                            .border_1()
                            .border_color(rgb(BORDER_SUBTLE))
                            .flex()
                            .items_center()
                            .gap(px(2.0))
                            .child(
                                div()
                                    .id("tab-pdf")
                                    .px(px(10.0))
                                    .py(px(4.0))
                                    .rounded(px(4.0))
                                    .cursor_pointer()
                                    .bg(if self.active_tab == ActiveTab::Pdf {
                                        rgb(BG_HOVER)
                                    } else {
                                        rgb(BG_VOID)
                                    })
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(if self.active_tab == ActiveTab::Pdf {
                                        rgb(TEXT_PRIMARY)
                                    } else {
                                        rgb(TEXT_SECONDARY)
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.active_tab = ActiveTab::Pdf;
                                        cx.notify();
                                    }))
                                    .child("PDF Workbench"),
                            )
                            .child(
                                div()
                                    .id("tab-sandbox")
                                    .px(px(10.0))
                                    .py(px(4.0))
                                    .rounded(px(4.0))
                                    .cursor_pointer()
                                    .bg(if self.active_tab == ActiveTab::Sandbox {
                                        rgb(BG_HOVER)
                                    } else {
                                        rgb(BG_VOID)
                                    })
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(if self.active_tab == ActiveTab::Sandbox {
                                        rgb(TEXT_PRIMARY)
                                    } else {
                                        rgb(TEXT_SECONDARY)
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.active_tab = ActiveTab::Sandbox;
                                        cx.notify();
                                    }))
                                    .child("Text Sandbox"),
                            )
                            .child(
                                div()
                                    .id("tab-models")
                                    .px(px(10.0))
                                    .py(px(4.0))
                                    .rounded(px(4.0))
                                    .cursor_pointer()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .bg(if self.active_tab == ActiveTab::Models {
                                        rgb(BG_HOVER)
                                    } else {
                                        rgb(BG_VOID)
                                    })
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(if self.active_tab == ActiveTab::Models {
                                        rgb(TEXT_PRIMARY)
                                    } else if !self.engine_ready {
                                        rgb(AMBER)
                                    } else {
                                        rgb(TEXT_SECONDARY)
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.active_tab = ActiveTab::Models;
                                        cx.notify();
                                    }))
                                    .child(
                                        div()
                                            .w(px(6.0))
                                            .h(px(6.0))
                                            .rounded(px(99.0))
                                            .bg(rgb(if !self.engine_ready {
                                                AMBER
                                            } else if self.vision_ready {
                                                CYAN
                                            } else {
                                                EMERALD
                                            })),
                                    )
                                    .child("Models"),
                            ),
                    ),
            )
            // Center: Document navigation & View Mode (only in PDF mode when scanned)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.0))
                    .when(
                        self.active_tab == ActiveTab::Pdf && has_scanned,
                        |el| {
                            el.child(
                                div()
                                    .max_w(px(220.0))
                                    .truncate()
                                    .text_size(px(12.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child(doc_filename.clone().unwrap_or_default()),
                            )
                            .when(page_count > 1, |el| {
                                el.child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(4.0))
                                        .px(px(6.0))
                                        .py(px(3.0))
                                        .rounded(px(5.0))
                                        .bg(rgb(BG_ELEVATED))
                                        .border_1()
                                        .border_color(rgb(BORDER_SUBTLE))
                                        .child(
                                            div()
                                                .id("prev-pg")
                                                .px(px(5.0))
                                                .cursor_pointer()
                                                .text_size(px(11.5))
                                                .text_color(if cur_page > 0 {
                                                    rgb(TEXT_PRIMARY)
                                                } else {
                                                    rgb(TEXT_MUTED)
                                                })
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    if this.current_page > 0 {
                                                        this.current_page -= 1;
                                                        this.refresh_current_preview(cx);
                                                    }
                                                }))
                                                .child("<"),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(11.0))
                                                .text_color(rgb(TEXT_SECONDARY))
                                                .child(format!(
                                                    "{} / {}",
                                                    cur_page + 1,
                                                    page_count
                                                )),
                                        )
                                        .child(
                                            div()
                                                .id("next-pg")
                                                .px(px(5.0))
                                                .cursor_pointer()
                                                .text_size(px(11.5))
                                                .text_color(if cur_page + 1 < page_count {
                                                    rgb(TEXT_PRIMARY)
                                                } else {
                                                    rgb(TEXT_MUTED)
                                                })
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    let n = this
                                                        .scanned_doc
                                                        .as_ref()
                                                        .map(|d| d.pages.len())
                                                        .unwrap_or(0);
                                                    if this.current_page + 1 < n {
                                                        this.current_page += 1;
                                                        this.refresh_current_preview(cx);
                                                    }
                                                }))
                                                .child(">"),
                                        ),
                                )
                            })
                            .child(
                                div()
                                    .p(px(2.0))
                                    .rounded(px(6.0))
                                    .bg(rgb(BG_VOID))
                                    .border_1()
                                    .border_color(rgb(BORDER_SUBTLE))
                                    .flex()
                                    .items_center()
                                    .gap(px(2.0))
                                    .children(
                                        [
                                            (PreviewStyle::ReviewOverlay, "Review"),
                                            (PreviewStyle::Burned, "Burned"),
                                            (PreviewStyle::Original, "Original"),
                                        ]
                                        .into_iter()
                                        .map(|(st, label)| {
                                            let active = self.preview_style == st;
                                            div()
                                                .id(SharedString::from(format!("view-{}", label)))
                                                .px(px(8.0))
                                                .py(px(3.0))
                                                .rounded(px(4.0))
                                                .cursor_pointer()
                                                .bg(if active {
                                                    rgb(BG_HOVER)
                                                } else {
                                                    rgb(BG_VOID)
                                                })
                                                .text_size(px(11.0))
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(if active {
                                                    rgb(TEXT_PRIMARY)
                                                } else {
                                                    rgb(TEXT_MUTED)
                                                })
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.preview_style = st;
                                                    this.refresh_current_preview(cx);
                                                }))
                                                .child(label)
                                        }),
                                    ),
                            )
                        },
                    ),
            )
            // Right: Primary Actions
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .when(self.active_tab == ActiveTab::Pdf, |el| {
                        el.child(
                            div()
                                .id("toolbar-open-pdf")
                                .px(px(11.0))
                                .py(px(5.0))
                                .rounded(px(6.0))
                                .cursor_pointer()
                                .bg(rgb(BG_ELEVATED))
                                .border_1()
                                .border_color(rgb(BORDER_STRONG))
                                .text_size(px(11.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(rgb(TEXT_PRIMARY))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.pick_pdf(cx);
                                }))
                                .child(if self.selected_pdf.is_some() {
                                    "Open Another..."
                                } else {
                                    "Open PDF..."
                                }),
                        )
                        .when(self.needs_rescan && self.selected_pdf.is_some(), |el| {
                            el.child(
                                div()
                                    .id("toolbar-rescan")
                                    .px(px(11.0))
                                    .py(px(5.0))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .bg(rgb(AMBER_SOFT))
                                    .border_1()
                                    .border_color(rgb(AMBER_BORDER))
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(AMBER))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.run_pdf_scan(cx);
                                    }))
                                    .child("Re-scan PDF"),
                            )
                        })
                        .when(has_scanned && !self.needs_rescan, |el| {
                            let disabled = self.pdf_burning || self.pdf_scanning;
                            el.child(
                                div()
                                    .id("toolbar-burn")
                                    .px(px(13.0))
                                    .py(px(5.0))
                                    .rounded(px(6.0))
                                    .bg(if disabled {
                                        rgb(BG_ELEVATED)
                                    } else {
                                        rgb(CRIMSON)
                                    })
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(if disabled {
                                        rgb(TEXT_MUTED)
                                    } else {
                                        rgb(0xffffff)
                                    })
                                    .when(!disabled, |b| b.cursor_pointer())
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.run_burn_export(cx);
                                    }))
                                    .child(if self.pdf_burning {
                                        if self
                                            .selected_pdf
                                            .as_deref()
                                            .map(is_image_path)
                                            .unwrap_or(false)
                                        {
                                            "Burning Image...".to_string()
                                        } else {
                                            "Burning PDF...".to_string()
                                        }
                                    } else {
                                        format!("Burn & Export ({})", armed_count)
                                    }),
                            )
                        })
                    })
                    .when(self.active_tab == ActiveTab::Sandbox, |el| {
                        let can_run = self.engine_ready && !self.text_busy;
                        el.child(
                            div()
                                .id("toolbar-scan-text")
                                .px(px(13.0))
                                .py(px(5.0))
                                .rounded(px(6.0))
                                .bg(if can_run {
                                    rgb(TEXT_PRIMARY)
                                } else {
                                    rgb(BG_ELEVATED)
                                })
                                .text_size(px(11.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(if can_run {
                                    rgb(BG_VOID)
                                } else {
                                    rgb(TEXT_MUTED)
                                })
                                .when(can_run, |b| b.cursor_pointer())
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.run_text_redaction(cx);
                                }))
                                .child(if self.text_busy {
                                    "Scanning..."
                                } else {
                                    "Run Local Scan"
                                }),
                        )
                    }),
            )
    }

    fn render_document_stage(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let mut stage = div()
            .id("doc-stage")
            .flex_1()
            .h_full()
            .bg(rgb(BG_VOID))
            .overflow_y_scroll()
            .p(px(24.0))
            .flex()
            .flex_col()
            .items_center()
            .gap(px(16.0));

        // Guidance banner when Core Text model is not yet installed (e.g. Lite first run)
        if !self.text_model_installed && self.engine_error.is_none() {
            stage = stage.child(
                div()
                    .w_full()
                    .max_w(px(760.0))
                    .px(px(14.0))
                    .py(px(12.0))
                    .rounded(px(8.0))
                    .bg(rgb(AMBER_SOFT))
                    .border_1()
                    .border_color(rgb(AMBER_BORDER))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.0))
                    .child(
                        div()
                            .text_size(px(12.0))
                            .text_color(rgb(TEXT_PRIMARY))
                            .child("Redakta Text (278M INT8) is not installed yet. Download or import it in the Models tab to scan PDFs."),
                    )
                    .child(
                        div()
                            .id("stage-open-models")
                            .px(px(10.0))
                            .py(px(5.0))
                            .rounded(px(5.0))
                            .cursor_pointer()
                            .bg(rgb(AMBER))
                            .text_size(px(11.0))
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(BG_VOID))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.active_tab = ActiveTab::Models;
                                cx.notify();
                            }))
                            .child("Open Models"),
                    ),
            );
        }

        // Real engine load error banner (e.g. running .exe inside Windows ZIP preview)
        if let Some(ref err) = self.engine_error {
            let zip_hint = err.contains("not found") || err.contains("No such file");
            stage = stage.child(
                div()
                    .w_full()
                    .max_w(px(760.0))
                    .p(px(14.0))
                    .rounded(px(8.0))
                    .bg(rgb(CRIMSON_SOFT))
                    .border_1()
                    .border_color(rgb(CRIMSON_BORDER))
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .child(
                        div()
                            .text_size(px(12.5))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(0xfca5a5))
                            .child(format!("Model load error: {}", err)),
                    )
                    .when(zip_hint, |el| {
                        el.child(
                            div()
                                .text_size(px(11.5))
                                .text_color(rgb(TEXT_SECONDARY))
                                .child("Extract the full .zip archive before launching NusaTerra.exe, or install with the Windows setup.exe."),
                        )
                    }),
            );
        }

        if let Some(ref err) = self.pdf_error {
            let needs_models = err.contains("Models tab");
            stage = stage.child(
                div()
                    .w_full()
                    .max_w(px(760.0))
                    .p(px(12.0))
                    .rounded(px(8.0))
                    .bg(rgb(CRIMSON_SOFT))
                    .border_1()
                    .border_color(rgb(CRIMSON_BORDER))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.0))
                    .child(
                        div()
                            .text_size(px(12.0))
                            .text_color(rgb(0xfca5a5))
                            .child(err.clone()),
                    )
                    .when(needs_models, |el| {
                        el.child(
                            div()
                                .id("pdf-err-open-models")
                                .px(px(10.0))
                                .py(px(5.0))
                                .rounded(px(5.0))
                                .cursor_pointer()
                                .bg(rgb(BG_ELEVATED))
                                .border_1()
                                .border_color(rgb(CRIMSON_BORDER))
                                .text_size(px(11.0))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(rgb(TEXT_PRIMARY))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.active_tab = ActiveTab::Models;
                                    cx.notify();
                                }))
                                .child("Open Models"),
                        )
                    }),
            );
        }

        // Post-burn verified completion bar
        if let Some(ref report) = self.burn_report {
            let output_name = Path::new(&report.output_pdf)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&report.output_pdf)
                .to_string();

            stage = stage.child(
                div()
                    .w_full()
                    .max_w(px(780.0))
                    .px(px(14.0))
                    .py(px(10.0))
                    .rounded(px(8.0))
                    .bg(rgb(EMERALD_SOFT))
                    .border_1()
                    .border_color(rgb(EMERALD_BORDER))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.0))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .child(
                                div()
                                    .text_size(px(12.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x6ee7b7))
                                    .child(format!(
                                        "Burned {} redactions into {} ({:.0} ms · {})",
                                        report.total_redactions,
                                        output_name,
                                        report.elapsed_ms,
                                        if is_image_path(Path::new(&report.output_pdf)) {
                                            "EXIF stripped · pixels burned"
                                        } else {
                                            "0 text bytes left"
                                        }
                                    )),
                            )
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child(
                                        self.audit_saved_notice
                                            .clone()
                                            .unwrap_or_else(|| report.output_pdf.clone()),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .id("stage-save-audit")
                            .px(px(10.0))
                            .py(px(5.0))
                            .rounded(px(5.0))
                            .cursor_pointer()
                            .bg(rgb(BG_CHROME))
                            .border_1()
                            .border_color(rgb(EMERALD_BORDER))
                            .text_size(px(11.0))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(rgb(0x6ee7b7))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.save_audit_json(cx);
                            }))
                            .child("Export Audit JSON"),
                    ),
            );
        }

        // Scanning state
        if self.pdf_scanning {
            let scanning_vision = self
                .selected_pdf
                .as_deref()
                .map(is_image_path)
                .unwrap_or(false)
                || self.ocr_mode == OcrMode::Vision;
            return stage.child(
                div()
                    .mt(px(80.0))
                    .w_full()
                    .max_w(px(440.0))
                    .p(px(24.0))
                    .rounded(px(10.0))
                    .bg(rgb(BG_CHROME))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .text_size(px(14.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(TEXT_PRIMARY))
                            .child("Scanning document locally..."),
                    )
                    .child(
                        div()
                            .text_size(px(12.0))
                            .text_color(rgb(TEXT_SECONDARY))
                            .child(if scanning_vision {
                                "Running Redakta Vision 9.4M OCR-Free pixel detector on CPU."
                            } else {
                                "Running PDFium + local OCR (if scanned) + Redakta 278M INT8 ONNX."
                            }),
                    ),
            );
        }

        // Loaded document preview
        if let Some(ref preview_img) = self.page_preview {
            let page_meta = self.scanned_doc.as_ref().and_then(|d| {
                d.pages.get(self.current_page).map(|p| {
                    let armed_on_page = p
                        .findings
                        .iter()
                        .filter(|f| self.active_finding_ids.contains(&f.id))
                        .count();
                    (
                        p.page_num,
                        d.pages.len(),
                        p.used_ocr,
                        p.used_vision,
                        armed_on_page,
                        p.findings.len(),
                    )
                })
            });

            return stage
                .when_some(page_meta, |el, (pg, total, ocr, vis, armed, found)| {
                    el.child(
                        div()
                            .w_full()
                            .max_w(px(780.0))
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_size(px(11.0))
                            .text_color(rgb(TEXT_MUTED))
                            .child(format!(
                                "Page {} of {} · {}",
                                pg,
                                total,
                                if vis {
                                    "Redakta Vision 9.4M (OCR-Free)"
                                } else if ocr {
                                    "Scanned image (Tesseract ind+eng OCR)"
                                } else {
                                    "Digital text layer (PDFium)"
                                }
                            ))
                            .child(format!(
                                "{} / {} hits armed on this page · {}",
                                armed,
                                found,
                                match self.preview_style {
                                    PreviewStyle::ReviewOverlay => "Review Overlay",
                                    PreviewStyle::Burned => "Burned Preview",
                                    PreviewStyle::Original => "Original Page",
                                }
                            )),
                    )
                })
                .child(
                    div()
                        .w_full()
                        .max_w(px(780.0))
                        .p(px(6.0))
                        .rounded(px(8.0))
                        .bg(rgb(BG_CHROME))
                        .border_1()
                        .border_color(rgb(BORDER_SUBTLE))
                        .child(
                            img(preview_img.clone())
                                .w_full()
                                .rounded(px(4.0))
                                .object_fit(ObjectFit::Contain),
                        ),
                );
        }

        // Empty state (Linear / Zed calm document prompt)
        stage.child(
            div()
                .mt(px(72.0))
                .w_full()
                .max_w(px(480.0))
                .p(px(28.0))
                .rounded(px(12.0))
                .bg(rgb(BG_CHROME))
                .border_1()
                .border_color(rgb(BORDER_SUBTLE))
                .flex()
                .flex_col()
                .items_center()
                .gap(px(14.0))
                .child(
                    div()
                        .px(px(9.0))
                        .py(px(3.0))
                        .rounded(px(99.0))
                        .bg(rgb(EMERALD_SOFT))
                        .border_1()
                        .border_color(rgb(EMERALD_BORDER))
                        .text_size(px(10.5))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(rgb(0x6ee7b7))
                        .child("AIR-GAPPED · UU NO. 27/2022"),
                )
                .child(
                    div()
                        .text_size(px(19.0))
                        .font_weight(FontWeight::BOLD)
                        .text_color(rgb(TEXT_PRIMARY))
                        .child("Open a PDF or photo to scan and review"),
                )
                .child(
                    div()
                        .text_size(px(12.5))
                        .text_color(rgb(TEXT_SECONDARY))
                        .child("Every detected NIK, name, address, face, or signature is highlighted for review before permanent pixel burn."),
                )
                .child(
                    div()
                        .pt(px(6.0))
                        .flex()
                        .items_center()
                        .gap(px(10.0))
                        .child(
                            div()
                                .id("empty-choose-pdf")
                                .px(px(18.0))
                                .py(px(9.0))
                                .rounded(px(7.0))
                                .cursor_pointer()
                                .bg(rgb(TEXT_PRIMARY))
                                .text_size(px(12.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(rgb(BG_VOID))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.pick_pdf(cx);
                                }))
                                .child("Choose PDF or Photo..."),
                        )
                        .child(
                            div()
                                .id("empty-try-sandbox")
                                .px(px(14.0))
                                .py(px(9.0))
                                .rounded(px(7.0))
                                .cursor_pointer()
                                .bg(rgb(BG_ELEVATED))
                                .border_1()
                                .border_color(rgb(BORDER_STRONG))
                                .text_size(px(12.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(rgb(TEXT_SECONDARY))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.active_tab = ActiveTab::Sandbox;
                                    cx.notify();
                                }))
                                .child("Try Text Sandbox"),
                        ),
                )
                .child(
                    div()
                        .w_full()
                        .pt(px(14.0))
                        .mt(px(4.0))
                        .border_t_1()
                        .border_color(rgb(BORDER_SUBTLE))
                        .flex()
                        .justify_between()
                        .text_size(px(10.5))
                        .text_color(rgb(TEXT_MUTED))
                        .child(if self.vision_ready {
                            "278M INT8 + 9.4M Vision"
                        } else {
                            "278M INT8 ONNX"
                        })
                        .child("PDF · Scanned OCR · Photos")
                        .child("0 Network Sockets"),
                ),
        )
    }

    fn render_inspector_rail(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let total_hits = self.total_findings_count();
        let armed_hits = self.armed_findings_count();
        let all_findings: Vec<(usize, usize, String, f32, String, bool)> = self
            .scanned_doc
            .as_ref()
            .map(|d| {
                d.pages
                    .iter()
                    .flat_map(|p| {
                        p.findings.iter().map(|f| {
                            (
                                f.id,
                                f.page,
                                f.label.clone(),
                                f.score,
                                truncate_snippet(&f.text, 34),
                                self.active_finding_ids.contains(&f.id),
                            )
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        div()
            .w(px(320.0))
            .h_full()
            .bg(rgb(BG_CHROME))
            .border_l_1()
            .border_color(rgb(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .overflow_hidden()
            // Top Controls Block
            .child(
                div()
                    .p(px(14.0))
                    .border_b_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .flex()
                    .flex_col()
                    .gap(px(12.0))
                    // Sensitivity
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .flex()
                                    .justify_between()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(TEXT_MUTED))
                                    .child("SENSITIVITY THRESHOLD")
                                    .child(format!("{:.2}", self.min_score)),
                            )
                            .child(
                                div()
                                    .p(px(2.0))
                                    .rounded(px(6.0))
                                    .bg(rgb(BG_VOID))
                                    .border_1()
                                    .border_color(rgb(BORDER_SUBTLE))
                                    .flex()
                                    .gap(px(2.0))
                                    .children(
                                        [
                                            (0.50_f32, "0.50 Strict"),
                                            (0.65_f32, "0.65"),
                                            (0.80_f32, "0.80"),
                                            (0.92_f32, "0.92"),
                                        ]
                                        .into_iter()
                                        .map(|(val, lbl)| {
                                            let active = (self.min_score - val).abs() < 0.005;
                                            div()
                                                .id(SharedString::from(format!("thr-{}", lbl)))
                                                .flex_1()
                                                .py(px(4.0))
                                                .rounded(px(4.0))
                                                .cursor_pointer()
                                                .flex()
                                                .justify_center()
                                                .bg(if active {
                                                    rgb(BG_HOVER)
                                                } else {
                                                    rgb(BG_VOID)
                                                })
                                                .text_size(px(10.5))
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(if active {
                                                    rgb(TEXT_PRIMARY)
                                                } else {
                                                    rgb(TEXT_MUTED)
                                                })
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.min_score = val;
                                                    if this.scanned_doc.is_some() {
                                                        this.needs_rescan = true;
                                                    }
                                                    cx.notify();
                                                }))
                                                .child(lbl)
                                        }),
                                    ),
                            ),
                    )
                    // OCR Mode
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .flex()
                                    .justify_between()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(TEXT_MUTED))
                                    .child("OCR PIPELINE")
                                    .child(if self.ocr_mode == OcrMode::Vision {
                                        if self.vision_ready {
                                            "OCR-free (Vision)"
                                        } else {
                                            "Vision not installed"
                                        }
                                    } else if self.tesseract_ready {
                                        "ind+eng ready"
                                    } else {
                                        "missing binary"
                                    }),
                            )
                            .child(
                                div()
                                    .p(px(2.0))
                                    .rounded(px(6.0))
                                    .bg(rgb(BG_VOID))
                                    .border_1()
                                    .border_color(rgb(BORDER_SUBTLE))
                                    .flex()
                                    .gap(px(2.0))
                                    .children(
                                        [
                                            (OcrMode::Auto, "Auto"),
                                            (OcrMode::Never, "Digital"),
                                            (OcrMode::Always, "OCR"),
                                            (OcrMode::Vision, "Vision"),
                                        ]
                                        .into_iter()
                                        .map(|(mode, lbl)| {
                                            let active = self.ocr_mode == mode;
                                            div()
                                                .id(SharedString::from(format!("ocr-{}", lbl)))
                                                .flex_1()
                                                .py(px(4.0))
                                                .rounded(px(4.0))
                                                .cursor_pointer()
                                                .flex()
                                                .justify_center()
                                                .bg(if active {
                                                    rgb(BG_HOVER)
                                                } else {
                                                    rgb(BG_VOID)
                                                })
                                                .text_size(px(10.5))
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(if active {
                                                    rgb(TEXT_PRIMARY)
                                                } else {
                                                    rgb(TEXT_MUTED)
                                                })
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.ocr_mode = mode;
                                                    if this.scanned_doc.is_some() {
                                                        this.needs_rescan = true;
                                                    }
                                                    cx.notify();
                                                }))
                                                .child(lbl)
                                        }),
                                    ),
                            ),
                    )
                    // 11 UU PDP Entity Filters
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(rgb(TEXT_MUTED))
                                            .child(format!(
                                                "UU PDP CLASSES ({}/11)",
                                                self.enabled_labels.len()
                                            )),
                                    )
                                    .child(
                                        div()
                                            .id("toggle-all-classes")
                                            .cursor_pointer()
                                            .text_size(px(10.5))
                                            .text_color(rgb(TEXT_SECONDARY))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                let enable_all =
                                                    this.enabled_labels.len() != ENTITY_LABELS.len();
                                                if enable_all {
                                                    this.enabled_labels = ENTITY_LABELS
                                                        .iter()
                                                        .map(|s| (*s).to_string())
                                                        .collect();
                                                } else {
                                                    this.enabled_labels.clear();
                                                }
                                                if let Some(scanned) = this.scanned_doc.clone() {
                                                    if enable_all {
                                                        this.active_finding_ids = scanned
                                                            .pages
                                                            .iter()
                                                            .flat_map(|p| {
                                                                p.findings.iter().map(|f| f.id)
                                                            })
                                                            .collect();
                                                    } else {
                                                        this.active_finding_ids.clear();
                                                    }
                                                    this.burn_report = None;
                                                    this.refresh_current_preview(cx);
                                                } else {
                                                    cx.notify();
                                                }
                                            }))
                                            .child(
                                                if self.enabled_labels.len() == ENTITY_LABELS.len() {
                                                    "Clear"
                                                } else {
                                                    "All"
                                                },
                                            ),
                                    ),
                            )
                            .child(div().flex().flex_wrap().gap(px(4.0)).children(
                                ENTITY_LABELS.iter().map(|&lbl| {
                                    let on = self.enabled_labels.contains(lbl);
                                    div()
                                        .id(SharedString::from(format!("cls-{}", lbl)))
                                        .px(px(6.0))
                                        .py(px(3.0))
                                        .rounded(px(4.0))
                                        .cursor_pointer()
                                        .bg(if on {
                                            rgb(CRIMSON_SOFT)
                                        } else {
                                            rgb(BG_ELEVATED)
                                        })
                                        .border_1()
                                        .border_color(if on {
                                            rgb(CRIMSON_BORDER)
                                        } else {
                                            rgb(BORDER_SUBTLE)
                                        })
                                        .text_size(px(10.0))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(if on {
                                            rgb(0xfca5a5)
                                        } else {
                                            rgb(TEXT_MUTED)
                                        })
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.toggle_label(lbl, cx);
                                        }))
                                        .child(lbl)
                                }),
                            )),
                    ),
            )
            // Findings Inspector Header
            .child(
                div()
                    .px(px(14.0))
                    .py(px(10.0))
                    .border_b_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child("DETECTED FINDINGS"),
                            )
                            .when(self.scanned_doc.is_some(), |el| {
                                el.child(
                                    div()
                                        .px(px(6.0))
                                        .py(px(1.0))
                                        .rounded(px(99.0))
                                        .bg(if armed_hits > 0 {
                                            rgb(CRIMSON_SOFT)
                                        } else {
                                            rgb(EMERALD_SOFT)
                                        })
                                        .text_size(px(10.0))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(if armed_hits > 0 {
                                            rgb(0xfca5a5)
                                        } else {
                                            rgb(0x6ee7b7)
                                        })
                                        .child(format!("{}/{}", armed_hits, total_hits)),
                                )
                            }),
                    )
                    .when(total_hits > 0, |el| {
                        let all_armed = armed_hits == total_hits;
                        el.child(
                            div()
                                .id("toggle-all-findings")
                                .cursor_pointer()
                                .text_size(px(10.5))
                                .text_color(rgb(TEXT_MUTED))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if let Some(scanned) = this.scanned_doc.clone() {
                                        if all_armed {
                                            this.active_finding_ids.clear();
                                        } else {
                                            this.active_finding_ids = scanned
                                                .pages
                                                .iter()
                                                .flat_map(|p| p.findings.iter().map(|f| f.id))
                                                .collect();
                                        }
                                        this.burn_report = None;
                                        this.refresh_current_preview(cx);
                                    }
                                }))
                                .child(if all_armed { "Uncheck all" } else { "Arm all" }),
                        )
                    }),
            )
            // Scrollable Findings List
            .child(
                div()
                    .id("findings-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .p(px(10.0))
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .when(self.scanned_doc.is_none(), |el| {
                        el.child(
                            div()
                                .p(px(12.0))
                                .text_size(px(11.5))
                                .text_color(rgb(TEXT_MUTED))
                                .child("Open a PDF to inspect detected UU PDP spans here. You can uncheck any item before burning."),
                        )
                    })
                    .when(
                        self.scanned_doc.is_some() && all_findings.is_empty(),
                        |el| {
                            el.child(
                                div()
                                    .p(px(12.0))
                                    .rounded(px(6.0))
                                    .bg(rgb(EMERALD_SOFT))
                                    .border_1()
                                    .border_color(rgb(EMERALD_BORDER))
                                    .text_size(px(11.5))
                                    .text_color(rgb(0x6ee7b7))
                                    .child("No citizen PII detected at this threshold."),
                            )
                        },
                    )
                    .children(all_findings.into_iter().map(
                        |(id, page_num, label, score, snippet, armed)| {
                            div()
                                .id(SharedString::from(format!("finding-{}", id)))
                                .px(px(10.0))
                                .py(px(8.0))
                                .rounded(px(6.0))
                                .cursor_pointer()
                                .bg(if armed {
                                    rgb(BG_ELEVATED)
                                } else {
                                    rgb(BG_VOID)
                                })
                                .border_1()
                                .border_color(if armed {
                                    rgb(BORDER_STRONG)
                                } else {
                                    rgb(BORDER_SUBTLE)
                                })
                                .flex()
                                .flex_col()
                                .gap(px(4.0))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if this.active_finding_ids.contains(&id) {
                                        this.active_finding_ids.remove(&id);
                                    } else {
                                        this.active_finding_ids.insert(id);
                                    }
                                    this.current_page = page_num.saturating_sub(1);
                                    this.burn_report = None;
                                    this.refresh_current_preview(cx);
                                }))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(6.0))
                                                .child(
                                                    div()
                                                        .w(px(13.0))
                                                        .h(px(13.0))
                                                        .rounded(px(3.0))
                                                        .bg(if armed {
                                                            rgb(CRIMSON)
                                                        } else {
                                                            rgb(BG_CHROME)
                                                        })
                                                        .border_1()
                                                        .border_color(if armed {
                                                            rgb(CRIMSON)
                                                        } else {
                                                            rgb(BORDER_STRONG)
                                                        })
                                                        .flex()
                                                        .items_center()
                                                        .justify_center()
                                                        .text_size(px(9.0))
                                                        .font_weight(FontWeight::BOLD)
                                                        .text_color(rgb(0xffffff))
                                                        .child(if armed { "x" } else { "" }),
                                                )
                                                .child(
                                                    div()
                                                        .px(px(5.0))
                                                        .py(px(1.0))
                                                        .rounded(px(3.0))
                                                        .bg(if armed {
                                                            rgb(CRIMSON_SOFT)
                                                        } else {
                                                            rgb(BG_CHROME)
                                                        })
                                                        .text_size(px(9.5))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(if armed {
                                                            rgb(0xfca5a5)
                                                        } else {
                                                            rgb(TEXT_MUTED)
                                                        })
                                                        .child(label),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(10.0))
                                                .text_color(rgb(TEXT_MUTED))
                                                .child(format!(
                                                    "P{} · {:.0}%",
                                                    page_num,
                                                    score * 100.0
                                                )),
                                        ),
                                )
                                .child(
                                    div()
                                        .pl(px(19.0))
                                        .text_size(px(11.5))
                                        .text_color(if armed {
                                            rgb(TEXT_PRIMARY)
                                        } else {
                                            rgb(TEXT_MUTED)
                                        })
                                        .child(snippet),
                                )
                        },
                    )),
            )
    }

    fn render_sandbox_workspace(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex_1()
            .h_full()
            .bg(rgb(BG_VOID))
            .p(px(20.0))
            .flex()
            .gap(px(16.0))
            .overflow_hidden()
            // Left: Input document text
            .child(
                div()
                    .flex_1()
                    .h_full()
                    .p(px(16.0))
                    .rounded(px(10.0))
                    .bg(rgb(BG_CHROME))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child("INPUT TEXT SPECIMEN"),
                            )
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .text_color(rgb(TEXT_MUTED))
                                    .child("Offline INT8 ONNX inference"),
                            ),
                    )
                    .child(
                        div()
                            .flex_1()
                            .rounded(px(6.0))
                            .bg(rgb(0xffffff))
                            .border_1()
                            .border_color(rgb(BORDER_STRONG))
                            .overflow_hidden()
                            .child(Textarea::new(&self.textarea).h_full()),
                    )
                    .when_some(self.text_error.clone(), |el, err| {
                        el.child(
                            div()
                                .p(px(10.0))
                                .rounded(px(6.0))
                                .bg(rgb(CRIMSON_SOFT))
                                .border_1()
                                .border_color(rgb(CRIMSON_BORDER))
                                .text_size(px(11.5))
                                .text_color(rgb(0xfca5a5))
                                .child(err),
                        )
                    }),
            )
            // Right: Redacted output + detected spans
            .child(
                div()
                    .id("sandbox-output-scroll")
                    .flex_1()
                    .h_full()
                    .overflow_y_scroll()
                    .p(px(16.0))
                    .rounded(px(10.0))
                    .bg(rgb(BG_CHROME))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .flex()
                    .flex_col()
                    .gap(px(14.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child("REDACTED OUTPUT"),
                            )
                            .when_some(self.text_elapsed_ms, |el, ms| {
                                el.child(
                                    div()
                                        .px(px(8.0))
                                        .py(px(2.0))
                                        .rounded(px(99.0))
                                        .bg(rgb(EMERALD_SOFT))
                                        .border_1()
                                        .border_color(rgb(EMERALD_BORDER))
                                        .text_size(px(10.5))
                                        .text_color(rgb(0x6ee7b7))
                                        .child(format!(
                                            "{} spans · {:.1} ms",
                                            self.text_spans.len(),
                                            ms
                                        )),
                                )
                            }),
                    )
                    .when(!self.engine_ready, |el| {
                        el.child(
                            div()
                                .px(px(12.0))
                                .py(px(10.0))
                                .rounded(px(6.0))
                                .bg(rgb(AMBER_SOFT))
                                .border_1()
                                .border_color(rgb(AMBER_BORDER))
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(px(10.0))
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child(if !self.text_model_installed {
                                            "Redakta Text model is not installed yet."
                                        } else {
                                            "Loading Redakta Text (278M INT8)..."
                                        }),
                                )
                                .when(!self.text_model_installed, |b| {
                                    b.child(
                                        div()
                                            .id("sandbox-open-models")
                                            .px(px(9.0))
                                            .py(px(4.0))
                                            .rounded(px(5.0))
                                            .cursor_pointer()
                                            .bg(rgb(AMBER))
                                            .text_size(px(11.0))
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(rgb(BG_VOID))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.active_tab = ActiveTab::Models;
                                                cx.notify();
                                            }))
                                            .child("Open Models"),
                                    )
                                }),
                        )
                    })
                    .child(
                        div()
                            .p(px(14.0))
                            .rounded(px(6.0))
                            .bg(rgb(BG_VOID))
                            .border_1()
                            .border_color(rgb(BORDER_SUBTLE))
                            .text_size(px(12.5))
                            .text_color(if self.text_redacted.is_empty() {
                                rgb(TEXT_MUTED)
                            } else {
                                rgb(TEXT_PRIMARY)
                            })
                            .child(if self.text_redacted.is_empty() {
                                "Click \"Run Local Scan\" in the top bar to test live Indonesian UU PDP detection.".to_string()
                            } else {
                                self.text_redacted.clone()
                            }),
                    )
                    .when(!self.text_spans.is_empty(), |el| {
                        el.child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgb(TEXT_MUTED))
                                        .child("MATCHED ENTITIES"),
                                )
                                .children(self.text_spans.iter().map(|sp| {
                                    div()
                                        .px(px(10.0))
                                        .py(px(7.0))
                                        .rounded(px(6.0))
                                        .bg(rgb(BG_ELEVATED))
                                        .border_1()
                                        .border_color(rgb(BORDER_SUBTLE))
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .gap(px(8.0))
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(8.0))
                                                .child(
                                                    div()
                                                        .px(px(5.0))
                                                        .py(px(1.0))
                                                        .rounded(px(3.0))
                                                        .bg(rgb(CRIMSON_SOFT))
                                                        .text_size(px(9.5))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(rgb(0xfca5a5))
                                                        .child(sp.label.clone()),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(12.0))
                                                        .text_color(rgb(TEXT_PRIMARY))
                                                        .child(sp.text.clone()),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(10.5))
                                                .text_color(rgb(TEXT_MUTED))
                                                .child(format!("{:.0}%", sp.score * 100.0)),
                                        )
                                })),
                        )
                    }),
            )
            // Keep right inspector accessible in Sandbox too for sensitivity/class toggles
            .child(self.render_inspector_rail(cx))
    }

    fn render_models_workspace(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let is_lite = models::is_lite_downloader_enabled();
        let progress = self.download_progress.lock().unwrap().clone();
        let text_downloading = self.model_busy == Some(ModelId::RedaktaText);
        let vision_downloading = self.model_busy == Some(ModelId::RedaktaVision);
        let any_busy = self.model_busy.is_some();

        let text_prog_str = progress
            .as_ref()
            .filter(|p| p.model == ModelId::RedaktaText)
            .map(|p| {
                let mb_done = p.bytes_done as f64 / (1024.0 * 1024.0);
                let mb_tot = p.bytes_total as f64 / (1024.0 * 1024.0);
                if p.verifying {
                    format!("Verifying SHA-256 for {}...", p.current_file)
                } else {
                    format!(
                        "Downloading {} — {:.1} / {:.1} MB",
                        p.current_file, mb_done, mb_tot
                    )
                }
            });

        let vision_prog_str = progress
            .as_ref()
            .filter(|p| p.model == ModelId::RedaktaVision)
            .map(|p| {
                let mb_done = p.bytes_done as f64 / (1024.0 * 1024.0);
                let mb_tot = p.bytes_total as f64 / (1024.0 * 1024.0);
                if p.verifying {
                    format!("Verifying SHA-256 for {}...", p.current_file)
                } else {
                    format!(
                        "Downloading {} — {:.1} / {:.1} MB",
                        p.current_file, mb_done, mb_tot
                    )
                }
            });

        let text_pct = progress
            .as_ref()
            .filter(|p| p.model == ModelId::RedaktaText && p.bytes_total > 0)
            .map(|p| ((p.bytes_done as f32 / p.bytes_total as f32) * 100.0).min(100.0))
            .unwrap_or(0.0);

        let vision_pct = progress
            .as_ref()
            .filter(|p| p.model == ModelId::RedaktaVision && p.bytes_total > 0)
            .map(|p| ((p.bytes_done as f32 / p.bytes_total as f32) * 100.0).min(100.0))
            .unwrap_or(0.0);

        let storage_root = models::user_models_root().display().to_string();

        div()
            .id("models-workspace")
            .flex_1()
            .w_full()
            .overflow_y_scroll()
            .px(px(28.0))
            .py(px(18.0))
            .child(
                div()
                    .w_full()
                    .max_w(px(960.0))
                    .mx_auto()
                    .flex()
                    .flex_col()
                    .gap(px(12.0))
                    // Header
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(EMERALD))
                                    .child("NUSATERRA MODEL MANAGER · INDEPENDENT OPEN-WEIGHT MODELS"),
                            )
                            .child(
                                div()
                                    .text_size(px(20.0))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child("Manage Local ONNX Engines"),
                            )
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child(format!(
                                        "NusaTerra Workbench wraps independent open-weight models locally on your CPU. Storage folder: {}",
                                        storage_root
                                    )),
                            ),
                    )
                    // Hard Network Guarantee Banner
                    .child(
                        div()
                            .p(px(13.0))
                            .rounded(px(10.0))
                            .bg(rgb(if is_lite { AMBER_SOFT } else { EMERALD_SOFT }))
                            .border_1()
                            .border_color(rgb(if is_lite { AMBER_BORDER } else { EMERALD_BORDER }))
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(if is_lite { AMBER } else { EMERALD }))
                                    .child(if is_lite {
                                        "HARD NETWORK GUARANTEE · INTERNET USED ONLY FOR MODEL DOWNLOADS"
                                    } else {
                                        "ALL-IN-ONE OFFLINE BUILD · ZERO HTTP CLIENT COMPILED IN"
                                    }),
                            )
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child(if is_lite {
                                        "This Lite executable NEVER sends telemetry, analytics, crash reports, or your documents over the network. Outbound HTTPS is strictly hardcoded to huggingface.co/nusaterra/* and ONLY triggers when you click Download below (every file is SHA-256 verified before loading). Once downloaded, unplug Wi-Fi — all scanning and redaction runs 100% offline."
                                    } else {
                                        "This All-in-One executable is compiled without any HTTP or TLS client crate. Both Redakta Text (278M) and Redakta Vision (9.4M) ship inside the package, and you can also import updated ONNX weights from a local USB drive below."
                                    }),
                            ),
                    )
                    // Feedback notices
                    .when_some(self.model_notice.clone(), |el, msg| {
                        el.child(
                            div()
                                .px(px(14.0))
                                .py(px(9.0))
                                .rounded(px(8.0))
                                .bg(rgb(EMERALD_SOFT))
                                .border_1()
                                .border_color(rgb(EMERALD_BORDER))
                                .text_size(px(12.0))
                                .text_color(rgb(EMERALD))
                                .child(msg),
                        )
                    })
                    .when_some(self.model_error.clone().or_else(|| self.vision_error.clone()), |el, err| {
                        el.child(
                            div()
                                .px(px(14.0))
                                .py(px(9.0))
                                .rounded(px(8.0))
                                .bg(rgb(CRIMSON_SOFT))
                                .border_1()
                                .border_color(rgb(CRIMSON_BORDER))
                                .text_size(px(12.0))
                                .text_color(rgb(CRIMSON))
                                .child(err),
                        )
                    })
                    // Model Card 1: Redakta Text (NT-004, Core)
                    .child(
                        div()
                            .p(px(16.0))
                            .rounded(px(10.0))
                            .bg(rgb(BG_CHROME))
                            .border_1()
                            .border_color(rgb(if self.engine_ready {
                                EMERALD_BORDER
                            } else {
                                CRIMSON_BORDER
                            }))
                            .flex()
                            .flex_col()
                            .gap(px(9.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(12.0))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(10.0))
                                            .child(
                                                div()
                                                    .px(px(8.0))
                                                    .py(px(3.0))
                                                    .rounded(px(5.0))
                                                    .bg(rgb(CRIMSON_SOFT))
                                                    .border_1()
                                                    .border_color(rgb(CRIMSON_BORDER))
                                                    .text_size(px(10.5))
                                                    .font_weight(FontWeight::BOLD)
                                                    .text_color(rgb(CRIMSON))
                                                    .child("NT-004 · CORE"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(16.0))
                                                    .font_weight(FontWeight::BOLD)
                                                    .text_color(rgb(TEXT_PRIMARY))
                                                    .child("Redakta Text — 278M INT8 ONNX (282 MB)"),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .px(px(10.0))
                                            .py(px(3.0))
                                            .rounded(px(99.0))
                                            .bg(rgb(if self.engine_ready {
                                                EMERALD_SOFT
                                            } else {
                                                AMBER_SOFT
                                            }))
                                            .border_1()
                                            .border_color(rgb(if self.engine_ready {
                                                EMERALD_BORDER
                                            } else {
                                                AMBER_BORDER
                                            }))
                                            .text_size(px(11.0))
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(rgb(if self.engine_ready {
                                                EMERALD
                                            } else {
                                                AMBER
                                            }))
                                            .child(if self.engine_ready {
                                                "INSTALLED · READY OFFLINE"
                                            } else if text_downloading {
                                                "DOWNLOADING..."
                                            } else {
                                                "REQUIRED FOR DIGITAL PDFS"
                                            }),
                                    ),
                            )
                            .child(
                                div()
                                    .text_size(px(13.0))
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child("Core UU PDP (UU No. 27/2022) text classifier for digital PDFs, Word-exported letters, tables, and structured Indonesian administrative files. Detects 11 PII classes (NAMA, NIK, NO_KK, NIP, NPWP, PASPOR, TTL, ALAMAT, NO_HP, EMAIL, REKENING) at 99.73% F1 and 102 ms/doc on laptop CPU while preserving public institutions, DIPA codes, and signing dates."),
                            )
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .text_color(rgb(TEXT_MUTED))
                                    .child("Source: huggingface.co/nusaterra/redakta-pdp-278m (MIT) · SHA-256: c13053ba...4981dc"),
                            )
                            .when_some(text_prog_str, |el, msg| {
                                el.child(
                                    div()
                                        .flex()
                                        .flex_col()
                                        .gap(px(6.0))
                                        .child(
                                            div()
                                                .text_size(px(11.5))
                                                .text_color(rgb(TEXT_PRIMARY))
                                                .child(msg),
                                        )
                                        .child(
                                            div()
                                                .w_full()
                                                .h(px(6.0))
                                                .rounded(px(99.0))
                                                .bg(rgb(BG_VOID))
                                                .overflow_hidden()
                                                .child(
                                                    div()
                                                        .h_full()
                                                        .w(relative(text_pct / 100.0))
                                                        .bg(rgb(CRIMSON)),
                                                ),
                                        ),
                                )
                            })
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(10.0))
                                    .when(is_lite, |el| {
                                        el.child(
                                            div()
                                                .id("dl-redakta-text")
                                                .px(px(14.0))
                                                .py(px(8.0))
                                                .rounded(px(7.0))
                                                .cursor_pointer()
                                                .bg(rgb(if any_busy { BG_ELEVATED } else { TEXT_PRIMARY }))
                                                .text_size(px(12.5))
                                                .font_weight(FontWeight::BOLD)
                                                .text_color(rgb(if any_busy { TEXT_MUTED } else { BG_VOID }))
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.start_model_download(ModelId::RedaktaText, cx);
                                                }))
                                                .child(if self.engine_ready {
                                                    "Re-download Redakta Text (282 MB)"
                                                } else {
                                                    "Download Redakta Text from Hugging Face (282 MB)"
                                                }),
                                        )
                                    })
                                    .child(
                                        div()
                                            .id("import-redakta-text")
                                            .px(px(14.0))
                                            .py(px(8.0))
                                            .rounded(px(7.0))
                                            .cursor_pointer()
                                            .bg(rgb(BG_ELEVATED))
                                            .border_1()
                                            .border_color(rgb(BORDER_STRONG))
                                            .text_size(px(12.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(rgb(TEXT_PRIMARY))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.import_text_folder(cx);
                                            }))
                                            .child("Import Local Folder (USB / Air-Gap)"),
                                    ),
                            ),
                    )
                    // Model Card 2: Redakta Vision (NT-005, Optional Add-on)
                    .child(
                        div()
                            .p(px(16.0))
                            .rounded(px(10.0))
                            .bg(rgb(BG_CHROME))
                            .border_1()
                            .border_color(rgb(if self.vision_ready {
                                CYAN_BORDER
                            } else {
                                BORDER_STRONG
                            }))
                            .flex()
                            .flex_col()
                            .gap(px(9.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(12.0))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(10.0))
                                            .child(
                                                div()
                                                    .px(px(8.0))
                                                    .py(px(3.0))
                                                    .rounded(px(5.0))
                                                    .bg(rgb(CYAN_SOFT))
                                                    .border_1()
                                                    .border_color(rgb(CYAN_BORDER))
                                                    .text_size(px(10.5))
                                                    .font_weight(FontWeight::BOLD)
                                                    .text_color(rgb(CYAN))
                                                    .child("NT-005 · OPTIONAL ADD-ON"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(16.0))
                                                    .font_weight(FontWeight::BOLD)
                                                    .text_color(rgb(TEXT_PRIMARY))
                                                    .child("Redakta Vision — 9.4M Pixel-Native ONNX (36.4 MB)"),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .px(px(10.0))
                                            .py(px(3.0))
                                            .rounded(px(99.0))
                                            .bg(rgb(if self.vision_ready {
                                                CYAN_SOFT
                                            } else {
                                                BG_ELEVATED
                                            }))
                                            .border_1()
                                            .border_color(rgb(if self.vision_ready {
                                                CYAN_BORDER
                                            } else {
                                                BORDER_STRONG
                                            }))
                                            .text_size(px(11.0))
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(rgb(if self.vision_ready {
                                                CYAN
                                            } else {
                                                TEXT_SECONDARY
                                            }))
                                            .child(if self.vision_ready {
                                                "INSTALLED · READY OFFLINE"
                                            } else if vision_downloading {
                                                "DOWNLOADING..."
                                            } else {
                                                "OPTIONAL · NOT INSTALLED"
                                            }),
                                    ),
                            )
                            .child(
                                div()
                                    .text_size(px(13.0))
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child("OPTIONAL ADD-ON — Install this if you redact phone or WhatsApp photos of e-KTP cards, Kartu Keluarga, payslips, or handwritten forms. Redakta Vision runs 100% OCR-free directly from pixels to detect visual biometrics that text-only OCR misses completely: portrait faces, wet-ink signatures, QR codes, plus skewed/blurred NIK, names, and addresses (93.5% Privacy F1, 355 ms CPU, 0/100 false positives on real Indonesian receipts). Skip this download if you only redact clean digital PDFs."),
                            )
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .text_color(rgb(TEXT_MUTED))
                                    .child("Source: huggingface.co/nusaterra/redakta-vision-9m (AGPL-3.0 weights) · SHA-256: cb88d5b2...6fb8cd59"),
                            )
                            .when_some(vision_prog_str, |el, msg| {
                                el.child(
                                    div()
                                        .flex()
                                        .flex_col()
                                        .gap(px(6.0))
                                        .child(
                                            div()
                                                .text_size(px(11.5))
                                                .text_color(rgb(TEXT_PRIMARY))
                                                .child(msg),
                                        )
                                        .child(
                                            div()
                                                .w_full()
                                                .h(px(6.0))
                                                .rounded(px(99.0))
                                                .bg(rgb(BG_VOID))
                                                .overflow_hidden()
                                                .child(
                                                    div()
                                                        .h_full()
                                                        .w(relative(vision_pct / 100.0))
                                                        .bg(rgb(CYAN)),
                                                ),
                                        ),
                                )
                            })
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(10.0))
                                    .when(is_lite, |el| {
                                        el.child(
                                            div()
                                                .id("dl-redakta-vision")
                                                .px(px(14.0))
                                                .py(px(8.0))
                                                .rounded(px(7.0))
                                                .cursor_pointer()
                                                .bg(rgb(if any_busy { BG_ELEVATED } else { CYAN }))
                                                .text_size(px(12.5))
                                                .font_weight(FontWeight::BOLD)
                                                .text_color(rgb(if any_busy { TEXT_MUTED } else { BG_VOID }))
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.start_model_download(ModelId::RedaktaVision, cx);
                                                }))
                                                .child(if self.vision_ready {
                                                    "Re-download Optional Vision Model (36.4 MB)"
                                                } else {
                                                    "Download Optional Vision Model (36.4 MB)"
                                                }),
                                        )
                                    })
                                    .child(
                                        div()
                                            .id("import-redakta-vision")
                                            .px(px(14.0))
                                            .py(px(8.0))
                                            .rounded(px(7.0))
                                            .cursor_pointer()
                                            .bg(rgb(BG_ELEVATED))
                                            .border_1()
                                            .border_color(rgb(BORDER_STRONG))
                                            .text_size(px(12.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(rgb(TEXT_PRIMARY))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.import_vision_file(cx);
                                            }))
                                            .child("Import Local .onnx (USB / Air-Gap)"),
                                    ),
                            ),
                    ),
            )
    }

    fn render_status_bar(&self) -> impl IntoElement {
        let model_status = if self.engine_ready {
            ("Text: Redakta 278M INT8", EMERALD)
        } else if self.model_busy == Some(ModelId::RedaktaText) {
            ("Downloading Redakta Text...", AMBER)
        } else if self.engine_error.is_some() {
            ("Text: Load error (see banner)", CRIMSON)
        } else if !self.text_model_installed {
            ("Text: Not installed (open Models)", AMBER)
        } else {
            ("Loading Redakta Text...", AMBER)
        };

        let vision_status = if self.vision_ready {
            ("Vision: 9.4M OCR-Free", CYAN)
        } else if self.model_busy == Some(ModelId::RedaktaVision) {
            ("Downloading Vision 9.4M...", CYAN)
        } else {
            ("Vision: Optional", TEXT_MUTED)
        };

        let net_status = if self.model_busy.is_some() {
            ("DOWNLOADING FROM HUGGINGFACE.CO", AMBER)
        } else {
            ("OFFLINE · 0 SOCKETS", EMERALD)
        };

        let last_timing = self
            .burn_report
            .as_ref()
            .map(|r| format!("Burned in {:.0} ms", r.elapsed_ms))
            .or_else(|| {
                self.scanned_doc
                    .as_ref()
                    .map(|d| format!("Scanned in {:.0} ms", d.scan_elapsed_ms))
            })
            .or_else(|| {
                self.text_elapsed_ms
                    .map(|ms| format!("Text scan: {:.1} ms", ms))
            })
            .unwrap_or_else(|| "Idle".to_string());

        div()
            .w_full()
            .h(px(26.0))
            .px(px(14.0))
            .bg(rgb(BG_CHROME))
            .border_t_1()
            .border_color(rgb(BORDER_SUBTLE))
            .flex()
            .items_center()
            .justify_between()
            .text_size(px(10.5))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(14.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .child(
                                div()
                                    .w(px(6.0))
                                    .h(px(6.0))
                                    .rounded(px(99.0))
                                    .bg(rgb(net_status.1)),
                            )
                            .child(
                                div()
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child(net_status.0),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .child(
                                div()
                                    .w(px(6.0))
                                    .h(px(6.0))
                                    .rounded(px(99.0))
                                    .bg(rgb(model_status.1)),
                            )
                            .child(
                                div()
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child(model_status.0),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .child(
                                div()
                                    .w(px(6.0))
                                    .h(px(6.0))
                                    .rounded(px(99.0))
                                    .bg(rgb(vision_status.1)),
                            )
                            .child(
                                div()
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child(vision_status.0),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(14.0))
                    .text_color(rgb(TEXT_MUTED))
                    .child(last_timing)
                    .child("UU PDP (27/2022) · NusaTerra Workbench"),
            )
    }
}

impl Render for RedaktaApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .bg(rgb(BG_VOID))
            .text_color(rgb(TEXT_PRIMARY))
            .flex()
            .flex_col()
            .overflow_hidden()
            .child(self.render_toolbar(cx))
            .child(
                div()
                    .flex_1()
                    .w_full()
                    .flex()
                    .overflow_hidden()
                    .when(self.active_tab == ActiveTab::Pdf, |el| {
                        el.child(self.render_document_stage(cx))
                            .child(self.render_inspector_rail(cx))
                    })
                    .when(self.active_tab == ActiveTab::Sandbox, |el| {
                        el.child(self.render_sandbox_workspace(cx))
                    })
                    .when(self.active_tab == ActiveTab::Models, |el| {
                        el.child(self.render_models_workspace(cx))
                    }),
            )
            .child(self.render_status_bar())
    }
}

fn main() {
    gpui_kit::application().run(|cx| {
        gpui_kit::init(cx);

        let bounds = Bounds::centered(None, size(px(1240.0), px(820.0)), cx);
        let opts = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(TitlebarOptions {
                title: Some("NusaTerra Workbench — Offline UU PDP Redactor".into()),
                ..Default::default()
            }),
            ..Default::default()
        };

        cx.open_window(opts, |window, cx| {
            let view = cx.new(|cx| RedaktaApp::new(window, cx));
            cx.new(|cx| Root::new(view, window, cx))
        })
        .expect("Failed to open NusaTerra Workbench GPUI window");
    });
}
