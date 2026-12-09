#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod models;

use gpui_kit::component::input::{Input, InputState, Textarea, TextareaState};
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
use redakta_core::profile::{
    default_profiles_path, discover_batch_files, ProfileStore, RedactionProfile,
};
use redakta_core::vision::{
    burn_scanned_image, is_image_path, scan_image_with_vision, RedaktaVisionEngine,
};
use redakta_core::{
    BatchAuditReport, BatchFileAuditEntry, DetectedSpan, OcrMode, RedactOptions, RedactReport,
    ENTITY_LABELS,
};
use std::collections::{BTreeMap, BTreeSet, HashSet};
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
    Profiles,
    Models,
}

#[derive(Clone)]
struct BatchItem {
    path: PathBuf,
    is_image: bool,
    scanned_doc: Option<Arc<ScannedDocument>>,
    active_finding_ids: HashSet<usize>,
    burn_report: Option<RedactReport>,
    error: Option<String>,
    scanning: bool,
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
    output_suffix: String,
    auto_save_audit: bool,

    // Saved Redaction Profiles (persisted to local JSON)
    profile_store: ProfileStore,
    profile_name_input: Entity<InputState>,
    profile_suffix_input: Entity<InputState>,
    profile_notice: Option<String>,
    profile_error: Option<String>,

    // Batch Queue state (mixed PDFs + PNG/JPG/WEBP)
    batch_items: Vec<BatchItem>,
    selected_batch_idx: Option<usize>,
    batch_running: bool,
    batch_progress_label: Option<String>,
    batch_report_notice: Option<String>,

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

        let profile_store = ProfileStore::load_default();
        let active_prof = profile_store.active().clone();
        let enabled_labels = active_prof.enabled_label_set();
        let initial_suffix = active_prof.sanitized_suffix();

        let profile_name_input = cx.new(|cx| InputState::new(window, cx));
        let profile_suffix_input = cx.new(|cx| {
            let mut st = InputState::new(window, cx);
            st.set_value(&initial_suffix, window, cx);
            st
        });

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
            min_score: active_prof.min_score,
            ocr_mode: active_prof.ocr_mode,
            enabled_labels,
            output_suffix: initial_suffix,
            auto_save_audit: active_prof.auto_save_audit,
            profile_store,
            profile_name_input,
            profile_suffix_input,
            profile_notice: None,
            profile_error: None,
            batch_items: Vec::new(),
            selected_batch_idx: None,
            batch_running: false,
            batch_progress_label: None,
            batch_report_notice: None,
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

    fn current_profile_snapshot(&self, id: String, name: String, description: String) -> RedactionProfile {
        RedactionProfile {
            id,
            name,
            description,
            builtin: false,
            min_score: self.min_score,
            ocr_mode: self.ocr_mode,
            enabled_labels: self.enabled_labels.iter().cloned().collect(),
            output_suffix: self.output_suffix.clone(),
            auto_save_audit: self.auto_save_audit,
        }
    }

    fn is_profile_modified(&self) -> bool {
        let active = self.profile_store.active();
        let active_labels = active.enabled_label_set();
        (self.min_score - active.min_score).abs() > 0.005
            || self.ocr_mode != active.ocr_mode
            || self.enabled_labels != active_labels
            || self.output_suffix != active.sanitized_suffix()
            || self.auto_save_audit != active.auto_save_audit
    }

    fn apply_profile(&mut self, profile_id: &str, window: Option<&mut Window>, cx: &mut Context<Self>) {
        let Some(prof) = self.profile_store.find_by_id(profile_id).cloned() else {
            return;
        };
        let threshold_or_ocr_changed =
            (self.min_score - prof.min_score).abs() > 0.005 || self.ocr_mode != prof.ocr_mode;

        self.profile_store.active_profile_id = prof.id.clone();
        self.min_score = prof.min_score;
        self.ocr_mode = prof.ocr_mode;
        self.enabled_labels = prof.enabled_label_set();
        self.output_suffix = prof.sanitized_suffix();
        self.auto_save_audit = prof.auto_save_audit;
        self.profile_error = None;
        self.profile_notice = Some(format!("Applied profile \"{}\".", prof.name));

        if let Some(win) = window {
            let suffix_val = self.output_suffix.clone();
            self.profile_suffix_input.update(cx, |st, cx| {
                st.set_value(&suffix_val, win, cx);
            });
        }

        let _ = self.profile_store.save_default();

        if let Some(scanned) = self.scanned_doc.clone() {
            if threshold_or_ocr_changed {
                self.needs_rescan = true;
                cx.notify();
            } else {
                self.active_finding_ids = scanned
                    .pages
                    .iter()
                    .flat_map(|p| {
                        p.findings
                            .iter()
                            .filter(|f| self.enabled_labels.contains(&f.label))
                            .map(|f| f.id)
                    })
                    .collect();
                self.sync_active_to_batch_item();
                self.burn_report = None;
                self.refresh_current_preview(cx);
            }
        } else {
            if !self.batch_items.is_empty() && threshold_or_ocr_changed {
                self.needs_rescan = true;
            }
            cx.notify();
        }
    }

    fn save_current_as_profile(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let raw_name = self.profile_name_input.read(cx).value().to_string();
        let raw_suffix = self.profile_suffix_input.read(cx).value().to_string();
        let name = raw_name.trim().to_string();
        if name.is_empty() {
            self.profile_error = Some("Enter a profile name before saving (e.g. \"Pengadaan Publik\").".to_string());
            self.profile_notice = None;
            cx.notify();
            return;
        }
        let cleaned_suffix: String = raw_suffix
            .trim()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
            .collect();
        self.output_suffix = if cleaned_suffix.is_empty() {
            "_REDACTED".to_string()
        } else {
            cleaned_suffix
        };

        let desc = format!(
            "Custom profile · {:.2} threshold · {:?} pipeline · {}/11 classes · suffix {}",
            self.min_score,
            self.ocr_mode,
            self.enabled_labels.len(),
            self.output_suffix
        );
        let prof = self.current_profile_snapshot(String::new(), name.clone(), desc);
        match self.profile_store.upsert_custom(prof) {
            Ok(_id) => {
                if let Err(e) = self.profile_store.save_default() {
                    self.profile_error = Some(format!("Saved in memory, failed to persist: {}", e));
                } else {
                    self.profile_error = None;
                    self.profile_notice = Some(format!(
                        "Saved profile \"{}\" to {}",
                        name,
                        default_profiles_path().display()
                    ));
                    self.profile_name_input.update(cx, |st, cx| {
                        st.set_value("", window, cx);
                    });
                }
            }
            Err(e) => {
                self.profile_error = Some(e.to_string());
                self.profile_notice = None;
            }
        }
        cx.notify();
    }

    fn delete_custom_profile(&mut self, profile_id: &str, cx: &mut Context<Self>) {
        match self.profile_store.delete_custom(profile_id) {
            Ok(()) => {
                let _ = self.profile_store.save_default();
                let next_id = self.profile_store.active().id.clone();
                self.apply_profile(&next_id, None, cx);
                self.profile_notice = Some("Custom profile deleted.".to_string());
                self.profile_error = None;
            }
            Err(e) => {
                self.profile_error = Some(e.to_string());
            }
        }
        cx.notify();
    }

    fn export_profile_dialog(&mut self, profile_id: String, cx: &mut Context<Self>) {
        let store_clone = self.profile_store.clone();
        let default_name = format!("{}.nusaterra-profile.json", profile_id);
        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    let save_path = rfd::FileDialog::new()
                        .set_title("Export NusaTerra Redaction Profile")
                        .set_file_name(&default_name)
                        .add_filter("NusaTerra Profile JSON", &["json"])
                        .save_file();
                    if let Some(p) = save_path {
                        store_clone
                            .export_profile(&profile_id, &p)
                            .map_err(|e| e.to_string())?;
                        Ok(Some(p.display().to_string()))
                    } else {
                        Ok(None)
                    }
                })
                .await;
            let _ = this.update(cx, |app, cx| {
                match res {
                    Ok(Some(p)) => {
                        app.profile_notice = Some(format!("Exported profile JSON to {}", p));
                        app.profile_error = None;
                    }
                    Ok(None) => {}
                    Err(e) => app.profile_error = Some(e),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn import_profile_dialog(&mut self, cx: &mut Context<Self>) {
        let mut store_clone = self.profile_store.clone();
        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    let picked = rfd::FileDialog::new()
                        .set_title("Import NusaTerra Redaction Profile JSON")
                        .add_filter("NusaTerra Profile JSON", &["json"])
                        .pick_file();
                    if let Some(p) = picked {
                        let id = store_clone
                            .import_profile_file(&p)
                            .map_err(|e| e.to_string())?;
                        store_clone.save_default().map_err(|e| e.to_string())?;
                        Ok(Some((store_clone, id)))
                    } else {
                        Ok(None)
                    }
                })
                .await;
            let _ = this.update(cx, |app, cx| {
                match res {
                    Ok(Some((new_store, id))) => {
                        app.profile_store = new_store;
                        app.apply_profile(&id, None, cx);
                        app.profile_notice = Some(format!("Imported and activated profile \"{}\".", id));
                        app.profile_error = None;
                    }
                    Ok(None) => {}
                    Err(e) => app.profile_error = Some(e),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn sync_active_to_batch_item(&mut self) {
        if let Some(idx) = self.selected_batch_idx {
            if let Some(item) = self.batch_items.get_mut(idx) {
                item.active_finding_ids = self.active_finding_ids.clone();
                if self.scanned_doc.is_some() {
                    item.scanned_doc = self.scanned_doc.clone();
                }
                item.burn_report = self.burn_report.clone();
            }
        }
    }

    fn select_batch_item(&mut self, idx: usize, cx: &mut Context<Self>) {
        self.sync_active_to_batch_item();
        let Some(item) = self.batch_items.get(idx).cloned() else {
            return;
        };
        self.selected_batch_idx = Some(idx);
        self.selected_pdf = Some(item.path.clone());
        self.scanned_doc = item.scanned_doc.clone();
        self.active_finding_ids = item.active_finding_ids.clone();
        self.burn_report = item.burn_report.clone();
        self.pdf_error = item.error.clone();
        self.current_page = 0;
        self.preview_style = if item.burn_report.is_some() {
            PreviewStyle::Burned
        } else {
            PreviewStyle::ReviewOverlay
        };
        if self.scanned_doc.is_some() {
            self.refresh_current_preview(cx);
        } else {
            self.page_preview = None;
            cx.notify();
        }
    }

    fn clear_batch_queue(&mut self, cx: &mut Context<Self>) {
        if self.batch_running {
            return;
        }
        self.batch_items.clear();
        self.selected_batch_idx = None;
        self.batch_progress_label = None;
        self.batch_report_notice = None;
        self.selected_pdf = None;
        self.scanned_doc = None;
        self.active_finding_ids.clear();
        self.page_preview = None;
        self.burn_report = None;
        self.pdf_error = None;
        self.needs_rescan = false;
        cx.notify();
    }

    fn enqueue_paths(&mut self, paths: Vec<PathBuf>, append: bool, cx: &mut Context<Self>) {
        if paths.is_empty() {
            return;
        }
        self.active_tab = ActiveTab::Pdf;
        self.pdf_error = None;
        self.batch_report_notice = None;
        self.audit_saved_notice = None;

        // Single-file fast path when not appending to an existing batch
        if !append && paths.len() == 1 && self.batch_items.is_empty() {
            let path = paths.into_iter().next().unwrap();
            let is_img = is_image_path(&path);
            self.selected_pdf = Some(path);
            self.burn_report = None;
            if is_img {
                self.ocr_mode = OcrMode::Vision;
            }
            self.run_pdf_scan(cx);
            return;
        }

        if !append {
            self.batch_items.clear();
            self.selected_batch_idx = None;
            self.scanned_doc = None;
            self.page_preview = None;
            self.burn_report = None;
        } else if self.batch_items.is_empty() {
            // Promote currently open single file into item 0 before appending new ones
            if let Some(cur_path) = self.selected_pdf.clone() {
                self.batch_items.push(BatchItem {
                    is_image: is_image_path(&cur_path),
                    path: cur_path,
                    scanned_doc: self.scanned_doc.clone(),
                    active_finding_ids: self.active_finding_ids.clone(),
                    burn_report: self.burn_report.clone(),
                    error: self.pdf_error.clone(),
                    scanning: false,
                });
                self.selected_batch_idx = Some(0);
            }
        }

        let existing: HashSet<PathBuf> = self.batch_items.iter().map(|b| b.path.clone()).collect();
        for p in paths {
            if !existing.contains(&p) {
                self.batch_items.push(BatchItem {
                    is_image: is_image_path(&p),
                    path: p,
                    scanned_doc: None,
                    active_finding_ids: HashSet::new(),
                    burn_report: None,
                    error: None,
                    scanning: false,
                });
            }
        }

        if self.selected_batch_idx.is_none() && !self.batch_items.is_empty() {
            self.select_batch_item(0, cx);
        }
        self.run_batch_scan(cx);
    }

    fn pick_pdf(&mut self, append: bool, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async {
                    rfd::FileDialog::new()
                        .set_title("Open PDFs or Photos (multi-select for Batch)")
                        .add_filter(
                            "PDF & Photos (KTP/KK/Scan)",
                            &["pdf", "png", "jpg", "jpeg", "webp"],
                        )
                        .pick_files()
                })
                .await;

            if let Some(paths) = picked {
                let _ = this.update(cx, |app, cx| {
                    app.enqueue_paths(paths, append, cx);
                });
            }
        })
        .detach();
    }

    fn pick_folder(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async {
                    let Some(folder) = rfd::FileDialog::new()
                        .set_title("Select Folder of PDFs & Photos to Batch Redact")
                        .pick_folder()
                    else {
                        return Ok(None);
                    };
                    let files = discover_batch_files(&folder).map_err(|e| e.to_string())?;
                    Ok::<Option<(PathBuf, Vec<PathBuf>)>, String>(Some((folder, files)))
                })
                .await;

            let _ = this.update(cx, |app, cx| match res {
                Ok(Some((folder, files))) => {
                    if files.is_empty() {
                        app.pdf_error = Some(format!(
                            "No supported PDF/PNG/JPG/WEBP files found in {}",
                            folder.display()
                        ));
                        cx.notify();
                    } else {
                        app.enqueue_paths(files, false, cx);
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    app.pdf_error = Some(e);
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn run_batch_scan(&mut self, cx: &mut Context<Self>) {
        if self.batch_running || self.batch_items.is_empty() {
            return;
        }
        let pending_indices: Vec<(usize, PathBuf)> = self
            .batch_items
            .iter()
            .enumerate()
            .filter(|(_, item)| self.needs_rescan || item.scanned_doc.is_none())
            .map(|(i, item)| (i, item.path.clone()))
            .collect();

        if pending_indices.is_empty() {
            return;
        }

        let total = pending_indices.len();
        self.batch_running = true;
        self.needs_rescan = false;
        self.batch_report_notice = None;
        self.pdf_error = None;
        self.batch_progress_label = Some(format!("Scanning batch 0 / {}...", total));
        cx.notify();

        let engine_arc = Arc::clone(&self.engine);
        let vision_arc = Arc::clone(&self.vision_engine);
        let pdfium_dir = self.paths.pdfium_dir.clone();
        let min_score = self.min_score;
        let ocr_mode = self.ocr_mode;
        let enabled_labels: Vec<String> = self.enabled_labels.iter().cloned().collect();
        let tesseract_bin = self.tesseract_bin.clone();
        let tessdata_dir = self
            .paths
            .tessdata_dir
            .as_ref()
            .map(|p| p.display().to_string());
        let engine_ready = self.engine_ready;
        let vision_ready = self.vision_ready;

        cx.spawn(async move |this, cx| {
            for (step, (idx, input_path)) in pending_indices.into_iter().enumerate() {
                let fname = input_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("file")
                    .to_string();
                let _ = this.update(cx, |app, cx| {
                    if let Some(it) = app.batch_items.get_mut(idx) {
                        it.scanning = true;
                        it.error = None;
                        it.burn_report = None;
                    }
                    app.batch_progress_label =
                        Some(format!("Scanning {}/{} · {}", step + 1, total, fname));
                    cx.notify();
                });

                let use_vision = is_image_path(&input_path) || ocr_mode == OcrMode::Vision;
                let opts = RedactOptions {
                    min_score: if use_vision {
                        (min_score - 0.15).clamp(0.25, 0.85)
                    } else {
                        min_score
                    },
                    ocr_mode,
                    dpi: 250,
                    include_raw_in_audit: false,
                    enabled_labels: if use_vision {
                        Vec::new()
                    } else {
                        enabled_labels.clone()
                    },
                    tesseract_bin: tesseract_bin.clone(),
                    tessdata_dir: tessdata_dir.clone(),
                    include_preview: false,
                };

                let eng_c = Arc::clone(&engine_arc);
                let vis_c = Arc::clone(&vision_arc);
                let pdf_c = pdfium_dir.clone();
                let path_c = input_path.clone();

                let res: Result<ScannedDocument, String> = cx
                    .background_executor()
                    .spawn(async move {
                        if use_vision && !vision_ready {
                            return Err("Redakta Vision (9.4M) not installed — open Models tab to download (36.4 MB).".to_string());
                        }
                        if !use_vision && !engine_ready {
                            return Err("Redakta Text (278M) not installed — open Models tab to download (282 MB).".to_string());
                        }
                        if is_image_path(&path_c) {
                            let mut vg = vis_c.lock().unwrap();
                            let veng = vg
                                .as_mut()
                                .ok_or_else(|| "Vision model is still loading.".to_string())?;
                            scan_image_with_vision(veng, &path_c, &opts).map_err(|e| e.to_string())
                        } else if opts.ocr_mode == OcrMode::Vision {
                            let pdfium = bind_pdfium(pdf_c.as_deref()).map_err(|e| e.to_string())?;
                            let mut vg = vis_c.lock().unwrap();
                            let veng = vg
                                .as_mut()
                                .ok_or_else(|| "Vision model is still loading.".to_string())?;
                            scan_pdf_with_vision(veng, &pdfium, &path_c, &opts)
                                .map_err(|e| e.to_string())
                        } else {
                            let pdfium = bind_pdfium(pdf_c.as_deref()).map_err(|e| e.to_string())?;
                            let mut eg = eng_c.lock().unwrap();
                            let eng = eg
                                .as_mut()
                                .ok_or_else(|| "Text model is still loading.".to_string())?;
                            scan_pdf(eng, &pdfium, &path_c, &opts).map_err(|e| e.to_string())
                        }
                    })
                    .await;

                let _ = this.update(cx, |app, cx| {
                    if let Some(it) = app.batch_items.get_mut(idx) {
                        it.scanning = false;
                        match res {
                            Ok(scanned) => {
                                let all_ids: HashSet<usize> = scanned
                                    .pages
                                    .iter()
                                    .flat_map(|p| p.findings.iter().map(|f| f.id))
                                    .collect();
                                it.active_finding_ids = all_ids;
                                it.scanned_doc = Some(Arc::new(scanned));
                                it.error = None;
                            }
                            Err(e) => {
                                it.error = Some(e);
                            }
                        }
                    }
                    if app.selected_batch_idx == Some(idx) {
                        app.select_batch_item(idx, cx);
                    } else {
                        cx.notify();
                    }
                });
            }

            let _ = this.update(cx, |app, cx| {
                app.batch_running = false;
                app.batch_progress_label = None;
                cx.notify();
            });
        })
        .detach();
    }

    fn run_batch_burn_all(&mut self, cx: &mut Context<Self>) {
        if self.batch_running || self.batch_items.is_empty() {
            return;
        }
        self.sync_active_to_batch_item();

        let ready_jobs: Vec<(usize, PathBuf, Arc<ScannedDocument>, HashSet<usize>)> = self
            .batch_items
            .iter()
            .enumerate()
            .filter_map(|(i, it)| {
                it.scanned_doc
                    .clone()
                    .map(|doc| (i, it.path.clone(), doc, it.active_finding_ids.clone()))
            })
            .collect();

        if ready_jobs.is_empty() {
            self.pdf_error = Some("No scanned batch files ready to burn yet.".to_string());
            cx.notify();
            return;
        }

        let active_profile = self.current_profile_snapshot(
            self.profile_store.active().id.clone(),
            self.profile_store.active().name.clone(),
            String::new(),
        );
        let auto_audit = self.auto_save_audit;

        cx.spawn(async move |this, cx| {
            let out_dir = cx
                .background_executor()
                .spawn(async {
                    rfd::FileDialog::new()
                        .set_title("Choose Output Folder for Batch Redacted Files & Audit JSON")
                        .pick_folder()
                })
                .await;

            let Some(dest_dir) = out_dir else {
                return;
            };

            let total = ready_jobs.len();
            let _ = this.update(cx, |app, cx| {
                app.batch_running = true;
                app.batch_report_notice = None;
                app.pdf_error = None;
                app.batch_progress_label = Some(format!("Burning batch 0 / {}...", total));
                cx.notify();
            });

            let t0 = std::time::Instant::now();
            let mut entries: Vec<BatchFileAuditEntry> = Vec::with_capacity(total);
            let mut totals_by_label: BTreeMap<String, usize> = BTreeMap::new();
            let mut total_redactions = 0usize;
            let mut succeeded = 0usize;
            let mut failed = 0usize;

            for (step, (idx, input_path, scanned, active_ids)) in ready_jobs.into_iter().enumerate() {
                let fname = input_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("file")
                    .to_string();
                let _ = this.update(cx, |app, cx| {
                    app.batch_progress_label =
                        Some(format!("Burning {}/{} · {}", step + 1, total, fname));
                    cx.notify();
                });

                let out_path = active_profile.output_path_for(&input_path, Some(&dest_dir));
                let is_img = is_image_path(&input_path);
                let out_c = out_path.clone();

                let res: Result<RedactReport, String> = cx
                    .background_executor()
                    .spawn(async move {
                        let rep = if is_img {
                            burn_scanned_image(&scanned, &active_ids, &out_c)
                                .map_err(|e| e.to_string())?
                        } else {
                            burn_scanned_pdf(&scanned, &active_ids, &out_c, false)
                                .map_err(|e| e.to_string())?
                        };
                        if auto_audit {
                            let stem = out_c
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("redakta");
                            let audit_p = out_c
                                .parent()
                                .unwrap_or_else(|| Path::new("."))
                                .join(format!("{}_audit.json", stem));
                            if let Ok(js) = serde_json::to_string_pretty(&rep) {
                                let _ = std::fs::write(&audit_p, js);
                            }
                        }
                        Ok(rep)
                    })
                    .await;

                match res {
                    Ok(report) => {
                        succeeded += 1;
                        total_redactions += report.total_redactions;
                        for (k, v) in &report.counts_by_label {
                            *totals_by_label.entry(k.clone()).or_insert(0) += v;
                        }
                        entries.push(BatchFileAuditEntry {
                            input: input_path.display().to_string(),
                            output: Some(out_path.display().to_string()),
                            status: "ok".to_string(),
                            total_redactions: report.total_redactions,
                            report: Some(report.clone()),
                            error: None,
                        });
                        let _ = this.update(cx, |app, cx| {
                            if let Some(it) = app.batch_items.get_mut(idx) {
                                it.burn_report = Some(report);
                                it.error = None;
                            }
                            if app.selected_batch_idx == Some(idx) {
                                app.select_batch_item(idx, cx);
                            } else {
                                cx.notify();
                            }
                        });
                    }
                    Err(e) => {
                        failed += 1;
                        entries.push(BatchFileAuditEntry {
                            input: input_path.display().to_string(),
                            output: None,
                            status: "error".to_string(),
                            total_redactions: 0,
                            report: None,
                            error: Some(e.clone()),
                        });
                        let _ = this.update(cx, |app, cx| {
                            if let Some(it) = app.batch_items.get_mut(idx) {
                                it.error = Some(e);
                            }
                            cx.notify();
                        });
                    }
                }
            }

            let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
            let manifest = BatchAuditReport {
                tool: "nusaterra-workbench-batch".to_string(),
                regulation: "UU No. 27 Tahun 2022 (UU PDP)".to_string(),
                profile_id: active_profile.id.clone(),
                profile_name: active_profile.name.clone(),
                output_dir: dest_dir.display().to_string(),
                total_files: total,
                succeeded_files: succeeded,
                failed_files: failed,
                total_redactions,
                counts_by_label: totals_by_label,
                elapsed_ms,
                files: entries,
            };
            let manifest_path = dest_dir.join("batch_audit.json");
            let manifest_ok = serde_json::to_string_pretty(&manifest)
                .ok()
                .and_then(|js| std::fs::write(&manifest_path, js).ok())
                .is_some();

            let _ = this.update(cx, |app, cx| {
                app.batch_running = false;
                app.batch_progress_label = None;
                app.batch_report_notice = Some(format!(
                    "Batch burned {}/{} files ({} redactions in {:.0} ms) -> {}{}",
                    succeeded,
                    total,
                    total_redactions,
                    elapsed_ms,
                    dest_dir.display(),
                    if manifest_ok { " · batch_audit.json saved" } else { "" }
                ));
                cx.notify();
            });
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
        let is_img = is_image_path(&input_path);
        let active_prof = self.current_profile_snapshot(
            self.profile_store.active().id.clone(),
            self.profile_store.active().name.clone(),
            String::new(),
        );
        let output_path = active_prof.output_path_for(&input_path, None);
        let auto_audit = self.auto_save_audit;

        let active_ids = self.active_finding_ids.clone();
        let page_idx = self
            .current_page
            .min(scanned.pages.len().saturating_sub(1));

        self.pdf_burning = true;
        self.pdf_error = None;
        self.audit_saved_notice = None;
        cx.notify();

        cx.spawn(async move |this, cx| {
            let res: Result<(RedactReport, Vec<u8>, Option<String>), String> = cx
                .background_executor()
                .spawn(async move {
                    let report = if is_img {
                        burn_scanned_image(&scanned, &active_ids, &output_path)
                            .map_err(|e| e.to_string())?
                    } else {
                        burn_scanned_pdf(&scanned, &active_ids, &output_path, false)
                            .map_err(|e| e.to_string())?
                    };
                    let auto_saved = if auto_audit {
                        let stem = output_path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("redakta");
                        let audit_p = output_path
                            .parent()
                            .unwrap_or_else(|| Path::new("."))
                            .join(format!("{}_audit.json", stem));
                        if let Ok(js) = serde_json::to_string_pretty(&report) {
                            if std::fs::write(&audit_p, js).is_ok() {
                                Some(format!("Auto-saved audit: {}", audit_p.display()))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let burned_png = if let Some(page) = scanned.pages.get(page_idx) {
                        render_page_preview_png(page, &active_ids, PreviewStyle::Burned, 1100)
                            .map_err(|e| e.to_string())?
                    } else {
                        Vec::new()
                    };
                    Ok((report, burned_png, auto_saved))
                })
                .await;

            let _ = this.update(cx, |app, cx| {
                app.pdf_burning = false;
                match res {
                    Ok((report, burned_png, auto_saved)) => {
                        app.burn_report = Some(report);
                        app.audit_saved_notice = auto_saved;
                        app.preview_style = PreviewStyle::Burned;
                        if !burned_png.is_empty() {
                            app.page_preview = Some(Arc::new(gpui_kit::Image::from_bytes(
                                gpui_kit::ImageFormat::Png,
                                burned_png,
                            )));
                        }
                        app.sync_active_to_batch_item();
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
            self.sync_active_to_batch_item();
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
                                    .child("Workbench"),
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
                                    .id("tab-profiles")
                                    .px(px(10.0))
                                    .py(px(4.0))
                                    .rounded(px(4.0))
                                    .cursor_pointer()
                                    .bg(if self.active_tab == ActiveTab::Profiles {
                                        rgb(BG_HOVER)
                                    } else {
                                        rgb(BG_VOID)
                                    })
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(if self.active_tab == ActiveTab::Profiles {
                                        rgb(TEXT_PRIMARY)
                                    } else {
                                        rgb(TEXT_SECONDARY)
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.active_tab = ActiveTab::Profiles;
                                        cx.notify();
                                    }))
                                    .child("Profiles"),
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
                        let in_batch = !self.batch_items.is_empty();
                        let batch_ready_count = self
                            .batch_items
                            .iter()
                            .filter(|it| it.scanned_doc.is_some())
                            .count();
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
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.pick_pdf(in_batch, cx);
                                }))
                                .child(if in_batch {
                                    "+ Add Files..."
                                } else {
                                    "Open Files..."
                                }),
                        )
                        .child(
                            div()
                                .id("toolbar-open-folder")
                                .px(px(10.0))
                                .py(px(5.0))
                                .rounded(px(6.0))
                                .cursor_pointer()
                                .bg(rgb(BG_ELEVATED))
                                .border_1()
                                .border_color(rgb(BORDER_SUBTLE))
                                .text_size(px(11.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(rgb(TEXT_SECONDARY))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.pick_folder(cx);
                                }))
                                .child("Folder..."),
                        )
                        .when(self.needs_rescan && (self.selected_pdf.is_some() || in_batch), |el| {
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
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        if in_batch {
                                            this.run_batch_scan(cx);
                                        } else {
                                            this.run_pdf_scan(cx);
                                        }
                                    }))
                                    .child(if in_batch { "Re-scan Batch" } else { "Re-scan" }),
                            )
                        })
                        .when(in_batch && batch_ready_count > 0 && !self.needs_rescan, |el| {
                            let disabled = self.batch_running || self.pdf_burning;
                            el.child(
                                div()
                                    .id("toolbar-burn-all")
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
                                        this.run_batch_burn_all(cx);
                                    }))
                                    .child(if self.batch_running {
                                        "Burning Batch...".to_string()
                                    } else {
                                        format!("Burn All ({} files)", batch_ready_count)
                                    }),
                            )
                        })
                        .when(!in_batch && has_scanned && !self.needs_rescan, |el| {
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

        // Batch completion summary banner
        if let Some(ref bmsg) = self.batch_report_notice {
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
                    .text_size(px(12.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(rgb(0x6ee7b7))
                    .child(bmsg.clone()),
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
                .max_w(px(540.0))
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
                        .flex_wrap()
                        .justify_center()
                        .items_center()
                        .gap(px(8.0))
                        .child(
                            div()
                                .id("empty-choose-pdf")
                                .px(px(16.0))
                                .py(px(9.0))
                                .rounded(px(7.0))
                                .cursor_pointer()
                                .bg(rgb(TEXT_PRIMARY))
                                .text_size(px(12.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(rgb(BG_VOID))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.pick_pdf(false, cx);
                                }))
                                .child("Open Files..."),
                        )
                        .child(
                            div()
                                .id("empty-choose-folder")
                                .px(px(14.0))
                                .py(px(9.0))
                                .rounded(px(7.0))
                                .cursor_pointer()
                                .bg(rgb(CYAN_SOFT))
                                .border_1()
                                .border_color(rgb(CYAN_BORDER))
                                .text_size(px(12.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(rgb(CYAN))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.pick_folder(cx);
                                }))
                                .child("Batch Folder..."),
                        )
                        .child(
                            div()
                                .id("empty-try-sandbox")
                                .px(px(13.0))
                                .py(px(9.0))
                                .rounded(px(7.0))
                                .cursor_pointer()
                                .bg(rgb(BG_ELEVATED))
                                .border_1()
                                .border_color(rgb(BORDER_STRONG))
                                .text_size(px(12.0))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(rgb(TEXT_SECONDARY))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.active_tab = ActiveTab::Sandbox;
                                    cx.notify();
                                }))
                                .child("Text Sandbox"),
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

    fn render_batch_queue_rail(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let total = self.batch_items.len();
        let burned_n = self
            .batch_items
            .iter()
            .filter(|it| it.burn_report.is_some())
            .count();
        let rows: Vec<(usize, String, bool, bool, usize, usize, bool, Option<String>)> = self
            .batch_items
            .iter()
            .enumerate()
            .map(|(i, it)| {
                let name = it
                    .path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("file")
                    .to_string();
                let found = it
                    .scanned_doc
                    .as_ref()
                    .map(|d| d.pages.iter().map(|p| p.findings.len()).sum())
                    .unwrap_or(0);
                (
                    i,
                    name,
                    it.is_image,
                    it.scanning,
                    it.active_finding_ids.len(),
                    found,
                    it.burn_report.is_some(),
                    it.error.clone(),
                )
            })
            .collect();
        let sel = self.selected_batch_idx;

        div()
            .w(px(252.0))
            .h_full()
            .bg(rgb(BG_CHROME))
            .border_r_1()
            .border_color(rgb(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .overflow_hidden()
            .child(
                div()
                    .px(px(12.0))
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
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child(format!("BATCH QUEUE ({})", total)),
                            )
                            .when(burned_n > 0, |el| {
                                el.child(
                                    div()
                                        .px(px(5.0))
                                        .py(px(1.0))
                                        .rounded(px(99.0))
                                        .bg(rgb(EMERALD_SOFT))
                                        .text_size(px(9.5))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgb(EMERALD))
                                        .child(format!("{}/{}", burned_n, total)),
                                )
                            }),
                    )
                    .child(
                        div()
                            .id("batch-clear")
                            .cursor_pointer()
                            .text_size(px(10.5))
                            .text_color(rgb(TEXT_MUTED))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.clear_batch_queue(cx);
                            }))
                            .child("Clear"),
                    ),
            )
            .when_some(self.batch_progress_label.clone(), |el, msg| {
                el.child(
                    div()
                        .px(px(12.0))
                        .py(px(8.0))
                        .bg(rgb(AMBER_SOFT))
                        .border_b_1()
                        .border_color(rgb(AMBER_BORDER))
                        .text_size(px(10.5))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(rgb(AMBER))
                        .child(msg),
                )
            })
            .child(
                div()
                    .id("batch-queue-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .p(px(8.0))
                    .flex()
                    .flex_col()
                    .gap(px(5.0))
                    .children(rows.into_iter().map(
                        |(idx, name, is_img, scanning, armed, found, burned, err)| {
                            let is_sel = sel == Some(idx);
                            let (status_txt, status_col) = if scanning {
                                ("Scanning...".to_string(), AMBER)
                            } else if err.is_some() {
                                ("Error".to_string(), CRIMSON)
                            } else if burned {
                                (format!("Burned ({})", armed), EMERALD)
                            } else if found > 0 || self.batch_items[idx].scanned_doc.is_some() {
                                (format!("{}/{} hits", armed, found), TEXT_SECONDARY)
                            } else {
                                ("Queued".to_string(), TEXT_MUTED)
                            };

                            div()
                                .id(SharedString::from(format!("batch-item-{}", idx)))
                                .px(px(9.0))
                                .py(px(7.0))
                                .rounded(px(6.0))
                                .cursor_pointer()
                                .bg(if is_sel {
                                    rgb(BG_HOVER)
                                } else {
                                    rgb(BG_ELEVATED)
                                })
                                .border_1()
                                .border_color(if is_sel {
                                    rgb(BORDER_STRONG)
                                } else {
                                    rgb(BORDER_SUBTLE)
                                })
                                .flex()
                                .flex_col()
                                .gap(px(3.0))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.select_batch_item(idx, cx);
                                }))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .gap(px(6.0))
                                        .child(
                                            div()
                                                .px(px(4.0))
                                                .py(px(1.0))
                                                .rounded(px(3.0))
                                                .bg(rgb(if is_img { CYAN_SOFT } else { CRIMSON_SOFT }))
                                                .text_size(px(9.0))
                                                .font_weight(FontWeight::BOLD)
                                                .text_color(rgb(if is_img { CYAN } else { CRIMSON }))
                                                .child(if is_img { "IMG" } else { "PDF" }),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(9.5))
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(rgb(status_col))
                                                .child(status_txt),
                                        ),
                                )
                                .child(
                                    div()
                                        .truncate()
                                        .text_size(px(11.0))
                                        .font_weight(if is_sel {
                                            FontWeight::SEMIBOLD
                                        } else {
                                            FontWeight::NORMAL
                                        })
                                        .text_color(if is_sel {
                                            rgb(TEXT_PRIMARY)
                                        } else {
                                            rgb(TEXT_SECONDARY)
                                        })
                                        .child(name),
                                )
                        },
                    )),
            )
    }

    fn render_inspector_rail(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let total_hits = self.total_findings_count();
        let armed_hits = self.armed_findings_count();
        let active_profile_id = self.profile_store.active().id.clone();
        let profile_modified = self.is_profile_modified();
        let quick_profiles: Vec<(String, String)> = self
            .profile_store
            .profiles
            .iter()
            .map(|p| (p.id.clone(), p.name.clone()))
            .collect();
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
                    .gap(px(11.0))
                    // Quick Profile Switcher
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
                                            .flex()
                                            .items_center()
                                            .gap(px(6.0))
                                            .child(
                                                div()
                                                    .text_size(px(10.5))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(rgb(TEXT_MUTED))
                                                    .child("PROFILE"),
                                            )
                                            .when(profile_modified, |el| {
                                                el.child(
                                                    div()
                                                        .px(px(5.0))
                                                        .py(px(1.0))
                                                        .rounded(px(4.0))
                                                        .bg(rgb(AMBER_SOFT))
                                                        .text_size(px(9.0))
                                                        .font_weight(FontWeight::BOLD)
                                                        .text_color(rgb(AMBER))
                                                        .child("Modified"),
                                                )
                                            }),
                                    )
                                    .child(
                                        div()
                                            .id("inspector-manage-profiles")
                                            .cursor_pointer()
                                            .text_size(px(10.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(rgb(EMERALD))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.active_tab = ActiveTab::Profiles;
                                                cx.notify();
                                            }))
                                            .child(if profile_modified {
                                                "Save Profile ->"
                                            } else {
                                                "Manage"
                                            }),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .gap(px(4.0))
                                    .children(quick_profiles.into_iter().map(|(pid, pname)| {
                                        let is_act = pid == active_profile_id;
                                        let short = truncate_snippet(&pname, 20);
                                        let pid_click = pid.clone();
                                        div()
                                            .id(SharedString::from(format!("qprof-{}", pid)))
                                            .px(px(7.0))
                                            .py(px(3.0))
                                            .rounded(px(4.0))
                                            .cursor_pointer()
                                            .bg(if is_act {
                                                rgb(EMERALD_SOFT)
                                            } else {
                                                rgb(BG_ELEVATED)
                                            })
                                            .border_1()
                                            .border_color(if is_act {
                                                rgb(EMERALD_BORDER)
                                            } else {
                                                rgb(BORDER_SUBTLE)
                                            })
                                            .text_size(px(10.0))
                                            .font_weight(if is_act {
                                                FontWeight::SEMIBOLD
                                            } else {
                                                FontWeight::MEDIUM
                                            })
                                            .text_color(if is_act {
                                                rgb(0x6ee7b7)
                                            } else {
                                                rgb(TEXT_SECONDARY)
                                            })
                                            .on_click(cx.listener(move |this, _, win, cx| {
                                                this.apply_profile(&pid_click, Some(win), cx);
                                            }))
                                            .child(short)
                                    })),
                            ),
                    )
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
                                                    this.sync_active_to_batch_item();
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
                                        this.sync_active_to_batch_item();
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
                                    this.sync_active_to_batch_item();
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

    fn render_profiles_workspace(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let store_path = default_profiles_path().display().to_string();
        let active_id = self.profile_store.active().id.clone();
        let mut profiles = self.profile_store.profiles.clone();
        // Show user custom profiles first so newly saved profiles appear immediately without scrolling.
        profiles.sort_by_key(|p| p.builtin);
        let auto_audit = self.auto_save_audit;

        div()
            .id("profiles-workspace")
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
                    .gap(px(14.0))
                    // Header
                    .child(
                        div()
                            .w_full()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(16.0))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .flex()
                                    .flex_col()
                                    .gap(px(4.0))
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(rgb(EMERALD))
                                            .child("NUSATERRA REDACTION PROFILES · LOCAL JSON CONFIG"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(20.0))
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(rgb(TEXT_PRIMARY))
                                            .child("Saved Settings & Team Profiles"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .text_color(rgb(TEXT_SECONDARY))
                                            .child(format!(
                                                "Save your favorite threshold, OCR/Vision pipeline, UU PDP classes, output suffix, and audit setting. Local file: {}",
                                                store_path
                                            )),
                                    ),
                            )
                            .child(
                                div()
                                    .id("profiles-import-json")
                                    .flex_shrink_0()
                                    .px(px(12.0))
                                    .py(px(7.0))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .bg(rgb(BG_ELEVATED))
                                    .border_1()
                                    .border_color(rgb(BORDER_STRONG))
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.import_profile_dialog(cx);
                                    }))
                                    .child("Import Profile JSON..."),
                            ),
                    )
                    // Feedback notices
                    .when_some(self.profile_notice.clone(), |el, msg| {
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
                    .when_some(self.profile_error.clone(), |el, err| {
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
                    // Save Current Settings Card
                    .child(
                        div()
                            .p(px(16.0))
                            .rounded(px(10.0))
                            .bg(rgb(BG_CHROME))
                            .border_1()
                            .border_color(rgb(EMERALD_BORDER))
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
                                            .text_size(px(13.0))
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(rgb(TEXT_PRIMARY))
                                            .child("Save Current Inspector Settings as New Profile"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.0))
                                            .text_color(rgb(TEXT_SECONDARY))
                                            .child(format!(
                                                "Thr {:.2} · {:?} · {}/11 classes",
                                                self.min_score,
                                                self.ocr_mode,
                                                self.enabled_labels.len()
                                            )),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_end()
                                    .gap(px(10.0))
                                    .child(
                                        div()
                                            .flex_1()
                                            .flex()
                                            .flex_col()
                                            .gap(px(4.0))
                                            .child(
                                                div()
                                                    .text_size(px(10.5))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(rgb(TEXT_MUTED))
                                                    .child("PROFILE NAME"),
                                            )
                                            .child(
                                                div()
                                                    .h(px(34.0))
                                                    .px(px(8.0))
                                                    .rounded(px(6.0))
                                                    .bg(rgb(BG_VOID))
                                                    .border_1()
                                                    .border_color(rgb(BORDER_STRONG))
                                                    .text_color(rgb(TEXT_PRIMARY))
                                                    .flex()
                                                    .items_center()
                                                    .overflow_hidden()
                                                    .child(
                                                        Input::new(&self.profile_name_input)
                                                            .appearance(false)
                                                            .h_full(),
                                                    ),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .w(px(155.0))
                                            .flex()
                                            .flex_col()
                                            .gap(px(4.0))
                                            .child(
                                                div()
                                                    .text_size(px(10.5))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(rgb(TEXT_MUTED))
                                                    .child("OUTPUT SUFFIX"),
                                            )
                                            .child(
                                                div()
                                                    .h(px(34.0))
                                                    .px(px(8.0))
                                                    .rounded(px(6.0))
                                                    .bg(rgb(BG_VOID))
                                                    .border_1()
                                                    .border_color(rgb(BORDER_STRONG))
                                                    .text_color(rgb(TEXT_PRIMARY))
                                                    .flex()
                                                    .items_center()
                                                    .overflow_hidden()
                                                    .child(
                                                        Input::new(&self.profile_suffix_input)
                                                            .appearance(false)
                                                            .h_full(),
                                                    ),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .id("toggle-auto-audit")
                                            .h(px(34.0))
                                            .px(px(11.0))
                                            .rounded(px(6.0))
                                            .cursor_pointer()
                                            .flex()
                                            .items_center()
                                            .bg(rgb(if auto_audit { EMERALD_SOFT } else { BG_ELEVATED }))
                                            .border_1()
                                            .border_color(rgb(if auto_audit {
                                                EMERALD_BORDER
                                            } else {
                                                BORDER_STRONG
                                            }))
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(rgb(if auto_audit {
                                                EMERALD
                                            } else {
                                                TEXT_SECONDARY
                                            }))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.auto_save_audit = !this.auto_save_audit;
                                                cx.notify();
                                            }))
                                            .child(if auto_audit {
                                                "Auto Audit JSON: ON"
                                            } else {
                                                "Auto Audit JSON: OFF"
                                            }),
                                    )
                                    .child(
                                        div()
                                            .id("save-current-profile")
                                            .h(px(34.0))
                                            .px(px(16.0))
                                            .rounded(px(6.0))
                                            .cursor_pointer()
                                            .flex()
                                            .items_center()
                                            .bg(rgb(TEXT_PRIMARY))
                                            .text_size(px(12.0))
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(rgb(BG_VOID))
                                            .on_click(cx.listener(|this, _, win, cx| {
                                                this.save_current_as_profile(win, cx);
                                            }))
                                            .child("Save Profile"),
                                    ),
                            )
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .text_color(rgb(TEXT_MUTED))
                                    .child("Tip: Customize sensitivity, OCR/Vision mode, and UU PDP classes in the right Inspector Rail (or Text Sandbox), then save them here. Exported JSON profiles also work directly in redakta-cli --profile <file.json>."),
                            ),
                    )
                    // Saved & Built-in Profiles List
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(10.0))
                            .children(profiles.into_iter().map(|prof| {
                                let is_active = prof.id == active_id;
                                let pid_apply = prof.id.clone();
                                let pid_export = prof.id.clone();
                                let pid_del = prof.id.clone();
                                let is_builtin = prof.builtin;
                                let meta_line = format!(
                                    "Threshold {:.2} · Pipeline {:?} · {}/11 UU PDP classes · Suffix {} · Auto Audit {}",
                                    prof.min_score,
                                    prof.ocr_mode,
                                    prof.enabled_labels.len(),
                                    prof.sanitized_suffix(),
                                    if prof.auto_save_audit { "ON" } else { "OFF" }
                                );

                                div()
                                    .p(px(15.0))
                                    .rounded(px(10.0))
                                    .bg(rgb(BG_CHROME))
                                    .border_1()
                                    .border_color(rgb(if is_active {
                                        EMERALD_BORDER
                                    } else {
                                        BORDER_SUBTLE
                                    }))
                                    .flex()
                                    .flex_col()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .gap(px(10.0))
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_center()
                                                    .gap(px(8.0))
                                                    .child(
                                                        div()
                                                            .px(px(7.0))
                                                            .py(px(2.0))
                                                            .rounded(px(4.0))
                                                            .bg(rgb(if is_builtin {
                                                                CYAN_SOFT
                                                            } else {
                                                                AMBER_SOFT
                                                            }))
                                                            .border_1()
                                                            .border_color(rgb(if is_builtin {
                                                                CYAN_BORDER
                                                            } else {
                                                                AMBER_BORDER
                                                            }))
                                                            .text_size(px(9.5))
                                                            .font_weight(FontWeight::BOLD)
                                                            .text_color(rgb(if is_builtin {
                                                                CYAN
                                                            } else {
                                                                AMBER
                                                            }))
                                                            .child(if is_builtin {
                                                                "BUILT-IN"
                                                            } else {
                                                                "CUSTOM"
                                                            }),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_size(px(14.5))
                                                            .font_weight(FontWeight::BOLD)
                                                            .text_color(rgb(TEXT_PRIMARY))
                                                            .child(prof.name.clone()),
                                                    )
                                                    .when(is_active, |el| {
                                                        el.child(
                                                            div()
                                                                .px(px(7.0))
                                                                .py(px(2.0))
                                                                .rounded(px(99.0))
                                                                .bg(rgb(EMERALD_SOFT))
                                                                .border_1()
                                                                .border_color(rgb(EMERALD_BORDER))
                                                                .text_size(px(9.5))
                                                                .font_weight(FontWeight::BOLD)
                                                                .text_color(rgb(EMERALD))
                                                                .child("ACTIVE"),
                                                        )
                                                    }),
                                            )
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_center()
                                                    .gap(px(6.0))
                                                    .child(
                                                        div()
                                                            .id(SharedString::from(format!("prof-apply-{}", prof.id)))
                                                            .px(px(11.0))
                                                            .py(px(5.0))
                                                            .rounded(px(5.0))
                                                            .cursor_pointer()
                                                            .bg(rgb(if is_active {
                                                                BG_ELEVATED
                                                            } else {
                                                                TEXT_PRIMARY
                                                            }))
                                                            .text_size(px(11.0))
                                                            .font_weight(FontWeight::BOLD)
                                                            .text_color(rgb(if is_active {
                                                                TEXT_MUTED
                                                            } else {
                                                                BG_VOID
                                                            }))
                                                            .on_click(cx.listener(move |this, _, win, cx| {
                                                                this.apply_profile(&pid_apply, Some(win), cx);
                                                            }))
                                                            .child(if is_active { "Applied" } else { "Apply" }),
                                                    )
                                                    .child(
                                                        div()
                                                            .id(SharedString::from(format!("prof-export-{}", prof.id)))
                                                            .px(px(10.0))
                                                            .py(px(5.0))
                                                            .rounded(px(5.0))
                                                            .cursor_pointer()
                                                            .bg(rgb(BG_ELEVATED))
                                                            .border_1()
                                                            .border_color(rgb(BORDER_STRONG))
                                                            .text_size(px(11.0))
                                                            .font_weight(FontWeight::MEDIUM)
                                                            .text_color(rgb(TEXT_SECONDARY))
                                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                                this.export_profile_dialog(pid_export.clone(), cx);
                                                            }))
                                                            .child("Export JSON"),
                                                    )
                                                    .when(!is_builtin, |el| {
                                                        el.child(
                                                            div()
                                                                .id(SharedString::from(format!("prof-del-{}", prof.id)))
                                                                .px(px(9.0))
                                                                .py(px(5.0))
                                                                .rounded(px(5.0))
                                                                .cursor_pointer()
                                                                .bg(rgb(CRIMSON_SOFT))
                                                                .border_1()
                                                                .border_color(rgb(CRIMSON_BORDER))
                                                                .text_size(px(11.0))
                                                                .font_weight(FontWeight::MEDIUM)
                                                                .text_color(rgb(CRIMSON))
                                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                                    this.delete_custom_profile(&pid_del, cx);
                                                                }))
                                                                .child("Delete"),
                                                        )
                                                    }),
                                            ),
                                    )
                                    .when(!prof.description.is_empty(), |el| {
                                        el.child(
                                            div()
                                                .text_size(px(12.0))
                                                .text_color(rgb(TEXT_SECONDARY))
                                                .child(prof.description.clone()),
                                        )
                                    })
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .text_color(rgb(TEXT_MUTED))
                                            .child(meta_line),
                                    )
                            })),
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
                    .child(format!(
                        "Profile: {}{}",
                        self.profile_store.active().name,
                        if self.is_profile_modified() { " *" } else { "" }
                    ))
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
                        el.when(!self.batch_items.is_empty(), |b| {
                            b.child(self.render_batch_queue_rail(cx))
                        })
                        .child(self.render_document_stage(cx))
                        .child(self.render_inspector_rail(cx))
                    })
                    .when(self.active_tab == ActiveTab::Sandbox, |el| {
                        el.child(self.render_sandbox_workspace(cx))
                    })
                    .when(self.active_tab == ActiveTab::Profiles, |el| {
                        el.child(self.render_profiles_workspace(cx))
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
