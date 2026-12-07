#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use base64::Engine as _;
use gpui_kit::base::Disableable as _;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::input::{Textarea, TextareaState};
use gpui_kit::component::Root;
use gpui_kit::*;
use redakta_core::engine::RedaktaEngine;
use redakta_core::pdf::{bind_pdfium, redact_pdf};
use redakta_core::{DetectedSpan, OcrMode, RedactOptions, RedactReport, ENTITY_LABELS};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const SAMPLE_ID_LETTER: &str = "\
SURAT KETERANGAN VERIFIKASI BANTUAN SOSIAL
Nomor: 460/1084/DINSOS/2026 — DIPA 023.01.2.419283/2026

Yang bertanda tangan di bawah ini menerangkan bahwa:
Nama     : Dr. Hj. Siti Aminah, M.Si.
NIK      : 3174051204850002
No. KK   : 3273012405090011
TTL      : Surakarta, 18 September 1987
Alamat   : Jl. Melati Indah No. 12 RT 03/RW 04, Kel. Menteng, Jakarta Pusat
No. HP   : 0812-3456-7890 | Email: siti.aminah87@gmail.com
Rekening : 137-00-0987654-3 (Bank Mandiri)

Rujukan pemeriksaan di RSUD Dr. Soetomo, Jl. Jenderal Sudirman Kav. 52, berdasarkan UU No. 27 Tahun 2022.
Ditetapkan di Surabaya, 14 April 2026.";

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Pdf,
    Sandbox,
}

#[derive(Clone)]
struct ResourcePaths {
    model_dir: PathBuf,
    pdfium_dir: Option<PathBuf>,
    tessdata_dir: Option<PathBuf>,
}

fn resolve_resource_paths() -> ResourcePaths {
    let mut model_candidates: Vec<PathBuf> = Vec::new();
    let mut pdfium_candidates: Vec<PathBuf> = Vec::new();
    let mut tess_candidates: Vec<PathBuf> = Vec::new();

    if let Ok(env_model) = std::env::var("REDAKTA_MODEL_DIR") {
        model_candidates.push(PathBuf::from(env_model));
    }
    if let Ok(env_pdfium) = std::env::var("REDAKTA_PDFIUM_DIR") {
        pdfium_candidates.push(PathBuf::from(env_pdfium));
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            // Portable bundle / Windows / Linux AppDir layout
            model_candidates.push(parent.join("resources").join("model"));
            model_candidates.push(parent.join("model"));
            pdfium_candidates.push(parent.join("resources").join("libs"));
            pdfium_candidates.push(parent.join("libs"));
            pdfium_candidates.push(parent.to_path_buf());
            tess_candidates.push(parent.join("resources").join("tessdata"));
            tess_candidates.push(parent.join("tessdata"));

            // macOS .app/Contents/MacOS/../Resources layout
            if let Some(contents) = parent.parent() {
                model_candidates.push(contents.join("Resources").join("model"));
                pdfium_candidates.push(contents.join("Resources").join("libs"));
                pdfium_candidates.push(contents.join("Frameworks"));
                tess_candidates.push(contents.join("Resources").join("tessdata"));
            }
        }
    }

    // Dev workspace fallbacks
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(root) = manifest_dir.parent().and_then(|p| p.parent()) {
        model_candidates.push(root.join("resources").join("model"));
        model_candidates.push(root.join("app").join("src-tauri").join("resources").join("model"));
        pdfium_candidates.push(root.join("resources").join("libs"));
        pdfium_candidates.push(root.join("vendor").join("pdfium-linux-x64").join("lib"));
        tess_candidates.push(root.join("resources").join("tessdata"));
        tess_candidates.push(root.join("app").join("src-tauri").join("resources").join("tessdata"));
    }

    let model_dir = model_candidates
        .into_iter()
        .find(|p| p.join("model_int8.onnx").exists())
        .unwrap_or_else(|| PathBuf::from("resources/model"));

    let pdfium_dir = pdfium_candidates.into_iter().find(|p| p.exists());
    let tessdata_dir = tess_candidates
        .into_iter()
        .find(|p| p.join("ind.traineddata").exists());

    ResourcePaths {
        model_dir,
        pdfium_dir,
        tessdata_dir,
    }
}

fn check_tesseract_available() -> bool {
    std::process::Command::new("tesseract")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

struct RedaktaApp {
    paths: ResourcePaths,
    engine: Arc<Mutex<Option<RedaktaEngine>>>,
    engine_ready: bool,
    engine_error: Option<String>,
    tesseract_ready: bool,

    active_tab: ActiveTab,
    min_score: f32,
    ocr_mode: OcrMode,
    enabled_labels: BTreeSet<String>,

    // PDF tab state
    selected_pdf: Option<PathBuf>,
    pdf_busy: bool,
    pdf_error: Option<String>,
    pdf_report: Option<RedactReport>,
    preview_before: Option<Arc<gpui_kit::Image>>,
    preview_after: Option<Arc<gpui_kit::Image>>,
    audit_saved_notice: Option<String>,

    // Quick Text Sandbox state
    textarea: Entity<TextareaState>,
    text_busy: bool,
    text_spans: Vec<DetectedSpan>,
    text_redacted: String,
    text_elapsed_ms: Option<f64>,
    text_error: Option<String>,
}

impl RedaktaApp {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let paths = resolve_resource_paths();
        let engine = Arc::new(Mutex::new(None));
        let tesseract_ready = check_tesseract_available();

        let textarea = cx.new(|cx| {
            let mut st = TextareaState::new(window, cx);
            st.set_value(SAMPLE_ID_LETTER, window, cx);
            st
        });

        let enabled_labels: BTreeSet<String> =
            ENTITY_LABELS.iter().map(|s| (*s).to_string()).collect();

        // Warm up the bundled 265 MB INT8 ONNX model off the UI thread.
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
                        app.engine_error = None;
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

        Self {
            paths,
            engine,
            engine_ready: false,
            engine_error: None,
            tesseract_ready,
            active_tab: ActiveTab::Pdf,
            min_score: 0.50,
            ocr_mode: OcrMode::Auto,
            enabled_labels,
            selected_pdf: None,
            pdf_busy: false,
            pdf_error: None,
            pdf_report: None,
            preview_before: None,
            preview_after: None,
            audit_saved_notice: None,
            textarea,
            text_busy: false,
            text_spans: Vec::new(),
            text_redacted: String::new(),
            text_elapsed_ms: None,
            text_error: None,
        }
    }

    fn pick_pdf(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async {
                    rfd::FileDialog::new()
                        .add_filter("PDF Documents", &["pdf"])
                        .pick_file()
                })
                .await;

            if let Some(path) = picked {
                let _ = this.update(cx, |app, cx| {
                    app.selected_pdf = Some(path);
                    app.pdf_error = None;
                    app.audit_saved_notice = None;
                    cx.notify();
                });
            }
        })
        .detach();
    }

    fn run_pdf_redaction(&mut self, cx: &mut Context<Self>) {
        let Some(input_path) = self.selected_pdf.clone() else {
            return;
        };
        if self.pdf_busy || !self.engine_ready {
            return;
        }

        let stem = input_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("document");
        let parent = input_path.parent().unwrap_or_else(|| Path::new("."));
        let output_path = parent.join(format!("{}_REDACTED.pdf", stem));

        let opts = RedactOptions {
            min_score: self.min_score,
            ocr_mode: self.ocr_mode,
            dpi: 250,
            include_raw_in_audit: false,
            enabled_labels: self.enabled_labels.iter().cloned().collect(),
            tesseract_bin: None,
            tessdata_dir: self
                .paths
                .tessdata_dir
                .as_ref()
                .map(|p| p.display().to_string()),
            include_preview: true,
        };

        self.pdf_busy = true;
        self.pdf_error = None;
        self.audit_saved_notice = None;
        cx.notify();

        let engine_arc = Arc::clone(&self.engine);
        let pdfium_dir = self.paths.pdfium_dir.clone();

        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    let mut guard = engine_arc.lock().unwrap();
                    let eng = guard
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("ONNX engine not loaded"))?;
                    let pdfium = bind_pdfium(pdfium_dir.as_deref())?;
                    let report = redact_pdf(eng, &pdfium, &input_path, &output_path, &opts)?;

                    let before_img = report.preview_before_b64.as_deref().and_then(|b64| {
                        base64::engine::general_purpose::STANDARD
                            .decode(b64)
                            .ok()
                            .map(|bytes| {
                                Arc::new(gpui_kit::Image::from_bytes(
                                    gpui_kit::ImageFormat::Png,
                                    bytes,
                                ))
                            })
                    });
                    let after_img = report.preview_after_b64.as_deref().and_then(|b64| {
                        base64::engine::general_purpose::STANDARD
                            .decode(b64)
                            .ok()
                            .map(|bytes| {
                                Arc::new(gpui_kit::Image::from_bytes(
                                    gpui_kit::ImageFormat::Png,
                                    bytes,
                                ))
                            })
                    });
                    Ok::<_, anyhow::Error>((report, before_img, after_img))
                })
                .await;

            let _ = this.update(cx, |app, cx| {
                app.pdf_busy = false;
                match result {
                    Ok((report, before_img, after_img)) => {
                        app.pdf_report = Some(report);
                        app.preview_before = before_img;
                        app.preview_after = after_img;
                        app.pdf_error = None;
                    }
                    Err(e) => {
                        app.pdf_error = Some(e.to_string());
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn save_audit_json(&mut self, cx: &mut Context<Self>) {
        let Some(report) = self.pdf_report.clone() else {
            return;
        };
        let mut clean = report.clone();
        clean.preview_before_b64 = None;
        clean.preview_after_b64 = None;
        let default_name = Path::new(&clean.output_pdf)
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| format!("{}_AUDIT.json", s))
            .unwrap_or_else(|| "redakta_audit.json".to_string());

        cx.spawn(async move |this, cx| {
            let saved = cx
                .background_executor()
                .spawn(async move {
                    let dest = rfd::FileDialog::new()
                        .set_file_name(&default_name)
                        .add_filter("JSON Audit Log", &["json"])
                        .save_file()?;
                    let json = serde_json::to_string_pretty(&clean).ok()?;
                    std::fs::write(&dest, json).ok()?;
                    Some(dest)
                })
                .await;

            if let Some(path) = saved {
                let _ = this.update(cx, |app, cx| {
                    app.audit_saved_notice = Some(format!("Audit saved: {}", path.display()));
                    cx.notify();
                });
            }
        })
        .detach();
    }

    fn run_text_sandbox(&mut self, cx: &mut Context<Self>) {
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
            let result = cx
                .background_executor()
                .spawn(async move {
                    let mut guard = engine_arc.lock().unwrap();
                    let eng = guard
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("ONNX engine not loaded"))?;
                    let t0 = std::time::Instant::now();
                    let all = eng.predict_text(&text)?;
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

                    let spans: Vec<DetectedSpan> = all
                        .into_iter()
                        .filter(|s| {
                            s.score >= min_score
                                && (enabled.is_empty() || enabled.contains(&s.label))
                        })
                        .collect();

                    let mut redacted = String::with_capacity(text.len());
                    let mut cursor = 0usize;
                    for sp in &spans {
                        if sp.start >= cursor && sp.end <= text.len() {
                            redacted.push_str(&text[cursor..sp.start]);
                            redacted.push_str(&format!("[{}]", sp.label));
                            cursor = sp.end;
                        }
                    }
                    if cursor <= text.len() {
                        redacted.push_str(&text[cursor..]);
                    }
                    Ok::<_, anyhow::Error>((spans, redacted, elapsed_ms))
                })
                .await;

            let _ = this.update(cx, |app, cx| {
                app.text_busy = false;
                match result {
                    Ok((spans, redacted, elapsed_ms)) => {
                        app.text_spans = spans;
                        app.text_redacted = redacted;
                        app.text_elapsed_ms = Some(elapsed_ms);
                        app.text_error = None;
                    }
                    Err(e) => {
                        app.text_error = Some(e.to_string());
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn render_topbar(&self) -> impl IntoElement {
        let (status_bg, status_fg, status_text) = if self.engine_ready {
            (
                rgb(0x1f5e3b),
                rgb(0xf5f2eb),
                "ENGINE READY · 265 MB INT8 ONNX".to_string(),
            )
        } else if let Some(ref err) = self.engine_error {
            (
                rgb(0xb42318),
                rgb(0xf5f2eb),
                format!("MODEL ERROR: {}", err),
            )
        } else {
            (
                rgb(0x3f3d38),
                rgb(0xf5f2eb),
                "LOADING BUNDLED INT8 ONNX...".to_string(),
            )
        };

        div()
            .w_full()
            .bg(rgb(0xf5f2eb))
            .border_b_2()
            .border_color(rgb(0x161513))
            .flex()
            .flex_col()
            // Archival monograph meta strip (mirrors nusaterra.site masthead-meta)
            .child(
                div()
                    .w_full()
                    .px(px(22.0))
                    .py(px(6.0))
                    .border_b_1()
                    .border_color(rgb(0xd8d3c8))
                    .flex()
                    .items_center()
                    .justify_between()
                    .text_size(px(10.0))
                    .text_color(rgb(0x6c6961))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("NUSATERRA FIELD INSTRUMENT · NT-004 · UU NO. 27 TAHUN 2022 (UU PDP)")
                    .child("PURE RUST GPUI · ZERO CLOUD · AIR-GAPPED"),
            )
            // Main masthead bar
            .child(
                div()
                    .w_full()
                    .px(px(22.0))
                    .py(px(13.0))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(12.0))
                            // Framed NusaTerra RD seal matching favicon.svg
                            .child(
                                div()
                                    .w(px(36.0))
                                    .h(px(36.0))
                                    .bg(rgb(0xfbf9f4))
                                    .border_2()
                                    .border_color(rgb(0x161513))
                                    .rounded(px(2.0))
                                    .flex()
                                    .flex_col()
                                    .items_center()
                                    .justify_between()
                                    .py(px(4.0))
                                    .child(
                                        div()
                                            .text_size(px(14.0))
                                            .font_weight(FontWeight::EXTRA_BOLD)
                                            .text_color(rgb(0x161513))
                                            .child("RD"),
                                    )
                                    .child(div().w(px(22.0)).h(px(3.0)).bg(rgb(0x0e5a52))),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .flex()
                                            .items_baseline()
                                            .gap(px(8.0))
                                            .child(
                                                div()
                                                    .font_weight(FontWeight::BOLD)
                                                    .text_size(px(19.0))
                                                    .text_color(rgb(0x161513))
                                                    .child("Redakta"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(11.0))
                                                    .text_color(rgb(0x6c6961))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .child("BY NUSATERRA RESEARCH"),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .text_color(rgb(0x3f3d38))
                                            .child("Air-Gapped Indonesian UU PDP Document Redactor"),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .px(px(10.0))
                                    .py(px(5.0))
                                    .rounded(px(2.0))
                                    .bg(status_bg)
                                    .text_color(status_fg)
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(status_text),
                            )
                            .child(
                                div()
                                    .px(px(10.0))
                                    .py(px(5.0))
                                    .rounded(px(2.0))
                                    .bg(rgb(0xece7dc))
                                    .border_1()
                                    .border_color(rgb(0x161513))
                                    .text_color(rgb(0x161513))
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child("OFFLINE · NO GPU"),
                            ),
                    ),
            )
    }

    fn render_tabs(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let pdf_active = self.active_tab == ActiveTab::Pdf;
        let sb_active = self.active_tab == ActiveTab::Sandbox;

        div()
            .w_full()
            .px(px(22.0))
            .bg(rgb(0xfbf9f4))
            .border_b_1()
            .border_color(rgb(0xd8d3c8))
            .flex()
            .gap(px(14.0))
            .child(
                div()
                    .id("tab-pdf")
                    .cursor_pointer()
                    .px(px(6.0))
                    .py(px(10.0))
                    .text_size(px(12.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .border_b_2()
                    .border_color(if pdf_active {
                        rgb(0x0e5a52)
                    } else {
                        rgb(0xfbf9f4)
                    })
                    .text_color(if pdf_active {
                        rgb(0x161513)
                    } else {
                        rgb(0x6c6961)
                    })
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.active_tab = ActiveTab::Pdf;
                        cx.notify();
                    }))
                    .child("REDACT PDF (DIGITAL & SCANNED)"),
            )
            .child(
                div()
                    .id("tab-sandbox")
                    .cursor_pointer()
                    .px(px(6.0))
                    .py(px(10.0))
                    .text_size(px(12.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .border_b_2()
                    .border_color(if sb_active {
                        rgb(0x0e5a52)
                    } else {
                        rgb(0xfbf9f4)
                    })
                    .text_color(if sb_active {
                        rgb(0x161513)
                    } else {
                        rgb(0x6c6961)
                    })
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.active_tab = ActiveTab::Sandbox;
                        cx.notify();
                    }))
                    .child("SPECIMEN TEXT SANDBOX"),
            )
    }

    fn render_sidebar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let thresholds: [(f32, &str); 4] = [
            (0.50, "0.50 Strict"),
            (0.65, "0.65"),
            (0.80, "0.80"),
            (0.92, "0.92 Balanced"),
        ];

        let ocr_options: [(OcrMode, &str); 3] = [
            (OcrMode::Auto, "Auto"),
            (OcrMode::Never, "Digital Only"),
            (OcrMode::Always, "Force OCR"),
        ];

        div()
            .w(px(292.0))
            .flex_shrink_0()
            .flex()
            .flex_col()
            .gap(px(12.0))
            // Sensitivity ledger card
            .child(
                div()
                    .bg(rgb(0xfbf9f4))
                    .border_1()
                    .border_color(rgb(0xd8d3c8))
                    .border_t_2()
                    .border_color(rgb(0x161513))
                    .rounded(px(2.0))
                    .p(px(14.0))
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(0x0e5a52))
                            .child("COMPLIANCE SENSITIVITY"),
                    )
                    .child(div().flex().flex_wrap().gap(px(6.0)).children(
                        thresholds.into_iter().map(|(val, lbl)| {
                            let active = (self.min_score - val).abs() < 0.01;
                            div()
                                .id(SharedString::from(format!("thr-{lbl}")))
                                .cursor_pointer()
                                .px(px(9.0))
                                .py(px(5.0))
                                .rounded(px(2.0))
                                .border_1()
                                .border_color(if active {
                                    rgb(0x161513)
                                } else {
                                    rgb(0xc8c2b6)
                                })
                                .bg(if active {
                                    rgb(0x161513)
                                } else {
                                    rgb(0xf5f2eb)
                                })
                                .text_color(if active {
                                    rgb(0xf5f2eb)
                                } else {
                                    rgb(0x3f3d38)
                                })
                                .text_size(px(11.0))
                                .font_weight(FontWeight::SEMIBOLD)
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.min_score = val;
                                    cx.notify();
                                }))
                                .child(lbl)
                        }),
                    ))
                    .child(
                        div()
                            .text_size(px(11.0))
                            .text_color(rgb(0x6c6961))
                            .child("0.50 = strict zero-leakage (UU PDP recommended)."),
                    ),
            )
            // OCR card
            .child(
                div()
                    .bg(rgb(0xfbf9f4))
                    .border_1()
                    .border_color(rgb(0xd8d3c8))
                    .rounded(px(2.0))
                    .p(px(14.0))
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(0x0e5a52))
                            .child("OCR MODE (SCANNED PDFS)"),
                    )
                    .child(div().flex().gap(px(6.0)).children(
                        ocr_options.into_iter().map(|(mode, lbl)| {
                            let active = self.ocr_mode == mode;
                            div()
                                .id(SharedString::from(format!("ocr-{lbl}")))
                                .cursor_pointer()
                                .px(px(9.0))
                                .py(px(5.0))
                                .rounded(px(2.0))
                                .border_1()
                                .border_color(if active {
                                    rgb(0x161513)
                                } else {
                                    rgb(0xc8c2b6)
                                })
                                .bg(if active {
                                    rgb(0x161513)
                                } else {
                                    rgb(0xf5f2eb)
                                })
                                .text_color(if active {
                                    rgb(0xf5f2eb)
                                } else {
                                    rgb(0x3f3d38)
                                })
                                .text_size(px(11.0))
                                .font_weight(FontWeight::SEMIBOLD)
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.ocr_mode = mode;
                                    cx.notify();
                                }))
                                .child(lbl)
                        }),
                    ))
                    .child(
                        div()
                            .text_size(px(11.0))
                            .text_color(rgb(0x6c6961))
                            .child(if self.tesseract_ready {
                                "Local Tesseract OCR ready (ind+eng)."
                            } else {
                                "Tesseract not in PATH (digital PDFs work natively)."
                            }),
                    ),
            )
            // 11 Entity classes card
            .child(
                div()
                    .bg(rgb(0xfbf9f4))
                    .border_1()
                    .border_color(rgb(0xd8d3c8))
                    .rounded(px(2.0))
                    .p(px(14.0))
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(0x0e5a52))
                                    .child("UU PDP ENTITIES (11)"),
                            )
                            .child(
                                div()
                                    .id("toggle-all-labels")
                                    .cursor_pointer()
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x0e5a52))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        if this.enabled_labels.len() == ENTITY_LABELS.len() {
                                            this.enabled_labels.clear();
                                        } else {
                                            this.enabled_labels = ENTITY_LABELS
                                                .iter()
                                                .map(|s| (*s).to_string())
                                                .collect();
                                        }
                                        cx.notify();
                                    }))
                                    .child("Toggle all"),
                            ),
                    )
                    .child(div().flex().flex_wrap().gap(px(6.0)).children(
                        ENTITY_LABELS.into_iter().map(|lbl| {
                            let on = self.enabled_labels.contains(lbl);
                            div()
                                .id(SharedString::from(format!("lbl-{lbl}")))
                                .cursor_pointer()
                                .px(px(8.0))
                                .py(px(4.0))
                                .rounded(px(2.0))
                                .border_1()
                                .border_color(if on {
                                    rgb(0x0e5a52)
                                } else {
                                    rgb(0xd8d3c8)
                                })
                                .bg(if on { rgb(0x0e5a52) } else { rgb(0xf5f2eb) })
                                .text_color(if on { rgb(0xf5f2eb) } else { rgb(0x6c6961) })
                                .text_size(px(11.0))
                                .font_weight(FontWeight::BOLD)
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if this.enabled_labels.contains(lbl) {
                                        this.enabled_labels.remove(lbl);
                                    } else {
                                        this.enabled_labels.insert(lbl.to_string());
                                    }
                                    cx.notify();
                                }))
                                .child(lbl)
                        }),
                    )),
            )
            // NusaTerra Instrument Ledger
            .child(
                div()
                    .bg(rgb(0xece7dc))
                    .border_1()
                    .border_color(rgb(0xc8c2b6))
                    .border_l_2()
                    .border_color(rgb(0x161513))
                    .rounded(px(2.0))
                    .p(px(14.0))
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .text_size(px(11.0))
                    .text_color(rgb(0x3f3d38))
                    .child(
                        div()
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(0x161513))
                            .child("INSTRUMENT LEDGER · NT-004"),
                    )
                    .child("Model: nusaterra/redakta-pdp-278m")
                    .child("Stack: Pure Rust + GPUI + INT8 ONNX")
                    .child("Authors: M. Dedi Irawan & R. Harviansyah")
                    .child("Network: Disabled (100% Air-Gapped)"),
            )
    }

    fn render_pdf_tab(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let selected_title = self
            .selected_pdf
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .map(ToString::to_string)
            .unwrap_or_else(|| "Drop a PDF specimen here or choose a file".to_string());

        let selected_sub = self
            .selected_pdf
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| {
                "Supports native digital PDFs and photocopied scans. Files never leave this machine."
                    .to_string()
            });

        let can_run = self.selected_pdf.is_some() && self.engine_ready && !self.pdf_busy;

        let mut panel = div()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(px(14.0))
            // Specimen dropzone
            .child(
                div()
                    .id("pdf-dropzone")
                    .bg(rgb(0xfbf9f4))
                    .border_2()
                    .border_dashed()
                    .border_color(if self.selected_pdf.is_some() {
                        rgb(0x0e5a52)
                    } else {
                        rgb(0xa8a296)
                    })
                    .rounded(px(2.0))
                    .p(px(28.0))
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(8.0))
                    .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                        if let Some(pdf) = paths.paths().iter().find(|p| {
                            p.extension()
                                .and_then(|e| e.to_str())
                                .map(|e| e.eq_ignore_ascii_case("pdf"))
                                .unwrap_or(false)
                        }) {
                            this.selected_pdf = Some(pdf.clone());
                            this.pdf_error = None;
                            this.audit_saved_notice = None;
                            cx.notify();
                        }
                    }))
                    .child(
                        div()
                            .px(px(12.0))
                            .py(px(4.0))
                            .rounded(px(2.0))
                            .bg(rgb(0x161513))
                            .text_color(rgb(0xf5f2eb))
                            .text_size(px(11.0))
                            .font_weight(FontWeight::BOLD)
                            .child("SPECIMEN PDF"),
                    )
                    .child(
                        div()
                            .text_size(px(18.0))
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(0x161513))
                            .child(selected_title),
                    )
                    .child(
                        div()
                            .text_size(px(12.0))
                            .text_color(rgb(0x6c6961))
                            .child(selected_sub),
                    )
                    .child(
                        div()
                            .mt(px(8.0))
                            .flex()
                            .gap(px(10.0))
                            .child(
                                Button::new("pick-pdf")
                                    .label("Choose PDF...")
                                    .on_click(cx.listener(|this, _, _, cx| this.pick_pdf(cx))),
                            )
                            .child(
                                Button::new("run-pdf")
                                    .primary()
                                    .disabled(!can_run)
                                    .label(if self.pdf_busy {
                                        "Redacting Offline..."
                                    } else {
                                        "Redact PDF Offline"
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.run_pdf_redaction(cx)
                                    })),
                            ),
                    ),
            );

        if let Some(ref err) = self.engine_error {
            panel = panel.child(
                div()
                    .bg(rgb(0xfef2f2))
                    .border_1()
                    .border_color(rgb(0xb42318))
                    .text_color(rgb(0xb42318))
                    .rounded(px(2.0))
                    .p(px(12.0))
                    .text_size(px(12.5))
                    .child(format!(
                        "{} — If you opened Redakta from inside a .zip archive, extract the whole folder first (Right-click -> Extract All) so the `resources/` folder stays next to Redakta.exe.",
                        err
                    )),
            );
        }

        if let Some(ref err) = self.pdf_error {
            panel = panel.child(
                div()
                    .bg(rgb(0xfef2f2))
                    .border_1()
                    .border_color(rgb(0xb42318))
                    .text_color(rgb(0xb42318))
                    .rounded(px(2.0))
                    .p(px(12.0))
                    .text_size(px(13.0))
                    .child(format!("Error: {}", err)),
            );
        }

        if let Some(ref report) = self.pdf_report {
            let out_pdf_path = report.output_pdf.clone();
            let breakdown = report.counts_by_label.clone();

            panel = panel
                .child(
                    div()
                        .bg(rgb(0xfbf9f4))
                        .border_1()
                        .border_color(rgb(0xd8d3c8))
                        .border_t_2()
                        .border_color(rgb(0x161513))
                        .rounded(px(2.0))
                        .p(px(14.0))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(16.0))
                        .child(
                            div()
                                .flex()
                                .gap(px(24.0))
                                .child(stat_box(
                                    report.total_redactions.to_string(),
                                    "PII SPANS REDACTED",
                                ))
                                .child(stat_box(report.pages.to_string(), "PAGES"))
                                .child(stat_box(
                                    format!("{:.0} ms", report.elapsed_ms),
                                    "OFFLINE TIME",
                                )),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(8.0))
                                .child(
                                    Button::new("open-pdf")
                                        .label("Open Redacted PDF")
                                        .on_click(move |_, _, _| {
                                            let _ = open::that(&out_pdf_path);
                                        }),
                                )
                                .child(
                                    Button::new("save-audit")
                                        .primary()
                                        .label("Save Audit JSON")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.save_audit_json(cx)
                                        })),
                                ),
                        ),
                )
                .child(
                    div()
                        .bg(rgb(0xece7dc))
                        .border_1()
                        .border_color(rgb(0xc8c2b6))
                        .rounded(px(2.0))
                        .px(px(12.0))
                        .py(px(8.0))
                        .text_size(px(12.0))
                        .text_color(rgb(0x161513))
                        .child(format!("Saved: {}", report.output_pdf)),
                );

            if let Some(ref notice) = self.audit_saved_notice {
                panel = panel.child(
                    div()
                        .text_size(px(12.0))
                        .text_color(rgb(0x1f5e3b))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(notice.clone()),
                );
            }

            if !breakdown.is_empty() {
                panel = panel.child(div().flex().flex_wrap().gap(px(6.0)).children(
                    breakdown.into_iter().map(|(lbl, cnt)| {
                        div()
                            .px(px(9.0))
                            .py(px(4.0))
                            .rounded(px(2.0))
                            .bg(rgb(0x161513))
                            .text_color(rgb(0xf5f2eb))
                            .text_size(px(11.0))
                            .font_weight(FontWeight::BOLD)
                            .child(format!("{}: {}", lbl, cnt))
                    }),
                ));
            }

            if let (Some(before), Some(after)) = (&self.preview_before, &self.preview_after) {
                panel = panel.child(
                    div()
                        .flex()
                        .gap(px(14.0))
                        .child(preview_card("BEFORE · PAGE 1 ORIGINAL", false, Arc::clone(before)))
                        .child(preview_card(
                            "AFTER · FORENSIC REDACTED",
                            true,
                            Arc::clone(after),
                        )),
                );
            }
        }

        panel
    }

    fn render_sandbox_tab(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let can_run = self.engine_ready && !self.text_busy;

        let mut panel = div()
            .flex_1()
            .min_w_0()
            .bg(rgb(0xfbf9f4))
            .border_1()
            .border_color(rgb(0xd8d3c8))
            .border_t_2()
            .border_color(rgb(0x161513))
            .rounded(px(2.0))
            .p(px(16.0))
            .flex()
            .flex_col()
            .gap(px(12.0))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(14.0))
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(0x161513))
                            .child("SPECIMEN TEXT SANDBOX (OFFLINE CPU)"),
                    )
                    .child(
                        Button::new("run-sandbox")
                            .primary()
                            .disabled(!can_run)
                            .label(if self.text_busy {
                                "Running ONNX..."
                            } else {
                                "Detect & Redact Text"
                            })
                            .on_click(cx.listener(|this, _, _, cx| this.run_text_sandbox(cx))),
                    ),
            )
            .child(Textarea::new(&self.textarea).h(px(200.0)));

        if let Some(ref err) = self.text_error {
            panel = panel.child(
                div()
                    .text_color(rgb(0xb42318))
                    .text_size(px(12.0))
                    .child(format!("Error: {}", err)),
            );
        }

        if let Some(ms) = self.text_elapsed_ms {
            panel = panel
                .child(
                    div()
                        .text_size(px(12.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(0x0e5a52))
                        .child(format!(
                            "Detected {} UU PDP entities in {:.1} ms on CPU (zero cloud).",
                            self.text_spans.len(),
                            ms
                        )),
                )
                .child(div().flex().flex_wrap().gap(px(6.0)).children(
                    self.text_spans.iter().map(|sp| {
                        div()
                            .px(px(8.0))
                            .py(px(4.0))
                            .rounded(px(2.0))
                            .bg(rgb(0x161513))
                            .text_color(rgb(0xf5f2eb))
                            .text_size(px(11.0))
                            .child(format!(
                                "[{}] {} ({:.0}%)",
                                sp.label,
                                sp.text,
                                sp.score * 100.0
                            ))
                    }),
                ))
                .child(
                    div()
                        .bg(rgb(0xf5f2eb))
                        .border_1()
                        .border_color(rgb(0xc8c2b6))
                        .rounded(px(2.0))
                        .p(px(12.0))
                        .text_size(px(13.0))
                        .text_color(rgb(0x161513))
                        .child(self.text_redacted.clone()),
                );
        } else {
            panel = panel.child(
                div()
                    .text_size(px(12.0))
                    .text_color(rgb(0x6c6961))
                    .child("Click 'Detect & Redact Text' to verify citizen PII vs. public distractors (RSUD Dr. Soetomo, DIPA, Surabaya signing date)."),
            );
        }

        panel
    }
}

fn stat_box(val: String, label: &'static str) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .child(
            div()
                .text_size(px(21.0))
                .font_weight(FontWeight::EXTRA_BOLD)
                .text_color(rgb(0x0e5a52))
                .child(val),
        )
        .child(
            div()
                .text_size(px(10.0))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(rgb(0x6c6961))
                .child(label),
        )
}

fn preview_card(
    title: &'static str,
    is_after: bool,
    image: Arc<gpui_kit::Image>,
) -> impl IntoElement {
    div()
        .flex_1()
        .min_w_0()
        .bg(rgb(0xfbf9f4))
        .border_1()
        .border_color(rgb(0x161513))
        .rounded(px(2.0))
        .overflow_hidden()
        .flex()
        .flex_col()
        .child(
            div()
                .px(px(12.0))
                .py(px(8.0))
                .bg(if is_after { rgb(0x0e5a52) } else { rgb(0xece7dc) })
                .text_color(if is_after { rgb(0xf5f2eb) } else { rgb(0x161513) })
                .text_size(px(11.0))
                .font_weight(FontWeight::BOLD)
                .border_b_1()
                .border_color(rgb(0x161513))
                .child(title),
        )
        .child(
            div()
                .p(px(8.0))
                .flex()
                .justify_center()
                .child(img(image).w_full().max_h(px(460.0)).object_fit(ObjectFit::Contain)),
        )
}

impl Render for RedaktaApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .bg(rgb(0xf5f2eb))
            .text_color(rgb(0x161513))
            .flex()
            .flex_col()
            .child(self.render_topbar())
            .child(self.render_tabs(cx))
            .child(
                div()
                    .id("main-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .p(px(18.0))
                    .child(
                        div()
                            .w_full()
                            .max_w(px(1360.0))
                            .mx_auto()
                            .flex()
                            .items_start()
                            .gap(px(18.0))
                            .child(self.render_sidebar(cx))
                            .child(match self.active_tab {
                                ActiveTab::Pdf => self.render_pdf_tab(cx).into_any_element(),
                                ActiveTab::Sandbox => self.render_sandbox_tab(cx).into_any_element(),
                            }),
                    ),
            )
    }
}

fn main() {
    gpui_kit::application().run(|cx| {
        gpui_kit::init(cx);
        let bounds = Bounds::centered(None, size(px(1200.0), px(800.0)), cx);
        cx.spawn(async move |cx| {
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("Redakta — Offline UU PDP Redactor (NusaTerra)".into()),
                    ..Default::default()
                }),
                ..Default::default()
            };
            cx.open_window(options, |window, cx| {
                let view = cx.new(|cx| RedaktaApp::new(window, cx));
                cx.new(|cx| Root::new(view, window, cx))
            })
            .expect("failed to open Redakta GPUI window");
        })
        .detach();
    });
}
