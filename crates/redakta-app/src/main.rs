#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use base64::Engine as _;
use gpui_kit::component::input::{Textarea, TextareaState};
use gpui_kit::component::Root;
use gpui_kit::*;
use redakta_core::engine::RedaktaEngine;
use redakta_core::ocr::check_tesseract_available;
use redakta_core::pdf::{bind_pdfium, redact_pdf};
use redakta_core::{DetectedSpan, OcrMode, RedactOptions, RedactReport, ENTITY_LABELS};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

// Sovereign Press & Censor's Desk palette (shared with nusaterra.site & redakta.nusaterra.site)
const KRAFT: u32 = 0xf2ece1;
const KRAFT_2: u32 = 0xe7dfd0;
const CHALK: u32 = 0xfaf7f0;
const CARBON: u32 = 0x121210;
const CARBON_2: u32 = 0x1b1a17;
const CARBON_3: u32 = 0x262520;
const INK_2: u32 = 0x3d3a34;
const INK_3: u32 = 0x6c675d;
const MUTED_LIGHT: u32 = 0xa8a296;
const VERMILION: u32 = 0xd9381e;
const VERMILION_BRIGHT: u32 = 0xff6e54;
const FOREST: u32 = 0x17603c;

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
            model_candidates.push(parent.join("resources").join("model"));
            model_candidates.push(parent.join("model"));
            pdfium_candidates.push(parent.join("resources").join("libs"));
            pdfium_candidates.push(parent.join("libs"));
            pdfium_candidates.push(parent.to_path_buf());
            tess_candidates.push(parent.join("resources").join("tessdata"));
            tess_candidates.push(parent.join("tessdata"));

            if let Some(contents) = parent.parent() {
                model_candidates.push(contents.join("Resources").join("model"));
                pdfium_candidates.push(contents.join("Resources").join("libs"));
                pdfium_candidates.push(contents.join("Frameworks"));
                tess_candidates.push(contents.join("Resources").join("tessdata"));
            }
        }
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(root) = manifest_dir.parent().and_then(|p| p.parent()) {
        model_candidates.push(root.join("resources").join("model"));
        pdfium_candidates.push(root.join("resources").join("libs"));
        pdfium_candidates.push(root.join("vendor").join("pdfium-linux-x64").join("lib"));
        tess_candidates.push(root.join("resources").join("tessdata"));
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

struct RedaktaApp {
    paths: ResourcePaths,
    engine: Arc<Mutex<Option<RedaktaEngine>>>,
    engine_ready: bool,
    engine_error: Option<String>,
    tesseract_ready: bool,
    tesseract_bin: Option<String>,

    active_tab: ActiveTab,
    min_score: f32,
    ocr_mode: OcrMode,
    enabled_labels: BTreeSet<String>,

    // PDF Desk state
    selected_pdf: Option<PathBuf>,
    pdf_busy: bool,
    pdf_error: Option<String>,
    pdf_report: Option<RedactReport>,
    preview_before: Option<Arc<gpui_kit::Image>>,
    preview_after: Option<Arc<gpui_kit::Image>>,
    audit_saved_notice: Option<String>,

    // Text Sandbox state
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
        let (tesseract_ready, tesseract_path) = check_tesseract_available(None);
        let tesseract_bin = tesseract_ready.then(|| tesseract_path.display().to_string());

        let textarea = cx.new(|cx| {
            let mut st = TextareaState::new(window, cx);
            st.set_value(SAMPLE_ID_LETTER, window, cx);
            st
        });

        let enabled_labels: BTreeSet<String> =
            ENTITY_LABELS.iter().map(|s| (*s).to_string()).collect();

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
            tesseract_bin,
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
            tesseract_bin: self.tesseract_bin.clone(),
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

    fn render_command_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let (led_col, status_text) = if self.engine_ready {
            (rgb(0x22c55e), "ARMED · v2.2 INT8 ONNX".to_string())
        } else if self.engine_error.is_some() {
            (rgb(VERMILION_BRIGHT), "MODEL MISSING".to_string())
        } else {
            (rgb(0xf59e0b), "LOADING 265 MB ONNX...".to_string())
        };

        let pdf_on = self.active_tab == ActiveTab::Pdf;
        let sb_on = self.active_tab == ActiveTab::Sandbox;

        div()
            .w_full()
            .bg(rgb(CARBON))
            .border_b_2()
            .border_color(rgb(VERMILION))
            .px(px(20.0))
            .py(px(12.0))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(16.0))
            // Left: Seal + Wordmark
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(12.0))
                    .child(
                        div()
                            .w(px(36.0))
                            .h(px(36.0))
                            .bg(rgb(CARBON))
                            .border_2()
                            .border_color(rgb(KRAFT))
                            .flex()
                            .flex_col()
                            .items_center()
                            .justify_between()
                            .py(px(4.0))
                            .child(
                                div()
                                    .text_size(px(14.0))
                                    .font_weight(FontWeight::EXTRA_BOLD)
                                    .text_color(rgb(KRAFT))
                                    .child("RD"),
                            )
                            .child(div().w(px(22.0)).h(px(4.0)).bg(rgb(VERMILION))),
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
                                            .text_size(px(18.0))
                                            .font_weight(FontWeight::EXTRA_BOLD)
                                            .text_color(rgb(KRAFT))
                                            .child("REDAKTA"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(rgb(MUTED_LIGHT))
                                            .child("BY NUSATERRA"),
                                    ),
                            )
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .text_color(rgb(MUTED_LIGHT))
                                    .child("Air-Gapped UU PDP (UU No. 27/2022) Censor Instrument"),
                            ),
                    ),
            )
            // Center: Hardware Mode Switcher
            .child(
                div()
                    .bg(rgb(CARBON_3))
                    .border_1()
                    .border_color(rgb(0x3a3832))
                    .p(px(3.0))
                    .flex()
                    .gap(px(4.0))
                    .child(
                        div()
                            .id("mode-pdf")
                            .cursor_pointer()
                            .px(px(14.0))
                            .py(px(6.0))
                            .bg(if pdf_on { rgb(VERMILION) } else { rgb(CARBON_3) })
                            .text_color(if pdf_on { rgb(0xffffff) } else { rgb(MUTED_LIGHT) })
                            .text_size(px(11.5))
                            .font_weight(FontWeight::BOLD)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.active_tab = ActiveTab::Pdf;
                                cx.notify();
                            }))
                            .child("PDF DESK"),
                    )
                    .child(
                        div()
                            .id("mode-sandbox")
                            .cursor_pointer()
                            .px(px(14.0))
                            .py(px(6.0))
                            .bg(if sb_on { rgb(VERMILION) } else { rgb(CARBON_3) })
                            .text_color(if sb_on { rgb(0xffffff) } else { rgb(MUTED_LIGHT) })
                            .text_size(px(11.5))
                            .font_weight(FontWeight::BOLD)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.active_tab = ActiveTab::Sandbox;
                                cx.notify();
                            }))
                            .child("TEXT SANDBOX"),
                    ),
            )
            // Right: Live Hardware LED + Offline Stamp
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.0))
                    .child(
                        div()
                            .px(px(10.0))
                            .py(px(5.0))
                            .bg(rgb(CARBON_2))
                            .border_1()
                            .border_color(rgb(0x3a3832))
                            .flex()
                            .items_center()
                            .gap(px(7.0))
                            .child(div().w(px(8.0)).h(px(8.0)).rounded(px(99.0)).bg(led_col))
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(KRAFT))
                                    .child(status_text),
                            ),
                    )
                    .child(
                        div()
                            .px(px(9.0))
                            .py(px(5.0))
                            .border_1()
                            .border_color(rgb(VERMILION))
                            .text_color(rgb(VERMILION_BRIGHT))
                            .text_size(px(10.5))
                            .font_weight(FontWeight::BOLD)
                            .child("ZERO CLOUD"),
                    ),
            )
    }

    fn render_instrument_rail(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let thresholds: [(f32, &str); 4] = [
            (0.50, "0.50 STRICT"),
            (0.65, "0.65"),
            (0.80, "0.80"),
            (0.92, "0.92"),
        ];

        let ocr_options: [(OcrMode, &str); 3] = [
            (OcrMode::Auto, "AUTO"),
            (OcrMode::Never, "DIGITAL"),
            (OcrMode::Always, "OCR"),
        ];

        div()
            .w(px(292.0))
            .h_full()
            .flex_shrink_0()
            .bg(rgb(CARBON_2))
            .border_r_2()
            .border_color(rgb(CARBON))
            .p(px(16.0))
            .flex()
            .flex_col()
            .justify_between()
            .gap(px(16.0))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(18.0))
                    // 01 Sensitivity Switches
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(VERMILION_BRIGHT))
                                    .child("01 / SENSITIVITY THRESHOLD"),
                            )
                            .child(div().flex().flex_wrap().gap(px(6.0)).children(
                                thresholds.into_iter().map(|(val, lbl)| {
                                    let active = (self.min_score - val).abs() < 0.01;
                                    div()
                                        .id(SharedString::from(format!("thr-{lbl}")))
                                        .cursor_pointer()
                                        .px(px(9.0))
                                        .py(px(6.0))
                                        .bg(if active {
                                            rgb(VERMILION)
                                        } else {
                                            rgb(CARBON_3)
                                        })
                                        .border_1()
                                        .border_color(if active {
                                            rgb(KRAFT)
                                        } else {
                                            rgb(0x3a3832)
                                        })
                                        .text_color(if active {
                                            rgb(0xffffff)
                                        } else {
                                            rgb(MUTED_LIGHT)
                                        })
                                        .text_size(px(11.0))
                                        .font_weight(FontWeight::BOLD)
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
                                    .text_color(rgb(MUTED_LIGHT))
                                    .child("0.50 = maximum citizen protection (recommended)."),
                            ),
                    )
                    // 02 OCR Engine
                    .child(
                        div()
                            .pt(px(14.0))
                            .border_t_1()
                            .border_color(rgb(0x2f2d27))
                            .flex()
                            .flex_col()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(VERMILION_BRIGHT))
                                    .child("02 / SCAN & OCR ENGINE"),
                            )
                            .child(div().flex().gap(px(6.0)).children(
                                ocr_options.into_iter().map(|(mode, lbl)| {
                                    let active = self.ocr_mode == mode;
                                    div()
                                        .id(SharedString::from(format!("ocr-{lbl}")))
                                        .cursor_pointer()
                                        .flex_1()
                                        .py(px(6.0))
                                        .flex()
                                        .justify_center()
                                        .bg(if active {
                                            rgb(KRAFT)
                                        } else {
                                            rgb(CARBON_3)
                                        })
                                        .border_1()
                                        .border_color(if active {
                                            rgb(KRAFT)
                                        } else {
                                            rgb(0x3a3832)
                                        })
                                        .text_color(if active {
                                            rgb(CARBON)
                                        } else {
                                            rgb(MUTED_LIGHT)
                                        })
                                        .text_size(px(11.0))
                                        .font_weight(FontWeight::BOLD)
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
                                    .text_color(rgb(MUTED_LIGHT))
                                    .child(if self.tesseract_ready {
                                        "Local Tesseract OCR online (ind+eng)."
                                    } else {
                                        "Digital PDFs ready. Install Tesseract for scans."
                                    }),
                            ),
                    )
                    // 03 Armed Entity Keycaps (11)
                    .child(
                        div()
                            .pt(px(14.0))
                            .border_t_1()
                            .border_color(rgb(0x2f2d27))
                            .flex()
                            .flex_col()
                            .gap(px(9.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(rgb(VERMILION_BRIGHT))
                                            .child(format!(
                                                "03 / ARMED TARGETS ({}/11)",
                                                self.enabled_labels.len()
                                            )),
                                    )
                                    .child(
                                        div()
                                            .id("toggle-all-labels")
                                            .cursor_pointer()
                                            .text_size(px(10.5))
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(rgb(KRAFT))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                if this.enabled_labels.len() == ENTITY_LABELS.len()
                                                {
                                                    this.enabled_labels.clear();
                                                } else {
                                                    this.enabled_labels = ENTITY_LABELS
                                                        .iter()
                                                        .map(|s| (*s).to_string())
                                                        .collect();
                                                }
                                                cx.notify();
                                            }))
                                            .child("ALL / NONE"),
                                    ),
                            )
                            .child(div().flex().flex_wrap().gap(px(6.0)).children(
                                ENTITY_LABELS.into_iter().map(|lbl| {
                                    let on = self.enabled_labels.contains(lbl);
                                    div()
                                        .id(SharedString::from(format!("lbl-{lbl}")))
                                        .cursor_pointer()
                                        .px(px(8.0))
                                        .py(px(5.0))
                                        .bg(if on { rgb(CARBON) } else { rgb(CARBON_3) })
                                        .border_1()
                                        .border_color(if on {
                                            rgb(VERMILION)
                                        } else {
                                            rgb(0x33312b)
                                        })
                                        .border_b_2()
                                        .text_color(if on {
                                            rgb(KRAFT)
                                        } else {
                                            rgb(0x6e6a61)
                                        })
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
                    ),
            )
            // Bottom Hardware Spec Plate
            .child(
                div()
                    .bg(rgb(CARBON))
                    .border_1()
                    .border_color(rgb(0x3a3832))
                    .border_l_2()
                    .border_color(rgb(VERMILION))
                    .p(px(12.0))
                    .flex()
                    .flex_col()
                    .gap(px(3.0))
                    .text_size(px(10.5))
                    .text_color(rgb(MUTED_LIGHT))
                    .child(
                        div()
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(KRAFT))
                            .child("NUSATERRA · REDAKTA v0.2.3"),
                    )
                    .child("Weights: redakta-pdp-278m v2.2")
                    .child("Runtime: Pure Rust + GPUI + ORT")
                    .child("Network: Physically Offline"),
            )
    }

    fn render_pdf_desk(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let has_file = self.selected_pdf.is_some();
        let selected_title = self
            .selected_pdf
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .map(ToString::to_string)
            .unwrap_or_else(|| "Drop a PDF onto the censor's desk".to_string());

        let selected_sub = self
            .selected_pdf
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| {
                "Digital surat dinas, lampiran SK, surat lamaran, or photocopied scans — nothing leaves this PC."
                    .to_string()
            });

        let can_run = has_file && self.engine_ready && !self.pdf_busy;

        let mut desk = div()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(px(16.0));

        if let Some(ref err) = self.engine_error {
            desk = desk.child(
                div()
                    .bg(rgb(0xfff1ef))
                    .border_2()
                    .border_color(rgb(VERMILION))
                    .text_color(rgb(VERMILION))
                    .p(px(14.0))
                    .text_size(px(12.5))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(format!(
                        "{} — If you opened Redakta.exe directly inside a .zip archive, right-click the .zip -> Extract All first so the `resources/` folder stays next to Redakta.exe.",
                        err
                    )),
            );
        }

        // Tactile Archival Folder Drop Sheet
        desk = desk.child(
            div()
                .id("pdf-dropzone")
                .bg(rgb(CHALK))
                .border_2()
                .border_color(if has_file { rgb(VERMILION) } else { rgb(CARBON) })
                .p(px(26.0))
                .flex()
                .flex_col()
                .gap(px(16.0))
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
                // Folder header row + Vermilion Stamp
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .pb(px(12.0))
                        .border_b_1()
                        .border_color(rgb(0xd4ccbc))
                        .child(
                            div()
                                .px(px(10.0))
                                .py(px(4.0))
                                .bg(rgb(CARBON))
                                .text_color(rgb(KRAFT))
                                .text_size(px(10.5))
                                .font_weight(FontWeight::BOLD)
                                .child(if has_file {
                                    "DOCUMENT LOADED ON DESK"
                                } else {
                                    "MAP ARSIP · READY FOR PDF"
                                }),
                        )
                        .child(
                            div()
                                .px(px(9.0))
                                .py(px(3.0))
                                .border_2()
                                .border_color(rgb(VERMILION))
                                .text_color(rgb(VERMILION))
                                .text_size(px(10.0))
                                .font_weight(FontWeight::EXTRA_BOLD)
                                .child("100% LOKAL · TANPA CLOUD"),
                        ),
                )
                // Center drop callout
                .child(
                    div()
                        .py(px(16.0))
                        .px(px(18.0))
                        .bg(rgb(KRAFT))
                        .border_1()
                        .border_dashed()
                        .border_color(rgb(INK_3))
                        .flex()
                        .flex_col()
                        .items_center()
                        .gap(px(8.0))
                        .child(
                            div()
                                .text_size(px(21.0))
                                .font_weight(FontWeight::EXTRA_BOLD)
                                .text_color(rgb(CARBON))
                                .child(selected_title),
                        )
                        .child(
                            div()
                                .text_size(px(12.5))
                                .text_color(rgb(INK_2))
                                .child(selected_sub),
                        )
                        .child(
                            div()
                                .mt(px(12.0))
                                .flex()
                                .gap(px(12.0))
                                .child(
                                    div()
                                        .id("btn-pick-pdf")
                                        .cursor_pointer()
                                        .px(px(18.0))
                                        .py(px(10.0))
                                        .bg(rgb(CHALK))
                                        .border_2()
                                        .border_color(rgb(CARBON))
                                        .text_color(rgb(CARBON))
                                        .text_size(px(12.5))
                                        .font_weight(FontWeight::BOLD)
                                        .on_click(cx.listener(|this, _, _, cx| this.pick_pdf(cx)))
                                        .child("CHOOSE PDF..."),
                                )
                                .child(
                                    div()
                                        .id("btn-run-pdf")
                                        .cursor(if can_run {
                                            CursorStyle::PointingHand
                                        } else {
                                            CursorStyle::Arrow
                                        })
                                        .px(px(22.0))
                                        .py(px(10.0))
                                        .bg(if can_run {
                                            rgb(VERMILION)
                                        } else {
                                            rgb(0xc8c0b2)
                                        })
                                        .border_2()
                                        .border_color(if can_run {
                                            rgb(CARBON)
                                        } else {
                                            rgb(0xa8a092)
                                        })
                                        .text_color(if can_run {
                                            rgb(0xffffff)
                                        } else {
                                            rgb(0x6e6a61)
                                        })
                                        .text_size(px(12.5))
                                        .font_weight(FontWeight::EXTRA_BOLD)
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            if can_run {
                                                this.run_pdf_redaction(cx);
                                            }
                                        }))
                                        .child(if self.pdf_busy {
                                            "BURNING REDACTIONS..."
                                        } else {
                                            "BURN & REDACT PDF"
                                        }),
                                ),
                        ),
                ),
        );

        if let Some(ref err) = self.pdf_error {
            desk = desk.child(
                div()
                    .bg(rgb(0xfff1ef))
                    .border_2()
                    .border_color(rgb(VERMILION))
                    .text_color(rgb(VERMILION))
                    .p(px(12.0))
                    .text_size(px(13.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(format!("Error: {}", err)),
            );
        }

        if let Some(ref report) = self.pdf_report {
            let out_pdf_path = report.output_pdf.clone();
            let breakdown = report.counts_by_label.clone();

            desk = desk
                // Bold Carbon Stamp Result Ribbon
                .child(
                    div()
                        .bg(rgb(CARBON))
                        .border_2()
                        .border_color(rgb(CARBON))
                        .p(px(16.0))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(16.0))
                        .child(
                            div()
                                .flex()
                                .gap(px(26.0))
                                .child(dark_stat(
                                    report.total_redactions.to_string(),
                                    "SPANS BURNED",
                                    true,
                                ))
                                .child(dark_stat(report.pages.to_string(), "PAGES", false))
                                .child(dark_stat(
                                    format!("{:.0} ms", report.elapsed_ms),
                                    "OFFLINE TIME",
                                    false,
                                ))
                                .child(dark_stat("0 B".to_string(), "TEXT LAYER LEFT", true)),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(8.0))
                                .child(
                                    div()
                                        .id("btn-open-pdf")
                                        .cursor_pointer()
                                        .px(px(14.0))
                                        .py(px(8.0))
                                        .bg(rgb(CHALK))
                                        .text_color(rgb(CARBON))
                                        .text_size(px(11.5))
                                        .font_weight(FontWeight::BOLD)
                                        .on_click(move |_, _, _| {
                                            let _ = open::that(&out_pdf_path);
                                        })
                                        .child("OPEN PDF"),
                                )
                                .child(
                                    div()
                                        .id("btn-save-audit")
                                        .cursor_pointer()
                                        .px(px(14.0))
                                        .py(px(8.0))
                                        .bg(rgb(VERMILION))
                                        .text_color(rgb(0xffffff))
                                        .text_size(px(11.5))
                                        .font_weight(FontWeight::BOLD)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.save_audit_json(cx)
                                        }))
                                        .child("SAVE AUDIT JSON"),
                                ),
                        ),
                )
                .child(
                    div()
                        .bg(rgb(KRAFT_2))
                        .border_1()
                        .border_color(rgb(CARBON))
                        .px(px(12.0))
                        .py(px(8.0))
                        .text_size(px(12.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(CARBON))
                        .child(format!("OUTPUT: {}", report.output_pdf)),
                );

            if let Some(ref notice) = self.audit_saved_notice {
                desk = desk.child(
                    div()
                        .text_size(px(12.0))
                        .text_color(rgb(FOREST))
                        .font_weight(FontWeight::BOLD)
                        .child(notice.clone()),
                );
            }

            if !breakdown.is_empty() {
                desk = desk.child(div().flex().flex_wrap().gap(px(6.0)).children(
                    breakdown.into_iter().map(|(lbl, cnt)| {
                        div()
                            .px(px(9.0))
                            .py(px(4.0))
                            .bg(rgb(CARBON))
                            .border_b_2()
                            .border_color(rgb(VERMILION))
                            .text_color(rgb(KRAFT))
                            .text_size(px(11.0))
                            .font_weight(FontWeight::BOLD)
                            .child(format!("{} × {}", lbl, cnt))
                    }),
                ));
            }

            if let (Some(before), Some(after)) = (&self.preview_before, &self.preview_after) {
                desk = desk.child(
                    div()
                        .flex()
                        .gap(px(16.0))
                        .child(preview_card("ORIGINAL · PAGE 1", false, Arc::clone(before)))
                        .child(preview_card(
                            "BURNED · REDAKTA v2.2",
                            true,
                            Arc::clone(after),
                        )),
                );
            }
        }

        desk
    }

    fn render_sandbox_desk(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let can_run = self.engine_ready && !self.text_busy;

        let mut panel = div()
            .flex_1()
            .min_w_0()
            .bg(rgb(CHALK))
            .border_2()
            .border_color(rgb(CARBON))
            .p(px(20.0))
            .flex()
            .flex_col()
            .gap(px(14.0))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .pb(px(10.0))
                    .border_b_1()
                    .border_color(rgb(0xd4ccbc))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .text_size(px(15.0))
                                    .font_weight(FontWeight::EXTRA_BOLD)
                                    .text_color(rgb(CARBON))
                                    .child("INSTANT OFFLINE TEXT SANDBOX"),
                            )
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .text_color(rgb(INK_3))
                                    .child("Test any Indonesian letter, CV, or form snippet directly on CPU."),
                            ),
                    )
                    .child(
                        div()
                            .id("btn-run-sandbox")
                            .cursor(if can_run {
                                CursorStyle::PointingHand
                            } else {
                                CursorStyle::Arrow
                            })
                            .px(px(18.0))
                            .py(px(9.0))
                            .bg(if can_run {
                                rgb(VERMILION)
                            } else {
                                rgb(0xc8c0b2)
                            })
                            .border_2()
                            .border_color(rgb(CARBON))
                            .text_color(rgb(0xffffff))
                            .text_size(px(12.0))
                            .font_weight(FontWeight::EXTRA_BOLD)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if can_run {
                                    this.run_text_sandbox(cx);
                                }
                            }))
                            .child(if self.text_busy {
                                "RUNNING ONNX..."
                            } else {
                                "DETECT & REDACT"
                            }),
                    ),
            )
            .child(Textarea::new(&self.textarea).h(px(210.0)));

        if let Some(ref err) = self.text_error {
            panel = panel.child(
                div()
                    .text_color(rgb(VERMILION))
                    .text_size(px(12.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(format!("Error: {}", err)),
            );
        }

        if let Some(ms) = self.text_elapsed_ms {
            panel = panel
                .child(
                    div()
                        .px(px(12.0))
                        .py(px(7.0))
                        .bg(rgb(CARBON))
                        .text_color(rgb(KRAFT))
                        .text_size(px(12.0))
                        .font_weight(FontWeight::BOLD)
                        .child(format!(
                            "DETECTED {} UU PDP SPANS IN {:.1} MS ON CPU · ZERO CLOUD",
                            self.text_spans.len(),
                            ms
                        )),
                )
                .child(div().flex().flex_wrap().gap(px(6.0)).children(
                    self.text_spans.iter().map(|sp| {
                        div()
                            .px(px(9.0))
                            .py(px(4.0))
                            .bg(rgb(CARBON))
                            .border_b_2()
                            .border_color(rgb(VERMILION))
                            .text_color(rgb(KRAFT))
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
                        .bg(rgb(KRAFT))
                        .border_1()
                        .border_color(rgb(CARBON))
                        .p(px(14.0))
                        .text_size(px(13.0))
                        .text_color(rgb(CARBON))
                        .child(self.text_redacted.clone()),
                );
        }

        panel
    }
}

fn dark_stat(val: String, label: &'static str, hot: bool) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .child(
            div()
                .text_size(px(22.0))
                .font_weight(FontWeight::EXTRA_BOLD)
                .text_color(if hot {
                    rgb(VERMILION_BRIGHT)
                } else {
                    rgb(KRAFT)
                })
                .child(val),
        )
        .child(
            div()
                .text_size(px(10.0))
                .font_weight(FontWeight::BOLD)
                .text_color(rgb(MUTED_LIGHT))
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
        .bg(rgb(CHALK))
        .border_2()
        .border_color(rgb(CARBON))
        .overflow_hidden()
        .flex()
        .flex_col()
        .child(
            div()
                .px(px(12.0))
                .py(px(8.0))
                .bg(if is_after {
                    rgb(VERMILION)
                } else {
                    rgb(CARBON)
                })
                .text_color(rgb(0xffffff))
                .text_size(px(11.0))
                .font_weight(FontWeight::EXTRA_BOLD)
                .child(title),
        )
        .child(
            div()
                .p(px(10.0))
                .bg(rgb(KRAFT_2))
                .flex()
                .justify_center()
                .child(img(image).w_full().max_h(px(460.0)).object_fit(ObjectFit::Contain)),
        )
}

impl Render for RedaktaApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .bg(rgb(KRAFT))
            .text_color(rgb(CARBON))
            .flex()
            .flex_col()
            .child(self.render_command_bar(cx))
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .child(self.render_instrument_rail(cx))
                    .child(
                        div()
                            .id("desk-scroll")
                            .flex_1()
                            .h_full()
                            .overflow_y_scroll()
                            .p(px(22.0))
                            .child(match self.active_tab {
                                ActiveTab::Pdf => self.render_pdf_desk(cx).into_any_element(),
                                ActiveTab::Sandbox => {
                                    self.render_sandbox_desk(cx).into_any_element()
                                }
                            }),
                    ),
            )
    }
}

fn main() {
    gpui_kit::application().run(|cx| {
        gpui_kit::init(cx);
        let bounds = Bounds::centered(None, size(px(1220.0), px(810.0)), cx);
        cx.spawn(async move |cx| {
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("Redakta by NusaTerra — Offline UU PDP Censor Instrument".into()),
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
