const invoke = window.__TAURI__?.core?.invoke;
const dialog = window.__TAURI__?.dialog;

const LABELS = [
  "NAMA", "NIK", "NO_KK", "NIP", "NPWP",
  "PASPOR", "TTL", "ALAMAT", "NO_HP", "EMAIL", "REKENING"
];

const enabledLabels = new Set(LABELS);
let selectedPdfPath = null;
let lastReport = null;

const $ = (id) => document.getElementById(id);

function renderLabelChips() {
  const wrap = $("label-chips");
  wrap.innerHTML = "";
  for (const lbl of LABELS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip" + (enabledLabels.has(lbl) ? " on" : "");
    btn.textContent = lbl;
    btn.onclick = () => {
      if (enabledLabels.has(lbl)) enabledLabels.delete(lbl);
      else enabledLabels.add(lbl);
      renderLabelChips();
    };
    wrap.appendChild(btn);
  }
}

$("toggle-all-btn").onclick = () => {
  if (enabledLabels.size === LABELS.length) enabledLabels.clear();
  else LABELS.forEach((l) => enabledLabels.add(l));
  renderLabelChips();
};

$("min-score").oninput = (e) => {
  $("min-score-val").textContent = Number(e.target.value).toFixed(2);
};

// Tabs
document.querySelectorAll(".tab").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $("panel-" + btn.dataset.tab).classList.add("active");
  };
});

async function initEngine() {
  renderLabelChips();
  if (!invoke) {
    $("status-badge").textContent = "Preview Mode (run via Tauri)";
    return;
  }
  try {
    const st = await invoke("get_engine_status");
    const badge = $("status-badge");
    if (st.ready) {
      badge.className = "pill pill-ready";
      badge.textContent = "Engine Ready · 265 MB INT8 ONNX";
    } else {
      badge.className = "pill pill-error";
      badge.textContent = "Model Error: " + (st.error || "not found");
    }
    $("ocr-status").textContent = st.tesseract_ready
      ? "Local Tesseract OCR detected (scanned PDFs ready)."
      : "Tesseract not found in PATH — digital PDFs still work natively.";
  } catch (err) {
    $("status-badge").className = "pill pill-error";
    $("status-badge").textContent = "Init failed: " + err;
  }
}

function setSelectedFile(path) {
  selectedPdfPath = path;
  const name = path.split(/[\\/]/).pop();
  $("selected-file-title").textContent = name;
  $("selected-file-path").textContent = path;
  $("run-pdf-btn").disabled = false;
  $("pdf-error").classList.add("hidden");
}

$("pick-pdf-btn").onclick = async () => {
  if (!dialog) return;
  const chosen = await dialog.open({
    multiple: false,
    filters: [{ name: "PDF Documents", extensions: ["pdf"] }],
  });
  if (typeof chosen === "string") setSelectedFile(chosen);
};

// Native Tauri drag-and-drop file event
if (window.__TAURI__?.webview?.getCurrentWebview) {
  window.__TAURI__.webview.getCurrentWebview().onDragDropEvent((event) => {
    const dz = $("dropzone");
    if (event.payload.type === "over") {
      dz.classList.add("dragover");
    } else if (event.payload.type === "drop") {
      dz.classList.remove("dragover");
      const pdf = (event.payload.paths || []).find((p) => p.toLowerCase().endsWith(".pdf"));
      if (pdf) setSelectedFile(pdf);
    } else {
      dz.classList.remove("dragover");
    }
  });
}

$("run-pdf-btn").onclick = async () => {
  if (!selectedPdfPath || !invoke) return;
  $("pdf-error").classList.add("hidden");
  $("pdf-result").classList.add("hidden");
  $("pdf-progress").classList.remove("hidden");
  $("run-pdf-btn").disabled = true;

  try {
    const report = await invoke("redact_pdf_cmd", {
      req: {
        input_pdf: selectedPdfPath,
        output_pdf: null,
        min_score: Number($("min-score").value),
        ocr_mode: $("ocr-mode").value,
        enabled_labels: Array.from(enabledLabels),
        include_raw_in_audit: false,
      },
    });
    lastReport = report;
    $("res-total").textContent = report.total_redactions;
    $("res-pages").textContent = report.pages;
    $("res-time").textContent = `${Math.round(report.elapsed_ms)} ms`;
    $("res-out-path").textContent = report.output_pdf;

    const bd = $("res-breakdown");
    bd.innerHTML = "";
    for (const [k, v] of Object.entries(report.counts_by_label || {})) {
      const el = document.createElement("div");
      el.className = "badge-count";
      el.innerHTML = `${k}<span>${v}</span>`;
      bd.appendChild(el);
    }

    if (report.preview_before_b64) {
      $("preview-before").src = "data:image/png;base64," + report.preview_before_b64;
    }
    if (report.preview_after_b64) {
      $("preview-after").src = "data:image/png;base64," + report.preview_after_b64;
    }
    $("pdf-result").classList.remove("hidden");
  } catch (err) {
    $("pdf-error").textContent = String(err);
    $("pdf-error").classList.remove("hidden");
  } finally {
    $("pdf-progress").classList.add("hidden");
    $("run-pdf-btn").disabled = false;
  }
};

$("export-audit-btn").onclick = async () => {
  if (!lastReport || !dialog || !invoke) return;
  const dest = await dialog.save({
    defaultPath: lastReport.output_pdf.replace(/\.pdf$/i, "_AUDIT.json"),
    filters: [{ name: "JSON Audit Log", extensions: ["json"] }],
  });
  if (!dest) return;
  const clean = { ...lastReport };
  delete clean.preview_before_b64;
  delete clean.preview_after_b64;
  await invoke("save_audit_json", { path: dest, content: JSON.stringify(clean, null, 2) });
};

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

$("run-text-btn").onclick = async () => {
  if (!invoke) return;
  const text = $("sample-text").value;
  $("run-text-btn").disabled = true;
  try {
    const res = await invoke("predict_text_cmd", {
      req: {
        text,
        min_score: Number($("min-score").value),
        enabled_labels: Array.from(enabledLabels),
      },
    });
    $("text-redacted").textContent = res.redacted_text;

    // Decode UTF-8 byte offsets safely using TextEncoder/TextDecoder
    const bytes = new TextEncoder().encode(text);
    const dec = new TextDecoder();
    let html = "";
    let cursor = 0;
    for (const sp of res.spans) {
      if (sp.start >= cursor && sp.end <= bytes.length) {
        html += escapeHtml(dec.decode(bytes.slice(cursor, sp.start)));
        const piece = dec.decode(bytes.slice(sp.start, sp.end));
        html += `<span class="hl-span">${escapeHtml(piece)}<span class="hl-tag">${sp.label} ${(sp.score * 100).toFixed(0)}%</span></span>`;
        cursor = sp.end;
      }
    }
    html += escapeHtml(dec.decode(bytes.slice(cursor)));
    $("text-highlighted").innerHTML = html;
    $("text-meta").textContent = `Detected ${res.spans.length} UU PDP entities in ${res.elapsed_ms.toFixed(1)} ms on CPU (zero cloud).`;
  } catch (err) {
    $("text-meta").textContent = "Error: " + err;
  } finally {
    $("run-text-btn").disabled = false;
  }
};

initEngine();
