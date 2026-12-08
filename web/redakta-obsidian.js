// Interactive Hero GPUI Workbench Preview
(function () {
  let mode = "review";
  const armed = new Set(["0", "1", "2", "3", "4"]);
  const btnReview = document.getElementById("mode-review");
  const btnBurned = document.getElementById("mode-burned");
  const burnBtn = document.getElementById("wb-burn-btn");
  const inspCount = document.getElementById("insp-count");

  function sync() {
    if (!btnReview || !btnBurned || !burnBtn || !inspCount) return;
    btnReview.classList.toggle("active", mode === "review");
    btnBurned.classList.toggle("active", mode === "burned");
    inspCount.textContent = armed.size + " / 5 armed";
    burnBtn.textContent =
      mode === "burned"
        ? "Burned (" + armed.size + " applied)"
        : "Burn & Export (" + armed.size + ")";

    document.querySelectorAll(".pii-token").forEach((el) => {
      const id = el.dataset.id;
      const isOn = armed.has(id);
      el.classList.toggle("review", mode === "review");
      el.classList.toggle("burned", mode === "burned");
      el.classList.toggle("armed", isOn);
      el.classList.toggle("off", !isOn);
    });

    document.querySelectorAll(".finding-row").forEach((row) => {
      row.classList.toggle("off", !armed.has(row.dataset.id));
    });
  }

  if (btnReview) btnReview.addEventListener("click", () => { mode = "review"; sync(); });
  if (btnBurned) btnBurned.addEventListener("click", () => { mode = "burned"; sync(); });
  if (burnBtn) burnBtn.addEventListener("click", () => {
    mode = mode === "burned" ? "review" : "burned";
    sync();
  });

  document.querySelectorAll(".finding-row").forEach((row) => {
    row.addEventListener("click", () => {
      const id = row.dataset.id;
      if (armed.has(id)) armed.delete(id);
      else armed.add(id);
      sync();
    });
  });

  sync();
})();

// OS auto-detection for primary download button & card highlight
(function detectOS() {
  const ua = navigator.userAgent.toLowerCase();
  let os = "windows";
  let label = "Windows (.exe)";
  if (ua.includes("mac")) { os = "macos"; label = "macOS (.dmg)"; }
  else if (ua.includes("linux")) { os = "linux"; label = "Linux (.tar.gz)"; }

  const primary = document.getElementById("primary-dl-btn");
  if (primary) {
    primary.textContent = `Download for ${label} →`;
  }
  const card = document.querySelector(`.dl-card[data-os="${os}"]`);
  if (card) card.classList.add("featured");
})();

// Interactive Before / After comparison slider
const range = document.getElementById("compare-range");
const afterLayer = document.getElementById("compare-after");
const divider = document.getElementById("compare-divider");

function updateSplit(pct) {
  if (!afterLayer || !divider) return;
  afterLayer.style.clipPath = `inset(0 0 0 ${pct}%)`;
  divider.style.left = `${pct}%`;
}

if (range) {
  range.addEventListener("input", (e) => updateSplit(e.target.value));
  updateSplit(range.value);
}

// Switch between Digital PDF and Photocopied Scanned PDF proof
const PROOF_DATA = {
  digital: {
    before: "assets/digital-before.webp",
    after: "assets/digital-after.webp",
    title: "Surat Keterangan Verifikasi Bantuan (Digital PDF)",
    desc: "All 19 citizen PII spans (NIK, No. KK, NAMA, TTL, residential address, phone, email, bank account) are scanned, reviewed, and permanently burned in ~0.8 seconds on a plain laptop CPU.",
  },
  scanned: {
    before: "assets/scanned-before.webp",
    after: "assets/scanned-after.webp",
    title: "Photocopied & Rubber-Stamped Scan (Zero Text Layer, Bundled OCR)",
    desc: "Auto-detected as an image-only scan: Redakta runs bundled Indonesian Tesseract OCR + 265 MB INT8 ONNX and burns redaction bars directly into raster pixels — 0/19 PII leaked, 9/9 public items intact.",
  },
};

document.querySelectorAll("#proof-tabs button").forEach((btn) => {
  btn.addEventListener("click", () => {
    const key = btn.dataset.proof;
    const item = PROOF_DATA[key];
    if (!item) return;
    document.querySelectorAll("#proof-tabs button").forEach((b) => b.classList.toggle("active", b === btn));
    document.getElementById("img-before").src = item.before;
    document.getElementById("img-after").src = item.after;
    document.getElementById("proof-title").textContent = item.title;
    document.getElementById("proof-desc").textContent = item.desc;
  });
});

// Developer Bench code tabs
const CODE_SNIPPETS = {
  onnx: `# Zero-PyTorch CPU inference (~704 MB RAM, zero GPU, 102 ms/doc)
pip install onnxruntime tokenizers huggingface-hub numpy

import numpy as np, onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

model = hf_hub_download("nusaterra/redakta-pdp-278m", "onnx/model_int8.onnx")
tok_f = hf_hub_download("nusaterra/redakta-pdp-278m", "onnx/tokenizer.json")

tok = Tokenizer.from_file(tok_f)
sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])

enc = tok.encode("Nama: Siti Aminah, NIK: 3174051204850002, Alamat: Jl. Merdeka dalam no 77")
logits = sess.run(["logits"], {
    "input_ids": np.array([enc.ids], dtype=np.int64),
    "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
})[0]`,
  transformers: `# Hugging Face Transformers (PyTorch safetensors, MIT)
pip install transformers torch

from transformers import pipeline

redactor = pipeline(
    "token-classification",
    model="nusaterra/redakta-pdp-278m",
    aggregation_strategy="simple",
)

text = "Nama: Siti Aminah, NIK: 3174051204850002, DIPA 023.01.2.419283/2026"
for ent in redactor(text):
    print(ent["entity_group"], ent["word"], round(ent["score"], 3))`,
  cli: `# Air-gapped Rust CLI (bundled inside every Redakta release)
./redakta-cli input.pdf input_REDACTED.pdf ./resources/model \\
  --ocr auto \\
  --min-score 0.50 \\
  --audit input_audit.json

# Verify zero recoverable text remains in output PDF
pdftotext input_REDACTED.pdf - | wc -c   # -> 0`,
  bibtex: `@article{irawan2026redakta,
  title   = {Redakta: A 278M Air-Gapped Indonesian UU PDP PII Redactor Outperforming Fine-Tuned 7B LLMs},
  author  = {Irawan, M. Dedi and Harviansyah, Rivaldo},
  year    = {2026},
  note    = {NusaTerra Research. Weights: https://huggingface.co/nusaterra/redakta-pdp-278m}
}`,
};

const codePre = document.getElementById("code-pre");
const copyBtn = document.getElementById("copy-code-btn");
let activeTab = "onnx";

document.querySelectorAll(".code-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    activeTab = tab.dataset.tab;
    document.querySelectorAll(".code-tab").forEach((t) => t.classList.toggle("active", t === tab));
    if (codePre) codePre.textContent = CODE_SNIPPETS[activeTab];
  });
});

if (codePre) codePre.textContent = CODE_SNIPPETS.onnx;

if (copyBtn) {
  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(CODE_SNIPPETS[activeTab]);
      copyBtn.textContent = "Copied";
      setTimeout(() => { copyBtn.textContent = "Copy"; }, 1400);
    } catch (_) {}
  });
}
