// Interactive Hero Redaction Shutter
const slipLines = document.getElementById("slip-lines");
const slipToggle = document.getElementById("slip-toggle");
const strikeWord = document.getElementById("strike-word");

function toggleHeroShutter() {
  if (!slipLines || !slipToggle) return;
  const armed = slipLines.classList.toggle("armed");
  slipToggle.textContent = armed ? "REVEAL RAW PII" : "SLAM REDACTION BAR";
}
if (slipToggle) slipToggle.addEventListener("click", toggleHeroShutter);
if (strikeWord) strikeWord.addEventListener("click", toggleHeroShutter);

// OS auto-detection for Download CTA
(function detectOS() {
  const ua = navigator.userAgent.toLowerCase();
  let os = "windows";
  let label = "Windows (.exe / .zip)";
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
    desc: "All 19 citizen PII spans (NIK, No. KK, NAMA, TTL, residential address, phone, email, bank account) are burned out in ~0.8 seconds on a plain laptop CPU.",
  },
  scanned: {
    before: "assets/scanned-before.webp",
    after: "assets/scanned-after.webp",
    title: "Photocopied & Rubber-Stamped Scan (Zero Text Layer, OCR)",
    desc: "Auto-detected as an image-only scan: Redakta runs local Indonesian Tesseract OCR + 265 MB INT8 ONNX and permanently burns redaction bars straight into the raster pixels — 0/19 PII leaked, 9/9 public items intact.",
  },
};

document.querySelectorAll("#proof .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#proof .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const d = PROOF_DATA[btn.dataset.mode];
    document.getElementById("img-before").src = d.before;
    document.getElementById("img-after").src = d.after;
    document.getElementById("proof-title").textContent = d.title;
    document.getElementById("proof-desc").textContent = d.desc;
  });
});

// Developer code snippets
const SNIPPETS = {
  onnx: `# Zero-PyTorch CPU inference (~700 MB RAM, zero GPU, 102 ms/doc)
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

  hf: `# Standard Hugging Face Transformers pipeline (530 MB safetensors, v2.2)
pip install transformers torch

from transformers import pipeline

ner = pipeline(
    "token-classification",
    model="nusaterra/redakta-pdp-278m",
    aggregation_strategy="simple",
)

text = (
    "Nama: Dr. Hj. Siti Aminah, M.Si., NIK: 3174051204850002, "
    "TTL: Bandung, 12 Mei 1995, Alamat: Jl. Merdeka dalam no 77. "
    "Ditetapkan di Jakarta, 20 Agustus 2014 (DIPA 023.01.2.419283/2026)."
)
for ent in ner(text):
    print(f"{ent['entity_group']:10s} | {ent['score']:.3f} | {ent['word']}")`,

  rust: `# Build & run the zero-Python Rust CLI on digital or scanned PDFs
git clone https://github.com/galohot/redakta.git
cd redakta && cargo build --release -p redakta-core

./target/release/redakta-cli \\
  surat_warga.pdf surat_warga_REDACTED.pdf ./resources/model \\
  --ocr auto --min-score 0.50 --audit surat_warga_AUDIT.json`,

  bib: `@misc{irawan2026redakta,
  title  = {Small Specialists Beat Fine-Tuned 7B and 14B LLMs for Air-Gapped Indonesian UU PDP Document Redaction},
  author = {Irawan, M. Dedi and Harviansyah, Rivaldo},
  year   = {2026},
  note   = {Redakta by NusaTerra — Open-source offline PDF/OCR redaction toolkit and benchmark for Indonesian UU No. 27 Tahun 2022 (UU PDP)},
  url    = {https://redakta.nusaterra.site}
}`,
};

const CODE_LABELS = {
  onnx: "SHELL · ZERO-PYTORCH INT8 ONNX (v2.2)",
  hf: "PYTHON · HUGGING FACE TRANSFORMERS (v2.2)",
  rust: "RUST · STANDALONE CLI (REDAKTA-CLI)",
  bib: "BIBTEX · NUSATERRA RESEARCH",
};

const codeBlock = document.getElementById("code-block");
const codeLabel = document.getElementById("code-label");
let activeSnippet = "onnx";
function renderCode(key) {
  activeSnippet = key;
  codeBlock.textContent = SNIPPETS[key];
  if (codeLabel) codeLabel.textContent = CODE_LABELS[key] || "CODE";
}
renderCode("onnx");

document.querySelectorAll("#code-tabs .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#code-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    renderCode(btn.dataset.code);
  });
});

document.getElementById("copy-code-btn").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(SNIPPETS[activeSnippet]);
    const b = document.getElementById("copy-code-btn");
    b.textContent = "COPIED";
    setTimeout(() => (b.textContent = "COPY"), 1500);
  } catch (_) {}
});
