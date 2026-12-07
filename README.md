# Redakta by NusaTerra

**Air-gapped Indonesian UU PDP (UU No. 27 Tahun 2022) PDF & OCR PII Redactor** built in **100% Pure Rust** (**GPUI** native desktop UI + ONNX Runtime INT8 + Hugging Face `tokenizers` + PDFium). Zero Electron, zero WebView, zero Python.

- **Website & Offline Installers:** [https://redakta.nusaterra.site](https://redakta.nusaterra.site) ([NusaTerra](https://nusaterra.site))
- **Open Model Weights (MIT):** [https://huggingface.co/nusaterra/redakta-pdp-278m](https://huggingface.co/nusaterra/redakta-pdp-278m)
- **Technical Preprint:** [`web/paper/redakta-uupdp-2026.pdf`](web/paper/redakta-uupdp-2026.pdf)

## Highlights

- **99.73% Strict Span F1 · 0.00% PII Leakage · 0.44% Distractor FPR** on the 150-doc matched unseen Indonesian administrative benchmark (beating 2-shot `Qwen2.5-7B`, 53x-larger 2-shot `Qwen2.5-14B`, and QLoRA fine-tuned `Qwen2.5-7B` on T4 GPU).
- **102.2 ms/doc on plain laptop CPU** — 211x faster than QLoRA-7B on GPU, with **zero GPU**, **zero cloud API**, and **zero Python** at runtime.
- **Forensic Pixel-Burn Redaction:** Permanently destroys original PII glyphs and document metadata on both native digital PDFs and photocopied image-only scans (`--ocr auto`).
- **All-in-One Offline Desktop App (~280 MB):** Bundles the 265 MB INT8 ONNX model, tokenizer, PDFium, and Indonesian OCR data directly inside the installer so casual users can unplug Wi-Fi before first launch.

## Repository Layout

- `crates/redakta-core/` — Pure Rust inference (`ort` + `tokenizers`), PDFium extraction, Tesseract TSV OCR, forensic pixel-burn, and `redakta-cli` binary.
- `crates/redakta-app/` — Pure Rust **GPUI** (`gpui-kit`) native desktop application (`Redakta`) wrapping `redakta-core`.
- `web/` — Release website deployed to `https://nusaterra.site` (Cloudflare Pages).
- `hf_card/` — Hugging Face Model Card for `nusaterra/redakta-pdp-278m`.
- `.github/workflows/release.yml` — Automated multi-OS release pipeline building bundled offline installers for Windows, macOS (ARM64 + x64), and Linux.

## Building Locally

```bash
# Build zero-Python Rust CLI
cargo build --release -p redakta-core

# Run on a digital or scanned PDF
./target/release/redakta-cli \
  input.pdf output_REDACTED.pdf ./app/src-tauri/resources/model \
  --ocr auto --min-score 0.50 --audit output_AUDIT.json
```

## Minimum Hardware Requirements

- **GPU:** None required (CPU-only)
- **RAM:** 2 GB minimum (4 GB recommended for desktop UI + scanned PDF OCR)
- **CPU:** Any 2–4 core 64-bit CPU (`x86_64` or `arm64`)
- **Disk:** ~1 GB free

## Authors & License

M. Dedi Irawan & Rivaldo Harviansyah (NusaTerra). Released under the **MIT License**.
