---
language:
  - id
  - en
license: mit
library_name: transformers
pipeline_tag: token-classification
base_model: FacebookAI/xlm-roberta-base
tags:
  - pii
  - pii-detection
  - redaction
  - uu-pdp
  - indonesia
  - indonesian
  - ner
  - token-classification
  - onnx
  - int8
  - air-gapped
  - privacy
  - nusaterra
  - redakta
metrics:
  - f1
  - precision
  - recall
model-index:
  - name: Redakta PDP 278M (v2.1)
    results:
      - task:
          type: token-classification
          name: Indonesian UU PDP PII Detection
        dataset:
          name: UU PDP 15-Genre Adversarial Test Set (150 Matched / 750 Full)
          type: synthetic-indonesian-admin
        metrics:
          - name: Strict Span F1 (150 Matched)
            type: f1
            value: 99.73
          - name: Strict Span F1 (750 Full Unseen)
            type: f1
            value: 99.56
          - name: PII Leakage Rate (<70% coverage, 150 Matched)
            type: custom
            value: 0.00
          - name: Public Distractor FPR (150 Matched)
            type: custom
            value: 0.44
      - task:
          type: token-classification
          name: Real Indonesian Prose Person NER (Cross-Domain)
        dataset:
          name: IndoNLU NERGRIT Test
          type: indonlu-nergrit
        metrics:
          - name: Strict PER F1
            type: f1
            value: 81.60
      - task:
          type: token-classification
          name: Real Indonesian Wikipedia Person NER (Cross-Domain)
        dataset:
          name: WikiANN-id Test
          type: wikiann
        metrics:
          - name: Strict PER F1
            type: f1
            value: 82.59
---

# Redakta PDP 278M (`nusaterra/redakta-pdp-278m`)

**Redakta** by **NusaTerra** is an air-gapped **Indonesian UU PDP (UU No. 27 Tahun 2022)** PII detection and document redaction specialist (`xlm-roberta-base`, 277M parameters), available in both **PyTorch `safetensors` (530 MB)** and **zero-PyTorch INT8 ONNX (`onnx/model_int8.onnx`, 265 MB)**.

- **Website & Offline Desktop App (Windows / macOS / Linux):** [https://redakta.nusaterra.site](https://redakta.nusaterra.site) ([NusaTerra](https://nusaterra.site))
- **Authors:** M. Dedi Irawan & Rivaldo Harviansyah (NusaTerra)
- **License:** MIT

## Why Redakta?

Under Indonesia's Personal Data Protection Law (*UU No. 27 Tahun 2022*, UU PDP), ministries, hospitals, schools, and enterprises cannot send citizen PDFs containing `NIK`, `No. KK`, `NIP`, `NPWP`, passports, home addresses, or bank accounts to external cloud LLM APIs.

**Redakta (`277M`, `265 MB` INT8 ONNX)** runs **100% offline on a plain laptop CPU** at **`102.2 ms/doc` (`587 docs/min`)** — **no GPU, no internet, ~700–800 MB RAM** — while beating 2-shot `Qwen2.5-7B`, 53x-larger 2-shot `Qwen2.5-14B`, and even a **QLoRA fine-tuned `Qwen2.5-7B`** running on a Tesla T4 GPU (**211x faster**).

## 11 Supported UU PDP Entity Classes (BIO)

| Label | Description | Examples |
|---|---|---|
| `NAMA` | Citizen / personal full names (including titles) | `Dr. Hj. Siti Aminah, M.Si.` |
| `NIK` | 16-digit Indonesian National ID (KTP) | `3174051204850002` |
| `NO_KK` | 16-digit Family Card number | `3273012405090011` |
| `NIP` | 18-digit Civil Servant ID | `19850412 201001 1 004` |
| `NPWP` | Indonesian Tax ID (15/16-digit) | `09.254.294.3-407.000` |
| `PASPOR` | Indonesian passport number | `X1234567`, `C4829104` |
| `TTL` | Place & date of birth (*Tempat, Tanggal Lahir*) | `Surakarta, 18 September 1987` |
| `ALAMAT` | Residential home address (distinguished from hero streets & public buildings) | `Jl. Melati No. 12 RT 03/RW 04` |
| `NO_HP` | Personal phone / WhatsApp number | `0812-3456-7890`, `+62 813...` |
| `EMAIL` | Personal email address | `budi.santoso@gmail.com` |
| `REKENING` | Personal bank account number | `137-00-0987654-3` |

### Hard-Negative Distractors Preserved (`0.0%`–`0.44%` FPR)

Redakta is explicitly trained **not** to destroy legitimate public/administrative content:
- Official letter signing dates (`Surabaya, 14 April 2026`) vs. citizen `TTL` (`0.00%` FPR)
- 16-digit DIPA & 18-digit SP2D/APBD budget codes (`0.00%` FPR)
- Statute and letter numbers (`UU No. 27 Tahun 2022`, `460/1084/DINSOS/2026`) (`0.00%` FPR)
- Public hospitals, ministries, universities (`RSUD Dr. Soetomo`, `Universitas Diponegoro`) (`0.00%` FPR)
- Hero street names in official headers (`Jl. Jenderal Sudirman Kav. 52`)

## Benchmark Results

### 1. Matched 150-Doc Stratified Unseen UU PDP Test Set (14-Model Showdown)

| Model | Params | Hardware | Strict Span F1 | PII Leakage (`<70%` cov) | Public Distractor FPR | Latency (ms/doc) |
|---|---:|---|---:|---:|---:|---:|
| Stock Indo-NER (`cahya/bert-base-indonesian-NER`) | 124M | Offline CPU | 10.8% | 80.1% | 22.8% | 208.1 ms |
| `0xcynyx/ner-pii-indonesian-mini` (OSS) | 11M | Offline CPU | 12.1% | 18.9% | 87.0% | 180.5 ms |
| Regex Engine (11 Indonesian UU PDP rules) | 0 | Offline CPU | 68.5% | 38.6% | 31.8% | 0.2 ms |
| Stock NER + Regex Hybrid | 124M | Offline CPU | 65.3% | 24.5% | 33.6% | 208.3 ms |
| `Qwen2.5-7B-Instruct` (2-shot, 4-bit NF4) | 7,616M | T4 GPU | 94.2% | 8.4% | 0.1% | 12,716.5 ms |
| `Qwen2.5-14B-Instruct` (2-shot, 4-bit NF4, 53x larger) | 14,770M | T4 GPU | 93.9% | 10.8% | 0.0% | 22,719.5 ms |
| `Qwen2.5-7B-Instruct` + QLoRA Fine-Tuned (4-bit) | 7,616M | T4 GPU | 98.1% | 1.5% | 1.9% | 21,533.3 ms |
| `IndoBERT-base` (uncased) | 124M | T4 GPU | 92.6% | 0.2% | 8.4% | 13.0 ms |
| `Distil-mBERT` (cased, 6L) | 135M | T4 GPU | 93.8% | 0.6% | 6.7% | 7.2 ms |
| `XLM-RoBERTa-large` (cased) | 560M | T4 GPU | 99.4% | 0.0% | 0.0% | 23.5 ms |
| **`Redakta PDP 278M INT8 ONNX` (v2.1 Joint)** | **277M** | **Offline CPU** | **99.73%** | **0.00%** | **0.44%** | **102.2 ms** |

On the full **750 unseen test documents** (15 genres including 4 unseen templates, 25% OCR noise): **99.56% Strict Span F1**, **0.03% leakage (`<70%` cov)**, **0.74% distractor FPR**.

![14-Model David vs Goliath Showdown](charts/05_v2_full_showdown.png)

### 2. Real Non-Synthetic Indonesian Prose & External Third-Party Benchmark (Zero-Shot)

| Model | Real Indonesian News (`NERGRIT` PER F1) | Real Wikipedia (`WikiANN-id` PER F1) | `WikiANN-id` Public ORG FPR | UU PDP 750-Doc F1 |
|---|---:|---:|---:|---:|
| `0xcynyx/ner-pii-indonesian-mini` (OSS) | 47.3% | 45.3% | 50.8% | 12.6% |
| Stock Indo-NER (`cahya`, news/wiki trained) | 73.8% | 60.5% | 6.1% | 10.6% |
| `Redakta v2.1` INT8 ONNX | 81.6% | 82.6% | 6.4% | 99.56% |
| **`Redakta v2.2` INT8 ONNX (Current)** | **83.4%** | **82.6%** | **4.7%** | **99.67%** |

### 3. Strictly Held-Out External Benchmark: `AIbnuHibban/indopii-bench` (Zero-Shot, 480 Docs × 16 Genres)

Evaluated strictly zero-shot (zero rows from `IndoPII-Bench` used in training) across all overlapping UU PDP classes (`>=70%` span coverage):

| Version | Overall Any-PII Recall | Exact-Label Recall | `NAMA` | `EMAIL` | `NO_KK` | `REKENING` | `NPWP` | `ALAMAT` | `TTL` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Redakta v2.1` | 83.2% | 78.7% | 90.8% | 98.9% | 66.7% | 59.0% | 83.3% | 62.3% | 55.6% |
| **`Redakta v2.2`** | **89.0%** | **85.0%** | **94.0%** | **100.0%** | **100.0%** | **94.9%** | **94.4%** | **72.5%** | **67.5%** |

On `IndoPII-Bench` `real-test` (450 real Indonesian news/Wikipedia/review sentences), `Redakta v2.2` achieves **93.7% `NAMA` recall** zero-shot.

![Closing the Synthetic-to-Real Domain Gap](charts/08_real_indonesian_crossdomain.png)

## Quick Start

### Option A: Offline Desktop App (No Code)

Download the all-in-one offline **Redakta** desktop app (Windows, macOS, Linux — model bundled inside, zero internet required) from **[redakta.nusaterra.site](https://redakta.nusaterra.site)**.

### Option B: Python (`transformers`)

```python
from transformers import pipeline

ner = pipeline(
    "token-classification",
    model="nusaterra/redakta-pdp-278m",
    aggregation_strategy="simple",
)

text = (
    "Yang bertanda tangan di bawah ini, Budi Santoso (NIK 3174051204850002), "
    "lahir di Surakarta, 18 September 1987, beralamat di Jl. Melati No. 12 RT 03/RW 04. "
    "Ditetapkan di Surabaya, 14 April 2026 berdasarkan DIPA 023.01.2.419283/2026."
)

for ent in ner(text):
    print(f"{ent['entity_group']:10s} | {ent['score']:.3f} | {ent['word']}")
```

### Option C: Zero-PyTorch INT8 ONNX (`onnxruntime` + `tokenizers`)

Download `onnx/model_int8.onnx` (265 MB) and `onnx/tokenizer.json` (17 MB) for lightweight CPU deployment (~700–800 MB RAM, no PyTorch, no GPU):

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

model_path = hf_hub_download("nusaterra/redakta-pdp-278m", "onnx/model_int8.onnx")
tok_path = hf_hub_download("nusaterra/redakta-pdp-278m", "onnx/tokenizer.json")

tok = Tokenizer.from_file(tok_path)
sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

enc = tok.encode("Nama: Budi Santoso, NIK: 3174051204850002")
logits = sess.run(
    ["logits"],
    {
        "input_ids": np.array([enc.ids], dtype=np.int64),
        "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
    },
)[0]
```

## Hardware Requirements (INT8 ONNX)

- **GPU:** None required (CPU-only)
- **RAM:** 2 GB minimum (4 GB recommended for scanned PDF OCR + desktop UI)
- **CPU:** Any 64-bit x86_64 or ARM64 CPU (2–4 cores recommended)
- **Disk:** ~282 MB for model + tokenizer

## Training Data & Privacy Notice

- All UU PDP training, validation, and test documents (`10,800` synthetic documents across 15 administrative genres + bare-cell tables) are **100% synthetic** and contain **zero real citizen PII**.
- Public academic Indonesian NER splits (`IndoNLU NERGRIT` and `WikiANN-id`, with `2,450` overlapping stubs programmatically scrubbed to prevent train/test leakage) were jointly mixed strictly for non-PII person-name generalization on real Indonesian prose.

## Citation

```bibtex
@misc{irawan2026redakta,
  title  = {Small Specialists Beat Fine-Tuned 7B and 14B LLMs for Air-Gapped Indonesian UU PDP Document Redaction},
  author = {Irawan, M. Dedi and Harviansyah, Rivaldo},
  year   = {2026},
  note   = {Redakta (NusaTerra) — Open-source offline PDF/OCR redaction toolkit and benchmark for Indonesian UU No. 27 Tahun 2022 (UU PDP)}
}
```
