//! Zero-PyTorch Rust ONNX Runtime INT8 BIO token-classification engine.

use crate::{DetectedSpan, BIO_LABELS};
use anyhow::Result;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use std::path::{Path, PathBuf};
use tokenizers::{Tokenizer, TruncationDirection, TruncationParams, TruncationStrategy};

pub struct RedaktaEngine {
    _env: ort::environment::Environment,
    session: Session,
    tokenizer: Tokenizer,
    model_path: PathBuf,
    has_token_type_ids: bool,
}

impl RedaktaEngine {
    pub fn load(model_dir: impl AsRef<Path>, intra_threads: usize) -> Result<Self> {
        let dir = model_dir.as_ref();
        let onnx_path = dir.join("model_int8.onnx");
        let tok_path = dir.join("tokenizer.json");

        if !onnx_path.exists() {
            anyhow::bail!("ONNX model not found at {}", onnx_path.display());
        }
        if !tok_path.exists() {
            anyhow::bail!("Tokenizer not found at {}", tok_path.display());
        }

        let mut tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer {}: {}", tok_path.display(), e))?;

        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: 512,
                stride: 128,
                strategy: TruncationStrategy::LongestFirst,
                direction: TruncationDirection::Right,
            }))
            .map_err(|e| anyhow::anyhow!("Failed to configure truncation: {}", e))?;
        tokenizer.with_padding(None);

        let threads = if intra_threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 8))
                .unwrap_or(4)
        } else {
            intra_threads
        };

        let env = ort::init()
            .with_name("redakta")
            .build()
            .map_err(|e| anyhow::anyhow!("Failed to initialize ONNX Runtime: {}", e))?;

        let session = Session::builder(&env)
            .map_err(|e| anyhow::anyhow!("Failed to create ONNX session builder: {}", e))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("Failed to set optimization level: {}", e))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("Failed to set intra-op threads: {}", e))?
            .commit_from_file(&onnx_path)
            .map_err(|e| anyhow::anyhow!("Failed to load ONNX model {}: {}", onnx_path.display(), e))?;

        let has_token_type_ids = session
            .inputs()
            .iter()
            .any(|inp| inp.name() == "token_type_ids");

        Ok(Self {
            _env: env,
            session,
            tokenizer,
            model_path: onnx_path,
            has_token_type_ids,
        })
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    /// Run sliding-window BIO inference on arbitrarily long text and bridge fragmented spans.
    pub fn predict_text(&mut self, text: &str) -> Result<Vec<DetectedSpan>> {
        if text.trim().is_empty() {
            return Ok(Vec::new());
        }

        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("Tokenization failed: {}", e))?;

        let mut all_spans = Vec::new();
        self.infer_encoding_chunk(text, &encoding, &mut all_spans)?;
        for overflow in encoding.get_overflowing() {
            self.infer_encoding_chunk(text, overflow, &mut all_spans)?;
        }

        let merged = merge_chunk_spans(all_spans);
        Ok(bridge_fragmented_spans(text, merged, 10))
    }

    fn infer_encoding_chunk(
        &mut self,
        text: &str,
        enc: &tokenizers::Encoding,
        out_spans: &mut Vec<DetectedSpan>,
    ) -> Result<()> {
        let ids_u32 = enc.get_ids();
        let seq_len = ids_u32.len();
        if seq_len == 0 {
            return Ok(());
        }

        let input_ids: Vec<i64> = ids_u32.iter().map(|&v| v as i64).collect();
        let attention_mask: Vec<i64> = enc
            .get_attention_mask()
            .iter()
            .map(|&v| v as i64)
            .collect();

        let id_tensor = Tensor::from_array(([1usize, seq_len], input_ids))?;
        let mask_tensor = Tensor::from_array(([1usize, seq_len], attention_mask))?;

        let outputs = if self.has_token_type_ids {
            let type_ids: Vec<i64> = enc.get_type_ids().iter().map(|&v| v as i64).collect();
            let type_tensor = Tensor::from_array(([1usize, seq_len], type_ids))?;
            self.session.run(ort::inputs![
                "input_ids" => id_tensor,
                "attention_mask" => mask_tensor,
                "token_type_ids" => type_tensor
            ])?
        } else {
            self.session.run(ort::inputs![
                "input_ids" => id_tensor,
                "attention_mask" => mask_tensor
            ])?
        };

        let (shape, logits) = outputs["logits"].try_extract_tensor::<f32>()?;
        if shape.len() != 3 {
            anyhow::bail!("Unexpected logits rank: {:?}", shape);
        }
        let n_tokens = shape[1] as usize;
        let n_classes = shape[2] as usize;

        let mut pred_ids = Vec::with_capacity(n_tokens);
        let mut max_probs = Vec::with_capacity(n_tokens);

        for t in 0..n_tokens {
            let row = &logits[t * n_classes..(t + 1) * n_classes];
            let mut max_val = f32::NEG_INFINITY;
            let mut argmax = 0usize;
            for (c, &v) in row.iter().enumerate() {
                if v > max_val {
                    max_val = v;
                    argmax = c;
                }
            }
            let sum_exp: f32 = row.iter().map(|&v| (v - max_val).exp()).sum();
            let prob = 1.0_f32 / sum_exp.max(1e-12);
            pred_ids.push(argmax);
            max_probs.push(prob);
        }

        let offsets = enc.get_offsets();
        let decoded = decode_bio_sequence(text, offsets, &pred_ids, &max_probs);
        out_spans.extend(decoded);
        Ok(())
    }
}

fn is_lead_trim(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '(' | '[' | '{' | ':' | '"' | '\'' | '`')
}

fn is_trail_trim(c: char) -> bool {
    matches!(
        c,
        ' ' | '\t' | '\n' | '\r' | ')' | ']' | '}' | ',' | ';' | ':' | '"' | '\'' | '`'
    )
}

pub fn decode_bio_sequence(
    text: &str,
    offsets: &[(usize, usize)],
    pred_ids: &[usize],
    probs: &[f32],
) -> Vec<DetectedSpan> {
    let mut spans = Vec::new();
    let mut cur_label: Option<&str> = None;
    let mut cur_start: usize = 0;
    let mut cur_end: usize = 0;
    let mut cur_scores: Vec<f32> = Vec::new();

    let flush = |spans: &mut Vec<DetectedSpan>,
                 cur_label: &mut Option<&str>,
                 cur_start: &mut usize,
                 cur_end: &mut usize,
                 cur_scores: &mut Vec<f32>| {
        if let Some(lbl) = *cur_label {
            if *cur_end > *cur_start && *cur_end <= text.len() && text.is_char_boundary(*cur_start) && text.is_char_boundary(*cur_end) {
                let mut st = *cur_start;
                let mut en = *cur_end;

                // Trim leading wrapper punctuation / whitespace safely on UTF-8 boundaries.
                while st < en {
                    if let Some(ch) = text[st..en].chars().next() {
                        if is_lead_trim(ch) {
                            st += ch.len_utf8();
                            continue;
                        }
                    }
                    break;
                }
                // Trim trailing wrapper punctuation / whitespace.
                while en > st {
                    if let Some(ch) = text[st..en].chars().next_back() {
                        if is_trail_trim(ch) || (lbl != "NAMA" && ch == '.') {
                            en -= ch.len_utf8();
                            continue;
                        }
                    }
                    break;
                }

                if en > st {
                    let score = if cur_scores.is_empty() {
                        1.0
                    } else {
                        cur_scores.iter().sum::<f32>() / cur_scores.len() as f32
                    };
                    spans.push(DetectedSpan {
                        start: st,
                        end: en,
                        label: lbl.to_string(),
                        text: text[st..en].to_string(),
                        score: (score * 10000.0).round() / 10000.0,
                    });
                }
            }
        }
        *cur_label = None;
        *cur_start = 0;
        *cur_end = 0;
        cur_scores.clear();
    };

    for (idx, &(st, en)) in offsets.iter().enumerate() {
        if st == 0 && en == 0 {
            flush(&mut spans, &mut cur_label, &mut cur_start, &mut cur_end, &mut cur_scores);
            continue;
        }
        let pid = *pred_ids.get(idx).unwrap_or(&0);
        let tag = *BIO_LABELS.get(pid).unwrap_or(&"O");
        let sc = *probs.get(idx).unwrap_or(&1.0);

        if tag == "O" {
            flush(&mut spans, &mut cur_label, &mut cur_start, &mut cur_end, &mut cur_scores);
        } else if let Some(lbl) = tag.strip_prefix("B-") {
            flush(&mut spans, &mut cur_label, &mut cur_start, &mut cur_end, &mut cur_scores);
            cur_label = Some(lbl);
            cur_start = st;
            cur_end = en;
            cur_scores.push(sc);
        } else if let Some(lbl) = tag.strip_prefix("I-") {
            if cur_label == Some(lbl) {
                cur_end = cur_end.max(en);
                cur_scores.push(sc);
            } else {
                flush(&mut spans, &mut cur_label, &mut cur_start, &mut cur_end, &mut cur_scores);
                cur_label = Some(lbl);
                cur_start = st;
                cur_end = en;
                cur_scores.push(sc);
            }
        }
    }
    flush(&mut spans, &mut cur_label, &mut cur_start, &mut cur_end, &mut cur_scores);
    spans
}

pub fn merge_chunk_spans(mut chunk_spans: Vec<DetectedSpan>) -> Vec<DetectedSpan> {
    if chunk_spans.is_empty() {
        return chunk_spans;
    }
    chunk_spans.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| (b.end - b.start).cmp(&(a.end - a.start)))
            .then_with(|| a.start.cmp(&b.start))
    });

    let mut kept: Vec<DetectedSpan> = Vec::new();
    for cand in chunk_spans {
        let overlaps = kept.iter().any(|k| {
            let inter_start = cand.start.max(k.start);
            let inter_end = cand.end.min(k.end);
            inter_end > inter_start
        });
        if !overlaps {
            kept.push(cand);
        }
    }
    kept.sort_by_key(|s| (s.start, s.end));
    kept
}

pub fn bridge_fragmented_spans(
    text: &str,
    spans: Vec<DetectedSpan>,
    max_gap_chars: usize,
) -> Vec<DetectedSpan> {
    if spans.len() <= 1 {
        return spans;
    }
    let mut merged: Vec<DetectedSpan> = vec![spans[0].clone()];
    for sp in spans.into_iter().skip(1) {
        let prev = merged.last_mut().unwrap();
        let can_bridge = prev.label == sp.label
            && matches!(prev.label.as_str(), "ALAMAT" | "NAMA" | "TTL")
            && sp.start >= prev.end
            && sp.end <= text.len();
        if can_bridge {
            let gap = &text[prev.end..sp.start];
            if gap.chars().count() <= max_gap_chars
                && !gap.chars().any(|c| matches!(c, '\n' | ':' | ';' | '(' | ')' | '[' | ']'))
            {
                prev.end = prev.end.max(sp.end);
                prev.text = text[prev.start..prev.end].to_string();
                prev.score = prev.score.min(sp.score);
                continue;
            }
        }
        merged.push(sp);
    }
    merged
}
