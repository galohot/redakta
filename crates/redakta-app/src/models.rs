use anyhow::{Context, Result, bail};
use std::fs;
use std::path::{Path, PathBuf};

#[allow(dead_code)]
pub const ALLOWED_HF_PREFIX: &str = "https://huggingface.co/nusaterra/";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ModelId {
    RedaktaText,
    RedaktaVision,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct ModelFileSpec {
    pub filename: &'static str,
    pub url: &'static str,
    pub expected_bytes: u64,
    pub sha256: &'static str,
}

pub const REDAKTA_TEXT_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        filename: "model_int8.onnx",
        url: "https://huggingface.co/nusaterra/redakta-pdp-278m/resolve/main/onnx/model_int8.onnx",
        expected_bytes: 278_306_991,
        sha256: "c13053bacef68c1ee4d955004cf0c1e22db92cce6bf62edc3d894d07064981dc",
    },
    ModelFileSpec {
        filename: "tokenizer.json",
        url: "https://huggingface.co/nusaterra/redakta-pdp-278m/resolve/main/onnx/tokenizer.json",
        expected_bytes: 17_098_086,
        sha256: "acbd420e2269cdc1ef45332d3d5c418be4aef6b8cb5a0b7ccae0893485307153",
    },
    ModelFileSpec {
        filename: "config.json",
        url: "https://huggingface.co/nusaterra/redakta-pdp-278m/resolve/main/onnx/config.json",
        expected_bytes: 1_675,
        sha256: "895c2fe2e612fb1e1063d3fc9f11da274fa3795ce1a35380a5d62a049dee2315",
    },
];

pub const REDAKTA_VISION_FILES: &[ModelFileSpec] = &[ModelFileSpec {
    filename: "yolo11s_v2_1_9m_1024.onnx",
    url: "https://huggingface.co/nusaterra/redakta-vision-9m/resolve/main/onnx/yolo11s_v2_1_9m_1024.onnx",
    expected_bytes: 38_204_714,
    sha256: "cb88d5b249712257313124d224a16a251382937bc1093595acd2ba406fb8cd59",
}];

#[allow(dead_code)]
impl ModelId {
    pub fn files(self) -> &'static [ModelFileSpec] {
        match self {
            ModelId::RedaktaText => REDAKTA_TEXT_FILES,
            ModelId::RedaktaVision => REDAKTA_VISION_FILES,
        }
    }

    pub fn total_bytes(self) -> u64 {
        self.files().iter().map(|f| f.expected_bytes).sum()
    }

    pub fn subdir(self) -> &'static str {
        match self {
            ModelId::RedaktaText => "redakta-pdp-278m",
            ModelId::RedaktaVision => "redakta-vision-9m",
        }
    }
}

pub fn is_lite_downloader_enabled() -> bool {
    cfg!(feature = "model-downloader")
}

/// Writable per-user directory for Lite downloads & USB-imported models.
/// Works cleanly even when the app is installed in read-only Program Files or /Applications.
pub fn user_models_root() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(local).join("NusaTerra").join("models");
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("NusaTerra")
                .join("models");
        }
    }

    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("nusaterra").join("models");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("nusaterra")
            .join("models");
    }
    PathBuf::from("resources").join("user_models")
}

pub fn user_text_model_dir() -> PathBuf {
    user_models_root().join(ModelId::RedaktaText.subdir())
}

pub fn user_vision_model_path() -> PathBuf {
    user_models_root()
        .join(ModelId::RedaktaVision.subdir())
        .join("yolo11s_v2_1_9m_1024.onnx")
}

/// Copy a local USB/folder copy of Redakta Text (`model_int8.onnx` + `tokenizer.json`) into the user models dir.
pub fn import_local_text_dir(src_dir: &Path) -> Result<PathBuf> {
    let dest_dir = user_text_model_dir();
    import_local_text_dir_to(src_dir, &dest_dir)?;
    Ok(dest_dir)
}

fn import_local_text_dir_to(src_dir: &Path, dest_dir: &Path) -> Result<()> {
    let model_src = src_dir.join("model_int8.onnx");
    let tok_src = src_dir.join("tokenizer.json");
    if !model_src.exists() || !tok_src.exists() {
        bail!(
            "Selected folder must contain both model_int8.onnx and tokenizer.json (from nusaterra/redakta-pdp-278m)."
        );
    }
    fs::create_dir_all(dest_dir)
        .with_context(|| format!("Failed to create {}", dest_dir.display()))?;
    fs::copy(&model_src, dest_dir.join("model_int8.onnx"))
        .context("Failed to copy model_int8.onnx")?;
    fs::copy(&tok_src, dest_dir.join("tokenizer.json"))
        .context("Failed to copy tokenizer.json")?;
    let cfg_src = src_dir.join("config.json");
    if cfg_src.exists() {
        let _ = fs::copy(&cfg_src, dest_dir.join("config.json"));
    }
    Ok(())
}

/// Copy a local USB `.onnx` file for Redakta Vision (`yolo11s_v2_1_9m_1024.onnx`) into the user models dir.
pub fn import_local_vision_file(src_file: &Path) -> Result<PathBuf> {
    let dest = user_vision_model_path();
    import_local_vision_file_to(src_file, &dest)?;
    Ok(dest)
}

fn import_local_vision_file_to(src_file: &Path, dest: &Path) -> Result<()> {
    let is_onnx = src_file
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("onnx"))
        .unwrap_or(false);
    if !src_file.exists() || !is_onnx {
        bail!("Please choose a valid .onnx file (yolo11s_v2_1_9m_1024.onnx).");
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create {}", parent.display()))?;
    }
    fs::copy(src_file, dest).with_context(|| format!("Failed to copy {}", src_file.display()))?;
    Ok(())
}

#[derive(Clone, Debug)]
pub struct DownloadProgress {
    pub model: ModelId,
    pub current_file: String,
    pub bytes_done: u64,
    pub bytes_total: u64,
    pub verifying: bool,
}

#[cfg(feature = "model-downloader")]
pub fn download_model_pack<F>(model: ModelId, on_progress: F) -> Result<PathBuf>
where
    F: FnMut(DownloadProgress),
{
    download_model_pack_to(model, &user_models_root(), on_progress)
}

#[cfg(feature = "model-downloader")]
fn verify_sha256_or_delete(part_path: &Path, filename: &str, expected: &str, actual: &str) -> Result<()> {
    if actual != expected {
        let _ = fs::remove_file(part_path);
        bail!(
            "SHA-256 mismatch for {}: expected {}, got {}. Temporary file deleted.",
            filename,
            expected,
            actual
        );
    }
    Ok(())
}

#[cfg(feature = "model-downloader")]
pub fn download_model_pack_to<F>(model: ModelId, root_dir: &Path, mut on_progress: F) -> Result<PathBuf>
where
    F: FnMut(DownloadProgress),
{
    use sha2::{Digest, Sha256};
    use std::io::{Read, Write};

    let dest_dir = root_dir.join(model.subdir());
    fs::create_dir_all(&dest_dir)
        .with_context(|| format!("Failed to create model directory {}", dest_dir.display()))?;

    let files = model.files();
    let total_bytes = model.total_bytes();
    let mut completed_prior_bytes: u64 = 0;

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(20))
        .timeout_read(std::time::Duration::from_secs(120))
        .user_agent(concat!(
            "NusaTerra-Workbench/",
            env!("CARGO_PKG_VERSION"),
            " (Model-Downloader; Zero-Telemetry)"
        ))
        .build();

    for spec in files {
        // Hard runtime allowlist: ONLY official NusaTerra Hugging Face repositories are permitted.
        if !spec.url.starts_with(ALLOWED_HF_PREFIX) {
            bail!(
                "Blocked non-allowlisted URL: {}. Only {} is permitted.",
                spec.url,
                ALLOWED_HF_PREFIX
            );
        }

        let final_path = dest_dir.join(spec.filename);
        let part_path = dest_dir.join(format!("{}.part", spec.filename));

        on_progress(DownloadProgress {
            model,
            current_file: spec.filename.to_string(),
            bytes_done: completed_prior_bytes,
            bytes_total: total_bytes,
            verifying: false,
        });

        let resp = agent
            .get(spec.url)
            .call()
            .with_context(|| format!("Failed to download {} from Hugging Face", spec.filename))?;

        let mut reader = resp.into_reader();
        let mut out = fs::File::create(&part_path)
            .with_context(|| format!("Failed to create {}", part_path.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        let mut file_bytes: u64 = 0;
        let mut last_report: u64 = 0;

        loop {
            let n = reader
                .read(&mut buf)
                .with_context(|| format!("Network read error while downloading {}", spec.filename))?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])
                .with_context(|| format!("Disk write error on {}", part_path.display()))?;
            hasher.update(&buf[..n]);
            file_bytes += n as u64;

            if file_bytes.saturating_sub(last_report) >= 512 * 1024 {
                last_report = file_bytes;
                on_progress(DownloadProgress {
                    model,
                    current_file: spec.filename.to_string(),
                    bytes_done: (completed_prior_bytes + file_bytes).min(total_bytes),
                    bytes_total: total_bytes,
                    verifying: false,
                });
            }
        }
        out.flush()?;
        drop(out);

        on_progress(DownloadProgress {
            model,
            current_file: spec.filename.to_string(),
            bytes_done: (completed_prior_bytes + file_bytes).min(total_bytes),
            bytes_total: total_bytes,
            verifying: true,
        });

        let actual_hex = hex::encode(hasher.finalize());
        verify_sha256_or_delete(&part_path, spec.filename, spec.sha256, &actual_hex)?;

        if final_path.exists() {
            let _ = fs::remove_file(&final_path);
        }
        fs::rename(&part_path, &final_path)
            .with_context(|| format!("Failed to finalize {}", final_path.display()))?;

        completed_prior_bytes += spec.expected_bytes;
    }

    on_progress(DownloadProgress {
        model,
        current_file: "Verified".to_string(),
        bytes_done: total_bytes,
        bytes_total: total_bytes,
        verifying: false,
    });

    match model {
        ModelId::RedaktaText => Ok(dest_dir),
        ModelId::RedaktaVision => Ok(dest_dir.join("yolo11s_v2_1_9m_1024.onnx")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_model_urls_are_strictly_nusaterra_huggingface() {
        for spec in REDAKTA_TEXT_FILES.iter().chain(REDAKTA_VISION_FILES.iter()) {
            assert!(
                spec.url.starts_with(ALLOWED_HF_PREFIX),
                "Unexpected URL: {}",
                spec.url
            );
            assert_eq!(spec.sha256.len(), 64, "Invalid sha256 length for {}", spec.filename);
            assert!(
                spec.sha256.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f')),
                "Non-hex sha256 for {}",
                spec.filename
            );
        }
    }

    #[test]
    fn local_import_helpers_copy_required_files() {
        let base = std::env::temp_dir().join(format!(
            "nusaterra_model_import_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let src_text = base.join("src_text");
        let dst_text = base.join("dst_text");
        fs::create_dir_all(&src_text).unwrap();
        fs::write(src_text.join("model_int8.onnx"), b"dummy_model").unwrap();
        fs::write(src_text.join("tokenizer.json"), b"{}").unwrap();
        import_local_text_dir_to(&src_text, &dst_text).unwrap();
        assert!(dst_text.join("model_int8.onnx").exists());
        assert!(dst_text.join("tokenizer.json").exists());

        let src_vis = base.join("yolo11s_v2_1_9m_1024.onnx");
        let dst_vis = base.join("dst_vis").join("yolo11s_v2_1_9m_1024.onnx");
        fs::write(&src_vis, b"dummy_vision").unwrap();
        import_local_vision_file_to(&src_vis, &dst_vis).unwrap();
        assert!(dst_vis.exists());

        let _ = fs::remove_dir_all(&base);
    }

    #[cfg(feature = "model-downloader")]
    #[test]
    fn sha256_mismatch_deletes_temp_part_file() {
        let base = std::env::temp_dir().join(format!(
            "nusaterra_sha256_reject_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let part = base.join("model_int8.onnx.part");
        fs::write(&part, b"tampered-bytes").unwrap();
        assert!(part.exists());

        let res = verify_sha256_or_delete(
            &part,
            "model_int8.onnx",
            "0000000000000000000000000000000000000000000000000000000000000000",
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        );
        assert!(res.is_err());
        assert!(!part.exists(), "Tampered .part file must be deleted immediately");
        let _ = fs::remove_dir_all(&base);
    }

    #[cfg(feature = "model-downloader")]
    #[test]
    #[ignore = "Live network test against huggingface.co/nusaterra"]
    fn live_hf_vision_download_verifies_sha256_and_loads() {
        let base = std::env::temp_dir().join(format!(
            "nusaterra_live_hf_vision_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let mut updates = 0usize;
        let path = download_model_pack_to(ModelId::RedaktaVision, &base, |p| {
            updates += 1;
            if p.verifying || p.bytes_done == p.bytes_total {
                eprintln!(
                    "[live-hf] {} {}/{} verifying={}",
                    p.current_file, p.bytes_done, p.bytes_total, p.verifying
                );
            }
        })
        .expect("Live Hugging Face Vision download should succeed and match pinned SHA-256");

        assert!(updates >= 3, "Expected streaming progress callbacks");
        assert!(path.exists(), "Downloaded Vision ONNX missing at {}", path.display());
        let eng = redakta_core::vision::RedaktaVisionEngine::load(&path, 1)
            .expect("Downloaded Vision ONNX should load into ONNX Runtime");
        assert_eq!(eng.model_path(), path.as_path());
        let _ = fs::remove_dir_all(&base);
    }
}
