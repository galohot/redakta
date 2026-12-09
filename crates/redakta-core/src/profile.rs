//! Persistent Redaction Profiles & Batch File Discovery for NusaTerra Workbench & CLI.
//!
//! Stores user-defined and built-in UU PDP redaction settings (sensitivity threshold,
//! OCR/Vision pipeline, enabled 11 UU PDP entity classes, output filename suffix, and
//! automatic audit JSON export) in a clean local JSON file with zero cloud sync.

use crate::vision::{is_image_path, is_supported_document_path};
use crate::{OcrMode, RedactOptions, ENTITY_LABELS};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// A single saved redaction profile (built-in preset or user-saved custom configuration).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RedactionProfile {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub builtin: bool,
    pub min_score: f32,
    pub ocr_mode: OcrMode,
    /// Enabled UU PDP entity classes (empty means all 11).
    pub enabled_labels: Vec<String>,
    /// Output filename suffix appended before extension (e.g. `"_REDACTED"`).
    #[serde(default = "default_output_suffix")]
    pub output_suffix: String,
    /// Automatically write `*_audit.json` alongside every burned file / batch run.
    #[serde(default = "default_auto_save_audit")]
    pub auto_save_audit: bool,
}

fn default_output_suffix() -> String {
    "_REDACTED".to_string()
}

fn default_auto_save_audit() -> bool {
    true
}

impl RedactionProfile {
    pub fn enabled_label_set(&self) -> BTreeSet<String> {
        if self.enabled_labels.is_empty() {
            ENTITY_LABELS.iter().map(|s| (*s).to_string()).collect()
        } else {
            self.enabled_labels.iter().cloned().collect()
        }
    }

    pub fn sanitized_suffix(&self) -> String {
        let cleaned: String = self
            .output_suffix
            .trim()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
            .collect();
        if cleaned.is_empty() {
            default_output_suffix()
        } else {
            cleaned
        }
    }

    /// Build the output path for a given input document inside `output_dir` (or beside input if `None`).
    pub fn output_path_for(&self, input: &Path, output_dir: Option<&Path>) -> PathBuf {
        let stem = input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("document");
        let ext = if is_image_path(input) { "png" } else { "pdf" };
        let parent = output_dir.unwrap_or_else(|| input.parent().unwrap_or_else(|| Path::new(".")));
        parent.join(format!("{}{}.{}", stem, self.sanitized_suffix(), ext))
    }

    /// Apply this profile's sensitivity, pipeline, and class toggles onto `RedactOptions`.
    pub fn apply_to_options(&self, opts: &mut RedactOptions, use_vision: bool) {
        opts.ocr_mode = self.ocr_mode;
        opts.min_score = if use_vision {
            (self.min_score - 0.15).clamp(0.25, 0.85)
        } else {
            self.min_score.clamp(0.10, 0.99)
        };
        opts.enabled_labels = if use_vision {
            Vec::new()
        } else {
            self.enabled_labels.clone()
        };
    }
}

/// On-disk JSON store holding built-in presets + user profiles + last selected profile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileStore {
    #[serde(default = "default_schema_version")]
    pub version: u32,
    pub active_profile_id: String,
    pub profiles: Vec<RedactionProfile>,
}

fn default_schema_version() -> u32 {
    1
}

/// Official built-in profiles shipped with NusaTerra Workbench.
pub fn builtin_profiles() -> Vec<RedactionProfile> {
    let all: Vec<String> = ENTITY_LABELS.iter().map(|s| (*s).to_string()).collect();
    let keep_names: Vec<String> = ENTITY_LABELS
        .iter()
        .copied()
        .filter(|&l| l != "NAMA")
        .map(str::to_string)
        .collect();
    let id_financial: Vec<String> = ["NIK", "NO_KK", "NIP", "NPWP", "PASPOR", "REKENING"]
        .into_iter()
        .map(str::to_string)
        .collect();

    vec![
        RedactionProfile {
            id: "uupdp-strict".to_string(),
            name: "UU PDP Strict (All 11)".to_string(),
            description: "Maximum privacy compliance for UU No. 27/2022. Redacts all 11 citizen PII classes at 0.50 Strict with Auto OCR and automatic audit JSON.".to_string(),
            builtin: true,
            min_score: 0.50,
            ocr_mode: OcrMode::Auto,
            enabled_labels: all.clone(),
            output_suffix: "_REDACTED".to_string(),
            auto_save_audit: true,
        },
        RedactionProfile {
            id: "public-filing".to_string(),
            name: "Public Filing (Keep Names)".to_string(),
            description: "For public decrees, procurement, and court filings where signatory names stay visible while NIK, KK, NIP, NPWP, address, phone, email, and bank accounts are burned.".to_string(),
            builtin: true,
            min_score: 0.65,
            ocr_mode: OcrMode::Auto,
            enabled_labels: keep_names,
            output_suffix: "_PUBLIC".to_string(),
            auto_save_audit: true,
        },
        RedactionProfile {
            id: "vision-photos".to_string(),
            name: "Phone & KTP Photos (Vision)".to_string(),
            description: "Uses Redakta Vision 9.4M OCR-free pixel detector for skewed e-KTP/KK photos, faces, wet-ink signatures, and QR codes (0.35 Vision threshold).".to_string(),
            builtin: true,
            min_score: 0.50,
            ocr_mode: OcrMode::Vision,
            enabled_labels: all,
            output_suffix: "_REDACTED".to_string(),
            auto_save_audit: true,
        },
        RedactionProfile {
            id: "ids-financial".to_string(),
            name: "IDs & Bank Accounts Only".to_string(),
            description: "Targeted burn of high-risk identifiers only (NIK, NO_KK, NIP, NPWP, PASPOR, REKENING) while preserving names, addresses, and dates.".to_string(),
            builtin: true,
            min_score: 0.50,
            ocr_mode: OcrMode::Auto,
            enabled_labels: id_financial,
            output_suffix: "_SAFE".to_string(),
            auto_save_audit: true,
        },
    ]
}

/// Platform-appropriate writable path for `profiles.json`.
pub fn default_profiles_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(local).join("NusaTerra").join("profiles.json");
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("NusaTerra")
                .join("profiles.json");
        }
    }

    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("nusaterra").join("profiles.json");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".config")
            .join("nusaterra")
            .join("profiles.json");
    }
    PathBuf::from("nusaterra_profiles.json")
}

pub fn slugify_profile_id(name: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in name.trim().chars() {
        let low = ch.to_ascii_lowercase();
        if low.is_ascii_alphanumeric() {
            out.push(low);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "custom-profile".to_string()
    } else {
        trimmed
    }
}

impl Default for ProfileStore {
    fn default() -> Self {
        let builtins = builtin_profiles();
        Self {
            version: 1,
            active_profile_id: builtins[0].id.clone(),
            profiles: builtins,
        }
    }
}

impl ProfileStore {
    /// Load profiles from disk, always ensuring built-in presets exist and merging user custom profiles.
    pub fn load_from(path: &Path) -> Self {
        let mut store = Self::default();
        let Ok(raw) = fs::read_to_string(path) else {
            return store;
        };
        let Ok(parsed) = serde_json::from_str::<ProfileStore>(&raw) else {
            return store;
        };

        // Keep fresh built-ins first, then append any user custom profiles (non-builtin IDs).
        let builtin_ids: BTreeSet<String> = store.profiles.iter().map(|p| p.id.clone()).collect();
        for mut p in parsed.profiles {
            if !p.builtin && !builtin_ids.contains(&p.id) {
                p.builtin = false;
                store.profiles.push(p);
            }
        }
        if store.find_by_id(&parsed.active_profile_id).is_some() {
            store.active_profile_id = parsed.active_profile_id;
        }
        store
    }

    pub fn load_default() -> Self {
        Self::load_from(&default_profiles_path())
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("Failed to create {}", parent.display()))?;
            }
        }
        let json = serde_json::to_string_pretty(self)?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, json).with_context(|| format!("Failed to write {}", tmp.display()))?;
        fs::rename(&tmp, path).with_context(|| format!("Failed to save {}", path.display()))?;
        Ok(())
    }

    pub fn save_default(&self) -> Result<()> {
        self.save_to(&default_profiles_path())
    }

    pub fn find_by_id(&self, id: &str) -> Option<&RedactionProfile> {
        self.profiles.iter().find(|p| p.id == id)
    }

    pub fn find_by_id_or_name(&self, query: &str) -> Option<&RedactionProfile> {
        let q = query.trim();
        self.profiles
            .iter()
            .find(|p| p.id.eq_ignore_ascii_case(q) || p.name.eq_ignore_ascii_case(q))
    }

    pub fn active(&self) -> &RedactionProfile {
        self.find_by_id(&self.active_profile_id)
            .unwrap_or(&self.profiles[0])
    }

    /// Save a new custom profile (or update an existing custom profile with the same name/slug).
    /// Returns the saved profile's ID.
    pub fn upsert_custom(&mut self, mut profile: RedactionProfile) -> Result<String> {
        let name = profile.name.trim().to_string();
        if name.is_empty() {
            bail!("Profile name cannot be empty.");
        }
        profile.name = name.clone();
        profile.builtin = false;
        profile.output_suffix = profile.sanitized_suffix();

        let base_id = if profile.id.trim().is_empty() {
            slugify_profile_id(&name)
        } else {
            slugify_profile_id(&profile.id)
        };

        // Never overwrite a built-in preset; auto-suffix if the user picks a built-in slug.
        let mut final_id = base_id.clone();
        if self.profiles.iter().any(|p| p.id == final_id && p.builtin) {
            final_id = format!("{}-custom", base_id);
            let mut n = 2usize;
            while self.profiles.iter().any(|p| p.id == final_id && p.builtin) {
                final_id = format!("{}-custom-{}", base_id, n);
                n += 1;
            }
        }
        profile.id = final_id.clone();

        if let Some(existing) = self
            .profiles
            .iter_mut()
            .find(|p| p.id == final_id && !p.builtin)
        {
            *existing = profile;
        } else {
            self.profiles.push(profile);
        }
        self.active_profile_id = final_id.clone();
        Ok(final_id)
    }

    /// Delete a user custom profile by ID. Built-in profiles cannot be deleted.
    pub fn delete_custom(&mut self, id: &str) -> Result<()> {
        let Some(pos) = self.profiles.iter().position(|p| p.id == id) else {
            bail!("Profile '{}' not found.", id);
        };
        if self.profiles[pos].builtin {
            bail!("Built-in profile '{}' cannot be deleted.", self.profiles[pos].name);
        }
        self.profiles.remove(pos);
        if self.active_profile_id == id {
            self.active_profile_id = self.profiles[0].id.clone();
        }
        Ok(())
    }

    /// Export a single profile to a standalone JSON file (portable across machines & CLI `--profile`).
    pub fn export_profile(&self, id: &str, dest: &Path) -> Result<()> {
        let prof = self
            .find_by_id(id)
            .with_context(|| format!("Profile '{}' not found", id))?;
        let mut exported = prof.clone();
        exported.builtin = false;
        let json = serde_json::to_string_pretty(&exported)?;
        fs::write(dest, json).with_context(|| format!("Failed to write {}", dest.display()))?;
        Ok(())
    }

    /// Import a standalone JSON profile file into this store and return its ID.
    pub fn import_profile_file(&mut self, src: &Path) -> Result<String> {
        let raw = fs::read_to_string(src)
            .with_context(|| format!("Failed to read profile {}", src.display()))?;
        let prof: RedactionProfile = serde_json::from_str(&raw)
            .with_context(|| format!("Invalid NusaTerra profile JSON in {}", src.display()))?;
        self.upsert_custom(prof)
    }
}

/// Load a `RedactionProfile` from either a JSON file path or a built-in/saved profile name/ID.
pub fn resolve_profile_arg(spec: &str) -> Result<RedactionProfile> {
    let p = Path::new(spec);
    if p.exists() && p.is_file() {
        let raw = fs::read_to_string(p)
            .with_context(|| format!("Failed to read profile file {}", p.display()))?;
        let prof: RedactionProfile = serde_json::from_str(&raw)
            .with_context(|| format!("Invalid profile JSON in {}", p.display()))?;
        return Ok(prof);
    }
    let store = ProfileStore::load_default();
    if let Some(found) = store.find_by_id_or_name(spec) {
        return Ok(found.clone());
    }
    let names: Vec<String> = store.profiles.iter().map(|p| p.id.clone()).collect();
    bail!(
        "Profile '{}' not found (not a readable JSON file or saved profile ID). Available IDs: {}",
        spec,
        names.join(", ")
    )
}

/// Discover all supported PDF & image files inside a directory (non-recursive, sorted),
/// automatically skipping previously burned outputs (`*_REDACTED.*`, `*_PUBLIC.*`, `*_SAFE.*`).
pub fn discover_batch_files(dir: &Path) -> Result<Vec<PathBuf>> {
    if !dir.is_dir() {
        bail!("Not a directory: {}", dir.display());
    }
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("Failed to read {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() || !is_supported_document_path(&path) {
            continue;
        }
        let stem_upper = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_uppercase();
        if stem_upper.ends_with("_REDACTED")
            || stem_upper.ends_with("_PUBLIC")
            || stem_upper.ends_with("_SAFE")
        {
            continue;
        }
        files.push(path);
    }
    files.sort();
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_store_persists_custom_profiles_and_active_id() {
        let base = std::env::temp_dir().join(format!(
            "nusaterra_profile_store_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let store_path = base.join("profiles.json");

        let mut store = ProfileStore::load_from(&store_path);
        assert_eq!(store.profiles.len(), 4);
        assert_eq!(store.active().id, "uupdp-strict");

        let custom = RedactionProfile {
            id: String::new(),
            name: "HR Payroll — Keep Names".to_string(),
            description: "Redact NIK, NPWP, Bank, HP only".to_string(),
            builtin: false,
            min_score: 0.65,
            ocr_mode: OcrMode::Auto,
            enabled_labels: vec!["NIK".into(), "NPWP".into(), "REKENING".into(), "NO_HP".into()],
            output_suffix: "_HR_SAFE".to_string(),
            auto_save_audit: true,
        };
        let id = store.upsert_custom(custom).unwrap();
        assert_eq!(id, "hr-payroll-keep-names");
        store.save_to(&store_path).unwrap();

        let reloaded = ProfileStore::load_from(&store_path);
        assert_eq!(reloaded.profiles.len(), 5);
        assert_eq!(reloaded.active().id, "hr-payroll-keep-names");
        assert_eq!(reloaded.active().enabled_labels.len(), 4);
        assert_eq!(reloaded.active().output_suffix, "_HR_SAFE");

        // Export & re-import single profile JSON
        let export_path = base.join("hr_profile.json");
        reloaded.export_profile(&id, &export_path).unwrap();
        let mut fresh = ProfileStore::default();
        let imported_id = fresh.import_profile_file(&export_path).unwrap();
        assert_eq!(imported_id, "hr-payroll-keep-names");
        assert!(fresh.delete_custom(&imported_id).is_ok());
        assert!(fresh.delete_custom("uupdp-strict").is_err());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn discover_batch_files_collects_mixed_pdfs_and_images_and_skips_redacted() {
        let base = std::env::temp_dir().join(format!(
            "nusaterra_batch_discover_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        fs::write(base.join("a_surat.pdf"), b"%PDF").unwrap();
        fs::write(base.join("b_ktp.jpg"), b"jpg").unwrap();
        fs::write(base.join("c_wa.webp"), b"webp").unwrap();
        fs::write(base.join("d_scan.PNG"), b"png").unwrap();
        fs::write(base.join("a_surat_REDACTED.pdf"), b"%PDF").unwrap();
        fs::write(base.join("notes.txt"), b"ignore").unwrap();

        let found = discover_batch_files(&base).unwrap();
        let names: Vec<String> = found
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
            .collect();
        assert_eq!(names, vec!["a_surat.pdf", "b_ktp.jpg", "c_wa.webp", "d_scan.PNG"]);

        let _ = fs::remove_dir_all(&base);
    }
}
