//! First-run downloads: model files from Hugging Face and the pinned
//! llama.cpp `llama-server` release for this platform. Everything lives in the
//! OS cache dir; downloads resume and are SHA-256 verified once.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use sha2::{Digest, Sha256};

use crate::config::{self, AsrEngine, MtModel};

/// Pinned llama.cpp release (has `hunyuan-dense` support, prebuilt for all
/// targets).
pub const LLAMA_CPP_TAG: &str = "b13023";

#[derive(Clone, Copy, Debug)]
pub struct Asset {
    pub repo: &'static str,
    pub file: &'static str,
}

pub const SILERO_VAD: Asset = Asset { repo: "handy-computer/silero-vad-v6.2-gguf", file: "silero-vad-v6.2-F32.gguf" };

pub fn asr_asset(engine: AsrEngine) -> Asset {
    match engine {
        AsrEngine::Nemotron => Asset {
            repo: "handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf",
            file: "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf",
        },
        AsrEngine::Parakeet => Asset { repo: "handy-computer/parakeet-tdt-0.6b-v3-gguf", file: "parakeet-tdt-0.6b-v3-Q8_0.gguf" },
        AsrEngine::Qwen3 => Asset { repo: "handy-computer/Qwen3-ASR-0.6B-gguf", file: "Qwen3-ASR-0.6B-Q8_0.gguf" },
    }
}

pub fn mt_asset(model: MtModel) -> Asset {
    match model {
        MtModel::HyMt3Q4 => Asset { repo: "tencent/Hy-MT3-1.8B-GGUF", file: "Hy-MT3-1.8B-Q4_K_M.gguf" },
        MtModel::HyMt3Q8 => Asset { repo: "tencent/Hy-MT3-1.8B-GGUF", file: "Hy-MT3-1.8B-Q8_0.gguf" },
        MtModel::StreamRevise => Asset {
            repo: "febilly/Hy-MT3-1.8B-StreamRevise-GGUF",
            file: "Hy-MT3-1.8B-StreamRevise-Q4_K_M.gguf",
        },
    }
}

/// Progress callback: (what, bytes done, bytes total or 0 if unknown).
pub type Progress = Arc<dyn Fn(&str, u64, u64) + Send + Sync>;

pub fn cache_dir() -> PathBuf {
    config::dirs().cache_dir().to_path_buf()
}

pub fn models_dir() -> PathBuf {
    cache_dir().join("models")
}

fn agent() -> ureq::Agent {
    let tls = ureq::tls::TlsConfig::builder().root_certs(ureq::tls::RootCerts::PlatformVerifier).build();
    ureq::Agent::config_builder()
        .tls_config(tls)
        .timeout_connect(Some(Duration::from_secs(20)))
        .user_agent("livecaption/0.1")
        .build()
        .into()
}

/// LFS metadata (size, sha256) of a file in a Hugging Face model repo.
fn hf_meta(repo: &str, file: &str) -> Result<(u64, Option<String>)> {
    let url = format!("https://huggingface.co/api/models/{repo}?blobs=true");
    let v: serde_json::Value = agent().get(&url).call()?.body_mut().read_json()?;
    let sib = v["siblings"]
        .as_array()
        .and_then(|a| a.iter().find(|s| s["rfilename"] == file))
        .ok_or_else(|| anyhow!("{file} not found in {repo}"))?;
    let size = sib["lfs"]["size"].as_u64().or(sib["size"].as_u64()).unwrap_or(0);
    let sha = sib["lfs"]["sha256"].as_str().map(str::to_owned);
    Ok((size, sha))
}

/// Return the local path of `asset`, downloading and verifying it if needed.
pub fn ensure(asset: Asset, progress: &Progress) -> Result<PathBuf> {
    let dir = models_dir();
    fs::create_dir_all(&dir)?;
    let path = dir.join(asset.file);
    let marker = dir.join(format!("{}.verified", asset.file));
    if path.exists() && marker.exists() {
        return Ok(path);
    }
    let (size, sha) = match hf_meta(asset.repo, asset.file) {
        Ok(m) => m,
        // Offline but already downloaded once: trust it.
        Err(e) if path.exists() => {
            log::warn!("cannot reach Hugging Face ({e}); using unverified {}", path.display());
            return Ok(path);
        }
        Err(e) => return Err(e.context(format!("looking up {}/{}", asset.repo, asset.file))),
    };
    let url = format!("https://huggingface.co/{}/resolve/main/{}", asset.repo, asset.file);
    if !(path.exists() && path.metadata()?.len() == size) {
        download(&url, &path, size, asset.file, progress)?;
    }
    if let Some(want) = sha {
        progress(&format!("verifying {}", asset.file), 0, 0);
        let got = sha256_file(&path)?;
        if got != want {
            let _ = fs::remove_file(&path);
            bail!("checksum mismatch for {} (got {got}, want {want}); deleted, retry", asset.file);
        }
    }
    fs::write(&marker, b"ok")?;
    Ok(path)
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

/// Resumable download to `dest` (via `dest.part`).
fn download(url: &str, dest: &Path, expected: u64, label: &str, progress: &Progress) -> Result<()> {
    let part = dest.with_extension(format!(
        "{}.part",
        dest.extension().and_then(|e| e.to_str()).unwrap_or("bin")
    ));
    let mut have = part.metadata().map(|m| m.len()).unwrap_or(0);
    if expected > 0 && have > expected {
        have = 0;
    }
    let mut req = agent().get(url);
    if have > 0 {
        req = req.header("Range", format!("bytes={have}-"));
    }
    let resp = req.call().with_context(|| format!("GET {url}"))?;
    let resumed = resp.status() == 206;
    if !resumed {
        have = 0;
    }
    let total = if expected > 0 {
        expected
    } else {
        resp.headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(0, |n| n + have)
    };
    let mut out = OpenOptions::new().create(true).write(true).append(resumed).truncate(!resumed).open(&part)?;
    let mut reader = resp.into_body().into_reader();
    let mut buf = vec![0u8; 1 << 16];
    let mut done = have;
    let mut last_report = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        done += n as u64;
        if done - last_report > (1 << 20) {
            progress(label, done, total);
            last_report = done;
        }
    }
    out.flush()?;
    drop(out);
    if expected > 0 && done != expected {
        bail!("download of {label} incomplete ({done}/{expected} bytes); retry to resume");
    }
    progress(label, done, total);
    fs::rename(&part, dest)?;
    Ok(())
}

/// llama.cpp release archive names for this platform, best first.
fn llama_archives() -> Vec<String> {
    let t = LLAMA_CPP_TAG;
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        vec![format!("llama-{t}-bin-macos-arm64.tar.gz")]
    } else if cfg!(all(windows, target_arch = "x86_64")) {
        vec![format!("llama-{t}-bin-win-vulkan-x64.zip"), format!("llama-{t}-bin-win-cpu-x64.zip")]
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        vec![format!("llama-{t}-bin-ubuntu-vulkan-x64.tar.gz"), format!("llama-{t}-bin-ubuntu-x64.tar.gz")]
    } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        vec![format!("llama-{t}-bin-ubuntu-vulkan-arm64.tar.gz"), format!("llama-{t}-bin-ubuntu-arm64.tar.gz")]
    } else {
        vec![]
    }
}

const SERVER_EXE: &str = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };

fn find_file(dir: &Path, name: &str) -> Option<PathBuf> {
    for e in fs::read_dir(dir).ok()?.flatten() {
        let p = e.path();
        if p.is_dir() {
            if let Some(f) = find_file(&p, name) {
                return Some(f);
            }
        } else if p.file_name().is_some_and(|n| n == name) {
            return Some(p);
        }
    }
    None
}

/// Path of a usable `llama-server`. `LIVECAPTION_LLAMA_SERVER` overrides.
/// `variant` 0 = preferred (GPU-capable) build, 1 = CPU-only fallback.
pub fn ensure_llama_server(variant: usize, progress: &Progress) -> Result<PathBuf> {
    if let Ok(p) = std::env::var("LIVECAPTION_LLAMA_SERVER") {
        return Ok(PathBuf::from(p));
    }
    let archives = llama_archives();
    let name = archives
        .get(variant)
        .or(archives.last())
        .ok_or_else(|| anyhow!("no prebuilt llama-server for this platform; set LIVECAPTION_LLAMA_SERVER"))?;
    let stem = name.trim_end_matches(".tar.gz").trim_end_matches(".zip");
    let dir = cache_dir().join("llama").join(stem);
    if let Some(p) = find_file(&dir, SERVER_EXE) {
        return Ok(p);
    }
    fs::create_dir_all(cache_dir().join("llama"))?;
    let archive = cache_dir().join("llama").join(name);
    let url = format!("https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/{name}");
    if !archive.exists() {
        download(&url, &archive, 0, name, progress)?;
    }
    progress(&format!("unpacking {name}"), 0, 0);
    let tmp = dir.with_extension("tmp");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp)?;
    if name.ends_with(".zip") {
        zip::ZipArchive::new(File::open(&archive)?)?.extract(&tmp)?;
    } else {
        tar::Archive::new(flate2::read::GzDecoder::new(File::open(&archive)?)).unpack(&tmp)?;
    }
    let _ = fs::remove_dir_all(&dir);
    fs::rename(&tmp, &dir)?;
    let _ = fs::remove_file(&archive);
    find_file(&dir, SERVER_EXE).ok_or_else(|| anyhow!("{SERVER_EXE} not found in {name}"))
}
