use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub micywmd: bool,
    pub input_device: String,
    pub output_device: String,
    pub preset_ms: u32,
    pub steps: u32,
    pub backend: String,
    pub threads: u32,
    pub voice_path: String,
    pub start_minimized: bool,
    pub theme: String,
    pub engine_dir: String,
    pub models_dir: String,
    #[serde(default)]
    pub game_mode: bool,
    #[serde(default)]
    pub monitor: bool,
    #[serde(default)]
    pub game_plan: String,
    #[serde(default)]
    pub agreed: bool,
    /// 一次性迁移标记：旧配置默认的 cpu_gpu 升级后切到 cpu，之后用户可自行改回。
    #[serde(default)]
    pub cpu_default_applied: bool,
    /// 修复说明弹窗是否已显示过（首次启动弹出一次）。
    #[serde(default)]
    pub fix_notice_shown: bool,
    /// 音色失效时在界面上显示的提示，不写入配置文件。
    #[serde(skip)]
    pub voice_notice: Option<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            micywmd: false,
            input_device: String::new(),
            output_device: String::new(),
            preset_ms: 120,
            steps: 2,
            backend: "cpu".to_string(),
            threads: 1,
            voice_path: String::new(),
            start_minimized: false,
            theme: "dark".to_string(),
            engine_dir: String::new(),
            models_dir: String::new(),
            game_mode: false,
            monitor: false,
            game_plan: String::new(),
            agreed: false,
            cpu_default_applied: false,
            fix_notice_shown: false,
            voice_notice: None,
        }
    }
}

pub fn app_data_dir() -> PathBuf {
    if let Ok(p) = std::env::var("MICLAB_DATA_DIR") {
        return PathBuf::from(p);
    }
    let base = std::env::var("APPDATA").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(base).join("MicLab")
}

pub fn voices_dir() -> PathBuf {
    app_data_dir().join("voices")
}

pub fn logs_dir() -> PathBuf {
    app_data_dir().join("logs")
}

/// 粗略检测 GPU 运行时是否可用：NVIDIA 看 CUDA EP，通用包看 DirectML 标记。
/// 真正的初始化仍可能在 worker 里失败，那里还有一次 CPU 重试兜底。
pub fn cuda_available(cfg: &Config) -> bool {
    // The DirectML package ships a marker next to its ORT runtime. DirectML
    // itself is a Windows component, so no vendor driver DLL is required here.
    if Path::new(&cfg.engine_dir).join("dml.flag").exists() {
        return true;
    }
    let driver = std::env::var("SystemRoot")
        .map(|root| Path::new(&root).join("System32").join("nvcuda.dll").exists())
        .unwrap_or(false)
        || unsafe { libloading::Library::new("nvcuda.dll").is_ok() };
    if !driver {
        return false;
    }
    std::fs::read_dir(&cfg.engine_dir)
        .map(|rd| rd.flatten().any(|e| {
            e.file_name()
                .to_string_lossy()
                .to_lowercase()
                .starts_with("onnxruntime_providers_cuda")
        }))
        .unwrap_or(false)
}

pub fn config_path() -> PathBuf {
    app_data_dir().join("config.json")
}

pub fn ensure_dirs() -> Result<()> {
    for d in [app_data_dir(), voices_dir(), logs_dir()] {
        fs::create_dir_all(&d).with_context(|| format!("create {}", d.display()))?;
    }
    Ok(())
}

/// First-run seed: the package ships `voices/` next to the executable. Copy
/// those timbres into the per-user data directory once, so the app remains
/// writable even when installed under Program Files.
pub fn seed_bundled_voices() {
    let Ok(exe) = std::env::current_exe() else { return };
    let Some(dir) = exe.parent() else { return };
    let src = dir.join("voices");
    if !src.is_dir() {
        return;
    }
    let dst = voices_dir();
    if src == dst {
        return;
    }
    if fs::create_dir_all(&dst).is_err() {
        return;
    }
    // Merge the package timbres into the user library every launch. This keeps
    // older appdata libraries from hiding newly shipped free voices, while only
    // copying files whose contents differ.
    for legacy in ["马宝国", "YuanBao"] {
        for ext in ["mvt", "png", "json", "txt", "jpg"] {
            let _ = fs::remove_file(dst.join(format!("{legacy}.{ext}")));
        }
    }
    if let Ok(rd) = fs::read_dir(&src) {
        for entry in rd.filter_map(|e| e.ok()) {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let target = dst.join(entry.file_name());
            let src_len = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let dst_len = fs::metadata(&target).map(|m| m.len()).unwrap_or(u64::MAX);
            let mut copy = !target.exists() || src_len != dst_len;
            if !copy && src_len <= 5 * 1024 * 1024 {
                if let (Ok(a), Ok(b)) = (fs::read(&path), fs::read(&target)) {
                    copy = a != b;
                }
            }
            if copy {
                let _ = fs::copy(&path, &target);
            }
        }
    }
}

impl Config {
    pub fn load() -> Self {
        let path = config_path();
        seed_bundled_voices();
        // 记录配置里原本的音色路径：自动找回/回退后据此在界面上明确提示用户，
        // 不再让音色“悄悄”变回元宝。
        let raw_voice = fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v.get("voice_path").and_then(|x| x.as_str()).map(|s| s.to_string()));
        let mut cfg = fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str::<Config>(&s).ok())
            .unwrap_or_default();
        // 旧配置默认走 gpu；升级后只迁移一次到 cpu，用户之后仍可自行切回。
        if !cfg.cpu_default_applied && cfg.backend == "cpu_gpu" {
            cfg.backend = "cpu".to_string();
            cfg.cpu_default_applied = true;
            let _ = cfg.save();
        }
        let before = cfg.backend.clone();
        cfg.fill_dev_defaults();
        // 没有可用 GPU 时把回退结果落盘，避免每次启动都重新尝试 CUDA。
        if before == "cpu_gpu" && cfg.backend == "cpu" {
            let _ = cfg.save();
        }
        if let Some(old) = raw_voice {
            if !old.is_empty() && cfg.voice_path != old {
                let name = Path::new(&old)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("原音色")
                    .to_string();
                let recovered = Path::new(&cfg.voice_path)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    == Some(name.as_str());
                let notice = if recovered {
                    format!("音色「{name}」的原文件已失效，已自动从音色库找回同名音色。如有异常请重新选择。")
                } else {
                    format!("音色「{name}」已失效且在音色库中未找到，已临时切换为默认音色「元宝」。请在音色库中重新选择。")
                };
                crate::logger::log("WARN", "音色失效", &notice);
                cfg.voice_notice = Some(notice);
            }
        }
        cfg
    }

    pub fn save(&self) -> Result<()> {
        ensure_dirs()?;
        let path = config_path();
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, serde_json::to_vec_pretty(self)?)?;
        fs::rename(&tmp, &path)?;
        Ok(())
    }

    pub fn fill_dev_defaults(&mut self) {
        let dev_engine = Path::new(r"E:\CV\meanvc2_cpp\build\Release");
        let dev_models = Path::new(r"E:\CV\meanvc2_cpp\models\120ms");
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|x| x.to_path_buf()));
        if let Some(dir) = &exe_dir {
            let portable_engine = dir.join("engine");
            if portable_engine.join("meanvc.dll").exists() {
                self.engine_dir = portable_engine.display().to_string();
            }
            let portable_models = dir.join("models").join(format!("{}ms", self.preset_ms));
            if portable_models.exists() {
                self.models_dir = portable_models.display().to_string();
            }
        }
        if self.engine_dir.is_empty() && dev_engine.exists() {
            self.engine_dir = dev_engine.display().to_string();
        }
        let models = if self.preset_ms == 40 {
            dev_models.parent().map(|p| p.join("40ms")).unwrap_or_else(|| dev_models.to_path_buf())
        } else {
            dev_models.to_path_buf()
        };
        if self.models_dir.is_empty() && models.exists() {
            self.models_dir = models.display().to_string();
        }
        // 音色路径失效时，优先按文件名在音色库里找回（例如音色被重装覆盖、
        // 路径短暂失效），找不到再回退默认，避免用户每次都被打回“元宝”。
        if !self.voice_path.is_empty() && !Path::new(&self.voice_path).exists() {
            let recovered = Path::new(&self.voice_path)
                .file_name()
                .map(|f| voices_dir().join(f))
                .filter(|p| p.exists());
            self.voice_path = recovered
                .map(|p| p.display().to_string())
                .unwrap_or_default();
        }
        if self.voice_path.is_empty() {
            let yb = voices_dir().join("元宝.mvt");
            let yb = if yb.exists() { yb } else { voices_dir().join("YuanBao.mvt") };
            if yb.exists() {
                self.voice_path = yb.display().to_string();
            }
        }
        if self.preset_ms != 120 && self.preset_ms != 40 {
            self.preset_ms = 120;
        }
        if !(1..=4).contains(&self.steps) {
            self.steps = 2;
        }
        if self.backend != "cpu" && self.backend != "cpu_gpu" {
            self.backend = "cpu".to_string();
        }
        // 没有 GPU / CUDA 运行时的电脑自动回退到纯 CPU，避免启动即报错。
        if self.backend == "cpu_gpu" && !cuda_available(self) {
            self.backend = "cpu".to_string();
        }
        if self.threads == 0 || self.threads > 4 {
            self.threads = 1;
        }
        // Automatic thread policy: GPU-assisted mode keeps one CPU thread as a
        // supplement; pure CPU uses two, which measured best for this model.
        self.threads = if self.backend == "cpu" { 2 } else { 1 };
    }

    pub fn models_for_preset(&self) -> PathBuf {
        let root = Path::new(&self.models_dir);
        let name = format!("{}ms", self.preset_ms);
        match root.file_name().and_then(|s| s.to_str()) {
            Some("120ms") | Some("40ms") => root
                .parent()
                .map(|p| p.join(name))
                .unwrap_or_else(|| root.to_path_buf()),
            _ => root.join(name),
        }
    }

    pub fn cuda(&self) -> bool {
        self.backend == "cpu_gpu"
    }
}

