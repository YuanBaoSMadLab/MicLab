use anyhow::{bail, Context, Result};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager};

use crate::audio::{self, AudioEngine, DeviceLists};
use crate::autostart::{self, AutostartStatus};
use crate::config::{self, Config};
use crate::worker_client::{self, WorkerManager, WorkerSlot};

pub struct AppState {
    pub config: Mutex<Config>,
    pub worker: WorkerSlot,
    pub audio: Mutex<Option<AudioEngine>>,
    pub error: Mutex<Option<String>>,
    pub quitting: AtomicBool,
    pub loading: AtomicBool,
    pub app: AppHandle,
}

#[derive(Serialize)]
pub struct VoiceItem {
    pub name: String,
    pub path: String,
    pub thumb: Option<String>,
    pub description: Option<String>,
    pub source: String,
    pub selected: bool,
}

#[derive(Serialize)]
pub struct AppView {
    pub config: Config,
    pub autostart: AutostartStatus,
    pub devices: Option<DeviceLists>,
    pub device_error: Option<String>,
    pub voices: Vec<VoiceItem>,
    pub provider: Option<String>,
    pub worker_pid: Option<u32>,
    pub worker_ready: bool,
    pub audio_error: Option<String>,
    pub engine_error: Option<String>,
    pub worker_exe: bool,
    pub loading: bool,
    /// 音色失效等需要在界面上显式提醒的消息。
    pub voice_notice: Option<String>,
}

#[derive(Serialize)]
pub struct RuntimeView {
    pub provider: Option<String>,
    pub worker_pid: Option<u32>,
    pub worker_ready: bool,
    pub audio_error: Option<String>,
    pub engine_error: Option<String>,
    pub error: Option<String>,
    pub loading: bool,
    pub micywmd: bool,
}

fn exe_path() -> Result<PathBuf> {
    std::env::current_exe().context("current exe")
}

impl AppState {
    pub fn new(app: AppHandle) -> Self {
        let cfg = Config::load();
        Self {
            config: Mutex::new(cfg),
            worker: Arc::new(Mutex::new(None)),
            audio: Mutex::new(None),
            error: Mutex::new(None),
            quitting: AtomicBool::new(false),
            loading: AtomicBool::new(false),
            app,
        }
    }

    pub fn config(&self) -> Config {
        self.config.lock().unwrap().clone()
    }

    pub fn set_error(&self, msg: Option<String>) {
        if let Some(m) = &msg {
            if !m.trim().is_empty() {
                crate::logger::log("ERROR", "状态", m);
            }
        }
        *self.error.lock().unwrap() = msg;
    }

    /// worker 因无 GPU 回退到 CPU 后，把结果同步回配置并持久化，
    /// 保证界面显示与实际推理后端一致。
    fn sync_gpu_fallback(&self, cfg: &Config, using_cuda: bool) {
        if !cfg.cuda() || using_cuda {
            return;
        }
        let mut updated = self.config();
        if updated.backend != "cpu_gpu" {
            return;
        }
        updated.backend = "cpu".to_string();
        if let Err(e) = updated.save() {
            crate::logger::log("ERROR", "GPU 回退", &format!("保存配置失败: {e}"));
        }
        *self.config.lock().unwrap() = updated;
        crate::logger::log(
            "WARN",
            "GPU 回退",
            "未检测到可用 GPU（或 CUDA 初始化失败），已自动切换到纯 CPU 推理",
        );
        let _ = self.app.emit("state-changed", ());
    }

    pub fn start_worker(&self, cfg: &Config) -> Result<()> {
        let mut guard = self.worker.lock().unwrap();
        if guard.is_some() {
            return Ok(());
        }
        self.loading.store(true, Ordering::SeqCst);
        let result = (|| -> Result<WorkerManager> {
            let mut mgr = WorkerManager::start(cfg, "")?;
            if !cfg.voice_path.is_empty() {
                mgr.set_voice(&cfg.voice_path)?;
            }
            Ok(mgr)
        })();
        self.loading.store(false, Ordering::SeqCst);
        let mgr = result?;
        let using_cuda = mgr.using_cuda;
        *guard = Some(mgr);
        drop(guard);
        self.sync_gpu_fallback(cfg, using_cuda);
        Ok(())
    }

    pub fn restart_worker(&self, cfg: &Config) -> Result<()> {
        let old = {
            let mut guard = self.worker.lock().unwrap();
            guard.take()
        };
        if let Some(mut old) = old {
            old.stop();
        }
        self.loading.store(true, Ordering::SeqCst);
        let result = (|| -> Result<WorkerManager> {
            let mut mgr = WorkerManager::start(cfg, "")?;
            if !cfg.voice_path.is_empty() {
                mgr.set_voice(&cfg.voice_path)?;
            }
            Ok(mgr)
        })();
        self.loading.store(false, Ordering::SeqCst);
        let mgr = result?;
        let using_cuda = mgr.using_cuda;
        *self.worker.lock().unwrap() = Some(mgr);
        self.sync_gpu_fallback(cfg, using_cuda);
        Ok(())
    }

    pub fn stop_worker(&self) {
        let old = {
            let mut guard = self.worker.lock().unwrap();
            guard.take()
        };
        if let Some(mut old) = old {
            old.stop();
        }
    }

    pub fn start_audio(&self, cfg: &Config) -> Result<()> {
        let mut guard = self.audio.lock().unwrap();
        if guard.is_some() {
            guard.take().map(|mut a| a.stop());
        }
        if cfg.input_device.is_empty() || cfg.output_device.is_empty() {
            bail!("请先选择输入和输出设备");
        }
        let engine = AudioEngine::start(
            cfg.input_device.clone(),
            cfg.output_device.clone(),
            cfg.micywmd,
            cfg.monitor,
            self.worker.clone(),
        )?;
        *guard = Some(engine);
        Ok(())
    }

    pub fn set_enabled(&self, enabled: bool) -> Result<()> {
        let mut cfg = self.config();
        cfg.micywmd = enabled;
        if enabled {
            if cfg.voice_path.is_empty() {
                bail!("请先导入音色");
            }
            if cfg.input_device.is_empty() || cfg.output_device.is_empty() {
                bail!("请先选择输入和输出设备");
            }
            self.start_worker(&cfg)?;
            let res = {
                let mut guard = self.worker.lock().unwrap();
                match guard.as_mut() {
                    Some(w) => w.set_voice(&cfg.voice_path),
                    None => Err(anyhow::anyhow!("worker 未启动")),
                }
            };
            res?;
            self.start_audio(&cfg)?;
        }
        cfg.save()?;
        *self.config.lock().unwrap() = cfg;
        if let Some(a) = self.audio.lock().unwrap().as_ref() {
            a.set_enabled(enabled);
        }
        Ok(())
    }

    pub fn apply_settings(
        &self,
        input: String,
        output: String,
        preset_ms: u32,
        steps: u32,
        backend: String,
        game_mode: bool,
        monitor: bool,
        voice_path: String,
    ) -> Result<()> {
        if preset_ms != 40 && preset_ms != 120 {
            bail!("预设必须是 40 或 120");
        }
        if backend != "cpu" && backend != "cpu_gpu" {
            bail!("后端必须是 cpu 或 cpu_gpu");
        }
        let old = self.config();
        let mut new = old.clone();
        new.input_device = input;
        new.output_device = output;
        new.preset_ms = preset_ms;
        new.steps = steps.clamp(1, 4);
        new.backend = backend.clone();
        new.game_mode = game_mode;
        new.monitor = monitor;
        new.voice_path = voice_path;
        // 游戏模式只负责按负载自动调步数，不应擅自覆盖用户选择的推理后端。
        // 纯 CPU 电脑若被强行改成 cpu_gpu 会初始化 CUDA 失败。
        new.fill_dev_defaults();
        if new.backend != backend {
            crate::logger::log(
                "WARN",
                "后端",
                &format!(
                    "用户选择 backend={backend}，实际生效 {}（无 GPU 自动回退或非法值修正）。若本机无 GPU 却显示 CPU+GPU，请对照此行排查。",
                    new.backend
                ),
            );
        }
        if new.micywmd && new.voice_path.is_empty() {
            bail!("MicyWMD 开启时必须先选择音色");
        }
        if new.game_mode && new.game_plan.is_empty() {
            new.game_plan = format!("{}|{}|{}", new.preset_ms, new.backend, new.steps);
        }

        let had_worker = self.worker.lock().unwrap().is_some();
        if let Some(mut a) = self.audio.lock().unwrap().take() {
            a.stop();
        }
        self.loading.store(true, Ordering::SeqCst);
        let result = (|| -> Result<()> {
            if had_worker || new.micywmd {
                self.restart_worker(&new)?;
            }
            if !new.input_device.is_empty() && !new.output_device.is_empty() {
                self.start_audio(&new)?;
            }
            new.save()?;
            *self.config.lock().unwrap() = new.clone();
            Ok(())
        })();
        self.loading.store(false, Ordering::SeqCst);
        if let Err(e) = result {
            // 失败时恢复设备/音频运行状态，但保留用户本次选择的后端与音色，
            // 避免“选什么音色都变回元宝 / 后端又变回 GPU”的错觉。
            let mut restored = old.clone();
            restored.backend = new.backend.clone();
            restored.voice_path = new.voice_path.clone();
            *self.config.lock().unwrap() = restored.clone();
            let _ = self.restart_worker(&restored);
            if !restored.input_device.is_empty() && !restored.output_device.is_empty() {
                let _ = self.start_audio(&restored);
            }
            return Err(e);
        }
        Ok(())
    }

    pub fn runtime(&self) -> RuntimeView {
        let cfg = self.config();
        let (provider, worker_pid, worker_ready) = match self.worker.lock().unwrap().as_ref() {
            Some(w) => (Some(w.provider.clone()), Some(w.pid()), true),
            None => (None, None, false),
        };
        let audio_error = self
            .audio
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|a| a.last_error());
        let (engine_ok, engine_error) = worker_client::engine_ready(&cfg);
        RuntimeView {
            provider,
            worker_pid,
            worker_ready,
            audio_error,
            engine_error: if engine_ok { None } else { Some(engine_error) },
            error: self.error.lock().unwrap().clone(),
            loading: self.loading.load(Ordering::SeqCst),
            micywmd: cfg.micywmd,
        }
    }

    pub fn accept_license(&self) -> Result<()> {
        let mut cfg = self.config();
        cfg.agreed = true;
        cfg.save()?;
        *self.config.lock().unwrap() = cfg;
        Ok(())
    }

    /// 用户确认音色失效提示后清除，避免下次刷新又弹出来。
    pub fn dismiss_voice_notice(&self) {
        let mut cfg = self.config();
        if cfg.voice_notice.take().is_some() {
            *self.config.lock().unwrap() = cfg;
        }
    }

    /// 修复说明只在首次启动弹一次，持久化标记。
    pub fn dismiss_fix_notice(&self) -> Result<()> {
        let mut cfg = self.config();
        cfg.fix_notice_shown = true;
        cfg.save()?;
        *self.config.lock().unwrap() = cfg;
        Ok(())
    }

    pub fn set_monitor(&self, enabled: bool) -> Result<()> {
        let mut cfg = self.config();
        cfg.monitor = enabled;
        cfg.save()?;
        *self.config.lock().unwrap() = cfg.clone();
        if !cfg.input_device.is_empty() && !cfg.output_device.is_empty() {
            self.start_audio(&cfg)?;
        }
        Ok(())
    }

    pub fn set_start_minimized(&self, value: bool) -> Result<()> {
        let mut cfg = self.config();
        cfg.start_minimized = value;
        cfg.save()?;
        *self.config.lock().unwrap() = cfg;
        Ok(())
    }

    pub fn set_theme(&self, value: String) -> Result<()> {
        let mut cfg = self.config();
        cfg.theme = if value == "light" { "light" } else { "dark" }.to_string();
        cfg.save()?;
        *self.config.lock().unwrap() = cfg;
        Ok(())
    }

    pub fn view(&self) -> AppView {        let cfg = self.config();
        let autostart = exe_path().map(|p| autostart::query(&p)).unwrap_or_default();
        let (devices, device_error) = match audio::list_devices() {
            Ok(d) => (Some(d), None),
            Err(e) => (None, Some(e.to_string())),
        };
        let voices = list_voice_files(&cfg);
        let (provider, worker_pid, worker_ready) = match self.worker.lock().unwrap().as_ref() {
            Some(w) => (Some(w.provider.clone()), Some(w.pid()), true),
            None => (None, None, false),
        };
        let audio_error = self
            .audio
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|a| a.last_error());
        let (engine_ok, engine_error) = worker_client::engine_ready(&cfg);
        let voice_notice = cfg.voice_notice.clone();
        AppView {
            config: cfg,
            autostart,
            devices,
            device_error,
            voices,
            provider,
            worker_pid,
            worker_ready,
            audio_error,
            engine_error: if engine_ok { None } else { Some(engine_error) },
            worker_exe: worker_client::worker_exe_exists(),
            loading: self.loading.load(Ordering::SeqCst),
            voice_notice,
        }
    }
}

pub fn list_voice_files(cfg: &Config) -> Vec<VoiceItem> {
    let dir = config::voices_dir();
    let selected = Path::new(&cfg.voice_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) != Some("mvt") {
                continue;
            }
            let name = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("voice")
                .to_string();
            let mut thumb = None;
            for ext in ["png", "jpg", "jpeg"] {
                let candidate = p.with_extension(ext);
                if candidate.exists() {
                    thumb = Some(candidate.display().to_string());
                    break;
                }
            }
            let mut description = None;
            let mut source = "general".to_string();
            for ext in ["txt", "md", "json", "desc"] {
                let candidate = p.with_extension(ext);
                if candidate.exists() {
                    if let Ok(text) = std::fs::read_to_string(&candidate) {
                        let desc = if ext == "json" {
                            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                                source = v.get("source").and_then(|s| s.as_str()).unwrap_or("general").to_string();
                                v.get("description").and_then(|d| d.as_str()).map(|s| s.to_string()).unwrap_or_default()
                            } else {
                                text
                            }
                        } else {
                            text
                        };
                        if !desc.is_empty() {
                            description = Some(desc.chars().take(2000).collect());
                        }
                    }
                    break;
                }
            }
            out.push(VoiceItem {
                name,
                selected: p.file_name().and_then(|s| s.to_str()) == Some(selected),
                path: p.display().to_string(),
                thumb,
                description,
                source,
            });
        }
    }
    out.sort_by(|a, b| {
        let da = a.name.to_lowercase().contains("yuanbao") || a.name.contains("元宝");
        let db = b.name.to_lowercase().contains("yuanbao") || b.name.contains("元宝");
        db.cmp(&da).then(a.name.cmp(&b.name))
    });
    out
}

pub fn import_voice(_state: &AppState, source: &str) -> Result<String> {
    let src = Path::new(source);
    if src.extension().and_then(|s| s.to_str()) != Some("mvt") {
        bail!("只支持 .mvt 音色文件");
    }
    let meta = std::fs::metadata(src)?;
    if meta.len() > 256 * 1024 * 1024 {
        bail!("音色文件过大");
    }
    config::ensure_dirs()?;
    let bytes = std::fs::read(src)?;
    let stem = src
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("voice")
        .replace(['/', '\\', ':'], "_");
    let mut dst = config::voices_dir().join(format!("{stem}.mvt"));
    let mut n = 2;
    while dst.exists() {
        let same = std::fs::read(&dst).map(|b| b == bytes).unwrap_or(false);
        if same {
            break;
        }
        dst = config::voices_dir().join(format!("{stem} ({n}).mvt"));
        n += 1;
    }
    let tmp = dst.with_extension("mvt.tmp");
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, &dst)?;
    Ok(dst.display().to_string())
}

pub fn remove_voice(state: &AppState, path: &str) -> Result<()> {
    let mut cfg = state.config();
    if Path::new(&cfg.voice_path) == Path::new(path) {
        cfg.voice_path.clear();
        cfg.micywmd = false;
        cfg.save()?;
        *state.config.lock().unwrap() = cfg.clone();
        state.stop_worker();
    }
    std::fs::remove_file(path).ok();
    Ok(())
}

pub fn start_game_loop(app: AppHandle) {
    std::thread::spawn(move || {
        let mut cool_low = 0u32;
        loop {
            std::thread::sleep(std::time::Duration::from_secs(5));
            let st = app.state::<AppState>();
            if st.quitting.load(Ordering::SeqCst) {
                break;
            }
            let cfg = st.config();
            if !cfg.game_mode || !cfg.micywmd {
                cool_low = 0;
                continue;
            }
            let stats = st
                .audio
                .lock()
                .unwrap()
                .as_ref()
                .map(|a| a.stats());
            let Some((_, avg)) = stats else { continue };
            if avg <= 0.0 {
                continue;
            }
            let mut changed = false;
            if avg > 80.0 && cfg.steps > 1 {
                let mut next = cfg.clone();
                next.steps -= 1;
                let res = {
                    let mut guard = st.worker.lock().unwrap();
                    match guard.as_mut() {
                        Some(w) => w.set_steps(next.steps),
                        None => Ok(()),
                    }
                };
                if res.is_ok() {
                    next.game_plan = format!("{}|{}|{}", next.preset_ms, next.backend, next.steps);
                    let _ = next.save();
                    *st.config.lock().unwrap() = next;
                    changed = true;
                    cool_low = 0;
                }
            } else if avg < 20.0 {
                cool_low += 1;
                if cool_low >= 3 && cfg.steps < 2 {
                    let mut next = cfg.clone();
                    next.steps = 2;
                    let _ = {
                        let mut guard = st.worker.lock().unwrap();
                        match guard.as_mut() {
                            Some(w) => w.set_steps(next.steps),
                            None => Ok(()),
                        }
                    };
                    next.game_plan = format!("{}|{}|{}", next.preset_ms, next.backend, next.steps);
                    let _ = next.save();
                    *st.config.lock().unwrap() = next;
                    changed = true;
                    cool_low = 0;
                }
            } else {
                cool_low = 0;
            }
            if changed {
                let _ = app.emit("state-changed", ());
            }
        }
    });
}

pub fn show_main(app: &AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.show();
        let _ = w.unminimize();
        // Windows may reject a plain set_focus when the window was hidden in the
        // tray. Toggling topmost reliably brings it to the foreground.
        let _ = w.set_always_on_top(true);
        let _ = w.set_focus();
        let _ = w.set_always_on_top(false);
    }
}

pub fn toggle_enabled(app: &AppHandle) {
    let state = app.state::<AppState>();
    let cur = state.config().micywmd;
    let res = state.set_enabled(!cur);
    if let Err(e) = res {
        state.set_error(Some(e.to_string()));
        let _ = state.set_enabled(false);
    }
    refresh_tray(app);
    let _ = app.emit("state-changed", ());
}

pub fn refresh_tray(app: &AppHandle) {
    crate::tray::refresh(app);
}

pub fn quit(app: &AppHandle) {
    let state = app.state::<AppState>();
    state.quitting.store(true, Ordering::SeqCst);
    if let Some(mut a) = state.audio.lock().unwrap().take() {
        a.stop();
    }
    state.stop_worker();
    app.exit(0);
}
