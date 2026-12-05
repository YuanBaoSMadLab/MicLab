mod audio;
mod autostart;
mod config;
mod logger;
pub mod ipc;
mod job;
mod state;
mod tray;
mod worker_client;

use std::path::Path;
use std::sync::atomic::Ordering;
use tauri::{AppHandle, Emitter, Manager, State, WindowEvent};

use state::{AppState, AppView};
use autostart::AutostartStatus;

#[track_caller]
fn err_string(e: impl std::fmt::Display) -> String {
    let msg = e.to_string();
    let caller = std::panic::Location::caller();
    let file = caller.file().rsplit(['/', '\\']).next().unwrap_or(caller.file());
    crate::logger::log("ERROR", &format!("命令 {file}:{}", caller.line()), &msg);
    msg
}

/// Cheap directory fingerprint so a timbre written by MicLabTrainer makes the
/// library refresh without restarting MicLab.
fn voices_stamp() -> u64 {
    let mut sum = 0u64;
    if let Ok(rd) = std::fs::read_dir(config::voices_dir()) {
        for entry in rd.flatten() {
            if let Ok(meta) = entry.metadata() {
                sum = sum.wrapping_add(meta.len());
                if let Ok(modified) = meta.modified() {
                    if let Ok(d) = modified.duration_since(std::time::UNIX_EPOCH) {
                        sum = sum.wrapping_add(d.as_nanos() as u64);
                    }
                }
            }
        }
    }
    sum
}

/// 前端把界面上显示给用户的报错回传落盘，确保用户看到的错误都能被收集。
#[tauri::command]
fn log_error(message: String) {
    crate::logger::log_ui_error(&message);
}

#[tauri::command]
fn get_state(state: State<'_, AppState>) -> AppView {
    state.view()
}

#[tauri::command]
fn get_status(state: State<'_, AppState>) -> state::RuntimeView {
    state.runtime()
}

#[tauri::command]
fn set_monitor(app: AppHandle, state: State<'_, AppState>, enabled: bool) -> Result<AppView, String> {
    state.set_monitor(enabled).map_err(err_string)?;
    let _ = app.emit("state-changed", ());
    Ok(state.view())
}

#[tauri::command]
fn set_start_minimized(app: AppHandle, state: State<'_, AppState>, value: bool) -> Result<(), String> {
    state.set_start_minimized(value).map_err(err_string)?;
    let _ = app.emit("state-changed", ());
    Ok(())
}

#[tauri::command]
fn set_theme(app: AppHandle, state: State<'_, AppState>, value: String) -> Result<(), String> {
    state.set_theme(value).map_err(err_string)?;
    let _ = app.emit("state-changed", ());
    Ok(())
}

#[tauri::command]
fn set_micywmd(app: AppHandle, state: State<'_, AppState>, enabled: bool) -> Result<AppView, String> {
    state.set_enabled(enabled).map_err(err_string)?;
    let _ = app.emit("state-changed", ());
    tray::refresh(&app);
    Ok(state.view())
}

#[tauri::command]
fn apply_settings(
    app: AppHandle,
    state: State<'_, AppState>,
    input: String,
    output: String,
    preset_ms: u32,
    steps: u32,
    backend: String,
    game_mode: bool,
    monitor: bool,
    voice_path: String,
) -> Result<AppView, String> {
    state
        .apply_settings(input, output, preset_ms, steps, backend, game_mode, monitor, voice_path)
        .map_err(err_string)?;
    let _ = app.emit("state-changed", ());
    Ok(state.view())
}

#[tauri::command]
fn set_devices(
    app: AppHandle,
    state: State<'_, AppState>,
    input: String,
    output: String,
) -> Result<AppView, String> {
    let mut cfg = state.config();
    cfg.input_device = input;
    cfg.output_device = output;
    cfg.save().map_err(err_string)?;
    *state.config.lock().unwrap() = cfg.clone();
    if !cfg.input_device.is_empty() && !cfg.output_device.is_empty() {
        if let Err(e) = state.start_audio(&cfg) {
            state.set_error(Some(e.to_string()));
            return Err(err_string(e));
        }
    }
    let _ = app.emit("state-changed", ());
    Ok(state.view())
}

#[tauri::command]
fn set_steps(app: AppHandle, state: State<'_, AppState>, steps: u32) -> Result<AppView, String> {
    let mut cfg = state.config();
    cfg.steps = steps.clamp(1, 4);
    let old = state.config();
    let res = {
        let mut guard = state.worker.lock().unwrap();
        match guard.as_mut() {
            Some(w) => w.set_steps(cfg.steps),
            None => Ok(()),
        }
    };
    if let Err(e) = res {
        *state.config.lock().unwrap() = old;
        return Err(format!("设置步数失败: {e}"));
    }
    cfg.save().map_err(err_string)?;
    *state.config.lock().unwrap() = cfg;
    let _ = app.emit("state-changed", ());
    Ok(state.view())
}

#[tauri::command]
fn set_preset(app: AppHandle, state: State<'_, AppState>, preset_ms: u32) -> Result<AppView, String> {
    if preset_ms != 40 && preset_ms != 120 {
        return Err("预设必须是 40 或 120".to_string());
    }
    let mut cfg = state.config();
    cfg.preset_ms = preset_ms;
    cfg.save().map_err(err_string)?;
    *state.config.lock().unwrap() = cfg.clone();
    if let Err(e) = state.restart_worker(&cfg) {
        state.set_error(Some(e.to_string()));
        return Err(format!("切换预设失败: {e}"));
    }
    if !cfg.input_device.is_empty() && !cfg.output_device.is_empty() {
        let _ = state.start_audio(&cfg);
    }
    let _ = app.emit("state-changed", ());
    Ok(state.view())
}

#[tauri::command]
fn set_backend(
    app: AppHandle,
    state: State<'_, AppState>,
    backend: String,
    threads: u32,
) -> Result<AppView, String> {
    if backend != "cpu" && backend != "cpu_gpu" {
        return Err("后端必须是 cpu 或 cpu_gpu".to_string());
    }
    let mut cfg = state.config();
    cfg.backend = backend;
    cfg.threads = threads.clamp(1, 4);
    cfg.save().map_err(err_string)?;
    *state.config.lock().unwrap() = cfg.clone();
    if let Err(e) = state.restart_worker(&cfg) {
        state.set_error(Some(e.to_string()));
        return Err(format!("切换后端失败: {e}"));
    }
    if !cfg.input_device.is_empty() && !cfg.output_device.is_empty() {
        let _ = state.start_audio(&cfg);
    }
    let _ = app.emit("state-changed", ());
    Ok(state.view())
}

#[tauri::command]
fn import_voice(app: AppHandle, state: State<'_, AppState>, path: String) -> Result<String, String> {
    let p = state::import_voice(&state, &path).map_err(err_string)?;
    let _ = app.emit("state-changed", ());
    Ok(p)
}

#[tauri::command]
fn select_voice(app: AppHandle, state: State<'_, AppState>, path: String) -> Result<AppView, String> {
    let mut cfg = state.config();
    cfg.voice_path = path.clone();
    let res = {
        state.start_worker(&cfg).ok();
        let mut guard = state.worker.lock().unwrap();
        match guard.as_mut() {
            Some(w) => w.set_voice(&path),
            None => Err(anyhow::anyhow!("worker 未启动")),
        }
    };
    // 切换失败时不再静默回滚到旧音色（通常就是默认“元宝”），
    // 否则用户会以为“选什么都变回第一个、换不了”。失败时保留用户选择，
    // 并尝试用完整配置重启 worker 重试一次。
    if let Err(e) = res {
        if let Err(re) = state.restart_worker(&cfg) {
            let msg = format!("切换音色失败: {e}；重启重试仍失败: {re}");
            crate::logger::log("ERROR", "切换音色", &msg);
            cfg.save().map_err(err_string)?;
            *state.config.lock().unwrap() = cfg;
            let _ = app.emit("state-changed", ());
            return Err(msg);
        } else {
            // 重试成功也要让用户知道刚才那次失效，不再一声不吭。
            let notice = format!("音色切换时加载失败（{e}），已自动重启推理进程重试成功。如音色表现异常请查看日志。");
            crate::logger::log("WARN", "切换音色", &notice);
            cfg.voice_notice = Some(notice);
        }
    }
    cfg.save().map_err(err_string)?;
    *state.config.lock().unwrap() = cfg;
    let _ = app.emit("state-changed", ());
    Ok(state.view())
}

#[tauri::command]
fn remove_voice(app: AppHandle, state: State<'_, AppState>, path: String) -> Result<AppView, String> {
    state::remove_voice(&state, &path).map_err(err_string)?;
    let _ = app.emit("state-changed", ());
    Ok(state.view())
}

#[tauri::command]
fn get_autostart() -> AutostartStatus {
    let exe = std::env::current_exe().unwrap_or_default();
    autostart::query(&exe)
}

#[tauri::command]
fn set_autostart(app: AppHandle, enabled: bool) -> Result<AutostartStatus, String> {
    let exe = std::env::current_exe().map_err(err_string)?;
    let status = autostart::set_enabled(&exe, enabled).map_err(err_string)?;
    let _ = app.emit("state-changed", ());
    Ok(status)
}

#[tauri::command]
fn open_main(app: AppHandle) {
    state::show_main(&app);
}

#[tauri::command]
fn launch_trainer() -> Result<(), String> {
    let dir = std::env::current_exe()
        .map_err(|e| e.to_string())?
        .parent()
        .ok_or("无法定位程序目录")?
        .to_path_buf();
    let exe = dir.join("MicLabTrainer.exe");
    if !exe.is_file() {
        return Err("训练器未安装（MicLabTrainer.exe 不存在）".into());
    }
    std::process::Command::new(&exe)
        .current_dir(&dir)
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("启动训练器失败：{e}"))
}

#[tauri::command]
fn quit_app(app: AppHandle) {
    state::quit(&app);
}

#[tauri::command]
fn accept_license(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    state.accept_license().map_err(err_string)?;
    let _ = app.emit("state-changed", ());
    Ok(())
}

/// 用户确认音色失效提示后清除界面提醒。
#[tauri::command]
fn dismiss_voice_notice(state: State<'_, AppState>) {
    state.dismiss_voice_notice();
}

/// 修复说明弹窗只弹一次，确认后持久化标记。
#[tauri::command]
fn dismiss_fix_notice(state: State<'_, AppState>) -> Result<(), String> {
    state.dismiss_fix_notice().map_err(err_string)
}

#[tauri::command]
fn license_text() -> String {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            if let Ok(s) = std::fs::read_to_string(dir.join("LICENSE.txt")) {
                return s;
            }
        }
    }
    include_str!("../../LICENSE.txt").to_string()
}

#[tauri::command]
fn open_url(url: String) -> Result<(), String> {
    if !url.starts_with("https://") && !url.starts_with("http://") {
        return Err("只允许打开 http/https 链接".to_string());
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        std::process::Command::new("rundll32")
            .args(["url.dll,FileProtocolHandler", &url])
            .creation_flags(0x08000000)
            .spawn()
            .map_err(|e| e.to_string())?;
        Ok(())
    }
    #[cfg(not(windows))]
    {
        Err("unsupported".to_string())
    }
}

#[tauri::command]
fn voices_dir() -> String {
    config::voices_dir().display().to_string()
}

#[tauri::command]
fn thumb_data(path: String) -> Result<String, String> {
    use base64::Engine;
    let data = std::fs::read(&path).map_err(err_string)?;
    if data.len() > 4 * 1024 * 1024 {
        return Err("缩略图过大".to_string());
    }
    let mime = if path.to_ascii_lowercase().ends_with(".png") {
        "image/png"
    } else {
        "image/jpeg"
    };
    let b64 = base64::engine::general_purpose::STANDARD.encode(data);
    Ok(format!("data:{mime};base64,{b64}"))
}

#[derive(serde::Serialize)]
struct ConvertedFile {
    input: String,
    output: String,
    ok: bool,
    error: String,
}

#[derive(serde::Serialize)]
struct ConvertResult {
    output_dir: String,
    files: Vec<ConvertedFile>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct HistoryItem {
    id: String,
    input: String,
    output: String,
    name: String,
    voice: String,
    created_at: u64,
}

fn history_path() -> std::path::PathBuf {
    config::app_data_dir().join("history.json")
}

fn load_history() -> Vec<HistoryItem> {
    std::fs::read(history_path())
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

fn save_history(items: &[HistoryItem]) -> Result<(), String> {
    config::ensure_dirs().map_err(err_string)?;
    let data = serde_json::to_vec_pretty(items).map_err(err_string)?;
    std::fs::write(history_path(), data).map_err(err_string)
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn downloads_dir() -> std::path::PathBuf {
    let home = std::env::var("USERPROFILE").unwrap_or_else(|_| ".".to_string());
    std::path::PathBuf::from(home).join("Downloads").join("MicLab")
}

fn output_dir() -> std::path::PathBuf {
    if let Ok(home) = std::env::var("USERPROFILE") {
        let music = std::path::PathBuf::from(home).join("Music").join("MicLab");
        if music.parent().map(|p| p.exists()).unwrap_or(false) {
            return music;
        }
    }
    config::app_data_dir().join("output")
}

fn ffmpeg() -> Option<String> {
    let fixed = r"D:\ffmpeg\bin\ffmpeg.exe";
    if std::path::Path::new(fixed).exists() {
        return Some(fixed.to_string());
    }
    Some("ffmpeg".to_string())
}

fn run_ffmpeg(args: &[&str]) -> Result<(), String> {
    let exe = ffmpeg().ok_or("找不到 ffmpeg")?;
    let out = std::process::Command::new(exe)
        .args(args)
        .output()
        .map_err(|e| format!("ffmpeg 启动失败: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).chars().take(300).collect());
    }
    Ok(())
}

#[tauri::command]
fn convert_files(
    state: State<'_, AppState>,
    paths: Vec<String>,
    format: String,
    voice_path: Option<String>,
) -> Result<ConvertResult, String> {
    let cfg = state.config();
    let voice = voice_path
        .filter(|p| !p.is_empty())
        .unwrap_or_else(|| cfg.voice_path.clone());
    if voice.is_empty() {
        return Err("请先选择并保存一个音色".to_string());
    }
    let had_worker = state.worker.lock().unwrap().is_some();
    state.start_worker(&cfg).map_err(err_string)?;
    let out_dir = output_dir();
    std::fs::create_dir_all(&out_dir).map_err(err_string)?;
    let temp_dir = config::app_data_dir().join("tmp");
    std::fs::create_dir_all(&temp_dir).map_err(err_string)?;
    let mut files = Vec::new();
    let voice_name = std::path::Path::new(&voice)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("音色")
        .to_string();
    let mut history = load_history();
    let mut guard = state.worker.lock().unwrap();
    let worker = guard.as_mut().ok_or("推理进程未就绪")?;
    worker.set_voice(&voice).map_err(err_string)?;
    for (idx, input) in paths.into_iter().enumerate() {
        let inp = std::path::Path::new(&input);
        let stem = inp.file_stem().and_then(|s| s.to_str()).unwrap_or("audio");
        let ext = inp.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        if ext != "mp3" && ext != "wav" {
            files.push(ConvertedFile { input, output: String::new(), ok: false,
                                       error: "只支持 MP3 或 WAV".to_string() });
            continue;
        }
        // The C++ API uses narrow paths. Use ASCII temp files for the engine;
        // the final Chinese-named file is copied back by Rust afterwards.
        let raw_tmp = temp_dir.join(format!("in_{idx}.{ext}"));
        if let Err(e) = std::fs::copy(&input, &raw_tmp) {
            files.push(ConvertedFile { input, output: String::new(), ok: false,
                                       error: format!("读取输入失败: {e}") });
            continue;
        }
        let mut wav_in = raw_tmp.clone();
        let mut decoded = None;
        if ext == "mp3" {
            let wav_tmp = temp_dir.join(format!("dec_{idx}.wav"));
            let wav_s = wav_tmp.display().to_string();
            let raw_s = raw_tmp.display().to_string();
            if let Err(e) = run_ffmpeg(&["-hide_banner", "-loglevel", "error", "-y", "-i", &raw_s,
                                         "-ac", "1", "-ar", "16000", &wav_s]) {
                let _ = std::fs::remove_file(&raw_tmp);
                files.push(ConvertedFile { input, output: String::new(), ok: false, error: e });
                continue;
            }
            wav_in = wav_tmp.clone();
            decoded = Some(wav_tmp);
        }
        let wav_out = temp_dir.join(format!("out_{idx}.wav"));
        let result = worker.convert_file(&wav_in.display().to_string(), &wav_out.display().to_string(), cfg.steps);
        let _ = std::fs::remove_file(&raw_tmp);
        if let Some(p) = decoded { let _ = std::fs::remove_file(p); }
        match result {
            Ok(()) => {
                let ext_out = if format == "mp3" { "mp3" } else { "wav" };
                let final_path = out_dir.join(format!("{stem}_converted.{ext_out}"));
                let final_s = final_path.display().to_string();
                if format == "mp3" {
                    let mp3_tmp = temp_dir.join(format!("out_{idx}.mp3"));
                    let mp3_s = mp3_tmp.display().to_string();
                    let wav_s = wav_out.display().to_string();
                    if let Err(e) = run_ffmpeg(&["-hide_banner", "-loglevel", "error", "-y", "-i", &wav_s,
                                                 "-codec:a", "libmp3lame", "-b:a", "192k", &mp3_s]) {
                        let _ = std::fs::remove_file(&wav_out);
                        files.push(ConvertedFile { input, output: String::new(), ok: false, error: e });
                        continue;
                    }
                    let copy = std::fs::copy(&mp3_tmp, &final_path);
                    let _ = std::fs::remove_file(&wav_out);
                    let _ = std::fs::remove_file(&mp3_tmp);
                    if let Err(e) = copy {
                        files.push(ConvertedFile { input, output: String::new(), ok: false,
                                                   error: format!("写入输出失败: {e}") });
                        continue;
                    }
                } else if let Err(e) = std::fs::copy(&wav_out, &final_path) {
                    let _ = std::fs::remove_file(&wav_out);
                    files.push(ConvertedFile { input, output: String::new(), ok: false,
                                               error: format!("写入输出失败: {e}") });
                    continue;
                } else {
                    let _ = std::fs::remove_file(&wav_out);
                }
                let output_for_history = final_s.clone();
                let input_for_history = input.clone();
                let name = std::path::Path::new(&output_for_history)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("output")
                    .to_string();
                history.push(HistoryItem {
                    id: format!("{}-{}", now_secs(), history.len()),
                    input: input_for_history,
                    output: output_for_history,
                    name,
                    voice: voice_name.clone(),
                    created_at: now_secs(),
                });
                files.push(ConvertedFile { input, output: final_s, ok: true, error: String::new() });
            }
            Err(e) => {
                let _ = std::fs::remove_file(&wav_out);
                files.push(ConvertedFile { input, output: String::new(), ok: false,
                                           error: e.to_string() })
            }
        }
    }
    if had_worker {
        if !cfg.voice_path.is_empty() {
            let _ = worker.set_voice(&cfg.voice_path);
        }
        let _ = worker.set_steps(cfg.steps);
    }
    drop(guard);
    if !had_worker && !cfg.micywmd {
        state.stop_worker();
    }
    let _ = save_history(&history);
    Ok(ConvertResult { output_dir: out_dir.display().to_string(), files })
}

#[tauri::command]
fn get_history() -> Vec<HistoryItem> {
    load_history()
}

#[tauri::command]
fn delete_history(id: String) -> Result<Vec<HistoryItem>, String> {
    let mut items = load_history();
    if let Some(pos) = items.iter().position(|x| x.id == id) {
        let item = items.remove(pos);
        let _ = std::fs::remove_file(&item.output);
        save_history(&items)?;
    }
    Ok(items)
}

#[tauri::command]
fn download_files(paths: Vec<String>) -> Result<String, String> {
    let dest = downloads_dir();
    std::fs::create_dir_all(&dest).map_err(err_string)?;
    for p in paths {
        let src = std::path::Path::new(&p);
        if !src.is_file() {
            continue;
        }
        let name = src.file_name().ok_or("bad path")?;
        let target = dest.join(name);
        if src != target {
            std::fs::copy(src, &target).map_err(err_string)?;
        }
    }
    Ok(dest.display().to_string())
}

#[tauri::command]
fn audio_data(path: String) -> Result<String, String> {
    use base64::Engine;
    let data = std::fs::read(&path).map_err(err_string)?;
    if data.len() > 40 * 1024 * 1024 {
        return Err("音频文件过大".to_string());
    }
    let mime = if path.to_ascii_lowercase().ends_with(".mp3") {
        "audio/mpeg"
    } else {
        "audio/wav"
    };
    Ok(format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(data)))
}

#[tauri::command]
fn pick_audio_files() -> Vec<String> {
    rfd::FileDialog::new()
        .add_filter("音频文件", &["mp3", "wav"])
        .pick_files()
        .unwrap_or_default()
        .into_iter()
        .map(|p| p.display().to_string())
        .collect()
}

#[tauri::command]
fn test_audio() -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let test = dir.join("testaudio");
            if test.is_dir() {
                if let Ok(rd) = std::fs::read_dir(test) {
                    for e in rd.filter_map(|e| e.ok()) {
                        let p = e.path();
                        if p.extension().and_then(|x| x.to_str()).map(|x| x.eq_ignore_ascii_case("wav") || x.eq_ignore_ascii_case("mp3")).unwrap_or(false) {
                            out.push(p.display().to_string());
                        }
                    }
                }
            }
        }
    }
    if out.is_empty() {
        if let Ok(rd) = std::fs::read_dir(r"E:\CV\testaudio") {
            for e in rd.filter_map(|e| e.ok()) {
                let p = e.path();
                if p.extension().and_then(|x| x.to_str()).map(|x| x.eq_ignore_ascii_case("wav") || x.eq_ignore_ascii_case("mp3")).unwrap_or(false) {
                    out.push(p.display().to_string());
                }
            }
        }
    }
    out.sort();
    out
}

#[tauri::command]
fn open_path(_app: AppHandle, path: String) -> Result<(), String> {
    if !Path::new(&path).exists() {
        return Err("路径不存在".to_string());
    }
    std::process::Command::new("explorer")
        .arg(path)
        .spawn()
        .map(|_| ())
        .map_err(err_string)
}

/// 打开当前用户的日志文件，供界面"查看日志"按钮使用。
#[tauri::command]
fn open_log_file() -> Result<String, String> {
    let path = logger::log_path().ok_or_else(|| "日志尚未初始化".to_string())?;
    if !path.exists() {
        logger::log("INFO", "日志", "日志文件由界面按钮创建");
    }
    std::process::Command::new("explorer")
        .arg(&path)
        .spawn()
        .map(|_| ())
        .map_err(err_string)?;
    Ok(path.display().to_string())
}

pub fn run() {
    // 日志必须最先就绪：配置读取、目录创建阶段的崩溃也要能落盘。
    logger::early_init();
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        logger::log("FATAL", "panic", &info.to_string());
        if let Some(loc) = info.location() {
            logger::log("FATAL", "panic", &format!("位置: {}:{}", loc.file(), loc.line()));
        }
        default_hook(info);
    }));
    if let Err(e) = config::ensure_dirs() {
        logger::log("FATAL", "启动", &format!("创建数据目录失败: {e}"));
    }
    let cfg = config::Config::load();
    logger::init(&cfg);
    let autostart_launch = std::env::args().any(|a| a == "--autostart");

    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            state::show_main(app);
        }))
        .invoke_handler(tauri::generate_handler![
            get_state,
            get_status,
            set_monitor,
            set_start_minimized,
            set_theme,
            set_micywmd,
            apply_settings,
            set_devices,
            set_steps,
            set_preset,
            set_backend,
            import_voice,
            select_voice,
            remove_voice,
            get_autostart,
            set_autostart,
            open_main,
            quit_app,
            accept_license,
            dismiss_voice_notice,
            dismiss_fix_notice,
            license_text,
            open_url,
            open_path,
            open_log_file,
            voices_dir,
            launch_trainer,
            thumb_data,
            convert_files,
            get_history,
            delete_history,
            download_files,
            audio_data,
            test_audio,
            pick_audio_files,
            log_error
        ])
        .setup(move |app| {
            let handle = app.handle().clone();
            let app_state = AppState::new(handle.clone());
            app.manage(app_state);
            tray::build(&handle)?;
            state::start_game_loop(handle.clone());
            let watch_handle = handle.clone();
            std::thread::spawn(move || {
                let mut last = voices_stamp();
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(1500));
                    let now = voices_stamp();
                    if now != last {
                        last = now;
                        let _ = watch_handle.emit("state-changed", ());
                    }
                }
            });
            if autostart_launch || cfg.start_minimized {
                if let Some(w) = app.get_webview_window("main") {
                    let _ = w.hide();
                }
            } else {
                state::show_main(&handle);
            }
            let bg_handle = handle.clone();
            let bg_cfg = cfg.clone();
            std::thread::spawn(move || {
                let st = bg_handle.state::<AppState>();
                if bg_cfg.micywmd {
                    if let Err(e) = st.start_worker(&bg_cfg) {
                        st.set_error(Some(e.to_string()));
                        let mut c = bg_cfg.clone();
                        c.micywmd = false;
                        let _ = c.save();
                        *st.config.lock().unwrap() = c;
                    }
                }
                if !bg_cfg.input_device.is_empty() && !bg_cfg.output_device.is_empty() {
                    if let Err(e) = st.start_audio(&bg_cfg) {
                        st.set_error(Some(e.to_string()));
                    }
                }
                let _ = bg_handle.emit("state-changed", ());
            });
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                let app = window.app_handle();
                let state = app.state::<AppState>();
                if !state.quitting.load(Ordering::SeqCst) {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running MicLab");
}

