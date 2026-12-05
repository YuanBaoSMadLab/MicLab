#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tauri::{AppHandle, Emitter, Manager};

const SPEAKER_SIZE: u64 = 387_106_790;
const SPEAKER_SHA: &str = "ccd31b45eb2162937b94921d6e64fdd2cf5bf77193ad6f738e85f06a914a95ca";
const GTM_SHA: &str = "f03ff1e9da3c373445f7518fa36fc99980fe4326447235fa89ea1923f57ee224";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Prefs {
    accepted: bool,
    mirror: String,
    custom_output: String,
}

impl Default for Prefs {
    fn default() -> Self {
        Self { accepted: false, mirror: "domestic".into(), custom_output: String::new() }
    }
}

fn app_data() -> PathBuf {
    PathBuf::from(std::env::var("APPDATA").unwrap_or_else(|_| ".".into())).join("MicLab")
}
fn trainer_dir() -> PathBuf {
    app_data().join("trainer")
}
fn voices_dir() -> PathBuf {
    app_data().join("voices")
}
fn prefs_path() -> PathBuf {
    app_data().join("trainer.json")
}
fn exe_dir() -> PathBuf {
    std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_else(|| PathBuf::from("."))
}
fn helper_path() -> PathBuf {
    exe_dir().join("trainer-runtime").join("miclab-trainer-helper.exe")
}
fn cli_path() -> PathBuf {
    exe_dir().join("meanvc_cli.exe")
}
fn key_path() -> PathBuf {
    app_data().join("keys")
}
fn speaker_path() -> PathBuf {
    trainer_dir().join("models").join("speaker.int8.onnx")
}
fn gtm_paths() -> Vec<PathBuf> {
    vec![
        exe_dir().join("models").join("120ms").join("gtm.onnx"),
        trainer_dir().join("models").join("gtm.onnx"),
    ]
}

fn load_prefs() -> Prefs {
    fs::read_to_string(prefs_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}
fn save_prefs(p: &Prefs) -> Result<(), String> {
    fs::create_dir_all(app_data()).map_err(|e| e.to_string())?;
    fs::write(prefs_path(), serde_json::to_vec_pretty(p).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}

fn hash_file(path: &Path) -> Option<String> {
    let mut f = File::open(path).ok()?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf).ok()?;
        if n == 0 { break; }
        h.update(&buf[..n]);
    }
    Some(hex::encode(h.finalize()))
}

fn gtm_path() -> Option<PathBuf> {
    for p in gtm_paths() {
        if p.is_file() && hash_file(&p).as_deref() == Some(GTM_SHA) {
            return Some(p);
        }
    }
    None
}

#[derive(Serialize)]
struct Status {
    ready: bool,
    speaker_ok: bool,
    gtm_ok: bool,
    helper_ok: bool,
    partial: u64,
    expected: u64,
    message: String,
}

#[tauri::command]
fn get_prefs() -> Prefs { load_prefs() }

#[tauri::command]
fn accept_agreement() -> Result<(), String> {
    let mut p = load_prefs();
    p.accepted = true;
    save_prefs(&p)
}

#[tauri::command]
fn set_prefs(mirror: String, custom_output: String) -> Result<(), String> {
    let mut p = load_prefs();
    p.mirror = mirror;
    p.custom_output = custom_output;
    save_prefs(&p)
}

#[tauri::command]
fn model_status() -> Status {
    let sp = speaker_path();
    let speaker_ok = sp.is_file() && hash_file(&sp).as_deref() == Some(SPEAKER_SHA);
    let gtm_ok = gtm_path().is_some();
    let helper_ok = helper_path().is_file()
        && helper_path().with_file_name("onnxruntime.dll").is_file()
        && helper_path().with_file_name("libsndfile_x64.dll").is_file();
    let partial = sp.with_extension("onnx.part").metadata().map(|m| m.len()).unwrap_or(0);
    let ready = speaker_ok && gtm_ok && helper_ok && cli_path().is_file();
    let message = if !speaker_ok {
        if partial > 0 { "模型未下载完成，可继续下载".to_string() }
        else { "模型未下载".to_string() }
    } else if !gtm_ok {
        "基础模型缺失或校验失败，请重新下载".to_string()
    } else if !helper_ok || !cli_path().is_file() {
        "训练组件缺失，请重新安装 MicLab Trainer".to_string()
    } else {
        "模型就绪".to_string()
    };
    Status { ready, speaker_ok, gtm_ok, helper_ok, partial, expected: SPEAKER_SIZE, message }
}

#[derive(Clone, Serialize)]
struct Progress {
    phase: String,
    percent: u32,
    received: u64,
    total: u64,
    speed: f64,
    message: String,
}

fn emit_progress(app: &AppHandle, p: Progress) {
    let _ = app.emit("trainer-progress", p);
}

fn download_one(app: &AppHandle, base: &str) -> Result<(), String> {
    let target = speaker_path();
    fs::create_dir_all(target.parent().unwrap()).map_err(|e| e.to_string())?;
    let part = target.with_extension("onnx.part");

    if target.is_file() {
        if hash_file(&target).as_deref() == Some(SPEAKER_SHA) {
            emit_progress(app, Progress { phase: "download".into(), percent: 100, received: SPEAKER_SIZE, total: SPEAKER_SIZE, speed: 0.0, message: "模型已存在".into() });
            return Ok(());
        }
        let _ = fs::remove_file(&target);
    }
    if part.is_file() && part.metadata().map(|m| m.len()).unwrap_or(0) == SPEAKER_SIZE {
        if hash_file(&part).as_deref() == Some(SPEAKER_SHA) {
            fs::rename(&part, &target).map_err(|e| e.to_string())?;
            emit_progress(app, Progress { phase: "download".into(), percent: 100, received: SPEAKER_SIZE, total: SPEAKER_SIZE, speed: 0.0, message: "模型下载完成".into() });
            return Ok(());
        }
        let _ = fs::remove_file(&part);
    }

    let mut offset = part.metadata().map(|m| m.len()).unwrap_or(0);
    if offset > SPEAKER_SIZE { let _ = fs::remove_file(&part); offset = 0; }
    let url = format!("{base}/kiarina/MeanVC2-ONNX/resolve/main/speaker/speaker.int8.onnx");
    let mut req = ureq::get(&url);
    if offset > 0 { req = req.set("Range", &format!("bytes={offset}-")); }
    let resp = match req.call() {
        Ok(r) => r,
        Err(ureq::Error::Status(416, _)) if offset == SPEAKER_SIZE => {
            if hash_file(&part).as_deref() == Some(SPEAKER_SHA) {
                fs::rename(&part, &target).map_err(|e| e.to_string())?;
                return Ok(());
            }
            return Err("下载文件校验失败，请重试".into());
        }
        Err(ureq::Error::Status(code, _)) => return Err(format!("下载失败：HTTP {code}")),
        Err(e) => return Err(format!("网络错误：{e}")),
    };

    let status = resp.status();
    let mut offset = if status == 200 { 0 } else { offset };
    let content_len: u64 = resp.header("Content-Length").and_then(|s| s.parse().ok()).unwrap_or(0);
    if status == 200 && offset > 0 {
        // Server ignored Range; restart cleanly.
        offset = 0;
    }
    let total = if content_len > 0 { offset + content_len } else { SPEAKER_SIZE };
    let mut file = if offset > 0 {
        std::fs::OpenOptions::new().append(true).open(&part).map_err(|e| e.to_string())?
    } else {
        File::create(&part).map_err(|e| e.to_string())?
    };

    let mut reader = resp.into_reader();
    let mut buf = vec![0u8; 256 * 1024];
    let mut got = offset;
    let mut last = Instant::now();
    let started = Instant::now();
    let mut last_bytes = got;
    loop {
        let n = reader.read(&mut buf).map_err(|e| format!("读取下载数据失败：{e}"))?;
        if n == 0 { break; }
        file.write_all(&buf[..n]).map_err(|e| format!("写入模型失败：{e}"))?;
        got += n as u64;
        if last.elapsed() > Duration::from_millis(250) {
            let speed = (got.saturating_sub(last_bytes)) as f64 / started.elapsed().as_secs_f64().max(0.1) / 1_048_576.0;
            let pct = ((got as f64 / total.max(1) as f64) * 100.0).clamp(0.0, 99.0) as u32;
            emit_progress(app, Progress { phase: "download".into(), percent: pct, received: got, total, speed, message: format!("正在下载模型 {:.0} MB / {:.0} MB", got as f64 / 1_048_576.0, total as f64 / 1_048_576.0) });
            last = Instant::now();
            last_bytes = got;
        }
    }
    file.flush().map_err(|e| e.to_string())?;
    drop(file);

    if got != SPEAKER_SIZE {
        return Err(format!("下载不完整（{got} / {SPEAKER_SIZE} 字节），请继续下载"));
    }
    if hash_file(&part).as_deref() != Some(SPEAKER_SHA) {
        let _ = fs::remove_file(&part);
        return Err("模型校验失败，文件已删除，请重新下载".into());
    }
    fs::rename(&part, &target).map_err(|e| e.to_string())?;
    emit_progress(app, Progress { phase: "download".into(), percent: 100, received: SPEAKER_SIZE, total: SPEAKER_SIZE, speed: 0.0, message: "模型下载完成".into() });
    Ok(())
}

#[tauri::command]
async fn download_model(app: AppHandle, mirror: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        let domestic = "https://hf-mirror.com";
        let foreign = "https://huggingface.co";
        let bases = if mirror == "foreign" { [foreign, domestic] } else { [domestic, foreign] };
        let mut last = String::new();
        for base in bases {
            match download_one(&app, base) {
                Ok(()) => return Ok(()),
                Err(e) => last = e,
            }
        }
        Err(last)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Serialize)]
struct TrainResult {
    name: String,
    path: String,
    output_dir: String,
}

fn sanitize_name(s: &str) -> String {
    let mut out: String = s.chars().map(|c| if "<>:\"/\\|?*".contains(c) || c.is_control() { '_' } else { c }).collect();
    out = out.trim().trim_matches('.').to_string();
    if out.is_empty() { "本地音色".into() } else { out.chars().take(64).collect() }
}

#[tauri::command]
async fn start_training(app: AppHandle, audio: String, output_dir: Option<String>) -> Result<TrainResult, String> {
    tauri::async_runtime::spawn_blocking(move || train_impl(app, audio, output_dir))
        .await
        .map_err(|e| e.to_string())?
}

fn train_impl(app: AppHandle, audio: String, output_dir: Option<String>) -> Result<TrainResult, String> {
    let audio_path = PathBuf::from(&audio);
    if !audio_path.is_file() { return Err("请选择有效的音频文件".into()); }
    let sp = speaker_path();
    if !sp.is_file() || hash_file(&sp).as_deref() != Some(SPEAKER_SHA) {
        return Err("模型未下载，请先下载并校验说话人模型".into());
    }
    let gtm = gtm_path().ok_or("基础模型缺失或校验失败，请重新下载")?;
    if !helper_path().is_file() || !cli_path().is_file() {
        return Err("训练组件缺失，请重新安装".into());
    }
    let stem = audio_path.file_stem().and_then(|s| s.to_str()).unwrap_or("本地音色");
    let base_name = sanitize_name(stem);
    let dir = output_dir.filter(|s| !s.trim().is_empty()).map(PathBuf::from).unwrap_or_else(voices_dir);
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let mut name = base_name.clone();
    let mut out = dir.join(format!("{name}.mvt"));
    let mut n = 2;
    while out.exists() {
        name = format!("{base_name}-{n}");
        out = dir.join(format!("{name}.mvt"));
        n += 1;
    }

    emit_progress(&app, Progress { phase: "train".into(), percent: 3, received: 0, total: 0, speed: 0.0, message: "音频预处理".into() });
    let mut cmd = Command::new(helper_path());
    cmd.arg("--audio").arg(&audio_path)
        .arg("--out").arg(&out)
        .arg("--speaker-model").arg(&sp)
        .arg("--gtm-model").arg(&gtm)
        .arg("--cli").arg(cli_path())
        .arg("--key-dir").arg(key_path())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let mut child = cmd.spawn().map_err(|e| format!("启动训练组件失败：{e}"))?;
    let stdout = child.stdout.take().ok_or("无法读取训练进度")?;
    let stderr = child.stderr.take();
    let err_thread = stderr.map(|s| std::thread::spawn(move || {
        let mut b = String::new();
        let mut r = BufReader::new(s);
        let _ = r.read_to_string(&mut b);
        b
    }));
    let reader = BufReader::new(stdout);
    let started = Instant::now();
    for line in reader.lines().flatten() {
        let line = line.trim().to_string();
        if line.starts_with("[stage]") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            let pct = parts.get(2).and_then(|s| s.parse::<u32>().ok()).unwrap_or(10);
            let msg = match parts.get(1).copied().unwrap_or("") {
                "decode" => "音频预处理",
                "embedding" => "提取说话人特征",
                "gtm" => "构建音色记忆",
                "pack" => "打包音色",
                _ => "本地音色建模",
            };
            emit_progress(&app, Progress { phase: "train".into(), percent: pct, received: 0, total: 0, speed: 0.0, message: msg.into() });
        } else if line.starts_with("[error]") {
            emit_progress(&app, Progress { phase: "train".into(), percent: 0, received: 0, total: 0, speed: 0.0, message: line.clone() });
        }
    }
    let status = child.wait().map_err(|e| e.to_string())?;
    let err = err_thread.and_then(|t| t.join().ok()).unwrap_or_default();
    if !status.success() {
        let _ = fs::remove_file(&out);
        let detail = if err.trim().is_empty() { format!("训练失败（退出码 {:?}）", status.code()) } else { err.trim().to_string() };
        return Err(detail);
    }
    if started.elapsed() < Duration::from_millis(900) {
        std::thread::sleep(Duration::from_millis(900) - started.elapsed());
    }
    let desc = serde_json::json!({
        "description": "本地训练音色 · 由 MicLab Trainer 生成；更高质量音色请联系原作者",
        "source": "local"
    });
    let _ = fs::write(dir.join(format!("{name}.json")), serde_json::to_vec_pretty(&desc).unwrap_or_default());
    emit_progress(&app, Progress { phase: "train".into(), percent: 100, received: 0, total: 0, speed: 0.0, message: "音色训练完成".into() });
    Ok(TrainResult { name, path: out.display().to_string(), output_dir: dir.display().to_string() })
}

#[tauri::command]
fn pick_audio() -> Option<String> {
    rfd::FileDialog::new()
        .add_filter("音频文件", &["mp3", "wav"])
        .pick_file()
        .map(|p| p.display().to_string())
}

#[tauri::command]
fn pick_output_dir() -> Option<String> {
    rfd::FileDialog::new().pick_folder().map(|p| p.display().to_string())
}

#[tauri::command]
fn open_path(path: String) -> Result<(), String> {
    let p = PathBuf::from(path);
    if !p.exists() { return Err("路径不存在".into()); }
    let mut cmd = Command::new("explorer.exe");
    if p.is_dir() { cmd.arg(&p); } else { cmd.arg(format!("/select,{}", p.display())); }
    cmd.spawn().map(|_| ()).map_err(|e| e.to_string())
}

fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            get_prefs, accept_agreement, set_prefs, model_status, download_model,
            start_training, pick_audio, pick_output_dir, open_path
        ])
        .run(tauri::generate_context!())
        .expect("error while running MicLab Trainer");
}
