//! 轻量文件日志：把启动信息、命令错误、界面报错、worker 子进程输出等写入
//! `%APPDATA%\MicLab\logs\miclab.log`（可用 MICLAB_DATA_DIR 覆盖）。
//! 不引入额外 crate，时间直接取 Windows 本地时间。

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::SYSTEMTIME;
use windows_sys::Win32::System::SystemInformation::GetLocalTime;

const MAX_LOG_BYTES: u64 = 2 * 1024 * 1024;

static LOG_PATH: Mutex<Option<PathBuf>> = Mutex::new(None);
static WRITE_LOCK: Mutex<()> = Mutex::new(());
static LAST_UI_ERROR: Mutex<Option<(String, Instant)>> = Mutex::new(None);

fn local_time() -> String {
    // SAFETY: GetLocalTime 只写入我们提供的有效结构体。
    unsafe {
        let mut st: SYSTEMTIME = std::mem::zeroed();
        GetLocalTime(&mut st);
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03}",
            st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond, st.wMilliseconds
        )
    }
}

/// 超限时滚动日志。注意 Windows 上 rename 到已存在的目标会失败，必须先删旧备份。
fn rotate_if_needed(path: &Path, dir: &Path) {
    if fs::metadata(path).map(|m| m.len()).unwrap_or(0) <= MAX_LOG_BYTES {
        return;
    }
    let backup = dir.join("miclab.log.1");
    if backup.exists() {
        let _ = fs::remove_file(&backup);
    }
    if let Err(e) = fs::rename(path, &backup) {
        // 极端情况下删掉旧日志，保证新日志能继续写入，避免永久卡死。
        let _ = fs::remove_file(path);
        eprintln!("滚动日志失败: {e}");
    }
}

/// 尽早初始化：只依赖数据目录，不依赖配置。必须在 Config::load() 之前调用，
/// 这样配置读取阶段的崩溃也能被记录。
pub fn early_init() {
    let dir = crate::config::logs_dir();
    if let Err(e) = fs::create_dir_all(&dir) {
        eprintln!("创建日志目录失败: {e}");
        return;
    }
    let path = dir.join("miclab.log");
    rotate_if_needed(&path, &dir);
    *LOG_PATH.lock().unwrap() = Some(path);
    log("INFO", "启动", "===== MicLab 启动（日志已就绪） =====");
    let exe = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "未知".to_string());
    log("INFO", "启动", &format!("程序: {exe}"));
    log("INFO", "启动", &format!("数据目录: {}", crate::config::app_data_dir().display()));
    log("INFO", "启动", &format!("命令行: {:?}", std::env::args().collect::<Vec<_>>()));
}

/// 配置加载完成后补写配置详情。
pub fn init(cfg: &crate::config::Config) {
    log(
        "INFO",
        "启动",
        &format!(
            "配置 backend={} preset={}ms steps={} threads={} game_mode={} engine='{}' models='{}' voice='{}'",
            cfg.backend, cfg.preset_ms, cfg.steps, cfg.threads, cfg.game_mode,
            cfg.engine_dir, cfg.models_dir, cfg.voice_path
        ),
    );
    log(
        "INFO",
        "启动",
        &format!(
            "GPU 检测: cuda_available={} nvcuda.dll={}",
            crate::config::cuda_available(cfg),
            std::env::var("SystemRoot")
                .map(|r| Path::new(&r).join("System32").join("nvcuda.dll").exists())
                .unwrap_or(false)
        ),
    );
}

/// 返回当前日志文件路径，供界面"打开日志"按钮使用。
pub fn log_path() -> Option<PathBuf> {
    LOG_PATH.lock().unwrap().clone()
}

/// 追加一行日志。level 建议 INFO / WARN / ERROR / FATAL。
pub fn log(level: &str, target: &str, message: &str) {
    let path = LOG_PATH.lock().unwrap().clone();
    let Some(path) = path else { return };
    let _guard = WRITE_LOCK.lock().unwrap();
    if let Some(dir) = path.parent() {
        rotate_if_needed(&path, dir);
    }
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(
            file,
            "[{}] [{:<5}] [{}] {}",
            local_time(),
            level,
            target,
            message
        );
        let _ = file.flush();
    }
}

/// 界面报错去重写盘：状态栏每 2 秒刷新一次，同样的红字会被反复上报，
/// 若不合并会把启动信息冲掉，反而看不到真正关键的报错。
pub fn log_ui_error(message: &str) {
    let msg = message.trim();
    if msg.is_empty() {
        return;
    }
    let mut last = LAST_UI_ERROR.lock().unwrap();
    let now = Instant::now();
    if let Some((prev, at)) = last.as_ref() {
        if prev == msg && now.duration_since(*at) < Duration::from_secs(30) {
            return;
        }
    }
    *last = Some((msg.to_string(), now));
    drop(last);
    log("ERROR", "界面", msg);
}
