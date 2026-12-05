use anyhow::{bail, Context, Result};
use interprocess::local_socket::{prelude::*, GenericNamespaced, Stream};
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use uuid::Uuid;

use crate::config::Config;
use crate::ipc::{read_frame, write_frame, Request, Response};
use crate::job::JobObject;

pub type WorkerSlot = Arc<Mutex<Option<WorkerManager>>>;

/// C++ 引擎用窄字符(const char*)路径，在中文版 Windows 上按 GBK 解析；
/// Rust 传的是 UTF-8 字节。只要路径里任何一段含中文（音色名、中文用户名下的
/// %TEMP% / AppData），引擎就打不开。因此物化文件必须放在【整条都是 ASCII】
/// 的目录里，而不只是把文件名换成 hash。
fn ascii_cache_dir() -> Result<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    // ProgramData 默认是 C:\ProgramData（纯 ASCII），所有用户可写，首选。
    if let Some(pd) = std::env::var_os("ProgramData") {
        candidates.push(PathBuf::from(pd).join("MicLab").join("voices"));
    }
    candidates.push(PathBuf::from(r"C:\ProgramData\MicLab\voices"));
    // 最后兜底：临时目录（若用户名是英文则本身即 ASCII）。
    candidates.push(std::env::temp_dir().join("MicLab-voices"));

    for dir in candidates {
        // 关键：整条路径必须纯 ASCII，含中文用户名直接跳过。
        if !dir.to_string_lossy().is_ascii() {
            continue;
        }
        if std::fs::create_dir_all(&dir).is_ok() {
            let probe = dir.join(".write_probe");
            if std::fs::write(&probe, b"1").is_ok() {
                let _ = std::fs::remove_file(&probe);
                return Ok(dir);
            }
        }
    }
    bail!("找不到纯 ASCII 且可写的音色缓存目录")
}

/// The C++ C API uses narrow file paths. Chinese timbre filenames therefore need
/// an ASCII hardlink/copy for the engine, while the app keeps the original name.
fn materialize_voice(path: &str) -> Result<String> {
    if path.is_empty() || path.is_ascii() {
        return Ok(path.to_string());
    }
    let data = std::fs::read(path).with_context(|| format!("read voice {path}"))?;
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(&data);
    let digest = hex::encode(h.finalize());
    let dir = ascii_cache_dir()?;
    let dst = dir.join(format!("{digest}.mvt"));
    if !dst.exists() || std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(0) != data.len() as u64 {
        std::fs::write(&dst, &data)?;
    }
    let ascii_path = dst.display().to_string();
    crate::logger::log("INFO", "音色", &format!("中文音色已物化为 ASCII 路径: {ascii_path}"));
    Ok(ascii_path)
}

pub struct WorkerManager {
    pub socket: String,
    pub provider: String,
    /// 引擎实际使用的后端；无 GPU 回退后为 false。
    pub using_cuda: bool,
    child: Child,
    _job: JobObject,
    stream: Stream,
    last_error: Option<String>,
}

impl WorkerManager {
    pub fn start(cfg: &Config, voice_path: &str) -> Result<Self> {
        let exe = std::env::current_exe().context("current exe")?;
        let worker = exe
            .parent()
            .map(|p| p.join("miclab-worker.exe"))
            .context("exe dir")?;
        if !worker.exists() {
            bail!("找不到 miclab-worker.exe（{}）", worker.display());
        }
        let socket = format!("miclab-{}", Uuid::new_v4());
        let mut child = Command::new(&worker)
            .arg("--socket")
            .arg(&socket)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .creation_flags(0x08000000) // CREATE_NO_WINDOW
            .spawn()
            .with_context(|| format!("spawn {}", worker.display()))?;

        // 以前 stdout/stderr 直接丢弃，worker 里的 CUDA / 音色 / 引擎失败
        // 全部查不到。现在把两个输出流接进日志线程，进程退出后线程自然结束。
        if let Some(out) = child.stdout.take() {
            std::thread::spawn(move || {
                use std::io::{BufRead, BufReader};
                for line in BufReader::new(out).lines() {
                    match line {
                        Ok(l) if !l.trim().is_empty() => {
                            crate::logger::log("INFO", "worker-out", &l);
                        }
                        Ok(_) => {}
                        Err(e) => {
                            crate::logger::log("WARN", "worker-out", &format!("读取 stdout 失败: {e}"));
                            break;
                        }
                    }
                }
            });
        }
        if let Some(err) = child.stderr.take() {
            std::thread::spawn(move || {
                use std::io::{BufRead, BufReader};
                for line in BufReader::new(err).lines() {
                    match line {
                        Ok(l) if !l.trim().is_empty() => {
                            crate::logger::log("ERROR", "worker-err", &l);
                        }
                        Ok(_) => {}
                        Err(e) => {
                            crate::logger::log("WARN", "worker-err", &format!("读取 stderr 失败: {e}"));
                            break;
                        }
                    }
                }
            });
        }

        let job = JobObject::create()?;
        if let Err(e) = job.assign_pid(child.id()) {
            let mut child = child;
            let _ = child.kill();
            return Err(e);
        }

        let mut stream = None;
        for _ in 0..100 {
            let name = socket.clone().to_ns_name::<GenericNamespaced>()?;
            match Stream::connect(name) {
                Ok(s) => {
                    stream = Some(s);
                    break;
                }
                Err(_) => std::thread::sleep(Duration::from_millis(50)),
            }
        }
        let mut stream = stream.ok_or_else(|| anyhow::anyhow!("worker 没有在 5 秒内启动"))?;

        // 无 GPU / 缺少 CUDA 运行时时直接用 CPU 初始化；若检测通过但引擎仍初始化
        // 失败（驱动版本不匹配等），再用 CPU 重试一次。
        let want_cuda = cfg.cuda() && crate::config::cuda_available(cfg);
        let voice = materialize_voice(voice_path)?;
        let init_req = |cuda: bool| Request::Init {
            engine_dir: cfg.engine_dir.clone(),
            models_dir: cfg.models_for_preset().display().to_string(),
            variant_ms: cfg.preset_ms,
            steps: cfg.steps,
            threads: cfg.threads,
            cuda,
            voice_path: voice.clone(),
        };

        write_frame(&mut stream, &init_req(want_cuda))?;
        let (provider, using_cuda) = match read_frame::<_, Response>(&mut stream)? {
            Response::Ready { provider } => (provider, want_cuda),
            Response::Error { message } if want_cuda => {
                crate::logger::log(
                    "WARN",
                    "GPU 回退",
                    &format!("CUDA 初始化失败，自动改用 CPU 推理: {message}"),
                );
                write_frame(&mut stream, &init_req(false))?;
                match read_frame::<_, Response>(&mut stream)? {
                    Response::Ready { provider } => (provider, false),
                    Response::Error { message: fallback } => {
                        let mut child = child;
                        let _ = child.kill();
                        bail!("CPU 回退也失败: {fallback}（原 CUDA 错误: {message}）");
                    }
                    other => {
                        let mut child = child;
                        let _ = child.kill();
                        bail!("CPU 回退返回异常: {other:?}");
                    }
                }
            }
            Response::Error { message } => {
                let mut child = child;
                let _ = child.kill();
                bail!("worker 初始化失败: {message}")
            }
            other => {
                let mut child = child;
                let _ = child.kill();
                bail!("worker 初始化返回异常: {other:?}");
            }
        };

        Ok(Self {
            socket,
            provider,
            using_cuda,
            child,
            _job: job,
            stream,
            last_error: None,
        })
    }

    pub fn set_voice(&mut self, path: &str) -> Result<()> {
        let req = Request::SetVoice { path: materialize_voice(path)? };
        self.request(req)?;
        Ok(())
    }

    pub fn set_steps(&mut self, steps: u32) -> Result<()> {
        self.request(Request::SetSteps { steps })?;
        Ok(())
    }

    pub fn process(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        let req = Request::Process { samples: samples.to_vec() };
        match self.request(req)? {
            Response::Pcm { samples } => Ok(samples),
            other => bail!("worker 返回异常: {other:?}"),
        }
    }

    pub fn convert_file(&mut self, input: &str, output: &str, steps: u32) -> Result<()> {
        self.request(Request::ConvertFile {
            input: input.to_string(),
            output: output.to_string(),
            steps,
            seed: 42,
        })?;
        Ok(())
    }

    fn request(&mut self, req: Request) -> Result<Response> {
        write_frame(&mut self.stream, &req)?;
        let resp = read_frame::<_, Response>(&mut self.stream)?;
        match resp {
            Response::Error { message } => {
                self.last_error = Some(message.clone());
                bail!(message)
            }
            other => {
                self.last_error = None;
                Ok(other)
            }
        }
    }

    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    pub fn stop(&mut self) {
        let _ = write_frame(&mut self.stream, &Request::Shutdown);
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for WorkerManager {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn worker_exe_exists() -> bool {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("miclab-worker.exe")))
        .map(|p| p.exists())
        .unwrap_or(false)
}

pub fn engine_ready(cfg: &Config) -> (bool, String) {
    let engine = PathBuf::from(&cfg.engine_dir);
    let models = cfg.models_for_preset();
    let dll = engine.join("meanvc.dll");
    if !dll.exists() {
        return (false, format!("缺少 {}", dll.display()));
    }
    if !models.exists() {
        return (false, format!("缺少模型目录 {}", models.display()));
    }
    (true, String::new())
}
