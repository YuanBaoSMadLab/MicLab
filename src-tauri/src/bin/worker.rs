use anyhow::{anyhow, bail, Context, Result};
use libloading::{Library, Symbol};
use std::ffi::{c_char, c_void, CStr, CString};
use std::io::{Read, Write};
use std::ptr;
use windows_sys::Win32::System::LibraryLoader::SetDllDirectoryW;

use miclab_lib::ipc::{read_frame, write_frame, Request, Response};

type BundleCreate =
    unsafe extern "C" fn(*const c_char, i32, i32, i32, i32, *mut c_char, i32) -> *mut c_void;
type BundleDestroy = unsafe extern "C" fn(*mut c_void);
type BundleProvider = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type VoiceLoad = unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_char, i32) -> *mut c_void;
type VoiceDestroy = unsafe extern "C" fn(*mut c_void);
type StreamCreate =
    unsafe extern "C" fn(*mut c_void, *mut c_void, i32, u64, *mut c_char, i32) -> *mut c_void;
type StreamDestroy = unsafe extern "C" fn(*mut c_void);
type StreamProcess = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    i32,
    *mut f32,
    i32,
    *mut i32,
    *mut c_char,
    i32,
) -> i32;
type ConvertFile = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *const c_char,
    *const c_char,
    i32,
    u64,
    *mut c_char,
    i32,
) -> i32;

struct Engine {
    _lib: Library,
    bundle_create: BundleCreate,
    bundle_destroy: BundleDestroy,
    bundle_provider: BundleProvider,
    voice_load: VoiceLoad,
    voice_destroy: VoiceDestroy,
    stream_create: StreamCreate,
    stream_destroy: StreamDestroy,
    stream_process: StreamProcess,
    convert_file: ConvertFile,
    bundle: *mut c_void,
    voice: *mut c_void,
    stream: *mut c_void,
    voice_path: String,
    steps: i32,
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() {
                (self.stream_destroy)(self.stream);
            }
            if !self.voice.is_null() {
                (self.voice_destroy)(self.voice);
            }
            if !self.bundle.is_null() {
                (self.bundle_destroy)(self.bundle);
            }
        }
    }
}

fn err_text(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).to_string()
}

impl Engine {
    fn load(engine_dir: &str, models_dir: &str, variant: i32, steps: i32, threads: i32,
            cuda: bool, voice_path: &str) -> Result<Self> {
        let dir = std::path::Path::new(engine_dir);
        let dll_path = dir.join("meanvc.dll");
        if !dll_path.exists() {
            bail!("meanvc.dll not found at {}", dll_path.display());
        }
        // CUDA EP needs cuDNN/cuBLAS next to the executable or on PATH. In the
        // dev build torch ships them; packaged builds put them under runtime\engine.
        let mut search = vec![engine_dir.to_string()];
        if let Ok(p) = std::env::var("MICLAB_CUDA_LIB") {
            if !p.is_empty() {
                search.push(p);
            }
        }
        let torch_lib = r"C:\Users\38820\miniconda3\Lib\site-packages\torch\lib";
        if std::path::Path::new(torch_lib).exists() {
            search.push(torch_lib.to_string());
        }
        let old_path = std::env::var("PATH").unwrap_or_default();
        std::env::set_var("PATH", format!("{};{}", search.join(";"), old_path));
        let wide: Vec<u16> = engine_dir.encode_utf16().chain(std::iter::once(0)).collect();
        unsafe { SetDllDirectoryW(wide.as_ptr()); }
        let lib = unsafe { Library::new(&dll_path) }
            .with_context(|| format!("load {}", dll_path.display()))?;
        unsafe {
            let bundle_create: Symbol<BundleCreate> = lib.get(b"mvc_bundle_create")?;
            let bundle_destroy: Symbol<BundleDestroy> = lib.get(b"mvc_bundle_destroy")?;
            let bundle_provider: Symbol<BundleProvider> = lib.get(b"mvc_bundle_provider")?;
            let voice_load: Symbol<VoiceLoad> = lib.get(b"mvc_voice_load")?;
            let voice_destroy: Symbol<VoiceDestroy> = lib.get(b"mvc_voice_destroy")?;
            let stream_create: Symbol<StreamCreate> = lib.get(b"mvc_stream_create")?;
            let stream_destroy: Symbol<StreamDestroy> = lib.get(b"mvc_stream_destroy")?;
            let stream_process: Symbol<StreamProcess> = lib.get(b"mvc_stream_process")?;
            let convert_file: Symbol<ConvertFile> = lib.get(b"mvc_convert_file")?;
            let mut engine = Engine {
                bundle_create: *bundle_create,
                bundle_destroy: *bundle_destroy,
                bundle_provider: *bundle_provider,
                voice_load: *voice_load,
                voice_destroy: *voice_destroy,
                stream_create: *stream_create,
                stream_destroy: *stream_destroy,
                stream_process: *stream_process,
                convert_file: *convert_file,
                _lib: lib,
                bundle: ptr::null_mut(),
                voice: ptr::null_mut(),
                stream: ptr::null_mut(),
                voice_path: String::new(),
                steps,
            };
            let cmodels = CString::new(models_dir)?;
            let mut err = [0i8; 1024];
            engine.bundle = (engine.bundle_create)(
                cmodels.as_ptr(), variant, threads, 0, cuda as i32,
                err.as_mut_ptr() as *mut c_char, err.len() as i32);
            if engine.bundle.is_null() {
                bail!("load models: {}", err_text(unsafe {
                    std::slice::from_raw_parts(err.as_ptr() as *const u8, err.len())
                }));
            }
            if !voice_path.is_empty() {
                engine.set_voice(voice_path)?;
            }
            Ok(engine)
        }
    }

    fn set_voice(&mut self, path: &str) -> Result<()> {
        let cpath = CString::new(path)?;
        let mut err = [0i8; 1024];
        unsafe {
            // 先加载新音色，成功后再释放旧的；加载失败时当前音色仍保持不变。
            let voice = (self.voice_load)(self.bundle, cpath.as_ptr(),
                                         err.as_mut_ptr() as *mut c_char, err.len() as i32);
            if voice.is_null() {
                bail!("load voice: {}", err_text(std::slice::from_raw_parts(
                    err.as_ptr() as *const u8, err.len())));
            }
            if !self.stream.is_null() {
                (self.stream_destroy)(self.stream);
                self.stream = ptr::null_mut();
            }
            if !self.voice.is_null() {
                (self.voice_destroy)(self.voice);
                self.voice = ptr::null_mut();
            }
            self.voice = voice;
            self.voice_path = path.to_string();
            self.make_stream()
        }
    }

    fn make_stream(&mut self) -> Result<()> {
        if self.voice.is_null() {
            bail!("no voice loaded");
        }
        let mut err = [0i8; 1024];
        unsafe {
            if !self.stream.is_null() {
                (self.stream_destroy)(self.stream);
                self.stream = ptr::null_mut();
            }
            let stream = (self.stream_create)(self.bundle, self.voice, self.steps, 42,
                                              err.as_mut_ptr() as *mut c_char, err.len() as i32);
            if stream.is_null() {
                bail!("create stream: {}", err_text(std::slice::from_raw_parts(
                    err.as_ptr() as *const u8, err.len())));
            }
            self.stream = stream;
        }
        Ok(())
    }

    fn set_steps(&mut self, steps: i32) -> Result<()> {
        self.steps = steps.clamp(1, 4);
        if self.voice.is_null() {
            return Ok(());
        }
        self.make_stream()
    }

    fn provider(&self) -> String {
        unsafe {
            let p = (self.bundle_provider)(self.bundle);
            if p.is_null() {
                return "unknown".to_string();
            }
            CStr::from_ptr(p).to_string_lossy().to_string()
        }
    }

    fn process(&mut self, samples: &[f32]) -> Result<Vec<f32>> {        if self.stream.is_null() {
            bail!("no stream (load a voice first)");
        }
        let cap = samples.len().saturating_mul(4).saturating_add(4096);
        let mut out = vec![0f32; cap];
        let mut out_count = 0i32;
        let mut err = [0i8; 1024];
        let rc = unsafe {
            (self.stream_process)(self.stream, samples.as_ptr(), samples.len() as i32,
                                 out.as_mut_ptr(), cap as i32, &mut out_count,
                                 err.as_mut_ptr() as *mut c_char, err.len() as i32)
        };
        if rc != 0 {
            bail!("process: {}", err_text(unsafe {
                std::slice::from_raw_parts(err.as_ptr() as *const u8, err.len())
            }));
        }
        out.truncate(out_count.max(0) as usize);
        Ok(out)
    }

    fn convert_file(&mut self, input: &str, output: &str, steps: i32, seed: u64) -> Result<()> {
        if self.voice.is_null() {
            bail!("no voice loaded");
        }
        let cinput = CString::new(input)?;
        let coutput = CString::new(output)?;
        let mut err = [0i8; 1024];
        let rc = unsafe {
            (self.convert_file)(self.bundle, self.voice, cinput.as_ptr(), coutput.as_ptr(),
                                steps.clamp(1, 4), seed,
                                err.as_mut_ptr() as *mut c_char, err.len() as i32)
        };
        if rc < 0 {
            bail!("convert: {}", err_text(unsafe {
                std::slice::from_raw_parts(err.as_ptr() as *const u8, err.len())
            }));
        }
        Ok(())
    }
}

fn handle(mut stream: interprocess::local_socket::Stream, engine: &mut Option<Engine>) -> Result<()> {
    loop {
        let req: Request = match read_frame(&mut stream) {
            Ok(v) => v,
            Err(_) => return Ok(()),
        };
        let resp = match req {
            Request::Init { engine_dir, models_dir, variant_ms, steps, threads, cuda, voice_path } => {
                match Engine::load(&engine_dir, &models_dir, variant_ms as i32, steps as i32,
                                   threads as i32, cuda, &voice_path) {
                    Ok(e) => {
                        let provider = e.provider();
                        *engine = Some(e);
                        Response::Ready { provider }
                    }
                    Err(e) => Response::Error { message: e.to_string() },
                }
            }
            Request::SetVoice { path } => {
                let res = engine.as_mut().ok_or_else(|| anyhow!("engine not initialized"))
                    .and_then(|e| e.set_voice(&path));
                match res {
                    Ok(()) => Response::Status { message: "voice changed".into() },
                    Err(e) => Response::Error { message: e.to_string() },
                }
            }
            Request::SetSteps { steps } => {
                let res = engine.as_mut().ok_or_else(|| anyhow!("engine not initialized"))
                    .and_then(|e| e.set_steps(steps as i32));
                match res {
                    Ok(()) => Response::Status { message: "steps changed".into() },
                    Err(e) => Response::Error { message: e.to_string() },
                }
            }
            Request::Process { samples } => {
                let res = engine.as_mut().ok_or_else(|| anyhow!("engine not initialized"))
                    .and_then(|e| e.process(&samples));
                match res {
                    Ok(samples) => Response::Pcm { samples },
                    Err(e) => Response::Error { message: e.to_string() },
                }
            }
            Request::ConvertFile { input, output, steps, seed } => {
                let res = engine.as_mut().ok_or_else(|| anyhow!("engine not initialized"))
                    .and_then(|e| e.convert_file(&input, &output, steps as i32, seed));
                match res {
                    Ok(()) => Response::Status { message: output },
                    Err(e) => Response::Error { message: e.to_string() },
                }
            }
            Request::Reset => Response::Status { message: "reset not needed".into() },
            Request::Ping => Response::Pong,
            Request::Shutdown => return Ok(()),
        };
        write_frame(&mut stream, &resp)?;
    }
}

fn main() -> Result<()> {
    let mut socket = String::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--socket" {
            socket = args.next().unwrap_or_default();
        }
    }
    if socket.is_empty() {
        bail!("missing --socket");
    }
    use interprocess::local_socket::{prelude::*, GenericNamespaced, ListenerOptions};
    let name = socket.to_ns_name::<GenericNamespaced>()?;
    let listener = ListenerOptions::new().name(name).create_sync()?;
    let mut engine = None;
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                if let Err(_) = handle(stream, &mut engine) {
                    break;
                }
                // one client only; parent restarts worker if needed
                break;
            }
            Err(_) => break,
        }
    }
    Ok(())
}
