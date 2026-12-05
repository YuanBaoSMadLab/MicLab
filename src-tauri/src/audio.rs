use anyhow::{bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, SampleRate, StreamConfig, SupportedStreamConfigRange};
use ringbuf::{traits::*, HeapCons, HeapProd, HeapRb};
use serde::Serialize;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use crossbeam_channel::{bounded, Receiver, Sender};

use crate::worker_client::WorkerManager;

pub type WorkerSlot = Arc<Mutex<Option<WorkerManager>>>;

#[derive(Default)]
pub struct AudioStats {
    pub last_us: AtomicU64,
    pub avg_us: AtomicU64,
}

#[derive(Clone, Debug, Serialize)]
pub struct DeviceLists {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub default_input: String,
    pub default_output: String,
}

pub fn list_devices() -> Result<DeviceLists> {
    let host = cpal::default_host();
    let default_input = host
        .default_input_device()
        .and_then(|d| d.name().ok())
        .unwrap_or_default();
    let default_output = host
        .default_output_device()
        .and_then(|d| d.name().ok())
        .unwrap_or_default();
    let inputs = host
        .input_devices()?
        .filter_map(|d| d.name().ok())
        .collect::<Vec<_>>();
    let outputs = host
        .output_devices()?
        .filter_map(|d| d.name().ok())
        .collect::<Vec<_>>();
    Ok(DeviceLists {
        inputs,
        outputs,
        default_input,
        default_output,
    })
}

fn choose_config(device: &Device, input: bool) -> Result<(StreamConfig, u16)> {
    let ranges: Vec<SupportedStreamConfigRange> = if input {
        device.supported_input_configs()?.collect()
    } else {
        device.supported_output_configs()?.collect()
    };
    let wanted = SampleRate(48000);
    for range in ranges {
        if range.sample_format() == SampleFormat::F32
            && range.min_sample_rate() <= wanted
            && range.max_sample_rate() >= wanted
        {
            let channels = range.channels();
            return Ok((
                StreamConfig {
                    channels,
                    sample_rate: wanted,
                    buffer_size: cpal::BufferSize::Default,
                },
                channels,
            ));
        }
    }
    let cfg = if input {
        device.default_input_config()?
    } else {
        device.default_output_config()?
    };
    if cfg.sample_format() != SampleFormat::F32 {
        bail!("设备不支持 F32 采样格式");
    }
    Ok((cfg.config(), cfg.channels()))
}

fn find_device(device: &[Device], name: &str) -> Result<Device> {
    let mut found: Option<Device> = None;
    for d in device {
        if d.name().ok().as_deref() == Some(name) {
            found = Some(d.clone());
            break;
        }
    }
    found.ok_or_else(|| anyhow::anyhow!("找不到设备: {name}"))
}

fn resample_linear(input: &[f32], out_len: usize) -> Vec<f32> {
    if input.is_empty() || out_len == 0 {
        return vec![0.0; out_len];
    }
    if input.len() == out_len {
        return input.to_vec();
    }
    let mut out = Vec::with_capacity(out_len);
    let step = (input.len() as f64 - 1.0) / (out_len as f64 - 1.0).max(1.0);
    for i in 0..out_len {
        let pos = i as f64 * step;
        let i0 = pos.floor() as usize;
        let frac = (pos - i0 as f64) as f32;
        let a = input[i0.min(input.len() - 1)];
        let b = input[(i0 + 1).min(input.len() - 1)];
        out.push(a + (b - a) * frac);
    }
    out
}

struct Runtime {
    _input: cpal::Stream,
    _output: cpal::Stream,
    _monitor: Option<cpal::Stream>,
    stop: Arc<AtomicBool>,
    process: Option<JoinHandle<()>>,
}

impl Drop for Runtime {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.process.take() {
            let _ = h.join();
        }
    }
}

fn build_runtime(
    input_name: &str,
    output_name: &str,
    enabled: Arc<AtomicBool>,
    monitor: bool,
    worker: WorkerSlot,
    stats: Arc<AudioStats>,
    err_slot: Arc<Mutex<Option<String>>>,
) -> Result<Runtime> {
    let host = cpal::default_host();
    let inputs: Vec<Device> = host.input_devices()?.collect();
    let outputs: Vec<Device> = host.output_devices()?.collect();
    let input = find_device(&inputs, input_name)?;
    let output = find_device(&outputs, output_name)?;
    let (in_cfg, in_ch) = choose_config(&input, true)?;
    let (out_cfg, out_ch) = choose_config(&output, false)?;
    let stop = Arc::new(AtomicBool::new(false));

    let (in_prod, in_cons) = HeapRb::<f32>::new(48000 * 4).split();
    let (out_prod, out_cons) = HeapRb::<f32>::new(48000 * 4).split();
    let mut monitor_stream: Option<cpal::Stream> = None;
    let mut mon_prod: Option<HeapProd<f32>> = None;
    if monitor {
        if let Some(dev) = host.default_output_device() {
            let mon_name = dev.name().unwrap_or_default();
            if mon_name != output_name {
                let (mp, mc) = HeapRb::<f32>::new(48000 * 4).split();
                if let Ok((mcfg, mch)) = choose_config(&dev, false) {
                    let mut mcons = mc;
                    let merr = err_slot.clone();
                    match dev.build_output_stream(
                        &mcfg,
                        move |data: &mut [f32], _| {
                            if mcons.occupied_len() > 16800 {
                                let excess = mcons.occupied_len() - 16800;
                                for _ in 0..excess { let _ = mcons.try_pop(); }
                            }
                            for frame in data.chunks_mut(mch as usize) {
                                let v = mcons.try_pop().unwrap_or(0.0);
                                for s in frame.iter_mut() { *s = v; }
                            }
                        },
                        move |e| {
                            if let Ok(mut slot) = merr.lock() {
                                *slot = Some(format!("监听输出错误: {e}"));
                            }
                        },
                        None,
                    ) {
                        Ok(s) => {
                            let _ = s.play();
                            monitor_stream = Some(s);
                            mon_prod = Some(mp);
                        }
                        Err(_) => {}
                    }
                }
            }
        }
    }

    let in_err = err_slot.clone();
    let mut in_prod = in_prod;
    let input_stream = input
        .build_input_stream(
            &in_cfg,
            move |data: &[f32], _| {
                for frame in data.chunks(in_ch as usize) {
                    let sum: f32 = frame.iter().copied().sum();
                    let _ = in_prod.try_push(sum / in_ch as f32);
                }
            },
            move |e| {
                if let Ok(mut slot) = in_err.lock() {
                    *slot = Some(format!("输入设备错误: {e}"));
                }
            },
            None,
        )
        .context("build input stream")?;

    let out_err = err_slot.clone();
    let mut out_cons = out_cons;
    let output_stream = output
        .build_output_stream(
            &out_cfg,
            move |data: &mut [f32], _| {
                if out_cons.occupied_len() > 16800 {
                    let excess = out_cons.occupied_len() - 16800;
                    for _ in 0..excess { let _ = out_cons.try_pop(); }
                }
                for frame in data.chunks_mut(out_ch as usize) {
                    let v = out_cons.try_pop().unwrap_or(0.0);
                    for s in frame.iter_mut() {
                        *s = v;
                    }
                }
            },
            move |e| {
                if let Ok(mut slot) = out_err.lock() {
                    *slot = Some(format!("输出设备错误: {e}"));
                }
            },
            None,
        )
        .context("build output stream")?;

    let stop2 = stop.clone();
    let err2 = err_slot.clone();
    let mut in_cons = in_cons;
    let mut out_prod = out_prod;
    let mut mon_prod = mon_prod;
    let process = thread::spawn(move || {
        let mut buf = Vec::with_capacity(1920);
        while !stop2.load(Ordering::Relaxed) {
            if in_cons.occupied_len() > 24000 {
                let excess = in_cons.occupied_len() - 24000;
                for _ in 0..excess { let _ = in_cons.try_pop(); }
            }
            while buf.len() < 1920 {
                match in_cons.try_pop() {
                    Some(v) => buf.push(v),
                    None => break,
                }
            }
            if buf.len() < 1920 {
                thread::sleep(Duration::from_millis(4));
                continue;
            }
            let block: Vec<f32> = buf.drain(..1920).collect();
            let t0 = std::time::Instant::now();
            if !enabled.load(Ordering::Relaxed) {
                for v in block {
                    let _ = out_prod.try_push(v);
                    if let Some(m) = mon_prod.as_mut() {
                        let _ = m.try_push(v);
                    }
                }
                continue;
            }
            // 120/40 presets both run on 16 kHz; audio block is 40 ms at 48 kHz.
            let down = resample_linear(&block, 640);
            let mut processed = None;
            if let Ok(mut guard) = worker.lock() {
                if let Some(w) = guard.as_mut() {
                    match w.process(&down) {
                        Ok(out) => processed = Some(out),
                        Err(e) => {
                            if let Ok(mut slot) = err2.lock() {
                                *slot = Some(format!("MicyWMD: {e}"));
                            }
                        }
                    }
                } else if let Ok(mut slot) = err2.lock() {
                    *slot = Some("推理进程未就绪".to_string());
                }
            }
            let out16 = processed.unwrap_or_else(|| Vec::new());
            if out16.is_empty() {
                continue;
            }
            // The engine emits a full 120/40 ms chunk, not 40 ms. Preserve its
            // duration: resampling a 130 ms chunk down to 40 ms is what makes
            // the output sound like a squeaking mouse.
            let up = resample_linear(&out16, out16.len() * 3);
            for v in up {
                let _ = out_prod.try_push(v);
                if let Some(m) = mon_prod.as_mut() {
                    let _ = m.try_push(v);
                }
            }
            let us = t0.elapsed().as_micros() as u64;
            stats.last_us.store(us, Ordering::Relaxed);
            let old = stats.avg_us.load(Ordering::Relaxed);
            let avg = if old == 0 { us } else { (old * 9 + us) / 10 };
            stats.avg_us.store(avg, Ordering::Relaxed);
        }
    });

    input_stream.play()?;
    output_stream.play()?;
    Ok(Runtime {
        _input: input_stream,
        _output: output_stream,
        _monitor: monitor_stream,
        stop,
        process: Some(process),
    })
}

enum Cmd {
    Start {
        input: String,
        output: String,
        enabled: Arc<AtomicBool>,
        monitor: bool,
        worker: WorkerSlot,
        stats: Arc<AudioStats>,
        ack: Sender<Result<(), String>>,
    },
    SetEnabled(bool),
    Stop,
    Shutdown,
}

pub struct AudioEngine {
    tx: Sender<Cmd>,
    join: Option<JoinHandle<()>>,
    error: Arc<Mutex<Option<String>>>,
    enabled: Arc<AtomicBool>,
    stats: Arc<AudioStats>,
}

impl AudioEngine {
    pub fn start(
        input: String,
        output: String,
        enabled: bool,
        monitor: bool,
        worker: WorkerSlot,
    ) -> Result<Self> {
        let (tx, rx) = bounded::<Cmd>(16);
        let error = Arc::new(Mutex::new(None::<String>));
        let err2 = error.clone();
        let enabled_flag = Arc::new(AtomicBool::new(enabled));
        let enabled_for_thread = enabled_flag.clone();
        let stats = Arc::new(AudioStats::default());
        let stats_for_thread = stats.clone();
        let join = thread::spawn(move || {
            let mut runtime: Option<Runtime> = None;
            while let Ok(cmd) = rx.recv() {
                match cmd {
                    Cmd::Start { input, output, enabled, monitor, worker, stats, ack } => {
                        runtime = None;
                        match build_runtime(&input, &output, enabled, monitor, worker, stats, err2.clone()) {
                            Ok(rt) => {
                                runtime = Some(rt);
                                let _ = ack.send(Ok(()));
                            }
                            Err(e) => {
                                if let Ok(mut slot) = err2.lock() {
                                    *slot = Some(e.to_string());
                                }
                                let _ = ack.send(Err(e.to_string()));
                            }
                        }
                    }
                    Cmd::SetEnabled(v) => enabled_for_thread.store(v, Ordering::Relaxed),
                    Cmd::Stop => runtime = None,
                    Cmd::Shutdown => break,
                }
            }
            drop(runtime);
        });
        let (ack_tx, ack_rx) = bounded(1);
        tx.send(Cmd::Start {
            input,
            output,
            enabled: enabled_flag.clone(),
            monitor,
            worker,
            stats: stats_for_thread,
            ack: ack_tx,
        })
        .map_err(|_| anyhow::anyhow!("audio thread not available"))?;
        match ack_rx.recv_timeout(Duration::from_secs(8)) {
            Ok(Ok(())) => Ok(Self { tx, join: Some(join), error, enabled: enabled_flag, stats }),
            Ok(Err(e)) => {
                let _ = tx.send(Cmd::Shutdown);
                bail!("启动音频失败: {e}");
            }
            Err(_) => {
                let _ = tx.send(Cmd::Shutdown);
                bail!("启动音频超时");
            }
        }
    }

    pub fn set_enabled(&self, v: bool) {
        self.enabled.store(v, Ordering::Relaxed);
    }

    pub fn last_error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|g| g.clone())
    }

    pub fn stats(&self) -> (f32, f32) {
        let last = self.stats.last_us.load(Ordering::Relaxed) as f32 / 1000.0;
        let avg = self.stats.avg_us.load(Ordering::Relaxed) as f32 / 1000.0;
        (last, avg)
    }

    pub fn stop(&mut self) {
        let _ = self.tx.send(Cmd::Stop);
        let _ = self.tx.send(Cmd::Shutdown);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        self.stop();
    }
}

