use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};

pub const MAX_FRAME: usize = 8 * 1024 * 1024;

#[derive(Debug, Serialize, Deserialize)]
pub enum Request {
    Init {
        engine_dir: String,
        models_dir: String,
        variant_ms: u32,
        steps: u32,
        threads: u32,
        cuda: bool,
        voice_path: String,
    },
    SetVoice {
        path: String,
    },
    SetSteps {
        steps: u32,
    },
    Process {
        samples: Vec<f32>,
    },
    ConvertFile {
        input: String,
        output: String,
        steps: u32,
        seed: u64,
    },
    Reset,
    Ping,
    Shutdown,
}

#[derive(Debug, Serialize, Deserialize)]
pub enum Response {
    Ready { provider: String },
    Pcm { samples: Vec<f32> },
    Pong,
    Error { message: String },
    Status { message: String },
}

pub fn write_frame<W: Write, T: Serialize>(w: &mut W, msg: &T) -> Result<()> {
    let data = bincode::serialize(msg)?;
    if data.len() > MAX_FRAME {
        bail!("frame too large: {}", data.len());
    }
    w.write_all(&(data.len() as u32).to_le_bytes())?;
    w.write_all(&data)?;
    w.flush()?;
    Ok(())
}

pub fn read_frame<R: Read, T: for<'de> Deserialize<'de>>(r: &mut R) -> Result<T> {
    let mut len = [0u8; 4];
    r.read_exact(&mut len).context("read frame length")?;
    let n = u32::from_le_bytes(len) as usize;
    if n == 0 || n > MAX_FRAME {
        bail!("invalid frame length {n}");
    }
    let mut data = vec![0u8; n];
    r.read_exact(&mut data).context("read frame body")?;
    Ok(bincode::deserialize(&data)?)
}
