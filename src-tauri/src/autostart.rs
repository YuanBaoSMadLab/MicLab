use anyhow::{bail, Context, Result};
use serde::Serialize;
use std::path::Path;
use winreg::enums::{HKEY_CURRENT_USER, KEY_READ, KEY_WRITE};
use winreg::RegKey;

const RUN_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
const APPROVED_KEY: &str =
    r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run";
const VALUE_NAME: &str = "MicLab";

#[derive(Clone, Debug, Serialize, Default)]
pub struct AutostartStatus {
    pub enabled: bool,
    pub blocked: bool,
    pub run_value: Option<String>,
    pub approved_raw: Option<Vec<u8>>,
}

fn normalized(p: &str) -> String {
    p.trim()
        .trim_matches('"')
        .replace('/', "\\")
        .to_ascii_lowercase()
}

fn current_command(exe: &Path) -> String {
    format!("\"{}\" --autostart", exe.display())
}

fn approved_blocked(raw: &[u8]) -> bool {
    // Windows StartupApproved::Run values: 02/06 = enabled, 03/07/09 = disabled.
    match raw.first().copied() {
        None => false,
        Some(first) => first & 1 == 1,
    }
}

pub fn query(exe: &Path) -> AutostartStatus {
    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    let run_value = hkcu
        .open_subkey_with_flags(RUN_KEY, KEY_READ)
        .ok()
        .and_then(|k| k.get_value::<String, _>(VALUE_NAME).ok());
    let approved_raw = hkcu
        .open_subkey_with_flags(APPROVED_KEY, KEY_READ)
        .ok()
        .and_then(|k| k.get_raw_value(VALUE_NAME).ok())
        .map(|v| v.bytes);

    let expected = normalized(&exe.display().to_string());
    let run_ok = run_value
        .as_deref()
        .map(|v| normalized(v).contains(&expected))
        .unwrap_or(false);
    let blocked = run_ok
        && approved_raw
            .as_deref()
            .map(approved_blocked)
            .unwrap_or(false);

    AutostartStatus {
        enabled: run_ok && !blocked,
        blocked,
        run_value,
        approved_raw,
    }
}

pub fn set_enabled(exe: &Path, enabled: bool) -> Result<AutostartStatus> {
    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    let (run, _) = hkcu
        .create_subkey(RUN_KEY)
        .context("open HKCU Run key")?;
    let (approved, _) = hkcu
        .create_subkey(APPROVED_KEY)
        .context("open StartupApproved key")?;

    if enabled {
        run.set_value(VALUE_NAME, &current_command(exe))
            .context("write Run value")?;
        // Let Windows treat it as enabled again.
        let _ = approved.delete_value(VALUE_NAME);
    } else {
        let _ = run.delete_value(VALUE_NAME);
        let _ = approved.delete_value(VALUE_NAME);
    }
    drop(run);
    drop(approved);

    let status = query(exe);
    if enabled && !status.enabled {
        bail!(
            "系统没有接受自启动设置（可能被 StartupApproved 或安全软件阻止）"
        );
    }
    if !enabled && status.run_value.is_some() {
        bail!("无法删除自启动项");
    }
    Ok(status)
}

pub fn poll(exe: &Path) -> AutostartStatus {
    query(exe)
}
