const $ = (id) => document.getElementById(id);
const invoke = window.__TAURI__?.core?.invoke;

let state = null;
let draft = null;
let dirty = false;
let busy = false;
let voiceColumns = 4;
let currentPage = "live";
let fileItems = [];
let outputFiles = [];
let fileVoice = "";
let selectedFiles = new Set();

let lastLoggedError = "";
function showError(message) {
  const text = message ? String(message) : "";
  // 状态栏每 2 秒刷新，同样的红字不要重复刷进日志（否则关键日志被冲掉）。
  if (text && text !== lastLoggedError && typeof invoke === "function") {
    lastLoggedError = text;
    invoke("log_error", { message: text }).catch(() => {});
  }
  if (!text) lastLoggedError = "";
  for (const id of ["error", "file-error"]) {
    const el = $(id);
    if (!el) continue;
    el.textContent = text;
    el.classList.toggle("hidden", !text);
  }
}

// 前端自身崩溃也要落盘，否则界面一片空白却查不到原因。
window.addEventListener("error", (e) => {
  const msg = `前端未捕获异常: ${e.message || ""} @ ${e.filename || ""}:${e.lineno || 0}`;
  if (typeof invoke === "function") invoke("log_error", { message: msg }).catch(() => {});
});
window.addEventListener("unhandledrejection", (e) => {
  const r = e.reason;
  const msg = `前端未处理的 Promise: ${r && r.message ? r.message : (r || "未知")}`;
  if (typeof invoke === "function") invoke("log_error", { message: msg }).catch(() => {});
});

function setBusy(on, text) {
  busy = on;
  $("loading").classList.toggle("hidden", !on);
  if (on) {
    $("loading").querySelector("span").textContent = text || "正在加载模型 / 切换推理配置，请稍候，不要关闭窗口。";
  }
}

function setPill(text, kind) {
  const p = $("pill");
  p.textContent = text;
  p.className = "pill" + (kind ? " " + kind : "");
}

function syncDraft(force) {
  if (!state) return;
  if (force || !dirty || !draft) {
    draft = { ...state.config };
    dirty = false;
  }
}

function markDirty() {
  dirty = true;
  $("apply").textContent = "保存设置 • 未保存";
}

function fillSelect(select, values, current, placeholder) {
  select.innerHTML = "";
  const empty = document.createElement("option");
  empty.value = "";
  empty.textContent = placeholder;
  select.appendChild(empty);
  for (const v of values || []) {
    const o = document.createElement("option");
    o.value = v;
    o.textContent = v;
    select.appendChild(o);
  }
  select.value = current && (values || []).includes(current) ? current : "";
}

function render(s, force) {
  state = s;
  syncDraft(force);
  const c = draft;
  const enabled = !!state.config.micywmd;
  $("micywmd").checked = enabled;
  $("hero-title").textContent = s.loading ? "加载中…" : enabled ? "MicyWMD 运行中" : "MicyWMD 已关闭";
  $("hero-sub").textContent = s.loading
    ? "正在加载模型/推理配置，请稍候，不要关闭窗口"
    : enabled
      ? "输入正在经过变声推理，输出到所选虚拟声卡端点"
      : "输入原样直通到所选输出端点，不经过推理";
  setPill(s.loading ? "加载中" : enabled ? "运行中" : "已关闭",
    s.loading ? "" : enabled ? "ok" : "");

  fillSelect($("input-device"), s.devices?.inputs, c.input_device, "选择输入麦克风");
  fillSelect($("output-device"), s.devices?.outputs, c.output_device, "选择虚拟声卡输入端点");
  $("steps").value = c.steps;
  $("steps-value").textContent = c.steps;
  $("game_mode").checked = !!c.game_mode;
  $("monitor").textContent = c.monitor ? "监听：开" : "监听";
  $("monitor").classList.toggle("active", !!c.monitor);
  $("monitor-state").textContent = c.monitor ? "开启（默认输出）" : "关闭";
  document.querySelectorAll("#preset button").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.value) === Number(c.preset_ms));
  });
  document.querySelectorAll("#backend button").forEach((b) => {
    b.classList.toggle("active", b.dataset.value === c.backend);
  });
  $("apply").textContent = dirty ? "保存设置 • 未保存" : "保存设置";

  $("provider").textContent = s.worker_ready ? (s.provider || "worker") : "worker 未就绪";
  $("worker").textContent = s.worker_ready ? `PID ${s.worker_pid}` : "未启动";
  $("audio").textContent = s.audio_error ? "故障" : (enabled ? "运行" : "直通");
  $("engine").textContent = s.engine_error ? s.engine_error : "就绪";

  const vn = $("voice-notice");
  if (vn) {
    const note = s.voice_notice || "";
    $("voice-notice-text").textContent = note;
    vn.classList.toggle("hidden", !note);
  }

  renderVoiceList(s);
  // 文件转换页的音色由用户自己选，不再被 apply_settings 后的强制刷新
  // 重置成 config.voice_path（那通常正是默认“元宝”）。
  renderFileVoices(s);
  const selected = (s.voices || []).find((v) => v.path === draft.voice_path);
  $("voice-name").textContent = selected ? selected.name : "未选择音色";

  $("settings").classList.toggle("hidden", $("settings").dataset.open !== "1");
  $("loading").classList.toggle("hidden", !(busy || s.loading));
  const err = s.audio_error || s.engine_error || s.device_error || s.error;
  showError(err);
}

async function refreshState(force) {
  if (!invoke) return;
  try {
    const s = await invoke("get_state");
    render(s, force);
  } catch (e) {
    showError(String(e));
  }
}

function fileUrl(path) {
  try { return window.__TAURI__.core.convertFileSrc(path); }
  catch (_) { return ""; }
}

function fallbackThumb(name) {
  const d = document.createElement("div");
  d.className = "voice-thumb fallback";
  d.textContent = (name || "?").trim().charAt(0).toUpperCase();
  return d;
}

function renderVoiceList(s) {
  const query = ($("voice-search")?.value || "").trim().toLowerCase();
  const box = $("voices");
  document.documentElement.style.setProperty("--voice-cols", String(voiceColumns));
  box.innerHTML = "";
  const list = (s.voices || []).filter((v) => !query || v.name.toLowerCase().includes(query));
  if (!list.length) {
    const empty = document.createElement("div");
    empty.className = "muted";
    empty.style.padding = "8px 2px";
    empty.textContent = query ? "没有匹配的音色" : "还没有导入音色";
    box.appendChild(empty);
    return;
  }
  for (const v of list) {
    const row = document.createElement("div");
    row.className = "voice-item" + (draft?.voice_path === v.path ? " active" : "");
    row.title = v.description || v.path;
    if (v.thumb) {
      const img = document.createElement("img");
      img.className = "voice-thumb";
      img.alt = "";
      invoke("thumb_data", { path: v.thumb }).then((url) => { img.src = url; })
        .catch(() => { img.replaceWith(fallbackThumb(v.name)); });
      row.appendChild(img);
    } else {
      row.appendChild(fallbackThumb(v.name));
    }
    const meta = document.createElement("div");
    meta.className = "voice-meta";
    const nm = document.createElement("span");
    nm.className = "voice-name-text";
    nm.textContent = v.name;
    const desc = document.createElement("span");
    desc.className = "voice-desc";
    const firstLine = (v.description || "").split(/\r?\n/).find((x) => x.trim()) || "";
    desc.textContent = firstLine || (v.thumb ? "已关联封面" : "MVT 音色");
    desc.title = v.description || "";
    const src = document.createElement("span");
    src.className = "voice-source";
    src.textContent = (v.source === "local" || v.source === "owner") ? "我自己训练" : "通用";
    src.title = src.textContent === "我自己训练" ? "使用本机/作者信任密钥签发" : "使用公共信任密钥签发";
    meta.append(nm, desc, src);
    const rm = document.createElement("button");
    rm.className = "rm";
    rm.textContent = "×";
    rm.title = "删除本地音色";
    rm.onclick = async (e) => {
      e.stopPropagation();
      if (!confirm(`删除音色 ${v.name}？`)) return;
      try { await invoke("remove_voice", { path: v.path }); await refreshState(true); }
      catch (err) { showError(String(err)); }
    };
    row.onclick = () => {
      draft.voice_path = v.path;
      markDirty();
      renderVoiceList(s);
      const sel = (s.voices || []).find((x) => x.path === v.path);
      $("voice-name").textContent = sel ? sel.name : "未选择音色";
    };
    row.append(meta, rm);
    box.appendChild(row);
  }
}

function renderFileVoices(s) {
  const sel = $("file-voice");
  if (!sel) return;
  const voices = s.voices || [];
  if (!fileVoice) fileVoice = s.config.voice_path || voices[0]?.path || "";
  const current = voices.some((v) => v.path === fileVoice) ? fileVoice : (voices[0]?.path || "");
  fileVoice = current;
  sel.innerHTML = "";
  if (!voices.length) {
    const o = document.createElement("option");
    o.value = "";
    o.textContent = "请先在实时页面导入音色";
    sel.appendChild(o);
    return;
  }
  for (const v of voices) {
    const o = document.createElement("option");
    o.value = v.path;
    o.textContent = v.name;
    sel.appendChild(o);
  }
  sel.value = current;
}

async function refreshStatus() {
  if (!invoke || busy) return;
  try {
    const st = await invoke("get_status");
    if (st) {
      $("provider").textContent = st.worker_ready ? (st.provider || "worker") : "worker 未就绪";
      $("worker").textContent = st.worker_ready ? `PID ${st.worker_pid}` : "未启动";
      $("audio").textContent = st.audio_error ? "故障" : (st.micywmd ? "运行" : "直通");
      $("engine").textContent = st.engine_error ? st.engine_error : "就绪";
      $("hero-title").textContent = st.loading ? "加载中…" : st.micywmd ? "MicyWMD 运行中" : "MicyWMD 已关闭";
      setPill(st.loading ? "加载中" : st.micywmd ? "运行中" : "已关闭", st.loading ? "" : st.micywmd ? "ok" : "");
      $("loading").classList.toggle("hidden", !st.loading && !busy);
      showError(st.audio_error || st.engine_error || st.error);
      if (state && st.micywmd !== state.config.micywmd && !dirty) {
        refreshState(true);
      }
    }
  } catch (_) {}
}

function applyDraft() {
  if (!draft) return;
  return (async () => {
    setBusy(true, "正在应用设置并重启推理/音频，请稍候…");
    try {
      const s = await invoke("apply_settings", {
        input: draft.input_device,
        output: draft.output_device,
        presetMs: Number(draft.preset_ms),
        steps: Number(draft.steps),
        backend: draft.backend,
        gameMode: !!draft.game_mode,
        monitor: !!draft.monitor,
        voicePath: draft.voice_path || "",
      });
      render(s, true);
      showError("");
    } catch (e) {
      showError(String(e));
      await refreshState(false);
    } finally {
      setBusy(false);
    }
  })();
}

async function toggleMicywmd(enabled) {
  if (dirty) {
    showError("请先点击“保存设置”，保存音色和推理设置后再开启 MicyWMD。");
    $("micywmd").checked = !!state?.config?.micywmd;
    return;
  }
  setBusy(true, enabled ? "正在加载模型，请稍候，不要关闭窗口…" : "正在关闭 MicyWMD…");
  try {
    const s = await invoke("set_micywmd", { enabled });
    render(s, true);
    showError("");
  } catch (e) {
    showError(String(e));
    await refreshState(true);
  } finally {
    setBusy(false);
  }
}

async function refreshAutostart() {
  try {
    const a = await invoke("get_autostart");
    $("autostart").checked = !!a.enabled;
    $("autostart-sub").textContent = a.blocked
      ? "已关闭（被系统阻止）" : a.enabled ? "已开启，下次登录自动启动" : "已关闭";
    $("autostart-blocked").classList.toggle("hidden", !a.blocked);
  } catch (e) {
    $("autostart-sub").textContent = "查询失败";
  }
}

$("micywmd").addEventListener("change", (e) => toggleMicywmd(e.target.checked));
$("apply").onclick = () => applyDraft();
$("refresh-devices").onclick = () => refreshState(false);
$("voice-search").addEventListener("input", () => { if (state) renderVoiceList(state); });
$("open-voices").onclick = async () => {
  try { await invoke("open_path", { path: await invoke("voices_dir") }); }
  catch (e) { showError(String(e)); }
};
$("voice-notice-close").onclick = async () => {
  try { await invoke("dismiss_voice_notice"); } catch (_) {}
  $("voice-notice").classList.add("hidden");
  if (state) state.voice_notice = null;
};

$("input-device").addEventListener("change", async (e) => {
  try {
    const s = await invoke("set_devices", { input: e.target.value, output: $("output-device").value });
    if (draft) draft.input_device = e.target.value;
    state = s; render(s, false);
  } catch (err) { showError(String(err)); await refreshState(false); }
});
$("output-device").addEventListener("change", async (e) => {
  try {
    const s = await invoke("set_devices", { input: $("input-device").value, output: e.target.value });
    if (draft) draft.output_device = e.target.value;
    state = s; render(s, false);
  } catch (err) { showError(String(err)); await refreshState(false); }
});
$("steps").addEventListener("input", (e) => { draft.steps = Number(e.target.value); $("steps-value").textContent = e.target.value; markDirty(); });
$("game_mode").addEventListener("change", (e) => { draft.game_mode = e.target.checked; markDirty(); });
$("monitor").onclick = async () => {
  try {
    const s = await invoke("set_monitor", { enabled: !state.config.monitor });
    state = s;
    if (draft) draft.monitor = s.config.monitor;
    render(s, false);
  } catch (e) { showError(String(e)); }
};

document.querySelectorAll("#preset button").forEach((b) => {
  b.onclick = () => {
    draft.preset_ms = Number(b.dataset.value);
    document.querySelectorAll("#preset button").forEach((x) => x.classList.toggle("active", x === b));
    markDirty();
  };
});
document.querySelectorAll("#backend button").forEach((b) => {
  b.onclick = () => {
    draft.backend = b.dataset.value;
    document.querySelectorAll("#backend button").forEach((x) => x.classList.toggle("active", x === b));
    markDirty();
  };
});

$("settings-open").onclick = async () => {
  $("settings").dataset.open = "1";
  $("settings").classList.remove("hidden");
  if (state) $("start_minimized").checked = !!state.config.start_minimized;
  await refreshAutostart();
};
$("settings-close").onclick = $("settings-done").onclick = () => {
  $("settings").dataset.open = "0";
  $("settings").classList.add("hidden");
};
$("autostart").addEventListener("change", async (e) => {
  const enabled = e.target.checked;
  try {
    await invoke("set_autostart", { enabled });
  } catch (err) {
    showError(String(err));
  }
  await refreshAutostart();
});
$("re-enable").onclick = async () => {
  try { await invoke("set_autostart", { enabled: true }); }
  catch (e) { showError(String(e)); }
  await refreshAutostart();
};
$("start_minimized").addEventListener("change", async (e) => {
  try { await invoke("set_start_minimized", { value: e.target.checked }); }
  catch (err) { showError(String(err)); }
});
$("theme").onclick = async () => {
  const cur = document.documentElement.dataset.theme;
  const next = cur === "light" ? "dark" : "light";
  document.documentElement.dataset.theme = next;
  try { await invoke("set_theme", { value: next }); } catch (_) {}
};

async function setupDrop() {
  try {
    const { listen } = window.__TAURI__.event;
    await listen("tauri://drag-enter", () => $("drop").classList.add("over"));
    await listen("tauri://drag-leave", () => $("drop").classList.remove("over"));
    await listen("tauri://drag-drop", async (event) => {
      $("drop").classList.remove("over");
      $("file-drop")?.classList.remove("over");
      const paths = event.payload?.paths || [];
      if (currentPage === "file") {
        const audio = paths.filter((p) => /\.(mp3|wav)$/i.test(p));
        if (!audio.length) { showError("文件转换只支持 MP3 / WAV"); return; }
        const added = audio.filter((p) => !fileItems.includes(p));
        fileItems = fileItems.concat(added);
        added.forEach((p) => selectedFiles.add(p));
        renderFileList();
        return;
      }
      const path = paths.find((p) => p.toLowerCase().endsWith(".mvt"));
      if (!path) { showError("只支持 .mvt 音色文件"); return; }
      setBusy(true, "正在导入音色…");
      try {
        const saved = await invoke("import_voice", { path });
        await refreshState(true);
        draft.voice_path = saved;
        markDirty();
        renderVoiceList(state);
        const sel = (state.voices || []).find((x) => x.path === saved);
        $("voice-name").textContent = sel ? sel.name : "未选择音色";
        showError("");
      } catch (e) {
        showError(String(e));
      } finally {
        setBusy(false);
      }
    });
    await listen("state-changed", async () => { await refreshState(false); });
  } catch (_) {}
}

async function init() {
  try {
    const s = await invoke("get_state");
    document.documentElement.dataset.theme = s.config.theme === "light" ? "light" : "dark";
    render(s, true);
    initLicense(s);
    initFixNotice(s);
  } catch (e) {
    showError(String(e));
  }
  setupDrop();
  setInterval(refreshStatus, 2000);
}

init();
setInterval(() => {
  if ($("settings").dataset.open === "1") refreshAutostart();
}, 2000);
document.querySelectorAll('#voice-cols button').forEach((b) => {
  b.onclick = () => {
    voiceColumns = Number(b.dataset.cols);
    document.querySelectorAll('#voice-cols button').forEach((x) => x.classList.toggle('active', x === b));
    if (state) renderVoiceList(state);
  };
});

function switchPage(page) {
  currentPage = page;
  $("page-live").classList.toggle("hidden", page !== "live");
  $("page-file").classList.toggle("hidden", page !== "file");
  $("tab-live").classList.toggle("active", page === "live");
  $("tab-file").classList.toggle("active", page === "file");
  $("apply").classList.toggle("hidden", page !== "live");
  document.querySelector(".page-title").textContent = page === "live" ? "保存设置" : "文件转换";
  if (page === "file") loadHistory();
}
$("tab-live").onclick = () => switchPage("live");
$("tab-file").onclick = () => switchPage("file");

function renderFileList() {
  const box = $("file-list");
  box.innerHTML = "";
  if (!fileItems.length) {
    const e = document.createElement("div");
    e.className = "muted";
    e.textContent = "还没有添加文件";
    box.appendChild(e);
    return;
  }
  fileItems.forEach((p, i) => {
    const row = document.createElement("div");
    row.className = "file-row";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.className = "fcheck";
    cb.checked = selectedFiles.has(p);
    cb.onclick = (e) => e.stopPropagation();
    cb.onchange = () => {
      if (cb.checked) selectedFiles.add(p); else selectedFiles.delete(p);
      syncSelectAll();
    };
    const n = document.createElement("span");
    n.className = "fname";
    n.textContent = p.split(/[\\/]/).pop();
    n.title = p;
    const rm = document.createElement("button");
    rm.className = "rm";
    rm.textContent = "×";
    rm.onclick = (e) => {
      e.stopPropagation();
      fileItems.splice(i, 1);
      selectedFiles.delete(p);
      renderFileList();
    };
    row.onclick = () => previewPath(p);
    row.append(cb, n, rm);
    box.appendChild(row);
  });
  syncSelectAll();
}

function syncSelectAll() {
  const all = $("select-all-files");
  if (!all) return;
  all.checked = fileItems.length > 0 && fileItems.every((p) => selectedFiles.has(p));
}

function renderOutputs(result) {
  outputFiles = result.files || [];
  const box = $("output-list");
  box.innerHTML = "";
  for (const f of outputFiles) {
    const row = document.createElement("div");
    row.className = "file-row";
    const n = document.createElement("span");
    n.className = "fname";
    n.textContent = (f.ok ? "✓ " : "✕ ") + (f.output.split(/[\\/]/).pop() || f.input.split(/[\\/]/).pop());
    n.title = f.ok ? f.output : f.error;
    const st = document.createElement("span");
    st.className = "fstate";
    st.textContent = f.ok ? "完成" : "失败";
    row.append(n, st);
    if (f.ok) {
      row.onclick = () => invoke("open_path", { path: f.output }).catch(() => {});
      row.style.cursor = "pointer";
    }
    box.appendChild(row);
  }
  $("convert-status").textContent = `${outputFiles.filter((f) => f.ok).length}/${outputFiles.length} 完成`;
  $("convert-status").dataset.dir = result.output_dir;
}

$("file-format")?.addEventListener("change", () => {});
$("file-voice")?.addEventListener("change", (e) => { fileVoice = e.target.value; });
$("convert-files").onclick = async () => {
  if (!fileItems.length) { showError("请先拖入 MP3 或 WAV 文件"); return; }
  const format = $("file-format").value;
  setBusy(true, "正在批量转换，请稍候，不要关闭窗口…");
  try {
    const result = await invoke("convert_files", { paths: fileItems, format, voicePath: fileVoice });
    renderOutputs(result);
    showError("");
  } catch (e) {
    showError(String(e));
  } finally {
    setBusy(false);
  }
};
$("clear-files").onclick = () => { fileItems = []; selectedFiles.clear(); renderFileList(); };
$("file-drop").onclick = () => {};
$("open-output").onclick = async () => {
  const dir = $("convert-status").dataset.dir;
  if (!dir) { showError("还没有输出文件夹"); return; }
  try { await invoke("open_path", { path: dir }); } catch (e) { showError(String(e)); }
};

switchPage("live");
renderFileList();
let historyItems = [];
let previewId = "";
let outputDir = "";
let testAudios = [];
let testLoaded = false;

function renderTestAudios() {
  const box = $("test-audio-buttons");
  if (!box) return;
  box.innerHTML = "";
  for (const p of testAudios) {
    const b = document.createElement("button");
    b.textContent = "内置测试音频 · " + p.split(/[\\/]/).pop();
    b.onclick = () => {
      if (!fileItems.includes(p)) fileItems.push(p);
      selectedFiles.add(p);
      renderFileList();
      previewPath(p);
    };
    box.appendChild(b);
  }
}

function previewPath(path) {
  invoke("audio_data", { path }).then((data) => {
    $("input-audio").src = data;
    $("input-audio").load();
    $("input-audio").play().catch(() => {});
    $("preview-audio").src = data;
    $("preview-audio").load();
    $("preview-meta").textContent = "输入音频预览 · " + path.split(/[\\/]/).pop();
    previewId = "";
    renderHistory();
  }).catch((e) => showError(String(e)));
}

function previewAudio(item) {
  if (!item) {
    $("preview-audio").removeAttribute("src");
    $("preview-audio").load();
    $("input-audio").removeAttribute("src");
    $("input-audio").load();
    $("preview-meta").textContent = "选择一个历史记录进行预览";
    previewId = "";
    return;
  }
  previewId = item.id;
  invoke("audio_data", { path: item.output }).then((data) => {
    $("preview-audio").src = data;
    $("preview-audio").load();
    $("preview-audio").play().catch(() => {});
    $("input-audio").src = data;
    $("input-audio").load();
    $("preview-meta").textContent = `${item.name} · ${item.voice} · ${new Date(item.created_at * 1000).toLocaleString()}`;
  }).catch((e) => showError(String(e)));
  renderHistory();
}

function renderHistory() {
  const box = $("history-list");
  if (!box) return;
  box.innerHTML = "";
  if (!historyItems.length) {
    const e = document.createElement("div");
    e.className = "muted";
    e.textContent = "还没有转换记录";
    box.appendChild(e);
    return;
  }
  for (const item of historyItems.slice().reverse()) {
    const row = document.createElement("div");
    row.className = "history-row" + (previewId === item.id ? " active" : "");
    const main = document.createElement("div");
    main.className = "history-main";
    const nm = document.createElement("div");
    nm.className = "history-name";
    nm.textContent = item.name;
    const sub = document.createElement("div");
    sub.className = "history-sub";
    sub.textContent = `${item.voice} · ${new Date(item.created_at * 1000).toLocaleString()}`;
    main.append(nm, sub);
    const dl = document.createElement("button");
    dl.className = "icon-btn";
    dl.title = "下载";
    dl.textContent = "⇩";
    dl.onclick = async (e) => {
      e.stopPropagation();
      try {
        const dir = await invoke("download_files", { paths: [item.output] });
        $("convert-status").dataset.dir = dir;
      } catch (err) { showError(String(err)); }
    };
    const rm = document.createElement("button");
    rm.className = "icon-btn";
    rm.title = "删除文件与记录";
    rm.textContent = "×";
    rm.onclick = async (e) => {
      e.stopPropagation();
      if (!confirm(`删除 ${item.name} 和这条历史记录？`)) return;
      try {
        historyItems = await invoke("delete_history", { id: item.id });
        if (previewId === item.id) previewAudio(null);
        renderHistory();
      } catch (err) { showError(String(err)); }
    };
    row.onclick = () => previewAudio(item);
    row.append(main, dl, rm);
    box.appendChild(row);
  }
}

async function loadHistory() {
  try {
    historyItems = await invoke("get_history");
    renderHistory();
    if (historyItems.length) {
      const dir = historyItems[historyItems.length - 1].output.split(/[\\/]/).slice(0, -1).join("\\");
      outputDir = dir;
    }
  } catch (e) { showError(String(e)); }
}

async function initFilePage() {
  try {
    testAudios = await invoke("test_audio");
    renderTestAudios();
    if (!testLoaded && testAudios.length) {
      testLoaded = true;
      fileItems = [testAudios[0]];
      selectedFiles.add(testAudios[0]);
      renderFileList();
      // 启动时不自动播放内置测试音频；用户点击“内置测试音频”后再试听。
    }
  } catch (_) {}
  await loadHistory();
}

$("test-audio-buttons") && (function(){})();
$("convert-files").onclick = async () => {
  if (!fileItems.length) { showError("请先拖入 MP3 / WAV，或使用内置测试音频"); return; }
  const chosen = fileItems.filter((p) => selectedFiles.has(p));
  if (!chosen.length) { showError("请先勾选要转换的音频文件"); return; }
  const format = $("file-format").value;
  setBusy(true, "正在批量转换，请稍候，不要关闭窗口…");
  try {
    const result = await invoke("convert_files", { paths: chosen, format, voicePath: fileVoice });
    outputDir = result.output_dir || outputDir;
    await loadHistory();
    const ok = (result.files || []).filter((f) => f.ok);
    if (ok.length) {
      const last = ok[ok.length - 1];
      const rec = historyItems.slice().reverse().find((h) => h.output === last.output);
      if (rec) previewAudio(rec);
    }
    $("convert-status").textContent = `${ok.length}/${(result.files || []).length} 完成 · 已存入历史`;
    $("convert-status").dataset.dir = outputDir;
    showError("");
  } catch (e) {
    showError(String(e));
  } finally {
    setBusy(false);
  }
};

$("download-all").onclick = async () => {
  if (!historyItems.length) { showError("还没有可下载的记录"); return; }
  try {
    const dir = await invoke("download_files", { paths: historyItems.map((x) => x.output) });
    outputDir = dir;
    $("convert-status").dataset.dir = dir;
    await invoke("open_path", { path: dir }).catch(() => {});
  } catch (e) { showError(String(e)); }
};

$("open-output").onclick = async () => {
  if (!outputDir) { showError("还没有输出文件夹"); return; }
  try { await invoke("open_path", { path: outputDir }); } catch (e) { showError(String(e)); }
};

$("clear-files").onclick = () => { fileItems = []; selectedFiles.clear(); renderFileList(); };
initFilePage();
const UP_URL = "https://space.bilibili.com/3706939682850988";
let licenseReady = false;

async function initFixNotice(s) {
  if (!s || s.config.fix_notice_shown || !s.config.agreed) return;
  const modal = $("fix-notice");
  if (modal.dataset.shown === "1") return;
  modal.dataset.shown = "1";
  modal.classList.remove("hidden");
}
$("fix-notice-close").onclick = async () => {
  try { await invoke("dismiss_fix_notice"); } catch (_) {}
  $("fix-notice").classList.add("hidden");
  if (state) state.config.fix_notice_shown = true;
};

async function initLicense(s) {
  if (licenseReady) return;
  licenseReady = true;
  try {
    const text = await invoke("license_text");
    $("eula-text").textContent = text;
  } catch (_) {
    $("eula-text").textContent = "无法读取协议文件，请重新安装软件。";
  }
  $("eula").classList.toggle("hidden", !!s.config.agreed);
}
$("eula-check").addEventListener("change", (e) => {
  $("eula-accept").disabled = !e.target.checked;
});
$("eula-accept").onclick = async () => {
  if (!$("eula-check").checked) return;
  try {
    await invoke("accept_license");
    $("eula").classList.add("hidden");
    if (state) state.config.agreed = true;
    initFixNotice(state);
  } catch (e) {
    showError(String(e));
  }
};
$("eula-exit").onclick = async () => {
  try { await invoke("quit_app"); } catch (_) { window.close(); }
};
$("up-link").onclick = () => invoke("open_url", { url: UP_URL }).catch((e) => showError(String(e)));
$("open-log").onclick = async () => {
  try { await invoke("open_log_file"); } catch (e) { showError(String(e)); }
};
$("up-link-settings").onclick = () => invoke("open_url", { url: UP_URL }).catch((e) => showError(String(e)));
if (state) initLicense(state);

$("select-all-files").onchange = (e) => {
  if (e.target.checked) fileItems.forEach((p) => selectedFiles.add(p));
  else selectedFiles.clear();
  renderFileList();
};
$("delete-selected-files").onclick = () => {
  if (!selectedFiles.size) { showError("请先勾选要删除的输入文件"); return; }
  fileItems = fileItems.filter((p) => !selectedFiles.has(p));
  selectedFiles.clear();
  renderFileList();
};

$("file-drop").onclick = async () => {
  try {
    const picked = await invoke("pick_audio_files");
    if (!picked || !picked.length) return;
    for (const p of picked) {
      if (!fileItems.includes(p)) fileItems.push(p);
      selectedFiles.add(p);
    }
    renderFileList();
    previewPath(picked[0]);
  } catch (e) { showError(String(e)); }
};
$("open-trainer-main").onclick = async () => {
  try { await invoke("launch_trainer"); }
  catch (e) { showError(String(e)); }
};
$("open-trainer").onclick = async () => {
  try { await invoke("launch_trainer"); }
  catch (e) { showError(String(e)); }
};
