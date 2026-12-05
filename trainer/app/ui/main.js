const $ = (id) => document.getElementById(id);
const invoke = window.__TAURI__?.core?.invoke;
let prefs = { accepted: false, mirror: "domestic", custom_output: "" };
let status = null;
let audioPath = "";
let outputDir = "";
let training = false;

function showError(msg) {
  $("error").textContent = msg || "";
  $("error").classList.toggle("hidden", !msg);
}

function setGateReady() {
  $("gate-accept").disabled = !($("agree-1").checked && $("agree-2").checked);
}

async function loadStatus() {
  status = await invoke("model_status");
  const badge = $("model-badge");
  badge.textContent = status.ready ? "模型就绪" : (status.speaker_ok ? "基础模型异常" : "模型未下载");
  badge.className = "badge " + (status.ready ? "ok" : "bad");
  const partial = status.partial > 0 ? `，已下载 ${(status.partial / 1048576).toFixed(0)} MB` : "";
  $("model-detail").textContent = `${status.message}${partial}`;
  updateStart();
}

function updateStart() {
  $("start").disabled = training || !status?.ready || !audioPath;
}

function setDownloadProgress(p) {
  $("download-progress").classList.remove("hidden");
  $("download-progress").querySelector("div").style.width = `${p.percent || 0}%`;
  let text = p.message || "";
  if (p.total > 0) text += ` · ${(p.received / 1048576).toFixed(1)} / ${(p.total / 1048576).toFixed(1)} MB`;
  if (p.speed > 0) text += ` · ${p.speed.toFixed(1)} MB/s`;
  $("download-text").textContent = text;
}

function setTrainProgress(p) {
  $("train-progress").classList.remove("hidden");
  $("train-progress").querySelector("div").style.width = `${p.percent || 0}%`;
  $("train-text").textContent = p.message || "";
}

async function init() {
  prefs = await invoke("get_prefs");
  document.querySelectorAll('input[name="mirror"]').forEach((el) => {
    el.checked = el.value === (prefs.mirror || "domestic");
  });
  if (prefs.accepted) {
    $("gate").classList.add("hidden");
    $("app").classList.remove("hidden");
    await loadStatus();
  } else {
    $("gate").classList.remove("hidden");
  }
  await invoke("model_status").then(() => {});
  try {
    const { listen } = window.__TAURI__.event;
    await listen("trainer-progress", (e) => {
      const p = e.payload;
      if (p.phase === "download") setDownloadProgress(p);
      else if (p.phase === "train") setTrainProgress(p);
    });
  } catch (_) {}
}

$("agree-1").onchange = setGateReady;
$("agree-2").onchange = setGateReady;

$("gate-accept").onclick = async () => {
  if (!$("agree-1").checked || !$("agree-2").checked) return;
  await invoke("accept_agreement");
  $("gate").classList.add("hidden");
  $("app").classList.remove("hidden");
  await loadStatus();
};

document.querySelectorAll('input[name="mirror"]').forEach((el) => {
  el.onchange = async () => {
    prefs.mirror = el.value;
    await invoke("set_prefs", { mirror: prefs.mirror, customOutput: prefs.custom_output });
  };
});

$("download").onclick = async () => {
  $("download").disabled = true;
  showError("");
  try {
    await invoke("download_model", { mirror: prefs.mirror || "domestic" });
    await loadStatus();
  } catch (e) {
    showError(String(e));
  } finally {
    $("download").disabled = false;
    await loadStatus();
  }
};

$("pick-audio").onclick = async () => {
  if (audioPath) { showError("仅支持上传一个音频，请先移除当前音频"); return; }
  try {
    const p = await invoke("pick_audio");
    if (!p) return;
    audioPath = p;
    $("audio-name").textContent = p.split(/[\\/]/).pop();
    $("audio-empty").classList.add("hidden");
    $("audio-file").classList.remove("hidden");
    showError("");
    updateStart();
  } catch (e) { showError(String(e)); }
};

$("remove-audio").onclick = () => {
  audioPath = "";
  $("audio-empty").classList.remove("hidden");
  $("audio-file").classList.add("hidden");
  updateStart();
};

document.querySelectorAll('input[name="out"]').forEach((el) => {
  el.onchange = () => {
    const custom = document.querySelector('input[name="out"]:checked').value === "custom";
    $("pick-out").classList.toggle("hidden", !custom);
    $("out-path").textContent = custom ? (outputDir ? `输出到：${outputDir}` : "尚未选择文件夹") : "默认输出到 MicLab 音色库，完成后自动刷新";
  };
});

$("pick-out").onclick = async () => {
  const p = await invoke("pick_output_dir");
  if (!p) return;
  outputDir = p;
  $("out-path").textContent = `输出到：${outputDir}`;
};

$("start").onclick = async () => {
  if (training) return;
  if (!status?.ready) { showError("模型未下载，请先下载并校验模型"); return; }
  if (!audioPath) { showError("请先选择一个音频"); return; }
  const custom = document.querySelector('input[name="out"]:checked').value === "custom";
  if (custom && !outputDir) { showError("请先选择输出文件夹"); return; }
  training = true;
  updateStart();
  showError("");
  $("result").classList.add("hidden");
  $("train-progress").classList.remove("hidden");
  $("train-progress").querySelector("div").style.width = "2%";
  $("train-text").textContent = "准备训练…";
  try {
    const r = await invoke("start_training", { audio: audioPath, outputDir: custom ? outputDir : null });
    setTrainProgress({ percent: 100, message: "音色训练完成" });
    $("result").textContent = `已生成「${r.name}」：${r.path}`;
    $("result").classList.remove("hidden");
    $("open-out").classList.remove("hidden");
    $("open-out").dataset.dir = r.output_dir;
    $("open-out").onclick = () => invoke("open_path", { path: r.output_dir });
  } catch (e) {
    showError(String(e));
    $("train-text").textContent = "训练失败";
  } finally {
    training = false;
    updateStart();
    await loadStatus();
  }
};

init();
