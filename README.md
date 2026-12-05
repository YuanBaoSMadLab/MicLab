# MicLab

Windows 实时变声、文件音色转换与本地音色训练工具。

MicLab 使用 Rust + Tauri 2 构建桌面界面，C++/ONNX Runtime 执行推理；训练器为独立的 Tauri 应用，附带无 Python 依赖的 C++ 训练助手。

## 功能

- 实时麦克风变声，支持 CPU 与 CPU + GPU 混合推理。
- 批量转换 MP3 / WAV，输出 WAV / MP3。
- 音色库管理、封面与描述、拖放导入。
- **训练音色**：从 MicLab 音色库右上角打开，单条音频生成本地音色。
- 训练输出默认写入 `%APPDATA%\MicLab\voices`，MicLab 自动刷新。
- 模型下载支持断点续传、镜像/外网回退与 SHA-256 校验。

## GPU 安装包

- **NVIDIA**：CUDA 专用包，使用 `onnxruntime-cuda13`，保留 CUDA Graph / 低优先级流优化。
- **AMD / Intel / 其他支持 DirectX 12 的显卡**：DirectML 通用包。当前只把 ASR 阶段放到 DirectML；DiT/声码器在部分 AMD/Intel 驱动上会触发 DirectML 80070715，默认留在 CPU，避免整条链路中断。支持全部算子的显卡可用 `MVC_DML_ALL=1` 试验更多阶段。
- **AMD ROCm 专用包**：当前 Windows 上 ONNX Runtime 没有官方 ROCm 执行提供器（ROCm Windows 支持目前主要面向 PyTorch 预览），因此不发布一个实际无法运行的“ROCm 专用包”；AMD 显卡使用 DirectML 通用包。
- DirectML 在部分核显上可能不如纯 CPU，可在“后端”中切回 CPU；独显通常更适合 CPU + GPU。

## 音色来源与信任模型

安装包只包含**验签公钥**，不包含任何私钥，也不包含付费的“双神”模型。

| 来源 | 签名密钥 | 界面显示 |
| --- | --- | --- |
| 公共音色 | 公共信任私钥（作者持有） | 通用 |
| 作者音色 | 作者自己的私钥（仅作者本机） | 我自己训练 |
| 本机训练 | 用户本机生成的私钥 | 我自己训练 |

- 用户首次本地训练时，训练助手通过 Windows CNG 生成 P-256 密钥对。
- 私钥只保存到 `%APPDATA%\MicLab\keys\local_private.bin`，不上传、不打包、不写入仓库。
- 公钥保存到 `%APPDATA%\MicLab\keys\local_public.bin`，由本机 MicLab 引擎信任。
- 引擎内置作者公钥与公共信任公钥，并额外读取本机训练公钥。
- 音色旁的 `.json` 可标记 `source` 为 `general`、`owner` 或 `local`；缺省为 `general`。
- 想要更好的音色，请联系原作者；本地训练效果不会差很多。

## 目录

```
src-tauri/        MicLab 主程序与 worker
ui/               前端界面
engine-fork/      支持多公钥验签的推理引擎源码
trainer/app/      独立训练器（Tauri）
trainer/helper-cpp/  C++ 训练助手（ONNX Runtime + libsndfile）
installer/        NSIS 安装脚本
models/           模型目录（不随仓库分发）
```

## 构建

### 环境

- Windows 10/11 x64
- Rust stable + MSVC
- Visual Studio 2022/2026 C++ 工具链
- CMake
- ONNX Runtime 1.28.x（C++ 包）
- NSIS（仅打包安装程序时需要）

### 主程序

```powershell
cd src-tauri
cargo build --release
```

### 引擎

`engine-fork` 使用 ONNX Runtime C++ 包。按本机路径修改 `CMakeLists.txt` 中的 `ONNXRUNTIME_ROOT`，或传入：

```powershell
cmake -S engine-fork -B engine-fork/build -G "Visual Studio 18 2026" -A x64 `
  -DONNXRUNTIME_ROOT="C:/path/to/onnxruntime"
cmake --build engine-fork/build --config Release --target meanvc meanvc_cli
```

生成 `meanvc.dll` 与 `meanvc_cli.exe`。

DirectML 通用版使用同一份源码，只需换用 ONNX Runtime DirectML 包并打开 `MVC_DML`：

```powershell
cmake -S engine-fork -B engine-fork/build-dml -G "Visual Studio 18 2026" -A x64 `
  -DONNXRUNTIME_ROOT="C:/path/to/onnxruntime-directml" -DMVC_DML=ON
cmake --build engine-fork/build-dml --config Release --target meanvc meanvc_cli
```

DirectML 包的 `engine\` 目录需要额外放置 `dml.flag`，MicLab 用它判断通用 GPU 后端可用。

### 训练器

```powershell
cd trainer/app
cargo build --release

cmake -S trainer/helper-cpp -B trainer/helper-cpp/build -G "Visual Studio 18 2026" -A x64 `
  -DONNXRUNTIME_ROOT="C:/path/to/onnxruntime"
cmake --build trainer/helper-cpp/build --config Release
```

训练助手不需要 Python。运行时需要 `onnxruntime.dll` 与 `libsndfile_x64.dll` 位于助手同目录。

## 模型

公开音色模型使用 MeanVC2-ONNX：

- 国内镜像：<https://hf-mirror.com/kiarina/MeanVC2-ONNX>
- 外网：<https://huggingface.co/kiarina/MeanVC2-ONNX>

训练器下载的 speaker 模型：

```
speaker/speaker.int8.onnx
SHA-256: ccd31b45eb2162937b94921d6e64fdd2cf5bf77193ad6f738e85f06a914a95ca
```

模型与音色文件不随仓库分发；请自行下载并放入对应目录。

## 使用

1. 启动 MicLab，选择麦克风与输出设备。
2. 在音色库选择音色；首次使用可先保存设置。
3. 点击音色库右上角“训练音色”打开训练器。
4. 同意协议、下载 speaker 模型（支持断点续传），拖入**一条**音频。
5. 选择默认音色库或自定义输出目录，开始训练。
6. 训练完成后回到 MicLab，音色库会自动刷新；新音色显示“我自己训练”。

## 许可证与声明

- 项目代码以 `LICENSE-CODE`（MIT）为准；分发包同时受 `LICENSE.txt` 用户协议约束。
- `engine-fork` 来自 MeanVC2 的 C++ 推理实现，遵循其原始许可证；修改部分仅增加多公钥信任。
- 不得将作者私钥、公共信任私钥或用户私钥打包、上传或分发给他人。
- 本项目不提供、不下载付费“双神模型”；请尊重原作者与模型授权。

