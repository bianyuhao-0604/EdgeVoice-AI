# 03 环境安装与检查

## 1. 已检查的 Windows 环境

| 项目 | 实测结果 |
|---|---|
| 系统 | Windows 11 专业版，31.7 GiB RAM |
| Python | 3.11.6 |
| Git | 2.54.0.windows.1 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB VRAM |
| 驱动 | 566.24，驱动报告 CUDA 12.7 |
| 全局 PyTorch | 2.12.1+cpu，CUDA 不可用 |
| CUDA 编译器 | `nvcc` 不在 PATH |
| D 盘余量 | 检查时约 244 GiB |

全局 CPU PyTorch 不用于项目 GPU 推理，也不被初始化脚本修改。Windows 隔离环境已实测 PyYAML 6.0.5、psutil 7.2.2、NumPy 2.4.6、pytest 9.2.0；初始化脚本重复执行成功，8 项自动化测试通过。

## 2. 已检查的 WSL2 环境

| 项目 | 实测结果 |
|---|---|
| WSL | 3.0.3.0，默认版本 WSL2 |
| 系统 | Ubuntu 26.04.1 LTS，x86_64 |
| 系统 Python | 3.14.4，无 pip、ensurepip、PyTorch |
| Git | 2.53.0 |
| GPU 透传 | `nvidia-smi` 可识别 RTX 4060 |
| 项目映射 | `/mnt/d/Qwen-Voice-Assistant` |
| WSL 根文件系统余量 | 检查时约 879 GiB |

由于当前 AI 依赖栈以 Python 3.11 为稳妥基线，WSL 初始化使用项目内 uv managed Python 3.11。uv 采用 PyPI 官方 wheel，并按发布元数据执行 SHA-256 校验，避免依赖不可达的 GitHub 发布页。PyTorch wheel 自带 CUDA 运行时，所以当前缺少 `nvcc` 不影响基础推理；编译 CUDA 扩展前必须另查工具链。

隔离环境的实际验证结果：

| 项目 | 实测结果 |
|---|---|
| Python | 3.11.12，`.venv-wsl/bin/python`，虚拟环境检查通过 |
| PyTorch | 2.7.1+cu126 |
| NumPy | 2.4.6，已复测消除 PyTorch 初始化警告 |
| PyTorch CUDA | 12.6，`torch.cuda.is_available() == True` |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，compute capability 8.9 |
| FP16 运算 | 2×2 矩阵乘法及归约实际执行通过，结果 8.0 |
| 自动化测试 | 8 项通过 |
| 幂等性 | 初始化脚本重复执行成功，已有 Python、虚拟环境和包被复用 |

## 3. 初始化命令

Windows：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/init_windows.ps1
```

WSL2：

```bash
bash scripts/init_wsl.sh
```

脚本可重复执行。失败时会停止并显示错误，不会回退到不兼容的系统 Python。

## 4. 检查报告

```bash
# WSL
.venv-wsl/bin/python scripts/check_environment.py --json --require-cuda --cuda-test

# Windows PowerShell
.venv-windows\Scripts\python.exe scripts\check_environment.py --json
```

初始化脚本将 JSON 报告写入 `logs/`，该目录被 Git 忽略；单独运行检查器时可通过 `--output` 指定报告路径。`skipped` 表示可选组件未安装，`warning` 表示可用环境存在限制，`failed` 表示必要检查失败。

## 5. Jetson 实机检查

将项目独立放在 Jetson 的 `~/EdgeVoice-AI/` 后运行：

```bash
bash deployment/jetson/health_check.sh
```

脚本检查 ARM64、L4T/JetPack、CUDA、TensorRT、Python、内存、磁盘和 ALSA/USB 音频设备，不安装软件、不修改系统。

Jetson 实机检查与完整验收均已完成：设备为 Jetson AGX Orin 64GB，JetPack/L4T R36.4.7、TensorRT 10.3.0、CUDA 12.6；ARM64 离线安装、llama.cpp/whisper.cpp CUDA 原生构建、文本/WAV、UM10 PulseAudio 真实人声、HDMI/蓝牙播放和打断、断网冷启动及实时问答均通过。最终配置使用 `--device pulse` 采集，并以 `EDGEVOICE_APLAY_DEVICE=pulse` 跟随默认蓝牙输出。主证据见 [Jetson 实机验证报告](../evaluation/jetson_report.md)。

最新 Windows/WSL 全量自动化测试均为 **238 passed, 64 subtests passed**。实机仍保留术语误识别与短噪声误切分边界，后续质量工作不等于重新验证已通过的部署链路。

## 6. 常见问题

- **Windows 全局 PyTorch 显示 CUDA 不可用**：运行 Windows 初始化脚本，GPU 训练与模型推理使用 WSL 的 `.venv-wsl`。
- **pip 下载读取超时**：Windows 初始化脚本已设置 120 秒读取超时和 5 次重试；重跑脚本即可继续，不会重建已有虚拟环境。
- **WSL PyPI 元数据或 uv wheel 下载超时**：脚本对两个阶段分别进行最多 3 次有限重试，并校验 PyPI 发布元数据中的 SHA-256；持续失败时先检查网络，不要改用未知来源的二进制文件。
- **WSL Python 是 3.14**：不要删除或替换它；使用项目内 `.venv-wsl/bin/python`。
- **uv 或 PyTorch 下载失败**：检查网络及代理后重跑 `bash scripts/init_wsl.sh`；可设置 `PYTORCH_INDEX_URL`，但必须使用可信且兼容的 PyTorch CUDA 源。
- **PyTorch 官方专用源不可连接**：已实测当前环境无法连接 `download.pytorch.org:443`。默认使用南京大学镜像的 PyTorch 2.7.1+cu126 wheel，目标文件已实测返回 HTTP 200；PyPI 官方 `torch 2.7.1` Linux 包的 CUDA 12.6.77、cuDNN 9.5.1 依赖也已核验。可通过 `PYTORCH_INDEX_URL` 使用其他可信兼容源。
- **uv 下载 CPython 超时**：默认使用已实测可访问的 npmmirror `python-build-standalone` 镜像，可通过 `UV_PYTHON_INSTALL_MIRROR` 覆盖。南京大学该项目的 20250409 文件当前返回 404，因此未采用该路径。
- **Hugging Face 国内访问**：`configs/environment.yaml` 提供 `HF_ENDPOINT` 配置入口和镜像地址。第二阶段下载脚本会显式支持它，不将令牌写入配置或 Git。
- **Jetson 依赖**：不得复用 Windows/WSL 的 x86_64 wheel，也不得为安装本项目覆盖 JetPack 已有 CUDA/TensorRT。
