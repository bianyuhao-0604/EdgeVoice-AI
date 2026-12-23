# Changelog

本项目采用 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 格式，并在形成版本发布后使用语义化版本号。

## [Unreleased]

### Added

- 建立 EdgeVoice-AI 项目目录、MIT 许可证和 Git 资产忽略规则。
- 增加 Windows/WSL 独立环境初始化脚本。
- 增加 Python、Git、磁盘、PyTorch、CUDA 和 FP16 运算环境检查。
- 增加 Jetson ARM64、JetPack、TensorRT 和音频设备只读检查脚本。
- 增加分层依赖清单和初始环境配置。
- 增加第一阶段配置与环境测试。
- 增加环境文档、项目开发报告和 GitHub 持续集成。
- 建立公开 GitHub 仓库、`main` 分支和里程碑持续同步流程。

### Verified

- Windows Python 3.11.6 环境初始化和重复执行。
- WSL Python 3.11.12、PyTorch 2.7.1+cu126 和 NumPy 2.4.6。
- RTX 4060 Laptop GPU、compute capability 8.9 和实际 FP16 CUDA 运算。
- Windows/WSL 各 8 项第一阶段测试。
- GitHub Actions CI #1 和 #2 的 Ubuntu/Windows Python 3.11 测试。

### Pending

- Jetson 实机健康检查。
- Qwen3-1.7B、Whisper、中文 TTS、FastAPI 和 PyQt6 实现。
