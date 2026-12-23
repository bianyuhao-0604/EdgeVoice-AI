# 贡献与开发规范

## 开发原则

EdgeVoice-AI 以可复现和真实验证为基础。文档、测试报告和 README 只能描述已经执行或有明确证据的功能；规划功能应标注为“未开始”或“待验证”。

## 环境准备

Windows PowerShell：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/init_windows.ps1
```

WSL2：

```bash
bash scripts/init_wsl.sh
```

CI 只安装 `requirements/base.txt` 并执行 CPU 安全测试。CUDA、模型、音频设备和 Jetson 验证必须在相应硬件上另行执行。

## 分支与提交

- `main` 保存经过验证、可审查的里程碑。
- 较大的功能使用 `feat/<scope>`，修复使用 `fix/<scope>`。
- 提交信息采用 Conventional Commits：`feat:`、`fix:`、`docs:`、`test:`、`ci:`、`refactor:`、`chore:`。
- 一个提交聚焦一个可说明的变更，不混入无关格式化或文件。
- 不强制推送公共分支，不使用提交掩盖失败测试。

## 持续更新流程

每个开发里程碑按以下顺序同步 GitHub：

1. 完成当前范围内的实现和测试。
2. 更新 `README.md` 的当前状态。
3. 更新 `docs/PROJECT_DEVELOPMENT_REPORT.md` 的进度与验收对照。
4. 在 `CHANGELOG.md` 记录用户可理解的变更。
5. 检查新增第三方资产的来源、许可证和 Git 忽略规则。
6. 运行测试、脚本语法检查、敏感信息和大文件检查。
7. 使用有意义的提交信息提交并推送。
8. 确认 GitHub Actions 结果；失败时修复后再宣称里程碑完成。

小步提交可以覆盖明确的问题修复，阶段文档至少在阶段完成时更新。

## 测试要求

```bash
python -m pytest -q
python scripts/check_environment.py
```

WSL GPU 检查：

```bash
.venv-wsl/bin/python scripts/check_environment.py --require-cuda --cuda-test
```

提交说明或 PR 中应区分：

- 实际执行通过。
- Mock/Fake 通过。
- 尚未执行。
- 需要 Jetson 或音频硬件验证。

## Git 资产限制

不得提交：

- 模型权重、GGUF、Adapter 和大型 Checkpoint。
- 原始音频、大型数据集和运行日志。
- `.env`、访问令牌、密码、私钥和个人信息。
- 本地虚拟环境、uv/Python 安装和构建缓存。

新增第三方模型、数据集和代码时，在文档中记录名称、来源、版本和许可证。
