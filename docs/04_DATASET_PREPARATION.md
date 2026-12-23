# 04 中文语音助手数据集准备

## 目标与数据边界

第一版数据用于训练专业、自然、简洁的中文语音助手，同时覆盖技术问答、指令遵循、多轮上下文、不确定性识别和安全边界。目标总量为 3000～6000 条，最终构建为 3207 条：原始配额 3210 条，人工抽样后固定移除 3 条问题样本，不为补足数量引入新样本。

数据分为两类：

1. **项目策划核心数据**：人工编写技术、多轮、简洁语音、不确定性和安全样本，避免直接采用未经核验的生成技术答案。
2. **BELLE 通用单轮数据**：仅保留日常、写作、指令和文本变换内容。命中技术、医疗、投资、安全、身份冲突和特殊标记的样本会被过滤。

BELLE 多轮数据因来源明确提示未严格校验而不采用。外部通用数据不能被描述为已逐条人工核验。

## 来源与许可证

### 项目策划核心数据

- 文件：`datasets/seeds/curated.jsonl`
- 数量：210 条。
- 许可证：MIT。
- 类别：AI/机器学习 30、Python/PyTorch 35、Linux/计算机 30、视觉/YOLO 30、多轮 35、简洁语音 20、不确定性 15、安全 15。

### BELLE train_1M_CN

- 来源：https://huggingface.co/datasets/BelleGroup/train_1M_CN
- 原始文件：`Belle_open_source_1M.json`，457,667,956 字节；扩展名为 `.json`，实际内容是 917,424 行 JSONL。
- 模型卡许可证：GPL-3.0。
- 使用限制：仅限研究目的，不得用于商业用途。
- 原始数据位于 `datasets/raw/`，不提交 Git。
- 筛选后的派生样本保留 `source=belle`、`license=GPL-3.0` 和 `review_status=automatic_filtered`。

本仓库代码采用 MIT，但含 BELLE 派生样本的数据文件需要同时遵守 GPL-3.0 和研究用途限制。商业或其他用途应重新评估数据来源，不能用项目 MIT 许可证覆盖第三方条款。

## 数据格式

最终训练文件为 UTF-8 JSONL，每行一个样本：

```json
{"messages":[{"role":"system","content":"你是一个专业、自然、简洁的中文AI语音助手。回答准确清晰，不确定时明确说明。"},{"role":"user","content":"什么是过拟合？"},{"role":"assistant","content":"过拟合是模型过度适应训练数据，导致新数据表现较差。"}],"metadata":{"sample_id":"ai-009","source":"curated","category":"ai_ml","license":"MIT","group_id":"ai-009","review_status":"curated"}}
```

多轮样本在 system 后保存完整的 user/assistant 交替历史，最后一条必须为 assistant。特殊 Chat Template 标记、空消息、角色错位和冲突身份均被拒绝。

## 构建流程

```text
Curated Seeds + BELLE Raw
          |
          v
Schema / 内容过滤 / 技术来源限制
          |
          v
确定性分类蓄水池抽样
          |
          v
精确去重 + SimHash候选 + 4-gram Jaccard确认
          |
          v
类别配额选择
          |
          v
按类别和group_id分层隔离划分
          |
          v
train / validation / test + statistics
```

- 规范化使用 Unicode NFKC、大小写、空白和标点处理。
- 近似去重使用字符 4-gram，Jaccard 阈值为 0.85。
- 相同 `group_id` 的样本只能进入一个集合，防止变体跨集合泄漏。
- 划分比例为训练 90%、验证 5%、测试 5%，按类别分层。
- 样本 ID、抽样种子和输出 SHA-256 均记录，便于复现。

## 命令

构建：

```bash
.venv-wsl/bin/python scripts/download_datasets.py --endpoint https://hf-mirror.com
.venv-wsl/bin/python scripts/build_dataset.py --config configs/dataset.yaml
```

验证：

```bash
.venv-wsl/bin/python scripts/validate_dataset.py --config configs/dataset.yaml
.venv-wsl/bin/python scripts/audit_dataset.py
```

测试：

```bash
python -m pytest tests/test_dataset_utils.py tests/test_dataset_io.py -q
```

## 文件

- `datasets/train.jsonl`
- `datasets/validation.jsonl`
- `datasets/test.jsonl`
- `datasets/dataset_statistics.json`
- `configs/dataset.yaml`
- `scripts/download_datasets.py`
- `scripts/dataset_utils.py`
- `scripts/dataset_io.py`
- `scripts/build_dataset.py`
- `scripts/validate_dataset.py`
- `scripts/audit_dataset.py`

原始数据和中间文件被 Git 忽略。最终小型 JSONL 和统计文件随仓库保存，以供复现与审查。

## 质量解释

格式、数量、去重和集合隔离可以自动验证，事实正确性不能只靠脚本证明。核心 210 条由项目直接编写；BELLE 派生样本只承担通用语言和指令任务，开放式事实问答、数学统计、排行、实时请求、健康建议、无原文摘要、占位符输入和未核验技术内容均会被排除。非翻译任务若只输出英文也会被拒绝。

构建过程中执行了多轮分层人工审读，将错误平均值、过时“今天”假设、无依据预订承诺、无上下文排序、错误词频、占位符翻译、个性化投资建议和语言不匹配等实际样例转化为回归测试。当前共有 37 个此类子测试，最终抽样保存在 `evaluation/dataset_audit_samples.md`，质量结论见 `evaluation/dataset_quality_report.md`。

外部样本仍需持续抽查，不能声称全部经过人工事实核验。第四阶段训练前不得把独立测试集加入训练。
