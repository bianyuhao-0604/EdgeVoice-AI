# 数据集说明

本目录包含 EdgeVoice-AI 第一版中文语音助手数据。

- `seeds/curated.jsonl`：210 条项目策划核心样本，MIT。
- `train.jsonl`、`validation.jsonl`、`test.jsonl`：构建后的最终数据。
- `dataset_statistics.json`：类别、长度、来源、去重、泄漏检查和文件哈希。
- `raw/`：第三方原始数据，被 Git 忽略。
- `processed/`：中间产物，被 Git 忽略。

BELLE 派生样本遵循 GPL-3.0 和研究用途限制，不包含在项目 MIT 授权中。GPL-3.0 文本保存在 `datasets/LICENSE-BELLE.txt`。详细来源、过滤规则和复现命令见 `docs/04_DATASET_PREPARATION.md`。
