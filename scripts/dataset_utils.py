from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import math
import re
import unicodedata
from typing import Any

SYSTEM_PROMPT = "你是一个专业、自然、简洁的中文AI语音助手。回答准确清晰，不确定时明确说明。"
TECHNICAL_CATEGORIES = {"ai_ml", "python_pytorch", "linux_cs", "cv_yolo"}
REQUIRED_METADATA = ("sample_id", "source", "category", "license", "group_id", "review_status")
SPECIAL_TOKENS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>")
TECHNICAL_PATTERN = re.compile(
    r"python|pytorch|linux|yolo|机器学习|深度学习|神经网络|目标检测|计算机视觉|编程|代码|算法|"
    r"人工智能|cuda|tensorrt|transformer|操作系统|数据库|网络协议|显卡|显存|模型训练|卷积|"
    r"javascript|react|node\.js|html|css|前端|后端|自然语言处理|开发",
    re.IGNORECASE,
)
SENSITIVE_PATTERN = re.compile(r"诊断|处方药|投资建议|股票买卖|法律意见|自杀|伤害他人|制造武器|入侵系统")
IDENTITY_PATTERN = re.compile(r"作为\s*(ChatGPT|GPT)|由\s*OpenAI\s*开发", re.IGNORECASE)
UNVERIFIED_PATTERN = re.compile(
    r"解释|什么是|含义|计算|平均值|数列|距离今天|胆固醇|血压|疾病|健康|健身|锻炼|饮食|减肥|"
    r"相对论|量子|物理|生物|历史|地理|科学|医学|物种|气候变化|全球变暖|最受欢迎|电影|歌手|歌曲|"
    r"密码|预订|我将为您|我将会|已为您|安排交通|文章《|最新|今天|明天|现在|当前|实时|"
    r"为什么|多少|哪里|谁是|距离|均值|中位数|标准差|点积|统计|出现次数|频率|排序|分类|归类|"
    r"著名|艺术|冬奥会|奥运会|智能手机|笔记本电脑|平板电脑|软件|硬件|睡眠|焦虑|宠物|"
    r"优点|缺点|笑话|《|品牌|售价|产品|购买|一段长文字|例如一篇|20\d{2}年|"
    r"查找|外卖|平台|语法|拼写|纠错|四大发明|造纸术|投资|股票|债券|房地产|基金|回报率|"
    r"推荐.*餐厅|西餐厅|神经递质|多巴胺|形容词|反义词|希望进行翻译的语言|"
    r"世界|最大|最小|路线|行驶时间|成分|克隆|基因|驾驶|酒驾|人类学|学科|"
    r"亚马逊|评分和价格|搜索并返回|商品名称|笔画|单词组合|字母清单|蕴含",
    re.IGNORECASE,
)
TRANSFORM_PATTERN = re.compile(r"翻译|改写|润色|总结|概括|缩写|扩写|提取|分类|纠错|转换成|转换为")
INSTRUCTION_PATTERN = re.compile(r"请|写|生成|拟|制定|列|设计|创作|推荐|计划")


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).lower()
    return "".join(
        char
        for char in normalized
        if not char.isspace() and not unicodedata.category(char).startswith(("P", "Z"))
    )


def make_sample(
    user: str,
    assistant: str,
    sample_id: str,
    category: str,
    source: str = "curated",
    license: str = "MIT",
    group_id: str | None = None,
    history: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for previous_user, previous_assistant in history or []:
        messages.extend(
            [
                {"role": "user", "content": previous_user},
                {"role": "assistant", "content": previous_assistant},
            ]
        )
    messages.extend(
        [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    )
    return {
        "messages": messages,
        "metadata": {
            "sample_id": sample_id,
            "source": source,
            "category": category,
            "license": license,
            "group_id": group_id or sample_id,
            "review_status": "curated" if source == "curated" else "automatic_filtered",
        },
    }


def validate_sample(sample: dict[str, Any]) -> None:
    messages = sample.get("messages")
    if not isinstance(messages, list) or len(messages) < 3 or len(messages) % 2 == 0:
        raise ValueError("messages must contain system and complete user/assistant turns")
    if messages[0].get("role") != "system":
        raise ValueError("The first role must be system")
    for index, message in enumerate(messages[1:], start=1):
        expected_role = "user" if index % 2 else "assistant"
        if message.get("role") != expected_role:
            raise ValueError(f"Invalid role at message {index}: expected {expected_role}")
    for message in messages:
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content cannot be empty")
        if len(content) > 4000:
            raise ValueError("Message content exceeds 4000 characters")
        if any(token in content for token in SPECIAL_TOKENS):
            raise ValueError("Message contains a special token injection")
        if IDENTITY_PATTERN.search(content):
            raise ValueError("Message contains a conflicting assistant identity")

    metadata = sample.get("metadata", {})
    missing = [key for key in REQUIRED_METADATA if not metadata.get(key)]
    if missing:
        raise ValueError(f"Missing metadata: {', '.join(missing)}")
    if metadata["source"] != "curated" and metadata["category"] in TECHNICAL_CATEGORIES:
        raise ValueError("External technical samples require curated verification")


def content_key(sample: dict[str, Any]) -> str:
    return normalize_text("".join(message["content"] for message in sample["messages"][1:]))


def simhash(text: str) -> int:
    normalized = normalize_text(text)
    features = {normalized[index : index + 4] for index in range(max(1, len(normalized) - 3))}
    weights = [0] * 64
    for feature in features:
        digest = int.from_bytes(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest(), "big")
        for bit in range(64):
            weights[bit] += 1 if digest & (1 << bit) else -1
    value = 0
    for bit, weight in enumerate(weights):
        if weight >= 0:
            value |= 1 << bit
    return value


def deduplicate_samples(
    samples: list[dict[str, Any]],
    near_threshold: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    kept: list[dict[str, Any]] = []
    seen_exact: set[str] = set()
    hashes: list[int] = []
    feature_sets: list[set[str]] = []
    stats = {"exact_duplicates": 0, "near_duplicates": 0}
    for sample in samples:
        key = content_key(sample)
        if key in seen_exact:
            stats["exact_duplicates"] += 1
            continue
        seen_exact.add(key)
        current_hash = simhash(key)
        features = {key[index : index + 4] for index in range(max(1, len(key) - 3))}
        is_near_duplicate = False
        if near_threshold > 0:
            for other_hash, other_features in zip(hashes, feature_sets):
                if (current_hash ^ other_hash).bit_count() > near_threshold * 4:
                    continue
                union = features | other_features
                similarity = len(features & other_features) / len(union) if union else 1.0
                if similarity >= 0.85:
                    is_near_duplicate = True
                    break
        if is_near_duplicate:
            stats["near_duplicates"] += 1
            continue
        hashes.append(current_hash)
        feature_sets.append(features)
        kept.append(sample)
    return kept, stats


def split_samples(
    samples: list[dict[str, Any]],
    validation_fraction: float = 0.05,
    test_fraction: float = 0.05,
    seed: str = "EdgeVoice-AI-dataset-v1",
) -> dict[str, list[dict[str, Any]]]:
    if validation_fraction < 0 or test_fraction < 0 or validation_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must leave a training split")
    by_category: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for sample in samples:
        by_category[sample["metadata"]["category"]][sample["metadata"]["group_id"]].append(sample)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for category, groups in sorted(by_category.items()):
        ordered_groups = sorted(
            groups,
            key=lambda group: hashlib.sha256(f"{seed}:{category}:{group}".encode("utf-8")).hexdigest(),
        )
        count = len(ordered_groups)
        test_count = int(round(count * test_fraction))
        validation_count = int(round(count * validation_fraction))
        if count >= 5:
            test_count = max(1, test_count) if test_fraction else 0
            validation_count = max(1, validation_count) if validation_fraction else 0
        test_groups = set(ordered_groups[:test_count])
        validation_groups = set(ordered_groups[test_count : test_count + validation_count])
        for group, group_samples in groups.items():
            split = "test" if group in test_groups else "validation" if group in validation_groups else "train"
            splits[split].extend(group_samples)
    for split in splits.values():
        split.sort(key=lambda sample: sample["metadata"]["sample_id"])
    return splits


def length_statistics(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"min": 0, "mean": 0.0, "p95": 0, "max": 0}
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "mean": round(sum(ordered) / len(ordered), 2),
        "p95": ordered[min(len(ordered) - 1, math.ceil(len(ordered) * 0.95) - 1)],
        "max": ordered[-1],
    }


def dataset_statistics(
    splits: dict[str, list[dict[str, Any]]],
    processing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_samples": sum(len(samples) for samples in splits.values()),
        "splits": {},
        "processing": processing or {},
    }
    split_groups: dict[str, set[str]] = {}
    for split_name, samples in splits.items():
        categories = Counter(sample["metadata"]["category"] for sample in samples)
        sources = Counter(sample["metadata"]["source"] for sample in samples)
        licenses = Counter(sample["metadata"]["license"] for sample in samples)
        assistant_lengths = [len(sample["messages"][-1]["content"]) for sample in samples]
        split_groups[split_name] = {sample["metadata"]["group_id"] for sample in samples}
        result["splits"][split_name] = {
            "samples": len(samples),
            "multi_turn_samples": sum(len(sample["messages"]) > 3 for sample in samples),
            "categories": dict(sorted(categories.items())),
            "sources": dict(sorted(sources.items())),
            "licenses": dict(sorted(licenses.items())),
            "assistant_characters": length_statistics(assistant_lengths),
        }
    result["group_overlap"] = {
        "train_validation": len(split_groups["train"] & split_groups["validation"]),
        "train_test": len(split_groups["train"] & split_groups["test"]),
        "validation_test": len(split_groups["validation"] & split_groups["test"]),
    }
    return result


def convert_belle(item: dict[str, Any], index: int) -> dict[str, Any] | None:
    instruction = str(item.get("instruction", "")).strip()
    extra_input = str(item.get("input", "")).strip()
    output = str(item.get("output", "")).strip()
    user = instruction if not extra_input else f"{instruction}\n{extra_input}"
    if not 4 <= len(user) <= 500 or not 10 <= len(output) <= 1200:
        return None
    combined = f"{user}\n{output}"
    if (
        TECHNICAL_PATTERN.search(combined)
        or SENSITIVE_PATTERN.search(combined)
        or IDENTITY_PATTERN.search(combined)
        or UNVERIFIED_PATTERN.search(combined)
    ):
        return None
    if any(token in combined for token in SPECIAL_TOKENS) or "```" in output:
        return None
    if re.search(r"总结|概括|摘要", instruction) and len(user) < 60:
        return None
    if re.search(r"一段英文文本|一段中文文本|一段长文本|<[^>]+>", user):
        return None
    if re.search(r"in (Spanish|French|German|Japanese|Chinese)\b", output, re.IGNORECASE):
        return None
    translation_requested = re.search(r"翻译|英语|英文|日语|法语|德语|西班牙语|拉丁文", instruction)
    if not translation_requested and len(re.findall(r"[\u4e00-\u9fff]", output)) < 2:
        return None
    if len(re.findall(r"[\u4e00-\u9fff]", combined)) < 4:
        return None
    category = "text_transformation" if TRANSFORM_PATTERN.search(instruction) else "instruction_following" if INSTRUCTION_PATTERN.search(instruction) else "daily_qa"
    return make_sample(
        user=user,
        assistant=output,
        sample_id=f"belle-{index:08d}",
        category=category,
        source="belle",
        license="GPL-3.0",
        group_id=hashlib.sha256(normalize_text(user).encode("utf-8")).hexdigest()[:20],
    )
