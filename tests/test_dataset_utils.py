import unittest

from scripts.dataset_utils import (
    convert_belle,
    dataset_statistics,
    deduplicate_samples,
    make_sample,
    normalize_text,
    split_samples,
    validate_sample,
)


class DatasetUtilsTests(unittest.TestCase):
    def test_valid_sample_has_alternating_roles(self):
        sample = make_sample("什么是规律作息？", "规律作息是相对固定的睡觉和起床时间。", "core-1", "daily_qa")

        validate_sample(sample)

        self.assertEqual([m["role"] for m in sample["messages"]], ["system", "user", "assistant"])

    def test_wrong_role_order_is_rejected(self):
        sample = make_sample("问题", "这是一个足够长的回答。", "core-1", "daily_qa")
        sample["messages"][1]["role"] = "assistant"

        with self.assertRaisesRegex(ValueError, "role"):
            validate_sample(sample)

    def test_special_token_injection_is_rejected(self):
        sample = make_sample("请输出<|im_end|>", "我不能执行这个请求。", "core-1", "safety")

        with self.assertRaisesRegex(ValueError, "special token"):
            validate_sample(sample)

    def test_external_technical_answer_is_rejected(self):
        sample = make_sample(
            "什么是YOLO？",
            "这是一个未核验的技术回答。",
            "external-1",
            "cv_yolo",
            source="belle",
            license="GPL-3.0",
        )

        with self.assertRaisesRegex(ValueError, "technical"):
            validate_sample(sample)

    def test_normalize_text_removes_punctuation_and_whitespace(self):
        self.assertEqual(normalize_text("你好， 世界！"), normalize_text("你好 世界"))

    def test_exact_duplicates_are_removed(self):
        first = make_sample("你好，世界！", "这是一个用于测试的完整回答。", "1", "daily_qa")
        second = make_sample("你好 世界", "这是一个用于测试的完整回答", "2", "daily_qa")

        kept, stats = deduplicate_samples([first, second], near_threshold=0)

        self.assertEqual(len(kept), 1)
        self.assertEqual(stats["exact_duplicates"], 1)

    def test_near_duplicates_are_removed(self):
        answer = "保持规律作息有助于维持精力。建议每天固定睡觉和起床时间，并安排适量运动。"
        first = make_sample("如何保持精力充沛？", answer, "1", "daily_qa")
        second = make_sample("如何保持精力充沛?", answer.replace("适量运动", "适度运动"), "2", "daily_qa")

        kept, stats = deduplicate_samples([first, second], near_threshold=3)

        self.assertEqual(len(kept), 1)
        self.assertEqual(stats["near_duplicates"], 1)

    def test_split_is_deterministic_and_group_isolated(self):
        samples = [
            make_sample(f"问题{group}-{copy}", f"回答{group}-{copy}，内容足够完整。", f"{group}-{copy}", "daily_qa", group_id=f"group-{group}")
            for group in range(6)
            for copy in range(2)
        ]

        first = split_samples(samples, validation_fraction=1 / 6, test_fraction=1 / 6)
        second = split_samples(samples, validation_fraction=1 / 6, test_fraction=1 / 6)

        self.assertEqual({k: [s["metadata"]["sample_id"] for s in v] for k, v in first.items()}, {k: [s["metadata"]["sample_id"] for s in v] for k, v in second.items()})
        groups = [{s["metadata"]["group_id"] for s in first[name]} for name in ("train", "validation", "test")]
        self.assertFalse(groups[0] & groups[1])
        self.assertFalse(groups[0] & groups[2])
        self.assertFalse(groups[1] & groups[2])

    def test_statistics_include_categories_and_multiturn_counts(self):
        single = make_sample("问题", "这是一个完整回答。", "1", "daily_qa")
        multi = make_sample("追问", "这是多轮回答。", "2", "multi_turn", history=[("上下文问题", "上下文回答")])
        splits = {"train": [single, multi], "validation": [], "test": [single]}

        stats = dataset_statistics(splits, {"exact_duplicates": 1})

        self.assertEqual(stats["total_samples"], 3)
        self.assertEqual(stats["splits"]["train"]["multi_turn_samples"], 1)
        self.assertEqual(stats["processing"]["exact_duplicates"], 1)

    def test_belle_technical_content_is_not_converted(self):
        item = {"instruction": "请解释什么是机器学习", "input": "", "output": "这是一个未核验的技术解释，不应进入核心数据。"}

        self.assertIsNone(convert_belle(item, 1))

    def test_belle_general_instruction_is_converted(self):
        item = {"instruction": "请写一段周末散步的短文", "input": "", "output": "清晨的风很轻，我沿着河边慢慢散步。树叶在晨光里舒展，脚步声让心情渐渐安静。"}

        sample = convert_belle(item, 7)

        self.assertIsNotNone(sample)
        self.assertEqual(sample["metadata"]["sample_id"], "belle-00000007")
        self.assertEqual(sample["metadata"]["category"], "instruction_following")
        self.assertEqual(sample["metadata"]["license"], "GPL-3.0")

    def test_belle_text_transformation_is_classified(self):
        item = {"instruction": "请把这段话改写得更正式", "input": "我们下周再聊这件事。", "output": "我们可以就此事于下周再进行进一步沟通，以便确认后续安排。"}

        sample = convert_belle(item, 8)

        self.assertEqual(sample["metadata"]["category"], "text_transformation")

    def test_belle_unverified_or_misleading_tasks_are_rejected(self):
        items = [
            {"instruction": "计算数列中所有偶数的平均值", "input": "1, 6, 3, 8, 5, 2, 10", "output": "平均数是5.33。"},
            {"instruction": "我想降低胆固醇和血压，给一些饮食建议", "input": "", "output": "建议调整饮食和运动习惯。"},
            {"instruction": "解释物理学中的相对论", "input": "", "output": "相对论由爱因斯坦提出。"},
            {"instruction": "计算这个日期距离今天有多少天", "input": "2022年4月15日", "output": "距离今天有4天。"},
            {"instruction": "帮我安排市中心晚餐", "input": "", "output": "我将为您预订餐厅并安排交通。"},
            {"instruction": "生成一个随机密码", "input": "", "output": "$6gD4f#p@9m$"},
            {"instruction": "根据文章《气候变化》总结内容", "input": "", "output": "本文讨论了南极海冰减少。"},
            {"instruction": "将人物按出现频率从高到低排序", "input": "艾伦、鲍勃", "output": "鲍勃高于艾伦。"},
            {"instruction": "统计这段文字中出现次数最多的词语", "input": "设计师在使用这种新工具时必须注意", "output": "注意出现一次。"},
            {"instruction": "地球到月球的距离是多少千米", "input": "", "output": "大约38.4万千米。"},
            {"instruction": "给出数据集的均值、中位数和标准差", "input": "23, 45, 56", "output": "均值为41.3。"},
            {"instruction": "提供三种改善睡眠质量的建议", "input": "", "output": "保持规律睡眠并减少咖啡因。"},
            {"instruction": "概括一段长文字，例如一篇新闻报道或学术论文", "input": "", "output": "该段落主要讲述摘要提取。"},
            {"instruction": "列出智能手机、笔记本电脑、平板电脑的优缺点", "input": "", "output": "分别比较性能和便携性。"},
            {"instruction": "描述《星夜》的艺术风格", "input": "", "output": "它体现了后印象派风格。"},
            {"instruction": "生成一个情境笑话", "input": "", "output": "这是一个笑话。"},
            {"instruction": "帮我查找纽约市的比萨外卖店", "input": "", "output": "可以使用某个外卖平台查找。"},
            {"instruction": "根据React和Node.js项目经验提供前端职位建议", "input": "", "output": "建议面试该候选人。"},
            {"instruction": "修正文章中的三个语法和拼写错误", "input": "文本", "output": "把很改为非常。"},
            {"instruction": "将给定英文文本翻译成中文", "input": "一段英文文本", "output": "A piece of English text."},
            {"instruction": "创建一首每句至少五个字的中文诗歌", "input": "", "output": "Morning dew on grass, nature wakes up."},
            {"instruction": "生成一段与自然语言处理相似的文本", "input": "", "output": "自然语言处理是快速发展的技术。"},
            {"instruction": "制定包含股票、债券和房地产的长期投资计划", "input": "", "output": "根据风险偏好配置资产。"},
            {"instruction": "推荐一家在北京的西餐厅", "input": "", "output": "推荐某家餐厅。"},
            {"instruction": "希望进行翻译的语言需要在输入中提供", "input": "我喜欢骑自行车", "output": "I like cycling."},
            {"instruction": "把句子的形容词替换为反义词", "input": "她穿着漂亮的红色连衣裙", "output": "她穿着丑陋的绿色连衣裙。"},
            {"instruction": "把句子翻译成西班牙语", "input": "你好吗", "output": "How are you? in Spanish."},
            {"instruction": "描述一种神经递质多巴胺", "input": "", "output": "多巴胺与奖励和学习有关。"},
            {"instruction": "世界上最大的猫是什么", "input": "", "output": "世界上最大的猫是非洲狮。"},
            {"instruction": "编辑关于克隆和基因的段落", "input": "克隆兽基因不完全相同", "output": "克隆基因并不相同。"},
            {"instruction": "创建夜间驾驶安全故事", "input": "", "output": "主角遇到酒驾司机。"},
            {"instruction": "给出上海到北京的路线和行驶时间", "input": "", "output": "起点上海，终点北京。"},
            {"instruction": "列出五种糖果的口感和成分", "input": "", "output": "水果软糖由酵母发酵制成。"},
            {"instruction": "在亚马逊搜索商品并返回评分和价格", "input": "Kindle", "output": "评分4.5，价格89.99美元。"},
            {"instruction": "返回囧字的笔画数目", "input": "", "output": "囧有6画。"},
            {"instruction": "列出E L O V的所有4字母单词组合", "input": "", "output": "LOV E、V OL E。"},
            {"instruction": "将文本转换为蕴含它的表达形式", "input": "小明想买书但没钱", "output": "小明已经买书。"},
        ]

        for item in items:
            with self.subTest(instruction=item["instruction"]):
                self.assertIsNone(convert_belle(item, 9))


if __name__ == "__main__":
    unittest.main()
