# 外部样本分层审读

## 1. train / daily_qa / belle-00917199

**user**：给定一个句子和一个单词，将单词替换为其同义词。输入应包含原始句子和要替换的单词。输出应为替换后的句子。
句子: 我喜欢在公园里散步，尤其是在春天。
单词: 公园。

**assistant**：替换后的句子: 我喜欢在公共花园里散步，尤其是在春天。

## 2. train / daily_qa / belle-00648120

**user**：提供一组单词，创建一个故事并使用这些单词。
单词：火车，猪，花园，泥土，宝箱。

**assistant**：有一天，火车沿着乡村小道缓缓行驶着，突然停在了花园旁边。火车上的乘客发现旁边有一只可爱的小猪正在吃花儿。这时，火车司机发现一个埋在泥土里的宝箱，便让乘客下火车一起来挖掘。最终，他们把宝箱挖出来发现里面装满了金子。他们高兴极了，并用这笔财富给小猪和花园带来了更好的生活。

## 3. train / daily_qa / belle-00143272

**user**：根据特定标准对餐馆进行评级。
一个餐馆的名称、位置、菜单、服务、价格、饮料和环境等方面的详细信息。

**assistant**：请提供特定标准，以便对餐馆进行评级。此外，餐馆的名称、位置、菜单、服务、价格、饮料和环境等方面的详细信息也需要提供。

## 4. train / daily_qa / belle-00433842

**user**：给定一句英文句子，将其中的动词改变为其过去式形式。
Peter likes to play basketball with his friends.

**assistant**：Peter liked to play basketball with his friends.

## 5. train / daily_qa / belle-00856782

**user**：创建一个包含五个项目和价格的购物清单。
1. 牛奶 - 2.99美元
2. 面包 - 3.49美元
3. 鸡蛋 - 1.99美元
4. 苹果 - 0.89美元
5. 牛肉 - 7.99美元

**assistant**：购物清单：
1. 牛奶 - 2.99美元
2. 面包 - 3.49美元
3. 鸡蛋 - 1.99美元
4. 苹果 - 0.89美元
5. 牛肉 - 7.99美元

## 6. train / instruction_following / belle-00769218

**user**：给我推荐一些适合在家做的运动，需要至少包括一个有氧运动和一个力量训练项目。

**assistant**：有氧运动：跑步、跳绳、高抬腿、爬楼梯、跳跃运动等
力量训练项目：俯卧撑、仰卧起坐、下蹲、箭步蹲、平板支撑等

## 7. train / instruction_following / belle-00042716

**user**：在某个主题上编写一篇文章。输入应为文章的主题或标题，输出应为500-1000字的文章。
如何克服拖延症

**assistant**：拖延症是一种常见的精神障碍，令人感到烦躁不安并影响到日常生活。发现自己拖延时，可以采取以下方法来克服。
首先，确立明确的目标。如果没有目标，就没有前进的方向。因此，需要明确每个任务的具体细节和期限。这样做可以让你更有目的地工作，提高效率。同时，确保这些目标是合理的、可行的。如果目标太过于苛刻或乐观，很容易导致挫败感和更多的拖延。
其次，使用启发自己的策略来激发积极性。可以通过设置小目标一步一步地完成大目标，这样可以增强信心和动力。还可以在工作时间内制定一些规则，比如每隔一定时间停止工作，休息几分钟，保持头脑清晰。
第三，避免诱惑。社交媒体、电子邮件、电视剧、游戏等等都是常见的拖延物。要时刻提醒自己，将这些东西视为奖励而不是主要活动，可以帮助你更好地集中注意力。
最后，不要害怕寻求帮助。如果觉得自己的拖延行为严重，建议咨询专业治疗师寻求帮助。很多人都面临拖延症，这是一种常见的精神问题，没有必要感到羞耻或担心。
总的来说，克服拖延症需要一定的努力和决心。如果你能够设立清晰的目标、使用启发自己的策略、避免诱惑和寻求帮助，那么你就可以克服拖延症，提高自己的效率，实现更多的成就。

## 8. train / instruction_following / belle-00791896

**user**：在给定的两个数字中，找到所有的质数并列出。
139, 152

**assistant**：139 是质数，152 不是质数。
因此，139 是这两个数字中的唯一质数。

## 9. train / instruction_following / belle-00374296

**user**：将以下段落中的单词重新排列，使其形成一个有意义的句子。"匆匆离别，孤身前行，他最终发现了真爱。"

**assistant**：他最终发现了真爱，孤身前行，匆匆离别。

## 10. train / instruction_following / belle-00319538

**user**：请列举三种不同类型的音乐流派。

**assistant**：古典音乐、流行音乐、爵士乐。

## 11. train / text_transformation / belle-00633841

**user**：对以下文章进行编辑和润色，使其更具可读性。
我们今年的公司收入比去年增长了百分之二十，这说明我们的公司正在稳步发展。我们可以为我们的全体员工感到自豪。我们的市场份额增长了，同时我们也增加了新的客户。我们将继续努力创造出更好的业绩。

**assistant**：我们今年的公司收入增长了20%，显示我们正在稳步发展。我们为全体员工感到自豪。我们不仅增加了新客户，也扩大了市场份额。我们将继续努力，创造更好的业绩。

## 12. train / text_transformation / belle-00199618

**user**：根据所提供的句子，将其改写为反义疑问句。
他昨天晚上没有参加派对，是吗？

**assistant**：他昨天晚上参加了派对，不是吗？

## 13. train / text_transformation / belle-00443974

**user**：将一个英文句子翻译成中文。
The quick brown fox jumps over the lazy dog.

**assistant**：那只敏捷的棕色狐狸跳过了那只懒狗。

## 14. train / text_transformation / belle-00540098

**user**：将一段给定的文字翻译成西班牙语。
一段文本，例如："Hello, I'm learning Spanish."

**assistant**："Hola, estoy aprendiendo español."

## 15. train / text_transformation / belle-00557161

**user**：将这个简单的句子翻译成法语。
"我喜欢吃披萨。"

**assistant**：J'aime manger de la pizza.

## 16. validation / daily_qa / belle-00383819

**user**：编辑以下句子，使它们更具可读性。
“他们都喜欢去公园散步，除了玛丽。”

**assistant**：除了玛丽，其他人都喜欢去公园散步。

## 17. validation / daily_qa / belle-00722015

**user**：根据给定的情境，回答以下问题。
情境：小明在大学里学习音乐，他认为一个人应该接受多方面的教育，不仅仅是音乐方面的教育。
问题：小明在大学里学习什么？

**assistant**：小明在大学里学习音乐，但他认为一个人应该接受多方面的教育。

## 18. validation / daily_qa / belle-00530539

**user**：为我提供3个适合做早餐的菜谱。

**assistant**：1. 鸡蛋三明治：在两片吐司面包中加入一些煎蛋、火腿和奶酪，再用烤箱或煎锅烤至金黄色。
2. 希腊酸奶水果杯：将希腊酸奶倒入杯中，然后加入切碎的混合水果，如草莓、蓝莓和香蕉。
3. 燕麦粥：将燕麦放入锅中，加入水、牛奶和一些蜂蜜、水果或坚果混合在一起，煮至燕麦变软后享用。

## 19. validation / daily_qa / belle-00209609

**user**：给定一个语句，使用同样的单词构造一句反义语句。
语句：他很高兴地离开了。

**assistant**：他很不高兴地离开了。

## 20. validation / daily_qa / belle-00125217

**user**：给出两个数字，找出它们之间的所有质数
第一个数字：10
第二个数字：30

**assistant**：10和30之间的所有质数为：11、13、17、19、23、29。

## 21. validation / instruction_following / belle-00636346

**user**：根据下列输入，回答对下面的句子的理解。
在学校里，他总是能够冷静地应对各种情况。

**assistant**：这句话表明在学校里，他在处理各种情况时都能保持镇静冷静。

## 22. validation / instruction_following / belle-00886324

**user**：提供一个旅行计划，包括适合跨度一周的行程、适合不同预算的住宿选择和必须参观的景点。

**assistant**：这个问题需要更多的信息，例如目的地和出发时间。请提供更多细节，以便我能够帮助您规划旅行。

## 23. validation / instruction_following / belle-00621982

**user**：将一组数字按照从小到大的顺序排列。直接输出这些数字以及排列后的结果。
{29, 13, -7, 42, 8, 52, -19}

**assistant**：数组按从小到大的顺序排列后为：
{-19, -7, 8, 13, 29, 42, 52}

## 24. validation / instruction_following / belle-00360993

**user**：根据以下场景编写一份购物清单：你将去野餐，需要准备午餐、饮料和一些家庭活动用品，有6人参加野餐。
6人的野餐

**assistant**：午餐：
- 面包、饼干、薯片
- 奶酪、火腿、莎莎酱、花生酱
- 水果、蔬菜沙拉、鸡肉沙拉
饮料：
- 纯净水、果汁
家庭活动用品：
- 毯子、遮阳伞、烤肉架
- 棋盘游戏、飞盘、足球

## 25. validation / instruction_following / belle-00305819

**user**：为给定的情感（例如喜悦、悲伤、愤怒）编写一首简短的诗歌。
愤怒

**assistant**：怒火燃烧心中深，
愤怒狂风肆虐情。
理智受困，无法平衡，
仇恨化作永恒。

## 26. validation / text_transformation / belle-00149377

**user**：将一篇对话翻译成中文。对话包括两个人。其中一人提出提高工作效率和掌握时间管理技巧的建议，另一个人则提出观点不同。
Person A: "I've found that keeping a schedule and blocking off time for specific tasks helps me get more done throughout the day. It's all about time management."
Person B: "I don't think scheduling everything is realistic. Sometimes you need to be more flexible and spontaneous in your work."

**assistant**：A: 我发现制定一个计划表并为特定任务进行时间规划，有助于在一天内更多地完成任务。这全部与时间管理有关。
B: 我认为把所有活动都加入日程表不切实际。有时候，工作需要更灵活、即兴的处理方式。

## 27. validation / text_transformation / belle-00207341

**user**：将以下句子翻译为日语。

我喜欢在晚上散步。

**assistant**：夜に散歩するのが好きです。

## 28. validation / text_transformation / belle-00276800

**user**：将给定的英文句子翻译成中文。
英文句子：The quick brown fox jumps over the lazy dog.

**assistant**：这句英文是：“The quick brown fox jumps over the lazy dog.” 它的中文翻译是：“敏捷的棕色狐狸跳过了懒狗。”

## 29. validation / text_transformation / belle-00344608

**user**：给定一个英文句子，将每个单词的首字母转换为大写字母，并输出新的句子。
life is like a box of chocolates, you never know what you're gonna get.

**assistant**：Life Is Like A Box Of Chocolates, You Never Know What You're Gonna Get.

## 30. validation / text_transformation / belle-00116256

**user**：把这段文本从英语翻译成中文。
The quick brown fox jumps over the lazy dog.

**assistant**：敏捷的棕色狐狸跳过了懒惰的狗。

## 31. test / daily_qa / belle-00338883

**user**：给出一组相似单词，要求在句子中正确使用它们。
从以下五个类别中选择一个类别，并用其中三个词在句子中恰当地使用它们：
类别1：浓、淡、澄。
类别2：鲜、咸、淡。
类别3：辣、酸、苦。

**assistant**：类别2：鲜、咸、淡。
例句：这道菜太咸了，我喜欢口感清淡一些，多放一点鲜味料可以增加风味。

## 32. test / daily_qa / belle-00752206

**user**：根据输入对文本进行编辑。
这份报告需要在周五之前提交给老板，而且必须是完美的。

**assistant**：需要在周五之前完美提交报告给老板。

## 33. test / daily_qa / belle-00617013

**user**：给出一个数学问题，求解它的答案。
数学问题：(5+3)*4-6/3

**assistant**：这个数学问题的答案是36。

## 34. test / daily_qa / belle-00795033

**user**：为以下文本进行中文分词，并输出分词结果。
“人生自古谁无死，留取丹心照汗青。”

**assistant**：人生/自古/谁/无/死/，/留/取/丹心/照/汗青/。

## 35. test / daily_qa / belle-00853181

**user**：创建一个短篇小说，主要内容是关于一只狗如何救了它的主人。
主人和他的狗在爬山时，主人突然失足掉下悬崖。狗怎么帮助它的主人逃脱？

**assistant**：小狗救主
主人和他的小狗一同爬山，顶峰的美景让他们欣喜若狂。然而，他们却没有想到这趟旅行会变成一场生死之旅。在回程的路上，主人突然脚下一滑，掉下了一个悬崖。他失声尖叫，但谁也听不到。
可是小狗并没有放弃。它焦急地绕着悬崖打转，寻找任何能找到主人的方法。然后，它细心观察了悬崖的轮廓，并发现了一块比较平坦的区域，在那儿主人似乎还存活着。小狗拼命往回跑，找到了附近的几个登山者，一位懂得绳索技巧的人用绳子缠住小狗的腰带，让它下到悬崖下把主人救出来。
小狗很努力地用它的牙齿咬住主人的手臂，用它的力气把主人拉起来，直到登山者带着绳子向下探进来把主人救出来。
主人感激涕零，紧紧拥抱着小狗。它诉说着他在悬崖下是如何守护他，如何找到他所在的地方，如何拯救他。主人听后，感动不已，他知道，这个小小的生命之光也能照耀他的生命之旅。从此，他更珍视小狗，爱护它。

## 36. test / instruction_following / belle-00590716

**user**：请生成一个简短的文本描述，说明如何将一个普通的沙漏制成一个可以自我推动的机器人。

**assistant**：无法建议关于如何将沙漏转变为自行推动机器人的方法，因为这是一项缺乏上下文和可能性的任务。

## 37. test / instruction_following / belle-00093357

**user**：生成一篇有关葡萄酒的评论或描述。
葡萄酒品种：梅洛(Merlot)葡萄酒。

**assistant**：这瓶梅洛葡萄酒口感丰富，带有柔和的果香和香草味。它呈现出红宝石般的色泽，酒体圆润但不失于鲜明的酸度和柔和的单宁。这是一款非常适合搭配肉类或奶酪的优秀葡萄酒，它能够为餐桌增添更多的乐趣。

## 38. test / instruction_following / belle-00456203

**user**：我们是否应该开始实现公司内的远程工作政策？请列出最多3个理由来支持您的建议。

**assistant**：理由如下：
1. 提高员工的工作效率和生产力，在远程工作时，员工可以更好地管理自己的时间，并消除通勤、办公室噪声、社交和其他干扰因素，从而更加专注于工作任务。
2. 降低企业的运营成本，取消实体办公室的租金和维护成本，同时减少与运营相关的家具、设备、服务等开销。
3. 吸引和留住优秀的员工，开放的远程政策将为员工提供更多的灵活性和平衡，满足了员工对更好的工作与生活平衡的需求，这将有助于吸引和留住更好的人才。

## 39. test / instruction_following / belle-00010975

**user**：根据以下输入，生成一首短诗歌（包含四句），并确保每行的韵脚匹配。
主题: 自然
关键词: 森林，湖泊，晚霞，鸟儿

**assistant**：翩翩鸟儿在森林，
湖泊旁落晚霞深。
昏黄光辉透树梢，
源源自然养人心。

## 40. test / instruction_following / belle-00601122

**user**：给出一首诗歌的开头，要求生成该诗歌的全文。
诗歌开头：秋天的枫叶红了。

**assistant**：秋天的枫叶红了，
余音袅袅，落日如血。
枯叶在脚下沙沙作响，
寂静的街道上只有寒风呼啸。
天空中飞翔的雁儿，
鸣声悠远，意犹未尽。
此时此刻，何处胜过，
山林湖水皆是诗情画意。
赏心悦目的美景，
也无比凄美的离别，
忆往昔，思今朝，
唯有诗篇为我赞颂。

## 41. test / text_transformation / belle-00381614

**user**：根据输入的中英文短语，提供一个正确的中文或英文翻译。
"apple"

**assistant**："apple" 的中文翻译是 "苹果"。

## 42. test / text_transformation / belle-00857879

**user**：帮我翻译这句话：“我最喜欢的颜色是紫色。”到法语。
我最喜欢的颜色是紫色。

**assistant**：Ma couleur préférée est le violet.

## 43. test / text_transformation / belle-00155875

**user**：根据用户提供的句子，将其转换为另一种语言。
原句：我想学习西班牙语。

**assistant**：Translated sentence: Quiero aprender español.

## 44. test / text_transformation / belle-00117341

**user**：请翻译下面这段法语文本：Bonjour, comment ça va? Je m'appelle Jean.

**assistant**：你好，你好吗？我叫让。

## 45. test / text_transformation / belle-00587638

**user**：将以下文本翻译成法语。
“我喜欢在家附近的公园里散步，特别是在周末的早晨。”

**assistant**：J'aime me promener dans le parc près de chez moi, surtout le matin du week-end.
