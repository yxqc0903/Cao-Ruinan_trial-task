import re
from pathlib import Path
from collections import Counter

import pandas as pd


# 1.文件路径
data_dir = Path(r"C:\Users\14826\Desktop\trial_task")

input_path = data_dir / "Part2_公司匹配_最终结果.csv"

output_final_path = data_dir / "Part3_方法三_词典法_AI暴露度结果.csv"
output_keyword_detail_path = data_dir / "Part3_方法三_词典法_AI词语命中明细.csv"
output_summary_path = data_dir / "Part3_方法三_词典法_AI词语统计汇总.csv"


# 2.参数设置
# 这里仅使用人工智能词语出现次数衡量AI暴露度。
# AI暴露度 = 招聘岗位文本中AI词典词语出现的总次数。
TEXT_COLS = [
    "岗位",
    "岗位描述",
    "岗位标签"
]


# 3.函数类
def read_csv_safely(file_path):
    """
    解决中文csv文件编码兼容问题
    """
    encodings = ["utf-8-sig", "utf-8", "gbk", "gb18030"]
    for enc in encodings:
        try:
            return pd.read_csv(file_path, encoding=enc)
        except UnicodeDecodeError:
            pass
    raise ValueError("无法识别文件编码，检查csv文件")


def clean_text(x):
    """
    清理文本字段中的格式乱码，以及一些针对多余空格、不可见符号、换行符的清理
    """
    if pd.isna(x):
        return ""
    x = str(x)

    # 删除形如<$&0006&$>、<$&0007&$>的乱码
    x = re.sub(r"<\$&\d+&\$>", " ", x)

    # 替换不可见空格
    x = x.replace("\u3000", " ")
    x = x.replace("\xa0", " ")

    # 统一中英文括号
    x = x.replace("（", "(")
    x = x.replace("）", ")")

    # 合并多个空格、换行、制表符
    x = re.sub(r"\s+", " ", x)

    return x.strip()


def normalize_for_match(x):
    """
    用于词典匹配的文本标准化。
    这里保留中文、英文、数字，并把英文统一为小写。
    同时删除空格，避免“AI 产品”和“AI产品”不一致。
    """
    x = clean_text(x).lower()
    x = x.replace(" ", "")

    return x


def build_job_text(row):
    """
    拼接岗位、岗位描述、岗位标签三个字段，用于AI词典匹配。
    """
    text_list = []

    for col in TEXT_COLS:
        if col in row.index:
            value = clean_text(row.get(col, ""))
            if value != "":
                text_list.append(value)

    return " ".join(text_list)


def build_ai_keyword_dict():
    """
    构建人工智能词典。
    词典由两部分组成：
    第一部分来自文章附录Ⅱ表Ⅱ1中的“人工智能应用能力”关键词；
    第二部分为用户补充的人工智能相关词语。
    """

    # 3人工智能应用能力关键词
    ai_keywords = [
        "人工智能",
        "AI",
        "机器学习",
        "计算机视觉",
        "机器视觉",
        "深度学习",
        "虚拟代理",
        "图像识别",
        "自然语言处理",
        "语音识别",
        "模式识别",
        "目标识别",
        "神经网络",
        "监督学习",
        "非监督学习",
        "文本挖掘",
        "支持向量机",
        "SVM",
        "图像处理",
        "Mahout",
        "推荐系统",
        "随机森林",
        "大语言模型",
        "LLM",
        "基座模型",
        "通用模型",
        "预训练",
        "生成式AI",
        "生成式",
        "智能体",
        "AI Agent",
        "合成数据",
        "对齐数据",
        "大规模训练",
        "GPU推理",
        "推理优化",
        "向量数据库",
        "上下文学习",
        "检索增强生成",
        "人工智能",
        "计算机视觉",
        "图像识别",
        "知识图谱",
        "智能教育",
        "增强现实",
        "智能政务",
        "特征提取",
        "商业智能",
        "智能养老",
        "支持向量机",
        "SVM",
        "知识表示",
        "模式识别",
        "物联网",
        "人机对话",
        "AI产品",
        "人机交互",
        "数据挖掘",
        "智慧银行",
        "智能客服",
        "虚拟现实",
        "自动驾驶",
        "无人驾驶",
        "智慧金融",
        "大数据营销",
        "长短期记忆",
        "LSTM",
        "智能芯片",
        "边缘计算",
        "云计算",
        "深度神经网络",
        "AI芯片",
        "深度学习",
        "特征识别",
        "智能保险",
        "智能零售",
        "智能医疗",
        "智能运输",
        "智能家居",
        "循环神经网络",
        "大数据风控",
        "机器人流程自动化",
        "可穿戴产品",
        "大数据平台",
        "增强智能",
        "大数据运营",
        "机器翻译",
        "神经网络",
        "语音合成",
        "人机协同",
        "智能农业",
        "智能音箱",
        "卷积神经网络",
        "问答系统",
        "强化学习",
        "大数据分析",
        "自然语言处理",
        "大数据管理",
        "智能计算",
        "语音交互",
        "机器学习",
        "生物识别",
        "语音识别",
        "智能监管",
        "智能投顾",
        "智能语音",
        "声纹识别",
        "人脸识别",
        "智能体",
        "大数据处理",
        "分布式计算",
        "智能传感器",
        "智能搜索",
        "智能环保"
    ]

    # 去重，并保留原始顺序
    final_keywords = []
    seen = set()

    for kw in ai_keywords:
        kw_clean = clean_text(kw)
        kw_key = normalize_for_match(kw_clean)

        if kw_key == "":
            continue

        if kw_key in seen:
            continue

        seen.add(kw_key)
        final_keywords.append(kw_clean)

    return final_keywords


def count_keyword_occurrences(text, keywords):
    """
    统计一条招聘岗位文本中AI词典词语出现的次数。
    这里使用简单词典法：每个词出现几次就计几次。
    """
    text_match = normalize_for_match(text)

    keyword_count_dict = {}
    total_count = 0

    for kw in keywords:
        kw_match = normalize_for_match(kw)

        if kw_match == "":
            continue

        # 对英文缩写类词语使用边界匹配，降低误匹配风险
        if re.fullmatch(r"[a-z0-9]+", kw_match):
            text_for_english = clean_text(text).lower()
            pattern = r"(?<![a-zA-Z0-9])" + re.escape(kw_match) + r"(?![a-zA-Z0-9])"
            count = len(re.findall(pattern, text_for_english))
        else:
            count = text_match.count(kw_match)

        if count > 0:
            keyword_count_dict[kw] = count
            total_count += count

    return total_count, keyword_count_dict


def make_keyword_detail_records(row, keyword_count_dict):
    """
    生成每条岗位的AI词语命中明细。
    """
    records = []

    ad_id = row.get("original_id", row.get("id", ""))

    for keyword, count in keyword_count_dict.items():
        records.append({
            "original_id": ad_id,
            "岗位": row.get("岗位", ""),
            "公司名称": row.get("公司名称", ""),
            "匹配公司全称": row.get("匹配公司全称", ""),
            "AI词语": keyword,
            "出现次数": count
        })

    return records


# 4.读取数据
ads = read_csv_safely(input_path)

print("==========Part 3：方法三——词典法AI暴露度==========")
print(f"输入岗位行数：{len(ads)}条")


# 5.基础清理
for col in TEXT_COLS + ["公司名称", "匹配公司全称"]:
    if col in ads.columns:
        ads[col] = ads[col].apply(clean_text)

if "original_id" not in ads.columns:
    ads["original_id"] = ads["id"]


# 6.构建人工智能词典
ai_keywords = build_ai_keyword_dict()

print(f"AI词典词语数量：{len(ai_keywords)}个")


# 7.逐条招聘岗位计算AI词语出现次数
ai_exposure_counts = []
ai_keyword_types = []
ai_keyword_lists = []
detail_records = []

for _, row in ads.iterrows():
    job_text = build_job_text(row)

    total_count, keyword_count_dict = count_keyword_occurrences(
        text=job_text,
        keywords=ai_keywords
    )

    ai_exposure_counts.append(total_count)
    ai_keyword_types.append(len(keyword_count_dict))
    ai_keyword_lists.append("；".join([f"{k}:{v}" for k, v in keyword_count_dict.items()]))

    detail_records.extend(
        make_keyword_detail_records(row, keyword_count_dict)
    )

ads["AI暴露度_词语出现总次数"] = ai_exposure_counts
ads["AI暴露度_命中AI词语种类数"] = ai_keyword_types
ads["AI暴露度_命中AI词语明细"] = ai_keyword_lists
ads["是否包含AI词语"] = ads["AI暴露度_词语出现总次数"].apply(lambda x: 1 if x > 0 else 0)


# 8.生成AI词语命中明细表
keyword_detail_df = pd.DataFrame(detail_records)

if len(keyword_detail_df) > 0:
    keyword_summary_df = (
        keyword_detail_df
        .groupby("AI词语", as_index=False)
        .agg(
            出现总次数=("出现次数", "sum"),
            命中岗位数=("original_id", "nunique")
        )
        .sort_values(["出现总次数", "命中岗位数"], ascending=False)
    )
else:
    keyword_summary_df = pd.DataFrame(columns=["AI词语", "出现总次数", "命中岗位数"])


# 9.导出结果
ads.to_csv(output_final_path, index=False, encoding="utf-8-sig")
keyword_detail_df.to_csv(output_keyword_detail_path, index=False, encoding="utf-8-sig")
keyword_summary_df.to_csv(output_summary_path, index=False, encoding="utf-8-sig")


# 10.输出统计结果
print("\n==========词典法AI暴露度计算完成==========")
print(f"总岗位数：{len(ads)}条")
print(f"包含AI词语岗位数：{ads['是否包含AI词语'].sum()}条")
print(f"包含AI词语岗位占比：{ads['是否包含AI词语'].mean():.4f}")
print(f"AI词语出现总次数：{ads['AI暴露度_词语出现总次数'].sum()}次")

print("\n==========AI暴露度描述统计==========")
print(ads["AI暴露度_词语出现总次数"].describe())

print("\n==========出现频率最高的AI词语==========")
print(keyword_summary_df.head(30).to_string(index=False))

print("\n==========输出文件==========")
print(f"词典法AI暴露度结果：{output_final_path}")
print(f"AI词语命中明细：{output_keyword_detail_path}")
print(f"AI词语统计汇总：{output_summary_path}")