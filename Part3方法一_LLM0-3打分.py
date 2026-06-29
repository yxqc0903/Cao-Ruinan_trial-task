import os
import re
import json
import time
import threading
import concurrent.futures
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from openai import OpenAI


# 创建线程锁，保证并发时打印不混乱
print_lock = threading.Lock()


# 1.文件路径
data_dir = Path(r"C:\Users\14826\Desktop\trial_task")

input_path = data_dir / "Part2_公司匹配_最终结果.csv"

output_final_path = data_dir / "Part3_方法一_LLM_AI含量评分结果.csv"
output_failed_path = data_dir / "Part3_方法一_LLM_AI含量评分失败日志.csv"


# 2.参数设置
API_KEY = "sk-bkrbgfbeczmswcrfnkahcxifmtuumdmyrxhkjqudpqrmfagh"
BASE_URL = "https://api.siliconflow.cn/v1"

MODEL_NAME = "deepseek-ai/DeepSeek-V4-Pro"

MAX_WORKERS = 5
MAX_RETRIES = 3
TEXT_MAX_LENGTH = 3500


# 3.AI含量评分标准
AI_SCORE_STANDARD = """
请判断招聘广告中岗位任务对AI，尤其是大语言模型和生成式AI工具的暴露程度。这里的AI含量不是指岗位是否明确写了“AI、算法、大模型”等关键词，而是指在保持工作质量大致不变的前提下，当前AI工具能否缩短该岗位核心任务的完成时间，或者改变该岗位的工作方式。因此，即使招聘广告没有明确出现AI关键词，只要岗位包含较多文本处理、写作、总结、翻译、信息检索、客户沟通、数据解释、代码编写、文档处理、方案撰写、内容生成、知识问答、报告制作等任务，也应当判断为存在AI暴露。

0分：无AI暴露或极低AI暴露
定义：岗位核心任务主要依赖体力劳动、现场操作、实物处理、面对面服务、机器设备操作、线下巡检、搬运、安装、维修、清洁、安保、餐饮服务等，AI工具难以明显缩短核心任务时间。
判断标准：只有当岗位主要任务几乎不能被AI辅助完成，或AI只能产生非常有限帮助时，才给0分。不要仅仅因为岗位没有出现AI关键词就给0分。

1分：低AI暴露
定义：岗位核心任务仍以传统业务为主，但其中一部分工作可以被AI工具辅助提效。
判断标准：岗位涉及普通办公、行政、人事、销售支持、客服、财务基础工作、采购、运营、资料整理、表格处理、邮件沟通、客户信息维护、文案修改、简单报告、日常沟通等任务。即使没有明确AI关键词，只要AI可以辅助完成部分文本、信息、沟通或办公任务，就应给1分。

2分：中等AI暴露
定义：岗位核心任务中有较大比例可以被AI工具显著提效，或者岗位直接涉及AI应用、AIGC应用、智能客服、Prompt设计、AI产品、AI测试、模型评估、数据标注、AI解决方案等。
判断标准：岗位高度依赖文本生成、内容运营、营销策划、编辑、翻译、客服、销售话术、数据分析、商业分析、研究报告、产品方案、代码开发、软件测试、知识管理、培训材料、投标方案、法务文书、财务分析等认知型任务。只要AI能够显著缩短这些核心任务的完成时间，即使岗位不是AI技术岗，也应给2分。

3分：高AI暴露
定义：岗位核心职责直接涉及AI模型、算法或底层技术，或者岗位的大部分核心任务都高度适合由大语言模型、生成式AI或AI工具完成。
判断标准：明确涉及机器学习、深度学习、自然语言处理、计算机视觉、语音识别、推荐算法、知识图谱、大语言模型、多模态模型、AIGC算法、模型训练、模型微调、模型部署、算法工程化、AI产品研发等；或者岗位主要围绕高强度文本生成、代码生成、复杂文档分析、知识问答、智能内容生产等AI高度擅长的任务展开。
"""


# 4.函数类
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

    # 合并多个空格、换行、制表符
    x = re.sub(r"\s+", " ", x)

    return x.strip()


def build_ad_text(row):
    """
    拼接用于LLM判断AI含量的招聘广告文本。
    公司名称和行业只作为辅助信息，主要依据岗位、岗位描述和岗位标签。
    """
    fields = []

    for col in ["岗位", "岗位描述", "岗位标签", "学历", "待遇", "所在城市", "公司名称", "关联公司名称", "匹配公司全称", "匹配证监会行业"]:
        if col in row.index:
            value = clean_text(row.get(col, ""))
            if value != "":
                fields.append(f"{col}：{value}")

    text = "\n".join(fields)

    return text[:TEXT_MAX_LENGTH]


def parse_json_from_response(response_text):
    """
    从模型返回中解析JSON。
    如果模型返回了markdown代码块，也尽量提取其中内容。
    """
    if response_text is None:
        return None

    text = response_text.strip()

    # 去掉可能存在的markdown代码块
    text = re.sub(r"^```json", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^```", "", text).strip()
    text = re.sub(r"```$", "", text).strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    # 备用：截取第一个{到最后一个}
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            return None

    return None


class SiliconFlowAICoder:
    def __init__(self, api_key: str, base_url: str = BASE_URL, model: str = MODEL_NAME):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model

    def _create_client(self):
        """
        创建OpenAI客户端实例。
        每个线程单独创建，避免并发时客户端状态混乱。
        """
        return OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )

    def build_prompt(self, ad_text: str):
        """
        构造用于AI含量评分的prompt。
        """
        prompt = f"""
你是一个严谨的招聘文本编码员。请根据招聘广告内容，只判断该岗位的“AI含量”，并给出0-3分。

特别注意：
1. 必须主要依据岗位名称、岗位职责、岗位描述和岗位技能要求。
2. 请严格按照JSON格式输出，不要输出任何解释性文字。

评分标准如下：
{AI_SCORE_STANDARD}

请输出以下JSON字段：
{{
  "ai_score": 0或1或2或3,
  "ai_level": "无AI含量/弱AI含量/中等AI含量/高AI含量",
  "reason": "用一句话说明评分依据",
  "keywords": ["触发判断的AI相关关键词，如没有则为空列表"],
  "confidence": 0到1之间的小数
}}

需要判断的招聘广告如下：
{ad_text}
        """

        return prompt.strip()

    def call_api(self, prompt: str, max_retries: int = MAX_RETRIES):
        """
        调用硅基流动API，支持重试机制。
        """
        client = self._create_client()

        messages = [
            {
                "role": "system",
                "content": "你是一个招聘广告AI含量编码助手。你只能输出JSON，不要输出任何多余文字。"
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        for attempt in range(max_retries):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0,
                    max_tokens=800,
                    stream=False
                )

                result = response.choices[0].message.content

                if result is not None and result.strip() != "":
                    return result

            except Exception as e:
                error_msg = str(e)

                with print_lock:
                    print(f"API调用失败，第{attempt + 1}/{max_retries}次：{error_msg[:150]}")

                if "rate limit" in error_msg.lower():
                    time.sleep((attempt + 1) * 5)
                else:
                    time.sleep(2 ** attempt)

        return None

    def code_single_ad(self, row):
        """
        对单条招聘广告进行AI含量编码。
        """
        ad_id = row.get("original_id", row.get("id", ""))
        ad_text = build_ad_text(row)

        if ad_text == "":
            return {
                "original_id": ad_id,
                "编码成功": "否",
                "AI含量分数": "",
                "AI含量等级": "",
                "AI判断理由": "广告文本为空",
                "AI关键词": "",
                "AI置信度": "",
                "API原始返回": "",
                "错误信息": "广告文本为空"
            }

        prompt = self.build_prompt(ad_text)
        api_response = self.call_api(prompt)

        if api_response is None:
            return {
                "original_id": ad_id,
                "编码成功": "否",
                "AI含量分数": "",
                "AI含量等级": "",
                "AI判断理由": "",
                "AI关键词": "",
                "AI置信度": "",
                "API原始返回": "",
                "错误信息": "API返回为空"
            }

        parsed = parse_json_from_response(api_response)

        if parsed is None:
            return {
                "original_id": ad_id,
                "编码成功": "否",
                "AI含量分数": "",
                "AI含量等级": "",
                "AI判断理由": "",
                "AI关键词": "",
                "AI置信度": "",
                "API原始返回": api_response,
                "错误信息": "JSON解析失败"
            }

        try:
            ai_score = int(parsed.get("ai_score", ""))
        except Exception:
            ai_score = ""

        if ai_score not in [0, 1, 2, 3]:
            return {
                "original_id": ad_id,
                "编码成功": "否",
                "AI含量分数": "",
                "AI含量等级": parsed.get("ai_level", ""),
                "AI判断理由": parsed.get("reason", ""),
                "AI关键词": "、".join(parsed.get("keywords", [])) if isinstance(parsed.get("keywords", []), list) else str(parsed.get("keywords", "")),
                "AI置信度": parsed.get("confidence", ""),
                "API原始返回": api_response,
                "错误信息": "AI分数不在0-3范围内"
            }

        keywords = parsed.get("keywords", [])
        if isinstance(keywords, list):
            keywords = "、".join([str(x) for x in keywords])
        else:
            keywords = str(keywords)

        return {
            "original_id": ad_id,
            "编码成功": "是",
            "AI含量分数": ai_score,
            "AI含量等级": parsed.get("ai_level", ""),
            "AI判断理由": parsed.get("reason", ""),
            "AI关键词": keywords,
            "AI置信度": parsed.get("confidence", ""),
            "API原始返回": api_response,
            "错误信息": ""
        }


class ConcurrentAIProcessor:
    def __init__(self, api_key: str, max_workers: int = MAX_WORKERS):
        self.api_key = api_key
        self.max_workers = max_workers
        self.coder = SiliconFlowAICoder(api_key)

    def process_ads(self, df):
        """
        并发处理全部招聘广告。
        """
        results = []
        rows = [row for _, row in df.iterrows()]

        print(f"开始调用硅基流动API进行AI含量评分，共{len(rows)}条广告")
        print(f"最大并发数：{self.max_workers}")
        print("-" * 60)

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_id = {
                executor.submit(self.coder.code_single_ad, row): row.get("original_id", row.get("id", ""))
                for row in rows
            }

            with tqdm(total=len(future_to_id), desc="AI含量编码进度") as pbar:
                for future in concurrent.futures.as_completed(future_to_id):
                    ad_id = future_to_id[future]

                    try:
                        result = future.result()
                    except Exception as e:
                        result = {
                            "original_id": ad_id,
                            "编码成功": "否",
                            "AI含量分数": "",
                            "AI含量等级": "",
                            "AI判断理由": "",
                            "AI关键词": "",
                            "AI置信度": "",
                            "API原始返回": "",
                            "错误信息": str(e)
                        }

                    results.append(result)
                    pbar.update(1)

        return pd.DataFrame(results)


# 5.读取数据
if API_KEY is None or API_KEY.strip() == "":
    raise ValueError("没有检测到API_KEY。请先设置环境变量 SILICONFLOW_API_KEY，或在代码中手动填写API_KEY。")

ads = read_csv_safely(input_path)

print("==========Part 3：文本编码——AI含量==========")
print(f"输入广告行数：{len(ads)}条")


# 6.基础清理
for col in ["公司名称", "关联公司名称", "匹配公司全称", "匹配证监会行业", "岗位", "岗位描述", "岗位标签", "学历", "待遇", "所在城市"]:
    if col in ads.columns:
        ads[col] = ads[col].apply(clean_text)

if "original_id" not in ads.columns:
    ads["original_id"] = ads["id"]


# 7.调用硅基流动API进行AI含量评分
processor = ConcurrentAIProcessor(
    api_key=API_KEY,
    max_workers=MAX_WORKERS
)

ai_result_df = processor.process_ads(ads)


# 8.合并编码结果
# 为避免重复列，先删除旧的AI编码列。
drop_cols = [
    "编码成功",
    "AI含量分数",
    "AI含量等级",
    "AI判断理由",
    "AI关键词",
    "AI置信度",
    "API原始返回",
    "错误信息"
]

ads = ads.drop(columns=[c for c in drop_cols if c in ads.columns], errors="ignore")

ads_final = ads.merge(
    ai_result_df,
    on="original_id",
    how="left"
)


# 9.输出失败日志
failed_df = ads_final[ads_final["编码成功"] != "是"].copy()

if len(failed_df) > 0:
    failed_df.to_csv(output_failed_path, index=False, encoding="utf-8-sig")


# 10.输出最终结果
ads_final.to_csv(output_final_path, index=False, encoding="utf-8-sig")

print("\n==========AI含量评分完成==========")
print(f"总广告数：{len(ads_final)}条")
print(f"编码成功数：{(ads_final['编码成功'] == '是').sum()}条")
print(f"编码失败数：{(ads_final['编码成功'] != '是').sum()}条")

print("\n==========AI含量分数分布==========")
print(ads_final["AI含量分数"].value_counts(dropna=False).sort_index())

print("\n==========输出文件==========")
print(f"AI含量评分结果：{output_final_path}")

if len(failed_df) > 0:
    print(f"失败日志：{output_failed_path}")