import os
import re
import json
import time
import pickle
import threading
import concurrent.futures
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from openai import OpenAI


# 创建线程锁，保证并发时打印不混乱
print_lock = threading.Lock()


# 1.文件路径
data_dir = Path(r"C:\Users\14826\Desktop\trial_task")

ads_path = data_dir / "Part2_公司匹配_最终结果.csv"
dwa_path = data_dir / "GWAs to IWAs to DWAs.xlsx"

output_dwa_score_path = data_dir / "Part3_方法二_DWA_AI暴露度评分.csv"
output_activity_path = data_dir / "Part3_方法二_岗位详细工作活动提取结果.csv"

output_match_detail_path = data_dir / "Part3_方法二_Embedding_DWA匹配明细.csv"
output_final_path = data_dir / "Part3_方法二_Embedding_岗位AI暴露度结果.csv"
output_failed_path = data_dir / "Part3_方法二_API失败日志.csv"
output_embedding_cache_path = data_dir / "Part3_方法二_Embedding缓存.pkl"


# 2.参数设置
# 如果已经生成了DWA评分文件和岗位活动提取文件，则会自动跳过LLM步骤，只做最后的Embedding加权计算。
SKIP_LLM_IF_OUTPUT_EXISTS = True

# 是否强制重新调用LLM重做DWA评分
FORCE_REDO_DWA_SCORE = False

# 是否强制重新调用LLM重做岗位活动提取
FORCE_REDO_ACTIVITY = False

# 如果需要重新调用API，可以设置环境变量 SILICONFLOW_API_KEY，或者把下一行改成你的API_KEY
API_KEY = "sk-bkrbgfbeczmswcrfnkahcxifmtuumdmyrxhkjqudpqrmfagh"

BASE_URL = "https://api.siliconflow.cn/v1"

# LLM模型，用于DWA评分和岗位活动提取
MODEL_NAME = "deepseek-ai/DeepSeek-V4-Pro"

# Embedding模型，用于岗位活动词组和DWA之间的语义相似度计算
EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"

MAX_WORKERS = 10
MAX_RETRIES = 3
TEXT_MAX_LENGTH = 3500

# 每个岗位工作活动词组匹配前多少个最相似DWA
TOP_N_DWA = 5

# 低于该相似度的DWA不参与加权
SIMILARITY_THRESHOLD = 0

# Embedding批量调用大小
EMBEDDING_BATCH_SIZE = 64


# 3.AI暴露度评分标准
DWA_AI_EXPOSURE_STANDARD = """
请判断该工作活动对AI或大语言模型的暴露程度，并给出0-3分。0分表示该工作活动基本不能由AI或大语言模型显著加速，通常依赖体力劳动、现场操作、面对面服务、设备维修、实物处理等；1分表示AI或大语言模型只能辅助该活动中的小部分内容，例如辅助查询、辅助起草、辅助整理，但不能显著改变主要工作过程；2分表示AI或大语言模型可以显著提高该工作活动的效率，例如文本处理、信息检索、内容总结、资料整理、一般分析、报告生成、客户信息处理等，但仍需要较多人类判断、外部系统或专业知识；3分表示AI或大语言模型能够高度影响该工作活动，能够直接完成或大幅缩短核心任务时间，例如文本生成、翻译、摘要、分类、问答、代码生成、文档分析、知识推理、模型/算法相关任务等。只判断AI暴露度，不判断普通数字化程度；如果不确定，采用保守原则给较低分。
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


def file_exists_and_not_empty(file_path):
    """
    判断文件是否已经存在且非空。
    """
    return file_path.exists() and file_path.stat().st_size > 0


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


def build_ad_text(row):
    """
    拼接用于提取岗位详细工作活动的招聘广告文本。
    """
    fields = []

    for col in ["岗位", "岗位描述", "岗位标签", "学历", "待遇", "所在城市", "公司名称", "关联公司名称", "匹配公司全称", "匹配证监会行业"]:
        if col in row.index:
            value = clean_text(row.get(col, ""))
            if value != "":
                fields.append(f"{col}：{value}")

    text = "\n".join(fields)

    return text[:TEXT_MAX_LENGTH]


def normalize_english_text(x):
    """
    用于Embedding计算的英文文本清理。
    这里不做过强处理，避免损失语义信息。
    """
    if pd.isna(x):
        return ""
    x = str(x).lower()
    x = re.sub(r"\s+", " ", x)

    return x.strip()


def load_embedding_cache(cache_path):
    """
    读取Embedding缓存。
    """
    if file_exists_and_not_empty(cache_path):
        with open(cache_path, "rb") as f:
            cache = pickle.load(f)
        return cache

    return {}


def save_embedding_cache(cache, cache_path):
    """
    保存Embedding缓存。
    """
    with open(cache_path, "wb") as f:
        pickle.dump(cache, f)


def normalize_embedding_matrix(matrix):
    """
    对Embedding矩阵做L2标准化，方便后续直接点乘得到余弦相似度。
    """
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1

    return matrix / norms


def parse_activity_json(x):
    """
    解析岗位详细工作活动词组JSON。
    """
    if pd.isna(x):
        return []

    try:
        activities = json.loads(x)
    except Exception:
        return []

    if not isinstance(activities, list):
        return []

    activities = [clean_text(a) for a in activities if clean_text(a) != ""]
    activities = list(dict.fromkeys(activities))

    return activities


class SiliconFlowClient:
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

    def call_api(self, prompt: str, max_retries: int = MAX_RETRIES):
        """
        调用硅基流动API，支持重试机制。
        """
        client = self._create_client()

        messages = [
            {
                "role": "system",
                "content": "你是一个严谨的劳动经济学文本编码助手。你只能输出JSON，不要输出任何多余文字。"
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
                    max_tokens=1000,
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


class SiliconFlowEmbeddingClient:
    def __init__(self, api_key: str, base_url: str = BASE_URL, model: str = EMBEDDING_MODEL_NAME):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model

    def _create_client(self):
        """
        创建OpenAI客户端实例。
        """
        return OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )

    def embed_batch(self, texts, max_retries: int = MAX_RETRIES):
        """
        批量调用硅基流动Embedding API。
        """
        client = self._create_client()

        for attempt in range(max_retries):
            try:
                response = client.embeddings.create(
                    model=self.model,
                    input=texts
                )

                # 按index排序，保证向量顺序和输入文本顺序一致
                data_sorted = sorted(response.data, key=lambda x: x.index)
                vectors = [item.embedding for item in data_sorted]

                return vectors

            except Exception as e:
                error_msg = str(e)

                with print_lock:
                    print(f"Embedding API调用失败，第{attempt + 1}/{max_retries}次：{error_msg[:150]}")

                if "rate limit" in error_msg.lower():
                    time.sleep((attempt + 1) * 5)
                else:
                    time.sleep(2 ** attempt)

        raise RuntimeError("Embedding API多次调用失败")


def get_embeddings_with_cache(texts, embedding_client, cache_path):
    """
    使用缓存获取文本Embedding。
    如果缓存中已经存在，则不重复调用API。
    """
    clean_texts = [normalize_english_text(x) for x in texts]
    clean_texts = [x for x in clean_texts if x != ""]

    cache = load_embedding_cache(cache_path)

    unique_texts = []
    seen = set()

    for text in clean_texts:
        if text not in seen:
            seen.add(text)
            unique_texts.append(text)

    missing_texts = [text for text in unique_texts if text not in cache]

    if len(missing_texts) > 0:
        if embedding_client is None:
            raise ValueError("存在未缓存的Embedding文本，但没有可用的embedding_client")

        print(f"Embedding缓存已有文本数：{len(cache)}")
        print(f"本次需要新增Embedding文本数：{len(missing_texts)}")

        for start in tqdm(range(0, len(missing_texts), EMBEDDING_BATCH_SIZE), desc="Embedding计算进度"):
            batch_texts = missing_texts[start:start + EMBEDDING_BATCH_SIZE]
            batch_vectors = embedding_client.embed_batch(batch_texts)

            for text, vector in zip(batch_texts, batch_vectors):
                cache[text] = np.asarray(vector, dtype=np.float32)

            # 每个batch后保存一次，防止中途中断导致全部丢失
            save_embedding_cache(cache, cache_path)

    vectors = np.vstack([cache[text] for text in clean_texts])
    vectors = normalize_embedding_matrix(vectors)

    return clean_texts, vectors


class DWAAIExposureCoder:
    def __init__(self, api_key: str):
        self.client = SiliconFlowClient(api_key)

    def build_prompt(self, dwa_name: str):
        """
        构造DWA的AI暴露度评分prompt。
        """
        prompt = f"""你是一个严谨的工作任务AI暴露度编码员。请根据以下标准，对这个O*NET Detailed Work Activity的AI暴露度进行0-3评分：{DWA_AI_EXPOSURE_STANDARD} 请严格输出JSON格式，不要输出任何解释性文字，格式为：{{"dwa_ai_score": 0或1或2或3, "dwa_ai_level": "无AI暴露/低AI暴露/中等AI暴露/高AI暴露", "reason": "一句话说明评分依据", "confidence": 0到1之间的小数}}。需要判断的DWA为：{dwa_name}"""

        return prompt.strip()

    def score_single_dwa(self, row):
        """
        对单个DWA进行AI暴露度评分。
        """
        dwa_id = row.get("DWA_ID", "")
        dwa_name = clean_text(row.get("DWA Element Name", ""))

        if dwa_name == "":
            return {
                "DWA_ID": dwa_id,
                "DWA Element Name": dwa_name,
                "DWA编码成功": "否",
                "DWA_AI暴露度分数": "",
                "DWA_AI暴露度等级": "",
                "DWA判断理由": "",
                "DWA置信度": "",
                "DWA_API原始返回": "",
                "错误信息": "DWA为空"
            }

        prompt = self.build_prompt(dwa_name)
        api_response = self.client.call_api(prompt)

        if api_response is None:
            return {
                "DWA_ID": dwa_id,
                "DWA Element Name": dwa_name,
                "DWA编码成功": "否",
                "DWA_AI暴露度分数": "",
                "DWA_AI暴露度等级": "",
                "DWA判断理由": "",
                "DWA置信度": "",
                "DWA_API原始返回": "",
                "错误信息": "API返回为空"
            }

        parsed = parse_json_from_response(api_response)

        if parsed is None:
            return {
                "DWA_ID": dwa_id,
                "DWA Element Name": dwa_name,
                "DWA编码成功": "否",
                "DWA_AI暴露度分数": "",
                "DWA_AI暴露度等级": "",
                "DWA判断理由": "",
                "DWA置信度": "",
                "DWA_API原始返回": api_response,
                "错误信息": "JSON解析失败"
            }

        try:
            score = int(parsed.get("dwa_ai_score", ""))
        except Exception:
            score = ""

        if score not in [0, 1, 2, 3]:
            return {
                "DWA_ID": dwa_id,
                "DWA Element Name": dwa_name,
                "DWA编码成功": "否",
                "DWA_AI暴露度分数": "",
                "DWA_AI暴露度等级": parsed.get("dwa_ai_level", ""),
                "DWA判断理由": parsed.get("reason", ""),
                "DWA置信度": parsed.get("confidence", ""),
                "DWA_API原始返回": api_response,
                "错误信息": "DWA_AI分数不在0-3范围内"
            }

        return {
            "DWA_ID": dwa_id,
            "DWA Element Name": dwa_name,
            "DWA编码成功": "是",
            "DWA_AI暴露度分数": score,
            "DWA_AI暴露度等级": parsed.get("dwa_ai_level", ""),
            "DWA判断理由": parsed.get("reason", ""),
            "DWA置信度": parsed.get("confidence", ""),
            "DWA_API原始返回": api_response,
            "错误信息": ""
        }


class JobActivityExtractor:
    def __init__(self, api_key: str):
        self.client = SiliconFlowClient(api_key)

    def build_prompt(self, ad_text: str):
        """
        构造岗位详细工作活动提取prompt。
        """
        prompt = f"""You are a careful labor-market text coder. Based on the Chinese job advertisement below, extract comprehensive and relevant detailed work activity phrases in English. Each phrase should be a concise verb-object work activity similar in style to O*NET Detailed Work Activities, such as "Review customer information" or "Analyze financial information". Do not extract skills, education requirements, benefits, company descriptions, or generic qualities. Extract 3 to 15 activities depending on the richness of the job description. Only output JSON in this format: {{"activities": ["activity phrase 1", "activity phrase 2"], "reason": "one short sentence"}}. Job advertisement: {ad_text}"""

        return prompt.strip()

    def extract_single_ad(self, row):
        """
        对单条招聘广告提取英文详细工作活动词组。
        """
        ad_id = row.get("original_id", row.get("id", ""))
        ad_text = build_ad_text(row)

        if ad_text == "":
            return {
                "original_id": ad_id,
                "岗位详细工作活动提取成功": "否",
                "岗位详细工作活动词组_JSON": "[]",
                "岗位详细工作活动词组数量": 0,
                "岗位活动提取理由": "",
                "岗位活动API原始返回": "",
                "错误信息": "广告文本为空"
            }

        prompt = self.build_prompt(ad_text)
        api_response = self.client.call_api(prompt)

        if api_response is None:
            return {
                "original_id": ad_id,
                "岗位详细工作活动提取成功": "否",
                "岗位详细工作活动词组_JSON": "[]",
                "岗位详细工作活动词组数量": 0,
                "岗位活动提取理由": "",
                "岗位活动API原始返回": "",
                "错误信息": "API返回为空"
            }

        parsed = parse_json_from_response(api_response)

        if parsed is None:
            return {
                "original_id": ad_id,
                "岗位详细工作活动提取成功": "否",
                "岗位详细工作活动词组_JSON": "[]",
                "岗位详细工作活动词组数量": 0,
                "岗位活动提取理由": "",
                "岗位活动API原始返回": api_response,
                "错误信息": "JSON解析失败"
            }

        activities = parsed.get("activities", [])

        if not isinstance(activities, list):
            activities = []

        activities = [clean_text(x) for x in activities if clean_text(x) != ""]
        activities = list(dict.fromkeys(activities))

        return {
            "original_id": ad_id,
            "岗位详细工作活动提取成功": "是",
            "岗位详细工作活动词组_JSON": json.dumps(activities, ensure_ascii=False),
            "岗位详细工作活动词组数量": len(activities),
            "岗位活动提取理由": parsed.get("reason", ""),
            "岗位活动API原始返回": api_response,
            "错误信息": ""
        }


class ConcurrentProcessor:
    def __init__(self, api_key: str, max_workers: int = MAX_WORKERS):
        self.api_key = api_key
        self.max_workers = max_workers

    def process_dwa_scores(self, dwa_df):
        """
        并发处理DWA的AI暴露度评分。
        """
        coder = DWAAIExposureCoder(self.api_key)
        rows = [row for _, row in dwa_df.iterrows()]
        results = []

        print(f"开始调用硅基流动API判断DWA的AI暴露度，共{len(rows)}个DWA")
        print(f"最大并发数：{self.max_workers}")
        print("-" * 60)

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_id = {
                executor.submit(coder.score_single_dwa, row): row.get("DWA_ID", "")
                for row in rows
            }

            with tqdm(total=len(future_to_id), desc="DWA_AI暴露度评分进度") as pbar:
                for future in concurrent.futures.as_completed(future_to_id):
                    dwa_id = future_to_id[future]

                    try:
                        result = future.result()
                    except Exception as e:
                        result = {
                            "DWA_ID": dwa_id,
                            "DWA Element Name": "",
                            "DWA编码成功": "否",
                            "DWA_AI暴露度分数": "",
                            "DWA_AI暴露度等级": "",
                            "DWA判断理由": "",
                            "DWA置信度": "",
                            "DWA_API原始返回": "",
                            "错误信息": str(e)
                        }

                    results.append(result)
                    pbar.update(1)

        return pd.DataFrame(results)

    def process_job_activities(self, ads_df):
        """
        并发提取岗位详细工作活动词组。
        """
        extractor = JobActivityExtractor(self.api_key)
        rows = [row for _, row in ads_df.iterrows()]
        results = []

        print(f"开始调用硅基流动API提取岗位详细工作活动，共{len(rows)}条广告")
        print(f"最大并发数：{self.max_workers}")
        print("-" * 60)

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_id = {
                executor.submit(extractor.extract_single_ad, row): row.get("original_id", row.get("id", ""))
                for row in rows
            }

            with tqdm(total=len(future_to_id), desc="岗位详细工作活动提取进度") as pbar:
                for future in concurrent.futures.as_completed(future_to_id):
                    ad_id = future_to_id[future]

                    try:
                        result = future.result()
                    except Exception as e:
                        result = {
                            "original_id": ad_id,
                            "岗位详细工作活动提取成功": "否",
                            "岗位详细工作活动词组_JSON": "[]",
                            "岗位详细工作活动词组数量": 0,
                            "岗位活动提取理由": "",
                            "岗位活动API原始返回": "",
                            "错误信息": str(e)
                        }

                    results.append(result)
                    pbar.update(1)

        return pd.DataFrame(results)


def calculate_embedding_weighted_exposure(ads_df, activity_df, dwa_score_df, embedding_client):
    """
    使用Embedding计算岗位详细工作活动词组与2087个DWA的语义相似度，并用余弦相似度加权计算岗位AI暴露度。
    """
    dwa_score_df = dwa_score_df.copy()
    dwa_score_df["DWA_AI暴露度分数_num"] = pd.to_numeric(
        dwa_score_df["DWA_AI暴露度分数"],
        errors="coerce"
    )

    dwa_valid = dwa_score_df[
        (dwa_score_df["DWA编码成功"] == "是")
        & (dwa_score_df["DWA_AI暴露度分数_num"].isin([0, 1, 2, 3]))
    ].copy()

    dwa_valid["DWA_text_for_embedding"] = dwa_valid["DWA Element Name"].apply(normalize_english_text)
    dwa_valid = dwa_valid[dwa_valid["DWA_text_for_embedding"] != ""].copy()

    dwa_texts = dwa_valid["DWA_text_for_embedding"].tolist()
    dwa_scores = dwa_valid["DWA_AI暴露度分数_num"].astype(float).to_numpy()
    dwa_names = dwa_valid["DWA Element Name"].tolist()
    dwa_ids = dwa_valid["DWA_ID"].tolist()

    activity_df = activity_df.copy()
    activity_df["original_id"] = activity_df["original_id"].astype(str)

    all_activity_texts = []

    for _, row in activity_df.iterrows():
        activities = parse_activity_json(row.get("岗位详细工作活动词组_JSON", "[]"))

        for act in activities:
            act_clean = normalize_english_text(act)
            if act_clean != "":
                all_activity_texts.append(act_clean)

    activity_unique_texts = list(dict.fromkeys(all_activity_texts))

    print("\n==========Embedding文本准备完成==========")
    print(f"有效DWA数量：{len(dwa_texts)}个")
    print(f"唯一岗位活动词组数量：{len(activity_unique_texts)}个")

    if len(dwa_texts) == 0:
        raise ValueError("没有可用于Embedding匹配的DWA文本")

    if len(activity_unique_texts) == 0:
        raise ValueError("没有可用于Embedding匹配的岗位活动词组")

    # 计算DWA和岗位活动词组的Embedding
    _, dwa_matrix = get_embeddings_with_cache(
        texts=dwa_texts,
        embedding_client=embedding_client,
        cache_path=output_embedding_cache_path
    )

    activity_clean_texts, activity_matrix = get_embeddings_with_cache(
        texts=activity_unique_texts,
        embedding_client=embedding_client,
        cache_path=output_embedding_cache_path
    )

    activity_embedding_dict = {
        text: activity_matrix[i]
        for i, text in enumerate(activity_clean_texts)
    }

    match_records = []
    exposure_records = []

    for _, row in tqdm(activity_df.iterrows(), total=len(activity_df), desc="Embedding相似度与AI暴露度计算"):
        ad_id = row.get("original_id", "")
        activities = parse_activity_json(row.get("岗位详细工作活动词组_JSON", "[]"))

        if len(activities) == 0:
            exposure_records.append({
                "original_id": ad_id,
                "岗位AI暴露度_Embedding加权": "",
                "岗位AI暴露度_0到1标准化": "",
                "有效岗位活动词组数": 0,
                "有效匹配DWA数": 0,
                "匹配相似度总和": "",
                "最高相似度": "",
                "匹配状态": "无岗位活动词组"
            })
            continue

        total_weighted_score = 0.0
        total_similarity = 0.0
        valid_activity_count = 0
        valid_match_count = 0
        max_similarity_all = 0.0

        for activity in activities:
            activity_clean = normalize_english_text(activity)

            if activity_clean == "":
                continue

            if activity_clean not in activity_embedding_dict:
                continue

            activity_vector = activity_embedding_dict[activity_clean]
            sims = np.dot(dwa_matrix, activity_vector)

            if len(sims) == 0:
                continue

            top_indices = np.argsort(sims)[::-1][:TOP_N_DWA]

            activity_has_match = False

            for rank, idx in enumerate(top_indices, 1):
                sim_value = float(sims[idx])

                if sim_value < SIMILARITY_THRESHOLD:
                    continue

                dwa_score = float(dwa_scores[idx])

                total_weighted_score += sim_value * dwa_score
                total_similarity += sim_value
                valid_match_count += 1
                activity_has_match = True
                max_similarity_all = max(max_similarity_all, sim_value)

                match_records.append({
                    "original_id": ad_id,
                    "岗位详细工作活动词组": activity,
                    "匹配DWA排名": rank,
                    "匹配DWA_ID": dwa_ids[idx],
                    "匹配DWA名称": dwa_names[idx],
                    "Embedding余弦相似度": round(sim_value, 6),
                    "匹配DWA_AI暴露度分数": dwa_score
                })

            if activity_has_match:
                valid_activity_count += 1

        if total_similarity > 0:
            job_exposure = total_weighted_score / total_similarity
            job_exposure_std = job_exposure / 3

            exposure_records.append({
                "original_id": ad_id,
                "岗位AI暴露度_Embedding加权": round(job_exposure, 6),
                "岗位AI暴露度_0到1标准化": round(job_exposure_std, 6),
                "有效岗位活动词组数": valid_activity_count,
                "有效匹配DWA数": valid_match_count,
                "匹配相似度总和": round(total_similarity, 6),
                "最高相似度": round(max_similarity_all, 6),
                "匹配状态": "成功"
            })
        else:
            exposure_records.append({
                "original_id": ad_id,
                "岗位AI暴露度_Embedding加权": "",
                "岗位AI暴露度_0到1标准化": "",
                "有效岗位活动词组数": 0,
                "有效匹配DWA数": 0,
                "匹配相似度总和": "",
                "最高相似度": "",
                "匹配状态": "无有效DWA匹配"
            })

    match_detail_df = pd.DataFrame(match_records)
    exposure_df = pd.DataFrame(exposure_records)

    ads_df = ads_df.copy()
    ads_df["original_id"] = ads_df["original_id"].astype(str)

    final_df = ads_df.merge(
        activity_df,
        on="original_id",
        how="left"
    )

    final_df = final_df.merge(
        exposure_df,
        on="original_id",
        how="left"
    )

    return final_df, match_detail_df


# 5.读取招聘广告数据
ads = read_csv_safely(ads_path)

print("==========Part 3：方法四——基于DWA的岗位AI暴露度（Embedding版）==========")
print(f"招聘广告行数：{len(ads)}条")


# 6.整理招聘广告数据
for col in ["公司名称", "关联公司名称", "匹配公司全称", "匹配证监会行业", "岗位", "岗位描述", "岗位标签", "学历", "待遇", "所在城市"]:
    if col in ads.columns:
        ads[col] = ads[col].apply(clean_text)

if "original_id" not in ads.columns:
    ads["original_id"] = ads["id"]

ads["original_id"] = ads["original_id"].astype(str)


# 7.判断是否需要调用LLM
dwa_score_exists = file_exists_and_not_empty(output_dwa_score_path)
activity_exists = file_exists_and_not_empty(output_activity_path)

need_dwa_score = FORCE_REDO_DWA_SCORE or (not dwa_score_exists)
need_activity = FORCE_REDO_ACTIVITY or (not activity_exists)
need_llm = need_dwa_score or need_activity

if SKIP_LLM_IF_OUTPUT_EXISTS and (not need_llm):
    print("\n检测到DWA评分文件和岗位活动提取文件均已存在。")
    print("跳过LLM/API步骤，直接执行最后一步：Embedding相似度加权计算。")

if need_llm:
    if API_KEY is None or str(API_KEY).strip() == "":
        raise ValueError("需要调用LLM，但没有检测到API_KEY。请设置环境变量 SILICONFLOW_API_KEY，或在代码中手动填写API_KEY。")

    processor = ConcurrentProcessor(
        api_key=API_KEY,
        max_workers=MAX_WORKERS
    )


# 8.读取或生成DWA_AI暴露度评分
if need_dwa_score:
    dwa_raw = pd.read_excel(dwa_path)

    print(f"DWA原始行数：{len(dwa_raw)}条")

    if "DWA Element Name" not in dwa_raw.columns:
        raise ValueError("DWA文件中没有找到列：DWA Element Name")

    dwa_df = dwa_raw[["DWA Element Name"]].copy()
    dwa_df["DWA Element Name"] = dwa_df["DWA Element Name"].apply(clean_text)

    dwa_df = dwa_df[dwa_df["DWA Element Name"] != ""].copy()
    dwa_df = dwa_df.drop_duplicates(subset=["DWA Element Name"], keep="first").copy()
    dwa_df = dwa_df.reset_index(drop=True)
    dwa_df["DWA_ID"] = dwa_df.index + 1

    print(f"清理后DWA数量：{len(dwa_df)}个")

    dwa_score_df = processor.process_dwa_scores(dwa_df)
    dwa_score_df.to_csv(output_dwa_score_path, index=False, encoding="utf-8-sig")

    print(f"DWA_AI暴露度评分已保存：{output_dwa_score_path}")
else:
    dwa_score_df = read_csv_safely(output_dwa_score_path)
    print(f"\n读取已有DWA_AI暴露度评分文件：{output_dwa_score_path}")
    print(f"DWA评分记录数：{len(dwa_score_df)}条")


# 9.读取或生成岗位详细工作活动词组
if need_activity:
    activity_df = processor.process_job_activities(ads)
    activity_df.to_csv(output_activity_path, index=False, encoding="utf-8-sig")

    print(f"岗位详细工作活动提取结果已保存：{output_activity_path}")
else:
    activity_df = read_csv_safely(output_activity_path)
    print(f"\n读取已有岗位详细工作活动提取文件：{output_activity_path}")
    print(f"岗位活动提取记录数：{len(activity_df)}条")

activity_df["original_id"] = activity_df["original_id"].astype(str)


# 10.输出API失败日志
failed_logs = []

if "DWA编码成功" in dwa_score_df.columns:
    failed_dwa_df = dwa_score_df[dwa_score_df["DWA编码成功"] != "是"].copy()
    if len(failed_dwa_df) > 0:
        failed_dwa_df["失败类型"] = "DWA_AI暴露度评分失败"
        failed_logs.append(failed_dwa_df)

if "岗位详细工作活动提取成功" in activity_df.columns:
    failed_activity_df = activity_df[activity_df["岗位详细工作活动提取成功"] != "是"].copy()
    if len(failed_activity_df) > 0:
        failed_activity_df["失败类型"] = "岗位详细工作活动提取失败"
        failed_logs.append(failed_activity_df)

if len(failed_logs) > 0:
    failed_log_df = pd.concat(failed_logs, ignore_index=True)
    failed_log_df.to_csv(output_failed_path, index=False, encoding="utf-8-sig")
    print(f"\nAPI失败日志已保存：{output_failed_path}")


# 11.使用Embedding和余弦相似度计算岗位AI暴露度
if API_KEY is None or str(API_KEY).strip() == "":
    raise ValueError("需要计算Embedding，但没有检测到API_KEY。请设置环境变量SILICONFLOW_API_KEY，或在代码中手动填写API_KEY。")

embedding_client = SiliconFlowEmbeddingClient(
    api_key=API_KEY,
    base_url=BASE_URL,
    model=EMBEDDING_MODEL_NAME
)

final_df, match_detail_df = calculate_embedding_weighted_exposure(
    ads_df=ads,
    activity_df=activity_df,
    dwa_score_df=dwa_score_df,
    embedding_client=embedding_client
)


# 12.导出结果
final_df.to_csv(output_final_path, index=False, encoding="utf-8-sig")
match_detail_df.to_csv(output_match_detail_path, index=False, encoding="utf-8-sig")

print("\n==========基于DWA的岗位AI暴露度计算完成（Embedding版）==========")
print(f"招聘广告总数：{len(final_df)}条")
print(f"DWA评分记录数：{len(dwa_score_df)}条")
print(f"DWA评分成功数：{(dwa_score_df['DWA编码成功'] == '是').sum()}个")
print(f"岗位活动提取记录数：{len(activity_df)}条")
print(f"岗位活动提取成功数：{(activity_df['岗位详细工作活动提取成功'] == '是').sum()}条")
print(f"岗位AI暴露度计算成功数：{(final_df['匹配状态'] == '成功').sum()}条")

print("\n==========DWA_AI暴露度分布==========")
print(dwa_score_df["DWA_AI暴露度分数"].value_counts(dropna=False).sort_index())

print("\n==========岗位AI暴露度描述统计==========")
print(pd.to_numeric(final_df["岗位AI暴露度_Embedding加权"], errors="coerce").describe())

print("\n==========输出文件==========")
print(f"DWA_AI暴露度评分：{output_dwa_score_path}")
print(f"岗位详细工作活动提取结果：{output_activity_path}")
print(f"Embedding_DWA匹配明细：{output_match_detail_path}")
print(f"岗位AI暴露度最终结果：{output_final_path}")
print(f"Embedding缓存文件：{output_embedding_cache_path}")

if output_failed_path.exists():
    print(f"API失败日志：{output_failed_path}")