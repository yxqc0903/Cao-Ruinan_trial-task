import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# 1.文件路径
data_dir = Path(r"C:\Users\14826\Desktop\trial_task")
ads_path = data_dir / "ra_task_ads.csv"

output_clean_path = data_dir / "Part1_最终去重后招聘广告.csv"
output_duplicate_path = data_dir / "Part1_两层重复广告明细.csv"
output_preprocessed_path = data_dir / "Part1_预处理后招聘广告.csv"
output_long_gap_path = data_dir / "Part1_超过60天但高度相似样本对.csv"


# 2.参数设置
DAYS_WINDOW = 60

# 使用0.90作为去重阈值
TITLE_SIM_THRESHOLD = 0.90
DESC_SIM_THRESHOLD = 0.90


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
    清理文本字段中的格式乱码，如<$&0006&$><$&0007&$>，以及一些针对多余空格、不可见符号、换行符的清理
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


def parse_date_value(x):
    """
    更稳健地解析发布时间。
    兼容：
    2025/3/19
    2025-03-19
    2025.3.19
    2025年3月19日
    2025/3/19 0:00
    2025-03-19 00:00:00
    """
    if pd.isna(x):
        return pd.NaT

    x = clean_text(x)

    if x == "":
        return pd.NaT

    # 统一常见中文日期格式
    x = x.replace("年", "/")
    x = x.replace("月", "/")
    x = x.replace("日", "")

    # 统一分隔符
    x = x.replace(".", "/")
    x = x.replace("-", "/")

    # 删除星期信息
    x = re.sub(r"星期[一二三四五六日天]", "", x)
    x = re.sub(r"周[一二三四五六日天]", "", x)

    # 优先用正则提取年/月/日，避免整列推断格式失败
    match = re.search(r"(19\d{2}|20\d{2})/(\d{1,2})/(\d{1,2})", x)

    if match:
        year = int(match.group(1))
        month = int(match.group(2))
        day = int(match.group(3))

        try:
            return pd.Timestamp(year=year, month=month, day=day)
        except Exception:
            return pd.NaT

    # 处理格式
    match = re.search(r"^(19\d{2}|20\d{2})(\d{2})(\d{2})$", x)

    if match:
        year = int(match.group(1))
        month = int(match.group(2))
        day = int(match.group(3))

        try:
            return pd.Timestamp(year=year, month=month, day=day)
        except Exception:
            return pd.NaT

    # 处理Excel日期序列号
    if re.fullmatch(r"\d{5}", x):
        try:
            value = int(x)
            if 20000 <= value <= 60000:
                return pd.to_datetime(value, unit="D", origin="1899-12-30", errors="coerce")
        except Exception:
            pass

    # 备用：逐条调用pandas解析，而不是整列统一推断
    try:
        return pd.to_datetime(x, errors="coerce")
    except Exception:
        return pd.NaT


def parse_date_series(s):
    """
    逐条解析发布时间，避免 pd.to_datetime 整列解析混合格式时误判。
    """
    return s.apply(parse_date_value)


def normalize_for_match(x):
    """
    用于匹配和建模的标准化文本。
    这里保留中文、英文、数字，删除标点和多余符号。
    """
    x = clean_text(x).lower()
    x = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", x)

    return x


def date_gap_in_days(date1, date2):
    """
    计算两个发布时间之间相差多少天。
    如果日期缺失，就返回一个很大的数，避免误判为重复。
    """
    if pd.isna(date1) or pd.isna(date2):
        return 999999

    return abs((date1 - date2).days)


def safe_cosine_similarity(matrix, i, j):
    """
    计算TF-IDF向量之间的余弦相似度。
    """
    return float(cosine_similarity(matrix[i], matrix[j])[0, 0])


def make_pair_record(row1, row2, layer, days_gap, title_sim, desc_sim, used_for_dedup):
    """
    给出去重时可供追溯的样本对记录
    """
    return {
        "处理层次": layer,
        "是否用于去重": used_for_dedup,

        "id_1": row1["original_id"],
        "id_2": row2["original_id"],

        "公司名称_1": row1["公司名称"],
        "公司名称_2": row2["公司名称"],

        "主体公司_1": row1["关联公司名称"] if row1["关联公司名称"] != "" else row1["公司名称"],
        "主体公司_2": row2["关联公司名称"] if row2["关联公司名称"] != "" else row2["公司名称"],

        "城市_1": row1["所在城市"],
        "城市_2": row2["所在城市"],

        "发布时间_1": row1["发布时间"],
        "发布时间_2": row2["发布时间"],
        "标准化发布时间_1": row1["发布时间_std"],
        "标准化发布时间_2": row2["发布时间_std"],

        "相隔天数": days_gap,

        "岗位名称_1": row1["岗位"],
        "岗位名称_2": row2["岗位"],

        "岗位描述_1": row1["岗位描述"],
        "岗位描述_2": row2["岗位描述"],

        "岗位名_TFIDF余弦相似度": round(title_sim, 4),
        "岗位描述_TFIDF余弦相似度": round(desc_sim, 4),
    }


# 4.读入数据与描述性统计
ads = read_csv_safely(ads_path)

print("==========数据清洗==========")
print(f"原始招聘广告行数：{len(ads)} 条")

# 保留原始id，方便追踪重复记录
ads["original_id"] = ads["id"]

# 查看关键字段缺失情况
check_cols = ["公司名称", "关联公司名称", "岗位", "岗位描述", "所在城市", "发布时间"]

for col in check_cols:
    miss = ads[col].isna() | (ads[col].astype(str).str.strip() == "")
    print(f"{col}缺失行数：{miss.sum()}条")


# 5.清理文本字段
text_cols = [
    "公司名称",
    "关联公司名称",
    "岗位",
    "岗位描述",
    "岗位标签",
    "待遇",
    "学历",
    "所在城市",
    "发布时间",
]

for col in text_cols:
    if col in ads.columns:
        ads[col] = ads[col].apply(clean_text)


# 6.转换发布时间
# 这里不再使用pd.to_datetime(整列)，而是逐条解析，避免混合格式导致误判
ads["发布时间_dt"] = parse_date_series(ads["发布时间"])
ads["发布时间_std"] = ads["发布时间_dt"].dt.strftime("%Y-%m-%d")
ads.loc[ads["发布时间_dt"].isna(), "发布时间_std"] = ""

bad_date = ads["发布时间_dt"].isna()
print(f"发布时间无法识别行数：{bad_date.sum()}条")

if bad_date.sum() > 0:
    print("\n==========无法识别的发布时间示例==========")
    print(
        ads.loc[bad_date, ["original_id", "发布时间"]]
        .head(20)
        .to_string(index=False)
    )


# 7.生成匹配用字段
ads["公司_key"] = ads["公司名称"].apply(normalize_for_match)
ads["关联公司_key"] = ads["关联公司名称"].apply(normalize_for_match)
ads["岗位_key"] = ads["岗位"].apply(normalize_for_match)
ads["城市_key"] = ads["所在城市"].apply(normalize_for_match)
ads["描述_key"] = ads["岗位描述"].apply(normalize_for_match)
ads["标签_key"] = ads["岗位标签"].apply(normalize_for_match)

# 如果关联公司名称为空，就用公司名称作为主体公司
ads["主体公司_key"] = ads["关联公司_key"]
ads.loc[ads["主体公司_key"] == "", "主体公司_key"] = ads.loc[
    ads["主体公司_key"] == "", "公司_key"
]

preprocessed_cols = [
    "id",
    "original_id",
    "公司名称",
    "关联公司名称",
    "岗位",
    "岗位描述",
    "岗位标签",
    "待遇",
    "学历",
    "所在城市",
    "发布时间",
    "发布时间_std",
]

ads_preprocessed = ads[[c for c in preprocessed_cols if c in ads.columns]].copy()
ads_preprocessed.to_csv(output_preprocessed_path, index=False, encoding="utf-8-sig")


# 8.去重
# 8.1完全重复去重
# 完全重复的定义：公司、关联公司、岗位、描述、标签、待遇、学历、城市、标准化发布时间都一致。
# 这里使用发布时间_std，而不是原始发布时间，避免同一天日期格式不同导致无法识别为重复。
exact_key_cols = [
    "公司_key",
    "关联公司_key",
    "岗位_key",
    "描述_key",
    "标签_key",
    "待遇",
    "学历",
    "城市_key",
    "发布时间_std",
]

ads = ads.sort_values(["发布时间_dt", "original_id"], na_position="last").reset_index(drop=True)

exact_duplicate_mask = ads.duplicated(subset=exact_key_cols, keep=False)
exact_duplicate_rows = ads.loc[exact_duplicate_mask].copy()

exact_duplicate_pairs = []

for _, g in exact_duplicate_rows.groupby(exact_key_cols, dropna=False):
    g = g.sort_values(["发布时间_dt", "original_id"], na_position="last")

    if len(g) <= 1:
        continue

    keep_row = g.iloc[0]

    for k in range(1, len(g)):
        drop_row = g.iloc[k]
        days_gap = date_gap_in_days(keep_row["发布时间_dt"], drop_row["发布时间_dt"])

        exact_duplicate_pairs.append(
            make_pair_record(
                keep_row,
                drop_row,
                "第一层：完全重复",
                days_gap,
                1.0,
                1.0,
                "是"
            )
        )

ads_after_exact = ads.drop_duplicates(subset=exact_key_cols, keep="first").copy()
ads_after_exact = ads_after_exact.reset_index(drop=True)

print(f"完全重复广告涉及行数：{len(exact_duplicate_rows)}条")
print(f"完全重复去重后剩余：{len(ads_after_exact)}条")


# 8.2第二层：TF-IDF重复去重
# 将同一主体公司、同一城市、发布时间间隔不超过60天的条目进行二次判断。
# 要求岗位名称/岗位描述的TF-IDF余弦相似度均大于等于0.90，记作重复。
# 中文招聘文本这里不先分词，而是使用字符的n-gram，可以较好处理中文、英文、数字混合的情况。
df = ads_after_exact.copy()
df = df.reset_index(drop=True)

# 岗位名称一般比较短，使用1到3字符n-gram
title_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(1, 3),
    min_df=1
)

# 岗位描述较长，使用2到5字符n-gram
desc_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 5),
    min_df=1
)

title_tfidf = title_vectorizer.fit_transform(df["岗位_key"].fillna(""))
desc_tfidf = desc_vectorizer.fit_transform(df["描述_key"].fillna(""))

n = len(df)

# 把互相重复的广告归到同一组
parent = list(range(n))


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def union(a, b):
    root_a = find(a)
    root_b = find(b)
    if root_a != root_b:
        parent[root_b] = root_a


duplicate_pairs = []
long_gap_pairs = []

# 只在同一主体公司、同一城市的内部比较，避免误删不同公司或不同城市岗位
group_cols = ["主体公司_key", "城市_key"]

for _, group in df.groupby(group_cols, dropna=False):
    idx_list = list(group.index)

    for pos_i in range(len(idx_list)):
        i = idx_list[pos_i]

        for pos_j in range(pos_i + 1, len(idx_list)):
            j = idx_list[pos_j]

            days_gap = date_gap_in_days(df.loc[i, "发布时间_dt"], df.loc[j, "发布时间_dt"])

            title_sim = safe_cosine_similarity(title_tfidf, i, j)
            if title_sim < TITLE_SIM_THRESHOLD:
                continue

            desc_sim = safe_cosine_similarity(desc_tfidf, i, j)
            if desc_sim < DESC_SIM_THRESHOLD:
                continue

            if days_gap <= DAYS_WINDOW:
                union(i, j)
                duplicate_pairs.append(
                    make_pair_record(
                        df.loc[i],
                        df.loc[j],
                        "第二层：TF-IDF近似重复",
                        days_gap,
                        title_sim,
                        desc_sim,
                        "是"
                    )
                )
            else:
                long_gap_pairs.append(
                    make_pair_record(
                        df.loc[i],
                        df.loc[j],
                        "超过60天但高度相似",
                        days_gap,
                        title_sim,
                        desc_sim,
                        "否，仅用于说明"
                    )
                )


# 给每条记录分配重复组
df["duplicate_group"] = [find(i) for i in range(n)]

# 每组保留发布时间最早的记录；如果发布时间一样，保留original_id更小的记录
df["_sort_date"] = df["发布时间_dt"].fillna(pd.Timestamp.max)

keep_index = (
    df.sort_values(["duplicate_group", "_sort_date", "original_id"])
      .groupby("duplicate_group", as_index=False)
      .head(1)
      .index
)

dedup_ads = df.loc[keep_index].copy()
dedup_ads = dedup_ads.sort_values("original_id").reset_index(drop=True)

near_duplicate_count = len(df) - len(dedup_ads)

print(f"近似重复广告组内删除：{near_duplicate_count} 条")
print(f"最终去重后剩余：{len(dedup_ads)} 条")


# 9.输出结果
drop_cols = [
    "公司_key",
    "关联公司_key",
    "岗位_key",
    "城市_key",
    "描述_key",
    "标签_key",
    "主体公司_key",
    "发布时间_dt",
    "duplicate_group",
    "_sort_date",
]

dedup_ads_output = dedup_ads.drop(columns=[c for c in drop_cols if c in dedup_ads.columns])

exact_duplicate_pairs_df = pd.DataFrame(exact_duplicate_pairs)
near_duplicate_pairs_df = pd.DataFrame(duplicate_pairs)

duplicate_pairs_df = pd.concat(
    [exact_duplicate_pairs_df, near_duplicate_pairs_df],
    ignore_index=True
)

long_gap_pairs_df = pd.DataFrame(long_gap_pairs)

kept_ids = set(dedup_ads_output["original_id"])

if len(duplicate_pairs_df) > 0:
    duplicate_pairs_df["id_1最终状态"] = duplicate_pairs_df["id_1"].apply(
        lambda x: "保留" if x in kept_ids else "删除"
    )
    duplicate_pairs_df["id_2最终状态"] = duplicate_pairs_df["id_2"].apply(
        lambda x: "保留" if x in kept_ids else "删除"
    )

dedup_ads_output.to_csv(output_clean_path, index=False, encoding="utf-8-sig")
duplicate_pairs_df.to_csv(output_duplicate_path, index=False, encoding="utf-8-sig")
long_gap_pairs_df.to_csv(output_long_gap_path, index=False, encoding="utf-8-sig")


print("\n==========输出文件==========")
print(f"预处理后的招聘广告：{output_preprocessed_path}")
print(f"去重后的招聘广告：{output_clean_path}")
print(f"两层重复广告明细：{output_duplicate_path}")
print(f"超过60天但高度相似样本对：{output_long_gap_path}")

print("\n==========去重结果==========")
print(f"原始招聘广告行数：{len(ads)}条")
print(f"完全重复去重后剩余：{len(ads_after_exact)}条")
print(f"最终去重后剩余：{len(dedup_ads_output)}条")
print(f"完全重复样本对数量：{len(exact_duplicate_pairs_df)}对")
print(f"60天内TF-IDF近似重复样本对数量：{len(near_duplicate_pairs_df)}对")
print(f"超过60天但高度相似样本对数量：{len(long_gap_pairs_df)}对")


if len(long_gap_pairs_df) > 0:
    example = long_gap_pairs_df.iloc[0]

    print("\n==========超过60天但高度相似的样本对示例==========")
    print(f"id_1：{example['id_1']}")
    print(f"id_2：{example['id_2']}")
    print(f"主体公司_1：{example['主体公司_1']}")
    print(f"主体公司_2：{example['主体公司_2']}")
    print(f"城市：{example['城市_1']} / {example['城市_2']}")
    print(f"发布时间：{example['标准化发布时间_1']} / {example['标准化发布时间_2']}")
    print(f"相隔天数：{example['相隔天数']}")
    print(f"岗位名称_1：{example['岗位名称_1']}")
    print(f"岗位名称_2：{example['岗位名称_2']}")
    print(f"岗位名TF-IDF相似度：{example['岗位名_TFIDF余弦相似度']}")
    print(f"岗位描述TF-IDF相似度：{example['岗位描述_TFIDF余弦相似度']}")
else:
    print("\n没有发现“超过60天但岗位名和岗位描述TF-IDF相似度均不低于0.90”的样本对。")