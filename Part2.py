import re
from pathlib import Path

import pandas as pd
from rapidfuzz import process, fuzz


# 1.文件路径
data_dir = Path(r"C:\Users\14826\Desktop\trial_task")

ads_path = data_dir / "Part1_最终去重后招聘广告.csv"
firms_path = data_dir / "ra_task_firms.csv"
subsidiary_path_1 = data_dir / "FN_Fn061.xlsx"
subsidiary_path_2 = data_dir / "FN_Fn0611.xlsx"

output_final_path = data_dir / "Part2_公司匹配_最终结果.csv"
output_fuzzy_path = data_dir / "Part2_公司匹配_高置信模糊匹配明细.csv"
output_summary_path = data_dir / "Part2_公司匹配_汇总统计.csv"


# 2.参数设置
FUZZY_THRESHOLD = 0.95
FUZZY_SCORE_CUTOFF = FUZZY_THRESHOLD * 100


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


def read_csmar_subsidiary(file_path):
    """
    读取CSMAR子公司表，并统一整理为Stkcd、EndDate、FN_Fn06101三个字段
    """
    df = pd.read_excel(file_path)

    code_col = None
    date_col = None
    sub_col = None

    for col in df.columns:
        col_str = str(col)

        if code_col is None and col_str in ["Stkcd", "证券代码"]:
            code_col = col

        if date_col is None and col_str in ["EndDate", "统计截止日期"]:
            date_col = col

        if sub_col is None and (
            col_str in ["FN_Fn06101", "FN_Fn061101", "FN_Fn0611", "子公司名称"]
            or "子公司" in col_str
        ):
            sub_col = col

    if code_col is None or date_col is None or sub_col is None:
        raise ValueError(f"{file_path}中没有识别到证券代码、统计截止日期或子公司名称字段")

    df = df[[code_col, date_col, sub_col]].copy()
    df.columns = ["Stkcd", "EndDate", "FN_Fn06101"]
    df["数据来源文件"] = file_path.name

    return df


def clean_text(x):
    """
    清理文本字段中的格式乱码，以及一些针对多余空格、不可见符号、换行符的清理
    """
    if pd.isna(x):
        return ""
    x = str(x)

    #删除形如<$&0006&$>、<$&0007&$>的乱码
    x = re.sub(r"<\$&\d+&\$>", " ", x)

    #替换不可见空格
    x = x.replace("\u3000", " ")
    x = x.replace("\xa0", " ")

    #合并多个空格、换行、制表符
    x = re.sub(r"\s+", " ", x)

    return x.strip()


def standardize_date_series(s):
    """
    标准化发布时间。
    这里直接覆盖原来的“发布时间”列，不额外生成发布时间_std或发布时间_dt，保证最终文件只有一个时间列。
    """
    s = s.apply(clean_text)
    s = s.str.replace("-", "/", regex=False)
    s = s.str.replace(".", "/", regex=False)

    try:
        dt = pd.to_datetime(s, errors="coerce", format="mixed")
    except TypeError:
        dt = s.apply(lambda x: pd.to_datetime(x, errors="coerce"))

    out = dt.dt.strftime("%Y/%m/%d")
    out = out.fillna("")

    return out


def normalize_company_name(x):
    """
    用于公司精确匹配的名称标准化。
    这一步不删除“有限公司”“股份有限公司”等法律后缀，只删除标点、空格和多余符号。
    """
    x = clean_text(x).lower()
    x = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", x)

    return x


def extract_legal_entity_name(x):
    """
    将分公司、支公司、营销服务部等名称尽量还原为法人主体名称。
    例如：中国平安人寿保险股份有限公司广东分公司->中国平安人寿保险股份有限公司
    """
    x = clean_text(x)

    patterns = [
        r"(.+?股份有限公司)",
        r"(.+?有限责任公司)",
        r"(.+?集团有限公司)",
        r"(.+?有限公司)",
    ]

    for p in patterns:
        m = re.search(p, x)
        if m:
            return m.group(1)

    return x


def remove_company_suffix(x):
    """
    删除“有限公司”“股份有限公司”“有限责任公司”等公司法律后缀。
    这一步主要用于子公司名称筛选和高置信模糊匹配的补充。
    """
    x = extract_legal_entity_name(x)
    x = clean_text(x)

    suffixes = [
        "有限责任公司",
        "股份有限公司",
        "集团有限公司",
        "有限公司",
        "股份公司",
        "集团公司",
        "总公司",
        "公司",
    ]

    for s in suffixes:
        if x.endswith(s):
            x = x[:-len(s)]

    x = normalize_company_name(x)

    return x


def build_name_candidates(row):
    """
    为每条招聘广告生成多个待匹配名称，包括原始公司名称、关联公司名称、法人主体名称，以及删除公司法律后缀后的名称。
    """
    candidates = []

    company_name = clean_text(row.get("公司名称", ""))
    related_name = clean_text(row.get("关联公司名称", ""))

    company_entity = extract_legal_entity_name(company_name)
    related_entity = extract_legal_entity_name(related_name)

    candidates.append(("公司名称", company_name, normalize_company_name(company_name), remove_company_suffix(company_name)))
    candidates.append(("关联公司名称", related_name, normalize_company_name(related_name), remove_company_suffix(related_name)))
    candidates.append(("公司名称法人主体", company_entity, normalize_company_name(company_entity), remove_company_suffix(company_entity)))
    candidates.append(("关联公司名称法人主体", related_entity, normalize_company_name(related_entity), remove_company_suffix(related_entity)))

    final_candidates = []
    seen = set()

    for field, raw_name, strict_key, simple_key in candidates:
        if strict_key == "" and simple_key == "":
            continue
        if (field, strict_key, simple_key) in seen:
            continue

        seen.add((field, strict_key, simple_key))
        final_candidates.append((field, raw_name, strict_key, simple_key))

    return final_candidates


def build_unique_dict(df, key_col, info_cols):
    """
    构造一对一匹配字典，如果同一个简化名称对应多个上市公司，则不纳入自动精确匹配，避免误匹配。
    """
    tmp = df[df[key_col] != ""].copy()

    key_count = tmp.groupby(key_col)["股票代码6位"].nunique().reset_index(name="对应上市公司数")
    unique_keys = key_count[key_count["对应上市公司数"] == 1][key_col]

    tmp = tmp[tmp[key_col].isin(unique_keys)].copy()
    tmp = tmp.drop_duplicates(subset=[key_col], keep="last").copy()

    return tmp.set_index(key_col, drop=False)[info_cols].to_dict("index")


def init_match_columns(df):
    """
    初始化匹配结果字段
    """
    df = df.copy()

    df["是否匹配上市公司"] = "否"
    df["匹配股票代码"] = ""
    df["匹配股票代码6位"] = ""
    df["匹配证券简称"] = ""
    df["匹配公司全称"] = ""
    df["匹配证监会行业"] = ""
    df["匹配层次"] = ""
    df["匹配依据字段"] = ""
    df["广告匹配名称"] = ""
    df["匹配目标名称"] = ""
    df["匹配相似度"] = ""
    df["是否使用CSMAR子公司表"] = "否"
    df["CSMAR子公司名称"] = ""
    df["CSMAR统计截止日期"] = ""
    df["CSMAR数据来源文件"] = ""

    return df


def fill_match_result(row, info, layer, source_field, raw_name, target_name, score, use_csmar, sub_name="", sub_date="", source_file=""):
    """
    写入匹配结果
    """
    if pd.isna(sub_date):
        sub_date = ""
    elif isinstance(sub_date, pd.Timestamp):
        sub_date = sub_date.strftime("%Y/%m/%d")
    else:
        sub_date = str(sub_date)

    row["是否匹配上市公司"] = "是"
    row["匹配股票代码"] = str(info.get("股票代码", ""))
    row["匹配股票代码6位"] = str(info.get("股票代码6位", ""))
    row["匹配证券简称"] = str(info.get("证券简称", ""))
    row["匹配公司全称"] = str(info.get("公司全称", ""))
    row["匹配证监会行业"] = str(info.get("证监会行业", ""))
    row["匹配层次"] = str(layer)
    row["匹配依据字段"] = str(source_field)
    row["广告匹配名称"] = str(raw_name)
    row["匹配目标名称"] = str(target_name)
    row["匹配相似度"] = score
    row["是否使用CSMAR子公司表"] = str(use_csmar)
    row["CSMAR子公司名称"] = str(sub_name)
    row["CSMAR统计截止日期"] = sub_date
    row["CSMAR数据来源文件"] = str(source_file)

    return row


def make_fuzzy_record(row, source_field, raw_name, target_name, score, info, layer, use_csmar, sub_name="", sub_date="", source_file=""):
    """
    输出模糊匹配明细，方便人工核验
    """
    if pd.isna(sub_date):
        sub_date = ""
    elif isinstance(sub_date, pd.Timestamp):
        sub_date = sub_date.strftime("%Y/%m/%d")
    else:
        sub_date = str(sub_date)

    return {
        "广告id": row.get("original_id", row.get("id", "")),
        "公司名称": row.get("公司名称", ""),
        "关联公司名称": row.get("关联公司名称", ""),
        "岗位": row.get("岗位", ""),
        "所在城市": row.get("所在城市", ""),
        "发布时间": row.get("发布时间", ""),
        "匹配层次": layer,
        "匹配依据字段": source_field,
        "广告匹配名称": raw_name,
        "匹配目标名称": target_name,
        "匹配相似度": round(score / 100, 4),
        "是否使用CSMAR子公司表": use_csmar,
        "匹配股票代码": info.get("股票代码", ""),
        "匹配证券简称": info.get("证券简称", ""),
        "匹配公司全称": info.get("公司全称", ""),
        "CSMAR子公司名称": sub_name,
        "CSMAR统计截止日期": sub_date,
        "CSMAR数据来源文件": source_file,
    }


# 4.读取数据
ads = read_csv_safely(ads_path)
firms = read_csv_safely(firms_path)
subsidiaries_1 = read_csmar_subsidiary(subsidiary_path_1)
subsidiaries_2 = read_csmar_subsidiary(subsidiary_path_2)

subsidiaries = pd.concat(
    [subsidiaries_1, subsidiaries_2],
    ignore_index=True
)

print(f"招聘广告行数：{len(ads)}条")
print(f"上市公司名单行数：{len(firms)}条")
print(f"CSMAR子公司表原始行数：{len(subsidiaries)}条")
print(f"其中FN_Fn061.xlsx行数：{len(subsidiaries_1)}条")
print(f"其中FN_Fn0611.xlsx行数：{len(subsidiaries_2)}条")


# 5.整理招聘广告数据
# 这里只保留一个时间列：发布时间。如果Part1中已经存在发布时间_std或发布时间_dt，也会删除。
for col in ["公司名称", "关联公司名称", "岗位", "所在城市"]:
    if col in ads.columns:
        ads[col] = ads[col].apply(clean_text)

if "发布时间" in ads.columns:
    ads["发布时间"] = standardize_date_series(ads["发布时间"])

if "发布时间_std" in ads.columns:
    ads = ads.drop(columns=["发布时间_std"])

if "发布时间_dt" in ads.columns:
    ads = ads.drop(columns=["发布时间_dt"])

if "original_id" not in ads.columns:
    ads["original_id"] = ads["id"]

print(f"发布时间无法识别行数：{(ads['发布时间'] == '').sum()}条")


# 6.整理上市公司名单
firms["股票代码6位"] = firms["股票代码"].astype(str).str.extract(r"(\d{6})")[0]
firms["公司全称"] = firms["公司全称"].apply(clean_text)
firms["证券简称"] = firms["证券简称"].apply(clean_text)
firms["证监会行业"] = firms["证监会行业"].apply(clean_text)
firms["公司全称_key"] = firms["公司全称"].apply(normalize_company_name)
firms["公司全称_simple_key"] = firms["公司全称"].apply(remove_company_suffix)

firms = firms[
    firms["股票代码6位"].notna()
    & (firms["公司全称_key"] != "")
].copy()

firms = firms.drop_duplicates(subset=["股票代码6位"], keep="first").copy()

firm_info_cols = [
    "股票代码",
    "股票代码6位",
    "证券简称",
    "公司全称",
    "证监会行业",
    "公司全称_key",
    "公司全称_simple_key",
]

firm_strict_dict = build_unique_dict(firms, "公司全称_key", firm_info_cols)
firm_simple_dict = build_unique_dict(firms, "公司全称_simple_key", firm_info_cols)

firm_simple_choices = list(firm_simple_dict.keys())


# 7.第一步：公司名精确匹配
# 这里只匹配原始公司名称和关联公司名称，不使用法人主体还原，不删除“有限公司”等法律后缀，也不使用模糊匹配。
ads_exact = init_match_columns(ads)

matched_rows = []

for _, row in ads_exact.iterrows():
    row = row.copy()
    candidates = build_name_candidates(row)

    for source_field, raw_name, strict_key, simple_key in candidates:
        if source_field not in ["公司名称", "关联公司名称"]:
            continue

        if strict_key in firm_strict_dict:
            row = fill_match_result(
                row,
                firm_strict_dict[strict_key],
                "第一步：公司名严格精确匹配",
                source_field,
                raw_name,
                firm_strict_dict[strict_key].get("公司全称", ""),
                1.0,
                "否"
            )
            break

    matched_rows.append(row)

ads_exact = pd.DataFrame(matched_rows)

print("\n==========第一步：公司名精确匹配==========")
print(f"精确匹配广告数：{(ads_exact['是否匹配上市公司'] == '是').sum()}条")
print(f"精确匹配上市公司数：{ads_exact.loc[ads_exact['是否匹配上市公司'] == '是', '匹配股票代码'].nunique()}家")


# 8.第二步：仅使用给定数据集的补充匹配
# 这一步仅使用给定数据集子公司表。
# 先做法人主体严格精确匹配，再删除“有限公司”“股份有限公司”等法律后缀后做精确匹配，最后用0.95以上的模糊匹配作为补充。
ads_no_csmar = ads_exact.copy()
no_csmar_fuzzy_records = []

# 8.1法人主体严格精确匹配
unmatched_index = ads_no_csmar[ads_no_csmar["是否匹配上市公司"] == "否"].index

for idx in unmatched_index:
    row = ads_no_csmar.loc[idx].copy()
    candidates = build_name_candidates(row)

    for source_field, raw_name, strict_key, simple_key in candidates:
        if source_field not in ["公司名称法人主体", "关联公司名称法人主体"]:
            continue

        if strict_key in firm_strict_dict:
            ads_no_csmar.loc[idx] = fill_match_result(
                row,
                firm_strict_dict[strict_key],
                "第二步：法人主体严格精确匹配",
                source_field,
                raw_name,
                firm_strict_dict[strict_key].get("公司全称", ""),
                1.0,
                "否"
            )
            break

# 8.2删除公司法律后缀后的精确匹配
unmatched_index = ads_no_csmar[ads_no_csmar["是否匹配上市公司"] == "否"].index

for idx in unmatched_index:
    row = ads_no_csmar.loc[idx].copy()
    candidates = build_name_candidates(row)

    for source_field, raw_name, strict_key, simple_key in candidates:
        if simple_key in firm_simple_dict:
            ads_no_csmar.loc[idx] = fill_match_result(
                row,
                firm_simple_dict[simple_key],
                "第二步：删除公司后缀后精确匹配",
                source_field,
                raw_name,
                firm_simple_dict[simple_key].get("公司全称", ""),
                1.0,
                "否"
            )
            break

# 8.3删除公司法律后缀后的高置信模糊匹配
unmatched_index = ads_no_csmar[ads_no_csmar["是否匹配上市公司"] == "否"].index

for idx in unmatched_index:
    row = ads_no_csmar.loc[idx].copy()
    candidates = build_name_candidates(row)

    best_result = None

    for source_field, raw_name, strict_key, simple_key in candidates:
        if simple_key == "":
            continue

        result = process.extractOne(
            simple_key,
            firm_simple_choices,
            scorer=fuzz.ratio,
            score_cutoff=FUZZY_SCORE_CUTOFF
        )

        if result is None:
            continue

        target_key, score, _ = result

        if best_result is None or score > best_result["score"]:
            best_result = {
                "source_field": source_field,
                "raw_name": raw_name,
                "target_key": target_key,
                "score": score
            }

    if best_result is not None:
        info = firm_simple_dict[best_result["target_key"]]

        ads_no_csmar.loc[idx] = fill_match_result(
            row,
            info,
            "第二步：删除公司后缀后高置信模糊匹配",
            best_result["source_field"],
            best_result["raw_name"],
            info.get("公司全称", ""),
            round(best_result["score"] / 100, 4),
            "否"
        )

        no_csmar_fuzzy_records.append(
            make_fuzzy_record(
                row,
                best_result["source_field"],
                best_result["raw_name"],
                info.get("公司全称", ""),
                best_result["score"],
                info,
                "第二步：删除公司后缀后高置信模糊匹配",
                "否"
            )
        )

no_csmar_fuzzy_df = pd.DataFrame(no_csmar_fuzzy_records)

print("\n==========第二步：仅使用给定数据集的补充匹配==========")
print(f"匹配广告数：{(ads_no_csmar['是否匹配上市公司'] == '是').sum()}条")
print(f"其中高置信模糊匹配新增广告数：{len(no_csmar_fuzzy_df)}条")
print(f"仅使用给定数据集的匹配上市公司数：{ads_no_csmar.loc[ads_no_csmar['是否匹配上市公司'] == '是', '匹配股票代码'].nunique()}家")


# 9.第三步：清理CSMAR子公司表
# 这里加入自己下载的CSMAR的子公司表格，用于重新进行子公司筛选。
subsidiaries["股票代码6位"] = subsidiaries["Stkcd"].astype(str).str.replace(".0", "", regex=False).str.extract(r"(\d{1,6})")[0]
subsidiaries["股票代码6位"] = subsidiaries["股票代码6位"].fillna("").str.zfill(6)
subsidiaries["统计截止日期"] = pd.to_datetime(subsidiaries["EndDate"], errors="coerce")
subsidiaries["子公司名称"] = subsidiaries["FN_Fn06101"].apply(clean_text)
subsidiaries["子公司_key"] = subsidiaries["子公司名称"].apply(normalize_company_name)
subsidiaries["子公司_simple_key"] = subsidiaries["子公司名称"].apply(remove_company_suffix)

subsidiaries = subsidiaries[
    subsidiaries["股票代码6位"].str.match(r"^\d{6}$", na=False)
    & subsidiaries["统计截止日期"].notna()
    & (subsidiaries["子公司_key"] != "")
    & (~subsidiaries["子公司名称"].isin(["子公司名称", "没有单位"]))
].copy()

subsidiaries = subsidiaries.merge(
    firms[["股票代码6位", "股票代码", "证券简称", "公司全称", "证监会行业"]],
    on="股票代码6位",
    how="left"
)

subsidiaries = subsidiaries[subsidiaries["公司全称"].notna()].copy()

# 先判断子公司名称是否只对应一个上市公司，再保留最新披露记录，避免同名子公司被误归并。
strict_owner_count = subsidiaries.groupby("子公司_key")["股票代码6位"].nunique().reset_index(name="对应上市公司数")
strict_unique_keys = strict_owner_count[strict_owner_count["对应上市公司数"] == 1]["子公司_key"]

subsidiaries_strict_unique = subsidiaries[subsidiaries["子公司_key"].isin(strict_unique_keys)].copy()
subsidiaries_strict_unique = subsidiaries_strict_unique.sort_values(["子公司_key", "统计截止日期"])
subsidiaries_strict_latest = subsidiaries_strict_unique.drop_duplicates(subset=["子公司_key"], keep="last").copy()

simple_owner_count = subsidiaries.groupby("子公司_simple_key")["股票代码6位"].nunique().reset_index(name="对应上市公司数")
simple_unique_keys = simple_owner_count[simple_owner_count["对应上市公司数"] == 1]["子公司_simple_key"]

subsidiaries_simple_unique = subsidiaries[subsidiaries["子公司_simple_key"].isin(simple_unique_keys)].copy()
subsidiaries_simple_unique = subsidiaries_simple_unique.sort_values(["子公司_simple_key", "统计截止日期"])
subsidiaries_simple_latest = subsidiaries_simple_unique.drop_duplicates(subset=["子公司_simple_key"], keep="last").copy()

subsidiary_info_cols = [
    "股票代码",
    "股票代码6位",
    "证券简称",
    "公司全称",
    "证监会行业",
    "子公司名称",
    "统计截止日期",
    "子公司_key",
    "子公司_simple_key",
    "数据来源文件",
]

subsidiary_strict_dict = subsidiaries_strict_latest.set_index("子公司_key", drop=False)[subsidiary_info_cols].to_dict("index")
subsidiary_simple_dict = subsidiaries_simple_latest.set_index("子公司_simple_key", drop=False)[subsidiary_info_cols].to_dict("index")

subsidiary_simple_choices = list(subsidiary_simple_dict.keys())

print("\n==========第三步：CSMAR子公司表清理==========")
print(f"基础清理后可用CSMAR子公司记录数：{len(subsidiaries)}条")
print(f"严格名称唯一归属子公司数：{len(subsidiary_strict_dict)}个")
print(f"删除公司后缀后唯一归属子公司数：{len(subsidiary_simple_dict)}个")


# 10.第四步：加入CSMAR后重新进行子公司筛选
# 这一步从第一步精确匹配结果重新开始，不使用第二步的非CSMAR结果。
# 子公司先用原始公司名称、关联公司名称做严格精确匹配，再做法人主体严格精确匹配，再删除公司法律后缀后精确匹配，最后用0.95以上模糊匹配做补充。
ads_with_csmar = ads_exact.copy()
csmar_fuzzy_records = []

# 10.1CSMAR子公司严格精确匹配
unmatched_index = ads_with_csmar[ads_with_csmar["是否匹配上市公司"] == "否"].index

for idx in unmatched_index:
    row = ads_with_csmar.loc[idx].copy()
    candidates = build_name_candidates(row)

    for source_field, raw_name, strict_key, simple_key in candidates:
        if source_field not in ["公司名称", "关联公司名称"]:
            continue

        if strict_key in subsidiary_strict_dict:
            info = subsidiary_strict_dict[strict_key]

            ads_with_csmar.loc[idx] = fill_match_result(
                row,
                info,
                "第四步：CSMAR子公司严格精确匹配",
                source_field,
                raw_name,
                info.get("子公司名称", ""),
                1.0,
                "是",
                info.get("子公司名称", ""),
                info.get("统计截止日期", ""),
                info.get("数据来源文件", "")
            )
            break

# 10.2CSMAR子公司法人主体严格精确匹配
unmatched_index = ads_with_csmar[ads_with_csmar["是否匹配上市公司"] == "否"].index

for idx in unmatched_index:
    row = ads_with_csmar.loc[idx].copy()
    candidates = build_name_candidates(row)

    for source_field, raw_name, strict_key, simple_key in candidates:
        if source_field not in ["公司名称法人主体", "关联公司名称法人主体"]:
            continue

        if strict_key in subsidiary_strict_dict:
            info = subsidiary_strict_dict[strict_key]

            ads_with_csmar.loc[idx] = fill_match_result(
                row,
                info,
                "第四步：CSMAR子公司法人主体严格精确匹配",
                source_field,
                raw_name,
                info.get("子公司名称", ""),
                1.0,
                "是",
                info.get("子公司名称", ""),
                info.get("统计截止日期", ""),
                info.get("数据来源文件", "")
            )
            break

# 10.3CSMAR子公司删除公司法律后缀后的精确匹配
unmatched_index = ads_with_csmar[ads_with_csmar["是否匹配上市公司"] == "否"].index

for idx in unmatched_index:
    row = ads_with_csmar.loc[idx].copy()
    candidates = build_name_candidates(row)

    for source_field, raw_name, strict_key, simple_key in candidates:
        if simple_key in subsidiary_simple_dict:
            info = subsidiary_simple_dict[simple_key]

            ads_with_csmar.loc[idx] = fill_match_result(
                row,
                info,
                "第四步：CSMAR子公司删除公司后缀后精确匹配",
                source_field,
                raw_name,
                info.get("子公司名称", ""),
                1.0,
                "是",
                info.get("子公司名称", ""),
                info.get("统计截止日期", ""),
                info.get("数据来源文件", "")
            )
            break

# 10.4CSMAR子公司删除公司法律后缀后的高置信模糊匹配
unmatched_index = ads_with_csmar[ads_with_csmar["是否匹配上市公司"] == "否"].index

for idx in unmatched_index:
    row = ads_with_csmar.loc[idx].copy()
    candidates = build_name_candidates(row)

    best_result = None

    for source_field, raw_name, strict_key, simple_key in candidates:
        if simple_key == "":
            continue

        result = process.extractOne(
            simple_key,
            subsidiary_simple_choices,
            scorer=fuzz.ratio,
            score_cutoff=FUZZY_SCORE_CUTOFF
        )

        if result is None:
            continue

        target_key, score, _ = result

        if best_result is None or score > best_result["score"]:
            best_result = {
                "source_field": source_field,
                "raw_name": raw_name,
                "target_key": target_key,
                "score": score
            }

    if best_result is not None:
        info = subsidiary_simple_dict[best_result["target_key"]]

        ads_with_csmar.loc[idx] = fill_match_result(
            row,
            info,
            "第四步：CSMAR子公司删除公司后缀后高置信模糊匹配",
            best_result["source_field"],
            best_result["raw_name"],
            info.get("子公司名称", ""),
            round(best_result["score"] / 100, 4),
            "是",
            info.get("子公司名称", ""),
            info.get("统计截止日期", ""),
            info.get("数据来源文件", "")
        )

        csmar_fuzzy_records.append(
            make_fuzzy_record(
                row,
                best_result["source_field"],
                best_result["raw_name"],
                info.get("子公司名称", ""),
                best_result["score"],
                info,
                "第四步：CSMAR子公司删除公司后缀后高置信模糊匹配",
                "是",
                info.get("子公司名称", ""),
                info.get("统计截止日期", ""),
                info.get("数据来源文件", "")
            )
        )

csmar_fuzzy_df = pd.DataFrame(csmar_fuzzy_records)

print("\n==========第四步：加入CSMAR后的公司匹配==========")
print(f"加入CSMAR后匹配广告数：{(ads_with_csmar['是否匹配上市公司'] == '是').sum()}条")
print(f"其中CSMAR子公司高置信模糊匹配广告数：{len(csmar_fuzzy_df)}条")
print(f"加入CSMAR后匹配上市公司数：{ads_with_csmar.loc[ads_with_csmar['是否匹配上市公司'] == '是', '匹配股票代码'].nunique()}家")


# 11.输出汇总统计
exact_ads_count = (ads_exact["是否匹配上市公司"] == "是").sum()
exact_firm_count = ads_exact.loc[ads_exact["是否匹配上市公司"] == "是", "匹配股票代码"].nunique()

no_csmar_ads_count = (ads_no_csmar["是否匹配上市公司"] == "是").sum()
no_csmar_firm_count = ads_no_csmar.loc[ads_no_csmar["是否匹配上市公司"] == "是", "匹配股票代码"].nunique()

with_csmar_ads_count = (ads_with_csmar["是否匹配上市公司"] == "是").sum()
with_csmar_firm_count = ads_with_csmar.loc[ads_with_csmar["是否匹配上市公司"] == "是", "匹配股票代码"].nunique()

summary_rows = []

summary_rows.append({
    "匹配步骤": "第一步：公司名严格精确匹配",
    "本步新增广告数": exact_ads_count,
    "累计匹配广告数": exact_ads_count,
    "累计匹配上市公司数": exact_firm_count,
    "说明": "只使用原始公司名称、关联公司名称，不使用法人主体还原，不删除有限公司等法律后缀"
})

summary_rows.append({
    "匹配步骤": "第二步：仅使用给定数据集的补充匹配",
    "本步新增广告数": no_csmar_ads_count - exact_ads_count,
    "累计匹配广告数": no_csmar_ads_count,
    "累计匹配上市公司数": no_csmar_firm_count,
    "说明": "在第一步基础上，加入法人主体还原、删除有限公司等法律后缀后的精确匹配，以及0.95以上模糊匹配"
})

summary_rows.append({
    "匹配步骤": "第三步：加入CSMAR后的子公司匹配",
    "本步新增广告数": with_csmar_ads_count - exact_ads_count,
    "累计匹配广告数": with_csmar_ads_count,
    "累计匹配上市公司数": with_csmar_firm_count,
    "说明": "从第一步结果重新开始，加入CSMAR子公司表，先严格精确匹配，再法人主体还原，再删除有限公司等后缀后精确匹配，最后用0.95以上模糊匹配补充"
})

summary_df = pd.DataFrame(summary_rows)

# 合并两类高置信模糊匹配明细
if len(no_csmar_fuzzy_df) > 0:
    no_csmar_fuzzy_df["模糊匹配来源"] = "仅使用给定数据集，匹配上市公司名称"

if len(csmar_fuzzy_df) > 0:
    csmar_fuzzy_df["模糊匹配来源"] = "使用CSMAR，匹配子公司名称"

fuzzy_all_df = pd.concat(
    [no_csmar_fuzzy_df, csmar_fuzzy_df],
    ignore_index=True
)

print("\n==========最终结果按匹配层次统计==========")
print(ads_with_csmar["匹配层次"].value_counts(dropna=False))

# 导出文件
ads_with_csmar.to_csv(output_final_path, index=False, encoding="utf-8-sig")
fuzzy_all_df.to_csv(output_fuzzy_path, index=False, encoding="utf-8-sig")
summary_df.to_csv(output_summary_path, index=False, encoding="utf-8-sig")

print("\n==========公司匹配汇总==========")
print(summary_df.to_string(index=False))

print("\n==========输出文件==========")
print(f"公司匹配最终结果：{output_final_path}")
print(f"高置信模糊匹配明细：{output_fuzzy_path}")
print(f"公司匹配汇总统计：{output_summary_path}")