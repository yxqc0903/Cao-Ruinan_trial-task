import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


# 1.文件路径
data_dir = Path(r"C:\Users\14826\Desktop\trial_task")

part2_path = data_dir / "Part2_公司匹配_最终结果.csv"

method1_path = data_dir / "Part3_方法一_LLM_AI含量评分结果.csv"

method2_path = data_dir / "Part3_方法二_Embedding_岗位AI暴露度结果.csv"

method3_path = data_dir / "Part3_方法三_词典法_AI暴露度结果.csv"

output_merged_path = data_dir / "Part4_三类AI指标_合并结果.csv"
output_desc_path = data_dir / "Part4_三类AI指标_描述性统计.csv"
output_yearly_path = data_dir / "Part4_三类AI指标_年度趋势表.csv"
output_yearly_std_path = data_dir / "Part4_三方法标准化年度趋势表.csv"
output_excel_path = data_dir / "Part4_三类AI指标_汇总结果.xlsx"

fig_method1_path = data_dir / "Part4_趋势图_方法一_AI含量分数年度均值.png"
fig_method2_path = data_dir / "Part4_趋势图_方法二_Embedding暴露度年度均值.png"

# 词频法两个指标合并到一个图
fig_method3_combined_path = data_dir / "Part4_趋势图_方法三_词频法_AI词语次数与占比.png"

fig_all_std_path = data_dir / "Part4_趋势图_三个方法标准化年度趋势对比图.png"


# 2.参数设置
date_col = "发布时间"

method1_col = "AI含量分数"
method2_col = "岗位AI暴露度_Embedding加权"
method3_count_col = "AI暴露度_词语出现总次数"
method3_dummy_col = "是否包含AI词语"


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

    raise ValueError(f"无法识别文件编码：{file_path}")


def clean_text(x):
    """
    清理文本
    """
    if pd.isna(x):
        return ""

    x = str(x)
    x = x.replace("\u3000", " ")
    x = x.replace("\xa0", " ")
    x = re.sub(r"\s+", " ", x)

    return x.strip()


def make_merge_key(df):
    """
    构造合并键。
    优先使用original_id；如果没有original_id，则使用id。
    """
    df = df.copy()

    if "original_id" in df.columns:
        df["merge_id"] = df["original_id"].astype(str).apply(clean_text)
    elif "id" in df.columns:
        df["merge_id"] = df["id"].astype(str).apply(clean_text)
    else:
        raise ValueError("数据中既没有 original_id，也没有 id，无法合并")

    df["merge_id"] = df["merge_id"].str.replace(r"\.0$", "", regex=True)

    return df


def extract_year(x):
    """
    从发布时间中提取年份。
    兼容 2023/10/30、2023-10-30、2025/3/19、2025/3/19 0:00 等格式。
    """
    if pd.isna(x):
        return np.nan

    x = str(x).strip()

    if x == "":
        return np.nan

    match = re.search(r"(19\d{2}|20\d{2})", x)

    if match:
        return int(match.group(1))

    date_value = pd.to_datetime(x, errors="coerce")

    if pd.isna(date_value):
        return np.nan

    return int(date_value.year)


def to_numeric_safe(s):
    """
    转换为数值型
    """
    return pd.to_numeric(s, errors="coerce")


def to_binary_ai_word(x):
    """
    将“是否包含AI词语”统一转换为0/1。
    兼容：1/0、是/否、有/无、TRUE/FALSE。
    """
    if pd.isna(x):
        return np.nan

    if isinstance(x, (int, float)):
        if pd.isna(x):
            return np.nan
        return 1 if x > 0 else 0

    x = str(x).strip().lower()

    if x in ["1", "1.0", "是", "有", "true", "yes", "y", "包含", "包含ai词语"]:
        return 1

    if x in ["0", "0.0", "否", "无", "false", "no", "n", "不包含", "不包含ai词语"]:
        return 0

    return np.nan


def prepare_indicator_df(df, keep_cols, name):
    """
    整理待合并的指标表。
    如果同一个merge_id有多行，则按merge_id聚合。
    """
    df = make_merge_key(df)

    missing_cols = [col for col in keep_cols if col not in df.columns]

    if len(missing_cols) > 0:
        raise ValueError(f"{name} 缺少字段：{missing_cols}")

    temp = df[["merge_id"] + keep_cols].copy()

    agg_dict = {}

    for col in keep_cols:
        numeric_version = pd.to_numeric(temp[col], errors="coerce")

        if numeric_version.notna().sum() > 0:
            temp[col] = numeric_version
            agg_dict[col] = "mean"
        else:
            agg_dict[col] = "first"

    temp = temp.groupby("merge_id", as_index=False).agg(agg_dict)

    return temp


def load_method2_df():
    """
    读取方法二Embedding结果。
    """
    candidate_paths = [method2_path] + method2_alternative_paths

    for path in candidate_paths:
        if not path.exists():
            continue

        df = read_csv_safely(path)

        if method2_col in df.columns:
            print(f"方法二使用文件：{path}")
            return df
    raise ValueError(
        "没有找到包含“岗位AI暴露度_Embedding加权”的方法二结果文件。"
    )


def set_chinese_font():
    """
    设置中文字体，避免图片中文乱码。
    """
    plt.rcParams["font.sans-serif"] = [
        "SimHei",
        "Microsoft YaHei",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei"
    ]
    plt.rcParams["axes.unicode_minus"] = False


def plot_line(yearly_df, y_col, title, y_label, output_path, percent=False):
    """
    输出单指标年度趋势折线图
    """
    plot_df = yearly_df[["年份", y_col]].dropna().copy()

    if len(plot_df) == 0:
        print(f"跳过绘图，原因：{y_col} 没有有效数据")
        return

    plt.figure(figsize=(9, 5))
    plt.plot(plot_df["年份"], plot_df[y_col], marker="o")

    plt.title(title)
    plt.xlabel("年份")
    plt.ylabel(y_label)
    plt.grid(True, linestyle="--", alpha=0.4)

    if percent:
        plt.gca().yaxis.set_major_formatter(
            plt.FuncFormatter(lambda y, _: f"{y:.0%}")
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"趋势图已保存：{output_path}")


def get_axis_limit(values, min_zero=True, pad_ratio=0.08):
    """
    计算坐标轴上下限。
    """
    values = pd.to_numeric(values, errors="coerce").dropna()

    if len(values) == 0:
        return 0, 1

    vmin = values.min()
    vmax = values.max()

    if min_zero:
        vmin = 0

    if vmax == vmin:
        vmax = vmax + 1

    pad = (vmax - vmin) * pad_ratio

    return vmin, vmax + pad


def plot_method3_combined(yearly_df, output_path):
    """
    词频法趋势图：
    左轴：AI词语出现次数年度均值，折线图。
    右轴：包含AI词语岗位占比，面积图。
    注意：左右两边坐标横线高度一致。
    """
    count_col = "方法三_AI词语次数_年度均值"
    share_col = "方法三_包含AI词语岗位占比"

    plot_df = yearly_df[["年份", count_col, share_col]].dropna(subset=["年份"]).copy()
    plot_df = plot_df.sort_values("年份")

    if len(plot_df) == 0:
        print("跳过词频法合并图，原因：没有有效年度数据")
        return

    x = plot_df["年份"].astype(int)
    y_count = pd.to_numeric(plot_df[count_col], errors="coerce")
    y_share = pd.to_numeric(plot_df[share_col], errors="coerce")

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()

    # 左轴：词语次数，折线
    line1 = ax1.plot(
        x,
        y_count,
        marker="o",
        linewidth=2,
        label="AI词语出现次数年度均值"
    )

    # 右轴：占比，面积图
    area = ax2.fill_between(
        x,
        y_share,
        0,
        alpha=0.25,
        label="包含AI词语招聘信息占比"
    )

    line2 = ax2.plot(
        x,
        y_share,
        marker="o",
        linewidth=1.8,
        linestyle="--",
        label="包含AI词语招聘信息占比"
    )

    ax1.set_title("方法三：词频法AI暴露度年度趋势")
    ax1.set_xlabel("年份")
    ax1.set_ylabel("AI词语出现次数年度均值")
    ax2.set_ylabel("包含AI词语招聘信息占比")

    # 设置左右轴范围
    left_min, left_max = get_axis_limit(y_count, min_zero=True)
    right_min, right_max = get_axis_limit(y_share, min_zero=True)

    right_max = min(max(right_max, 0.05), 1)

    ax1.set_ylim(left_min, left_max)
    ax2.set_ylim(right_min, right_max)

    tick_num = 6

    left_ticks = np.linspace(left_min, left_max, tick_num)
    right_ticks = np.linspace(right_min, right_max, tick_num)

    ax1.set_yticks(left_ticks)
    ax2.set_yticks(right_ticks)

    ax2.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))

    # 只让左轴画网格线，右轴不重复画，避免错位视觉
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax2.grid(False)

    # 合并图例
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper left"
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"词频法合并趋势图已保存：{output_path}")


def zscore(series):
    """
    z-score 标准化
    """
    s = pd.to_numeric(series, errors="coerce")
    std = s.std()

    if pd.isna(std) or std == 0:
        return s * 0

    return (s - s.mean()) / std


# 4.读取数据
print("==========读取数据==========")

part2 = read_csv_safely(part2_path)
method1 = read_csv_safely(method1_path)
method2 = load_method2_df()
method3 = read_csv_safely(method3_path)

print(f"Part2主表行数：{len(part2)}")
print(f"方法一行数：{len(method1)}")
print(f"方法二行数：{len(method2)}")
print(f"方法三行数：{len(method3)}")


# 5.构造合并键
part2 = make_merge_key(part2)


# 6.整理三个方法的指标表
print("\n==========整理指标表==========")

method1_keep = [method1_col]
method2_keep = [method2_col]
method3_keep = [method3_count_col, method3_dummy_col]

method1_small = prepare_indicator_df(
    df=method1,
    keep_cols=method1_keep,
    name="方法一"
)

method2_small = prepare_indicator_df(
    df=method2,
    keep_cols=method2_keep,
    name="方法二"
)

method3_small = prepare_indicator_df(
    df=method3,
    keep_cols=method3_keep,
    name="方法三"
)

method3_small[method3_dummy_col] = method3_small[method3_dummy_col].apply(to_binary_ai_word)


# 7.左合并到Part2主表
print("\n==========左合并==========")

merged = part2.copy()

merged = merged.merge(
    method1_small,
    on="merge_id",
    how="left"
)

merged = merged.merge(
    method2_small,
    on="merge_id",
    how="left"
)

merged = merged.merge(
    method3_small,
    on="merge_id",
    how="left"
)

merged[method1_col] = to_numeric_safe(merged[method1_col])
merged[method2_col] = to_numeric_safe(merged[method2_col])
merged[method3_count_col] = to_numeric_safe(merged[method3_count_col])
merged[method3_dummy_col] = merged[method3_dummy_col].apply(to_binary_ai_word)

if date_col not in merged.columns:
    raise ValueError(f"主表中没有找到时间列：{date_col}")

merged["年份"] = merged[date_col].apply(extract_year)

merged["方法一_是否AI暴露"] = np.where(
    merged[method1_col].notna(),
    (merged[method1_col] > 0).astype(int),
    np.nan
)

print(f"合并后行数：{len(merged)}")
print("\n合并后关键字段缺失情况：")
print(merged[[method1_col, method2_col, method3_count_col, method3_dummy_col, "年份"]].isna().sum())


# 8.输出合并结果
merged.to_csv(output_merged_path, index=False, encoding="utf-8-sig")

print(f"\n合并结果已保存：{output_merged_path}")


# 9.描述性统计表
print("\n==========描述性统计==========")

desc_vars = [
    method1_col,
    method2_col,
    method3_count_col,
    method3_dummy_col,
    "方法一_是否AI暴露"
]

desc_records = []

for col in desc_vars:
    s = pd.to_numeric(merged[col], errors="coerce")

    desc_records.append({
        "变量名": col,
        "样本量": int(s.notna().sum()),
        "缺失值数量": int(s.isna().sum()),
        "均值": s.mean(),
        "标准差": s.std(),
        "最小值": s.min(),
        "25分位数": s.quantile(0.25),
        "中位数": s.median(),
        "75分位数": s.quantile(0.75),
        "最大值": s.max()
    })

desc_df = pd.DataFrame(desc_records)

round_cols = [
    "均值",
    "标准差",
    "最小值",
    "25分位数",
    "中位数",
    "75分位数",
    "最大值"
]

for col in round_cols:
    desc_df[col] = desc_df[col].round(6)

desc_df.to_csv(output_desc_path, index=False, encoding="utf-8-sig")

print(desc_df.to_string(index=False))
print(f"\n描述性统计已保存：{output_desc_path}")


# 10.年度趋势表
print("\n==========年度趋势表==========")

year_valid = merged[merged["年份"].notna()].copy()
year_valid["年份"] = year_valid["年份"].astype(int)

yearly_df = (
    year_valid
    .groupby("年份", as_index=False)
    .agg(
        招聘广告总数=("merge_id", "count"),

        方法一_AI含量分数_有效样本数=(method1_col, "count"),
        方法一_AI含量分数_年度均值=(method1_col, "mean"),
        方法一_AI暴露岗位数=("方法一_是否AI暴露", "sum"),
        方法一_AI暴露岗位占比=("方法一_是否AI暴露", "mean"),

        方法二_Embedding暴露度_有效样本数=(method2_col, "count"),
        方法二_Embedding暴露度_年度均值=(method2_col, "mean"),

        方法三_AI词语次数_有效样本数=(method3_count_col, "count"),
        方法三_AI词语次数_年度均值=(method3_count_col, "mean"),
        方法三_包含AI词语岗位数=(method3_dummy_col, "sum"),
        方法三_包含AI词语岗位占比=(method3_dummy_col, "mean")
    )
)

for col in [
    "方法一_AI含量分数_年度均值",
    "方法一_AI暴露岗位占比",
    "方法二_Embedding暴露度_年度均值",
    "方法三_AI词语次数_年度均值",
    "方法三_包含AI词语岗位占比"
]:
    yearly_df[f"{col}_同比变化"] = yearly_df[col].diff()
    yearly_df[f"{col}_同比增长率"] = yearly_df[col].pct_change()

yearly_df = yearly_df.round(6)

yearly_df.to_csv(output_yearly_path, index=False, encoding="utf-8-sig")

print(yearly_df.to_string(index=False))
print(f"\n年度趋势表已保存：{output_yearly_path}")


# 11.输出年度趋势图
print("\n==========输出年度趋势图==========")

set_chinese_font()

plot_line(
    yearly_df=yearly_df,
    y_col="方法一_AI含量分数_年度均值",
    title="方法一：LLM AI含量分数年度均值变化",
    y_label="AI含量分数年度均值",
    output_path=fig_method1_path,
    percent=False
)

plot_line(
    yearly_df=yearly_df,
    y_col="方法二_Embedding暴露度_年度均值",
    title="方法二：Embedding-DWA AI暴露度年度均值变化",
    y_label="Embedding加权AI暴露度年度均值",
    output_path=fig_method2_path,
    percent=False
)

plot_method3_combined(
    yearly_df=yearly_df,
    output_path=fig_method3_combined_path
)


# 12.三个方法标准化后的年度趋势表
print("\n==========三个方法标准化后的年度趋势表==========")

yearly_std_df = yearly_df[[
    "年份",
    "方法一_AI含量分数_年度均值",
    "方法二_Embedding暴露度_年度均值",
    "方法三_AI词语次数_年度均值"
]].copy()

yearly_std_df["方法一_标准化"] = zscore(yearly_std_df["方法一_AI含量分数_年度均值"])
yearly_std_df["方法二_标准化"] = zscore(yearly_std_df["方法二_Embedding暴露度_年度均值"])
yearly_std_df["方法三_标准化"] = zscore(yearly_std_df["方法三_AI词语次数_年度均值"])

yearly_std_df = yearly_std_df.round(6)

yearly_std_df.to_csv(output_yearly_std_path, index=False, encoding="utf-8-sig")

print(yearly_std_df.to_string(index=False))
print(f"\n三个方法标准化年度趋势表已保存：{output_yearly_std_path}")


# 13.三个方法标准化后放进一个图里
print("\n==========输出三个方法标准化年度趋势对比图==========")

plt.figure(figsize=(10, 6))

plt.plot(
    yearly_std_df["年份"],
    yearly_std_df["方法一_标准化"],
    marker="o",
    label="方法一：LLM AI含量分数"
)

plt.plot(
    yearly_std_df["年份"],
    yearly_std_df["方法二_标准化"],
    marker="o",
    label="方法二：Embedding AI暴露度"
)

plt.plot(
    yearly_std_df["年份"],
    yearly_std_df["方法三_标准化"],
    marker="o",
    label="方法三：词典法AI词语次数"
)

plt.axhline(0, linestyle="--", linewidth=1)

plt.title("三个方法标准化后的年度趋势对比图")
plt.xlabel("年份")
plt.ylabel("标准化值（z-score）")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(fig_all_std_path, dpi=300)
plt.close()

print(f"三个方法标准化年度趋势对比图已保存：{fig_all_std_path}")


# 14.可选输出Excel汇总文件
print("\n==========输出Excel汇总文件==========")

try:
    with pd.ExcelWriter(output_excel_path, engine="openpyxl") as writer:
        merged.to_excel(writer, sheet_name="合并结果", index=False)
        desc_df.to_excel(writer, sheet_name="描述性统计", index=False)
        yearly_df.to_excel(writer, sheet_name="年度趋势表", index=False)
        yearly_std_df.to_excel(writer, sheet_name="标准化年度趋势表", index=False)

    print(f"Excel汇总文件已保存：{output_excel_path}")

except Exception as e:
    print(f"Excel文件输出失败，但CSV文件已正常输出。原因：{e}")


# 15.完成提示
print("\n==========全部完成==========")
print(f"1. 合并结果：{output_merged_path}")
print(f"2. 描述性统计：{output_desc_path}")
print(f"3. 年度趋势表：{output_yearly_path}")
print(f"4. 三个方法标准化年度趋势表：{output_yearly_std_path}")
print(f"5. 方法一趋势图：{fig_method1_path}")
print(f"6. 方法二趋势图：{fig_method2_path}")
print(f"7. 方法三词频法合并趋势图：{fig_method3_combined_path}")
print(f"8. 三个方法标准化趋势对比图：{fig_all_std_path}")
print(f"9. Excel汇总文件：{output_excel_path}")