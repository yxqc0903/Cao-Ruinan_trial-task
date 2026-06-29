from pathlib import Path
import pandas as pd
from scipy.stats import ttest_rel


# 1.文件路径
data_dir = Path(r"C:\Users\14826\Desktop\trial_task\中间结果")

file1 = data_dir / "0-3打分+复核标签.xlsx"
file2 = data_dir / "DWA+复核标签.xlsx"


# 2.函数
def paired_ttest(file_path, score_col, label_col="打标", name=""):
    df = pd.read_excel(file_path)

    x = pd.to_numeric(df[score_col], errors="coerce")
    y = pd.to_numeric(df[label_col], errors="coerce")

    temp = pd.DataFrame({
        score_col: x,
        label_col: y
    }).dropna()

    t_stat, p_value = ttest_rel(temp[score_col], temp[label_col])

    print(f"\n=========={name}==========")
    print(f"有效样本量：{len(temp)}")
    print(f"{score_col}均值：{temp[score_col].mean():.4f}")
    print(f"{label_col}均值：{temp[label_col].mean():.4f}")
    print(f"均值差：{(temp[score_col] - temp[label_col]).mean():.4f}")
    print(f"t值：{t_stat:.4f}")
    print(f"p值：{p_value:.6f}")

    if p_value < 0.01:
        print("结论：差异在1%水平显著")
    elif p_value < 0.05:
        print("结论：差异在5%水平显著")
    elif p_value < 0.1:
        print("结论：差异在10%水平显著")
    else:
        print("结论：差异不显著")


# 3.配对t检验
paired_ttest(
    file_path=file1,
    score_col="AI含量分数",
    label_col="打标",
    name="方法一：AI含量分数 vs 人工打标"
)

paired_ttest(
    file_path=file2,
    score_col="DWA_AI暴露度分数",
    label_col="打标",
    name="DWA_AI暴露度分数 vs 人工打标"
)