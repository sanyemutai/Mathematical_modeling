# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import textwrap

from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side


# ============================================================
# 1. 基本设置
# ============================================================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

table_dir = "结果表"
output_dir = "结果图"

os.makedirs(table_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)


# ============================================================
# 2. 工具函数
# ============================================================
def find_file_by_keywords(search_dirs, keywords, suffix=".xlsx"):
    """
    在指定文件夹中查找文件。
    只要文件名中同时包含 keywords 中所有关键词，就返回该文件路径。
    """
    for search_dir in search_dirs:
        if not os.path.exists(search_dir):
            continue

        for root, dirs, files in os.walk(search_dir):
            for file in files:
                if file.endswith(suffix) and all(k in file for k in keywords):
                    return os.path.join(root, file)

    return None


def safe_read_excel(file_path, **kwargs):
    """
    安全读取 Excel 文件。
    """
    if file_path is None or not os.path.exists(file_path):
        return None

    try:
        return pd.read_excel(file_path, **kwargs)
    except Exception as e:
        print(f"读取失败：{file_path}")
        print(e)
        return None


def fmt_num(x, digits=4):
    """
    小数格式化。
    """
    try:
        if x is None or pd.isna(x):
            return "未找到"
        return f"{float(x):.{digits}f}"
    except Exception:
        return str(x)


def fmt_pct(x, digits=2):
    """
    百分比格式化。
    """
    try:
        if x is None or pd.isna(x):
            return "未找到"
        return f"{float(x) * 100:.{digits}f}%"
    except Exception:
        return str(x)


def wrap_chinese_text(text, width):
    """
    适合中文表格的自动换行函数。
    width 表示每行大约显示多少个字符。
    """
    text = str(text)

    lines = []
    for paragraph in text.split("\n"):
        wrapped = textwrap.wrap(
            paragraph,
            width=width,
            break_long_words=True,
            replace_whitespace=False
        )

        if wrapped:
            lines.extend(wrapped)
        else:
            lines.append("")

    return "\n".join(lines)


# ============================================================
# 3. 自动查找前面生成的结果表
# ============================================================
search_dirs = [table_dir, ".", "/mnt/data"]

file_model_compare = find_file_by_keywords(search_dirs, ["模型比较表", "五折交叉验证"])
file_cm = find_file_by_keywords(search_dirs, ["SVM", "混淆矩阵表"])
file_auc = find_file_by_keywords(search_dirs, ["SVM", "ROC_AUC"])
file_robust = find_file_by_keywords(search_dirs, ["SVM", "鲁棒性分析", "汇总表"])
file_unknown = find_file_by_keywords(search_dirs, ["SVM", "未知工件预测结果表"])
file_feature = find_file_by_keywords(search_dirs, ["GBDT", "全部特征重要性表"])

file_c_sensitivity = find_file_by_keywords(search_dirs, ["SVM", "C参数敏感性分析表"])
file_gamma_sensitivity = find_file_by_keywords(search_dirs, ["SVM", "gamma参数敏感性分析表"])
file_joint_sensitivity = find_file_by_keywords(search_dirs, ["SVM", "C_gamma联合敏感性分析表"])

print("已找到的文件：")
print("模型比较表：", file_model_compare)
print("SVM混淆矩阵表：", file_cm)
print("SVM ROC-AUC表：", file_auc)
print("SVM鲁棒性分析表：", file_robust)
print("SVM未知工件预测结果表：", file_unknown)
print("GBDT特征重要性表：", file_feature)
print("SVM C敏感性表：", file_c_sensitivity)
print("SVM gamma敏感性表：", file_gamma_sensitivity)
print("SVM C-gamma联合敏感性表：", file_joint_sensitivity)


# ============================================================
# 4. 读取结果表
# ============================================================
model_compare_df = safe_read_excel(file_model_compare)
cm_df = safe_read_excel(file_cm, index_col=0)
auc_df = safe_read_excel(file_auc)
robust_df = safe_read_excel(file_robust)
unknown_df = safe_read_excel(file_unknown)
feature_df = safe_read_excel(file_feature)

c_sens_df = safe_read_excel(file_c_sensitivity)
gamma_sens_df = safe_read_excel(file_gamma_sensitivity)
joint_sens_df = safe_read_excel(file_joint_sensitivity)


# ============================================================
# 5. 提取核心指标
# ============================================================

# ---------- 5.1 模型比较 ----------
svm_cv_acc = None
svm_cv_std = None
gbdt_cv_acc = None
gbdt_cv_std = None
best_model_name = "未找到"

if model_compare_df is not None and "模型名称" in model_compare_df.columns:
    svm_row = model_compare_df[model_compare_df["模型名称"].astype(str).str.upper() == "SVM"]
    gbdt_row = model_compare_df[model_compare_df["模型名称"].astype(str).str.upper() == "GBDT"]

    if len(svm_row) > 0:
        svm_cv_acc = svm_row["平均准确率"].values[0]
        if "准确率标准差" in svm_row.columns:
            svm_cv_std = svm_row["准确率标准差"].values[0]

    if len(gbdt_row) > 0:
        gbdt_cv_acc = gbdt_row["平均准确率"].values[0]
        if "准确率标准差" in gbdt_row.columns:
            gbdt_cv_std = gbdt_row["准确率标准差"].values[0]

    if "平均准确率" in model_compare_df.columns:
        best_model_name = model_compare_df.sort_values(
            by="平均准确率",
            ascending=False
        ).iloc[0]["模型名称"]


# ---------- 5.2 混淆矩阵 ----------
cm_total = None
cm_correct = None
cm_error = None
cm_acc = None

if cm_df is not None:
    cm_numeric = cm_df.apply(pd.to_numeric, errors="coerce").fillna(0)
    cm_values = cm_numeric.values

    cm_total = int(cm_values.sum())
    cm_correct = int(np.trace(cm_values))
    cm_error = int(cm_total - cm_correct)

    if cm_total != 0:
        cm_acc = cm_correct / cm_total


# ---------- 5.3 ROC-AUC ----------
macro_auc = None
micro_auc = None
class_auc_text = "未找到"

if auc_df is not None and "类别" in auc_df.columns and "AUC" in auc_df.columns:
    auc_df["类别"] = auc_df["类别"].astype(str)

    macro_row = auc_df[auc_df["类别"].str.contains("macro", case=False, na=False)]
    micro_row = auc_df[auc_df["类别"].str.contains("micro", case=False, na=False)]

    if len(macro_row) > 0:
        macro_auc = macro_row["AUC"].values[0]

    if len(micro_row) > 0:
        micro_auc = micro_row["AUC"].values[0]

    class_rows = auc_df[
        ~auc_df["类别"].str.contains("macro", case=False, na=False)
        & ~auc_df["类别"].str.contains("micro", case=False, na=False)
    ]

    class_auc_text = "；".join([
        f"{row['类别']} AUC={float(row['AUC']):.4f}"
        for _, row in class_rows.iterrows()
    ])


# ---------- 5.4 鲁棒性 ----------
robust_text = "未找到"
robust_conclusion = "未找到"

if robust_df is not None and "随机删除比例百分比" in robust_df.columns and "平均准确率" in robust_df.columns:
    robust_text_list = []

    for _, row in robust_df.iterrows():
        robust_text_list.append(
            f"删除{row['随机删除比例百分比']}：准确率{float(row['平均准确率']):.4f}"
        )

    robust_text = "；".join(robust_text_list)

    if "随机删除比例" in robust_df.columns:
        robust_df["随机删除比例"] = robust_df["随机删除比例"].astype(float)

        base_row = robust_df[robust_df["随机删除比例"].round(4) == 0]
        max_delete_row = robust_df.sort_values(by="随机删除比例", ascending=False).iloc[0]

        if len(base_row) > 0:
            base_acc = float(base_row.iloc[0]["平均准确率"])
        else:
            base_acc = float(robust_df["平均准确率"].iloc[0])

        max_delete_acc = float(max_delete_row["平均准确率"])
        acc_drop = base_acc - max_delete_acc

        if acc_drop <= 0.02:
            robust_conclusion = "检测数据随机缺失后准确率下降很小，模型鲁棒性较强。"
        elif acc_drop <= 0.08:
            robust_conclusion = "检测数据随机缺失后准确率有所下降，但整体仍较稳定。"
        else:
            robust_conclusion = "检测数据随机缺失后准确率下降明显，模型对数据完整性较敏感。"


# ---------- 5.5 参数敏感性 ----------
c_sens_text = "未找到"
gamma_sens_text = "未找到"
joint_sens_text = "未找到"

if c_sens_df is not None and "C参数" in c_sens_df.columns and "平均准确率" in c_sens_df.columns:
    best_c_row = c_sens_df.sort_values(by="平均准确率", ascending=False).iloc[0]
    c_acc_range = c_sens_df["平均准确率"].max() - c_sens_df["平均准确率"].min()

    c_sens_text = (
        f"最优C={best_c_row['C参数']}，"
        f"最高准确率={float(best_c_row['平均准确率']):.4f}，"
        f"准确率波动={c_acc_range:.4f}"
    )

if gamma_sens_df is not None and "gamma参数" in gamma_sens_df.columns and "平均准确率" in gamma_sens_df.columns:
    best_gamma_row = gamma_sens_df.sort_values(by="平均准确率", ascending=False).iloc[0]
    gamma_acc_range = gamma_sens_df["平均准确率"].max() - gamma_sens_df["平均准确率"].min()

    gamma_sens_text = (
        f"最优gamma={best_gamma_row['gamma参数']}，"
        f"最高准确率={float(best_gamma_row['平均准确率']):.4f}，"
        f"准确率波动={gamma_acc_range:.4f}"
    )

if joint_sens_df is not None and "C参数" in joint_sens_df.columns and "gamma参数" in joint_sens_df.columns and "平均准确率" in joint_sens_df.columns:
    best_joint_row = joint_sens_df.sort_values(by="平均准确率", ascending=False).iloc[0]
    stable_count = (joint_sens_df["平均准确率"] >= 0.99).sum()
    total_count = len(joint_sens_df)

    joint_sens_text = (
        f"最优组合C={best_joint_row['C参数']}，"
        f"gamma={best_joint_row['gamma参数']}，"
        f"最高准确率={float(best_joint_row['平均准确率']):.4f}；"
        f"准确率≥0.99的组合有{stable_count}/{total_count}组"
    )


# ---------- 5.6 GBDT特征重要性 ----------
top_feature_text = "未找到"
top20_importance_sum = None

if feature_df is not None and "检测位置编号" in feature_df.columns and "特征重要性" in feature_df.columns:
    feature_df_sorted = feature_df.sort_values(
        by="特征重要性",
        ascending=False
    ).reset_index(drop=True)

    top5 = feature_df_sorted.head(5)

    top_feature_text = "；".join([
        f"位置{int(row['检测位置编号'])}"
        for _, row in top5.iterrows()
    ])

    top20_importance_sum = feature_df_sorted.head(20)["特征重要性"].sum()


# ---------- 5.7 未知工件预测 ----------
unknown_text = "未找到"
unknown_conf_text = "未找到"

if unknown_df is not None and "预测类别" in unknown_df.columns:
    count_series = unknown_df["预测类别"].value_counts()

    unknown_text = "；".join([
        f"{cls}：{cnt}个"
        for cls, cnt in count_series.items()
    ])

    if "最大预测概率" in unknown_df.columns:
        mean_conf = unknown_df["最大预测概率"].mean()
        min_conf = unknown_df["最大预测概率"].min()
        high_count = (unknown_df["最大预测概率"] >= 0.90).sum()
        total_count = len(unknown_df)

        unknown_conf_text = (
            f"未知工件共{total_count}个；"
            f"平均最大预测概率{mean_conf:.4f}；"
            f"最低最大预测概率{min_conf:.4f}；"
            f"高置信度样本{high_count}个"
        )


# ============================================================
# 6. 构造模型评价总结表
# ============================================================
summary_rows = [
    {
        "评价维度": "模型选择依据",
        "关键结果": f"SVM五折平均准确率={fmt_num(svm_cv_acc)}；GBDT五折平均准确率={fmt_num(gbdt_cv_acc)}；最优模型={best_model_name}",
        "评价结论": "SVM平均准确率最高，因此适合作为最终未知工件分类预测模型。",
        "论文用途": "说明最终分类模型为什么选择SVM。"
    },
    {
        "评价维度": "分类准确性",
        "关键结果": f"混淆矩阵总样本数={cm_total}；正确分类数={cm_correct}；误分类数={cm_error}；混淆矩阵准确率={fmt_num(cm_acc)}",
        "评价结论": "混淆矩阵能够直观反映A、B、C三类工件的误分类情况。若非对角线元素较少或为0，说明分类效果较好。",
        "论文用途": "支撑模型分类准确性。"
    },
    {
        "评价维度": "类别区分能力",
        "关键结果": f"{class_auc_text}；Macro-AUC={fmt_num(macro_auc)}；Micro-AUC={fmt_num(micro_auc)}",
        "评价结论": "ROC-AUC值越接近1，说明模型对不同类别工件的区分能力越强。",
        "论文用途": "说明SVM不仅准确率高，而且类别判别能力强。"
    },
    {
        "评价维度": "泛化能力",
        "关键结果": f"SVM五折交叉验证平均准确率={fmt_num(svm_cv_acc)}；标准差={fmt_num(svm_cv_std)}",
        "评价结论": "五折交叉验证结果较高且标准差较小，说明模型在不同训练集和验证集划分下表现稳定，具有较好的泛化能力。",
        "论文用途": "用于问题三中的模型泛化能力评价。"
    },
    {
        "评价维度": "鲁棒性",
        "关键结果": robust_text,
        "评价结论": robust_conclusion,
        "论文用途": "说明模型在部分检测数据缺失情况下仍具有稳定性。"
    },
    {
        "评价维度": "参数敏感性",
        "关键结果": f"C参数：{c_sens_text}；gamma参数：{gamma_sens_text}；联合分析：{joint_sens_text}",
        "评价结论": "若较大范围参数组合下准确率保持较高水平，说明模型对参数扰动不敏感，稳定性较好。",
        "论文用途": "说明SVM模型参数选择的合理性与稳定性。"
    },
    {
        "评价维度": "特征解释能力",
        "关键结果": f"GBDT Top5关键检测位置：{top_feature_text}；Top20重要性总和={fmt_num(top20_importance_sum)}",
        "评价结论": "SVM分类精度高但可解释性较弱，因此使用分类性能接近的GBDT模型辅助分析关键检测位置。",
        "论文用途": "解释哪些检测位置对A、B、C类工件区分贡献较大。"
    },
    {
        "评价维度": "未知工件预测结果",
        "关键结果": f"{unknown_text}；{unknown_conf_text}",
        "评价结论": "未知工件预测类别和预测概率可作为问题二的最终分类结果，最大预测概率可用于衡量预测置信度。",
        "论文用途": "给出未知工件最终分类答案。"
    },
    {
        "评价维度": "模型优点",
        "关键结果": "SVM具有较强的非线性分类能力；在当前数据集上准确率高；混淆矩阵和ROC结果表现良好；对标准化后的高维检测数据适应性较强。",
        "评价结论": "SVM适合处理本题155维检测特征下的多分类问题。",
        "论文用途": "用于模型优点分析。"
    },
    {
        "评价维度": "模型缺点",
        "关键结果": "RBF核SVM可解释性相对较弱；参数C和gamma需要调节；当样本量大幅增加时训练成本可能上升；概率输出依赖概率校准。",
        "评价结论": "单独使用SVM难以直接解释关键检测位置，因此需要GBDT等模型辅助解释。",
        "论文用途": "用于模型缺点与改进方向分析。"
    },
    {
        "评价维度": "工程应用价值",
        "关键结果": "模型可用于未知工件自动分类；GBDT特征重要性可帮助定位关键检测位置；鲁棒性分析可评价数据缺失情况下的模型稳定性。",
        "评价结论": "模型具有较高分类精度、较强稳定性和一定工程应用价值。",
        "论文用途": "用于问题三最终总结。"
    }
]

summary_df = pd.DataFrame(summary_rows)


# ============================================================
# 7. 额外生成 SVM 与 GBDT 分工对比表
# ============================================================
role_df = pd.DataFrame([
    {
        "模型": "SVM",
        "五折平均准确率": fmt_num(svm_cv_acc),
        "主要作用": "最终分类预测",
        "使用特征": "全部155个检测位置",
        "优点": "分类准确率最高，适合处理非线性高维分类问题。",
        "不足": "可解释性较弱，难以直接输出每个检测位置的重要性。",
        "论文中定位": "作为最终未知工件分类模型。"
    },
    {
        "模型": "GBDT",
        "五折平均准确率": fmt_num(gbdt_cv_acc),
        "主要作用": "特征重要性解释",
        "使用特征": "全部155个检测位置",
        "优点": "可以输出特征重要性，便于分析关键检测位置。",
        "不足": "本题中准确率略低于SVM。",
        "论文中定位": "作为辅助解释模型，用于筛选Top20重要检测位置。"
    }
])


# ============================================================
# 8. 保存 Excel 和 CSV
# ============================================================
excel_save_path = os.path.join(table_dir, "模型评价总结表_优化版.xlsx")
csv_save_path = os.path.join(table_dir, "模型评价总结表_优化版.csv")

with pd.ExcelWriter(excel_save_path, engine="openpyxl") as writer:
    summary_df.to_excel(writer, sheet_name="模型评价总结表", index=False)
    role_df.to_excel(writer, sheet_name="SVM与GBDT分工对比", index=False)

summary_df.to_csv(csv_save_path, index=False, encoding="utf-8-sig")


# ============================================================
# 9. 美化 Excel
# ============================================================
wb = load_workbook(excel_save_path)

header_fill = PatternFill("solid", fgColor="1F4E78")
header_font = Font(color="FFFFFF", bold=True, size=11)
body_font = Font(size=10)
thin_border = Border(
    left=Side(style="thin", color="D9E2F3"),
    right=Side(style="thin", color="D9E2F3"),
    top=Side(style="thin", color="D9E2F3"),
    bottom=Side(style="thin", color="D9E2F3")
)

for ws in wb.worksheets:
    ws.freeze_panes = "A2"

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = thin_border

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = body_font
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            cell.border = thin_border

    if ws.title == "模型评价总结表":
        widths = {
            "A": 16,
            "B": 52,
            "C": 56,
            "D": 34
        }
    else:
        widths = {
            "A": 12,
            "B": 18,
            "C": 22,
            "D": 22,
            "E": 42,
            "F": 42,
            "G": 36
        }

    for col, width in widths.items():
        ws.column_dimensions[col].width = width

    for row_idx in range(2, ws.max_row + 1):
        ws.row_dimensions[row_idx].height = 70

    ws.row_dimensions[1].height = 30

wb.save(excel_save_path)


# ============================================================
# 10. 生成更美观的 PNG 表格
# ============================================================

plot_df = summary_df[["评价维度", "关键结果", "评价结论", "论文用途"]].copy()

# 每列换行宽度，可以根据实际效果微调
wrap_widths = {
    "评价维度": 7,
    "关键结果": 30,
    "评价结论": 32,
    "论文用途": 18
}

for col in plot_df.columns:
    plot_df[col] = plot_df[col].apply(lambda x: wrap_chinese_text(x, wrap_widths[col]))

# 计算每一行需要的高度
row_line_counts = []

for _, row in plot_df.iterrows():
    max_lines = max(str(row[col]).count("\n") + 1 for col in plot_df.columns)
    row_line_counts.append(max_lines)

# 根据文字行数动态设置图片高度
# 这样可以避免表格太小，也避免大面积空白
base_height = 1.2
line_height = 0.32
fig_height = base_height + sum([max(2.2, n * line_height) for n in row_line_counts])

fig_width = 18

fig, ax = plt.subplots(figsize=(fig_width, fig_height))
ax.axis("off")

# 标题靠近表格
fig.suptitle(
    "模型评价总结表",
    fontsize=20,
    fontweight="bold",
    y=0.985
)

# 表格铺满主体区域，减少白色空白
table_bbox = [0.01, 0.01, 0.98, 0.93]

table = ax.table(
    cellText=plot_df.values,
    colLabels=plot_df.columns,
    cellLoc="center",
    colLoc="center",
    loc="center",
    bbox=table_bbox,
    colWidths=[0.12, 0.33, 0.36, 0.19]
)

table.auto_set_font_size(False)

# 计算动态行高
header_units = 1.2
body_units = []

for n in row_line_counts:
    body_units.append(max(1.6, n * 0.58))

total_units = header_units + sum(body_units)
available_height = table_bbox[3]

header_height = available_height * header_units / total_units
body_heights = [available_height * u / total_units for u in body_units]

# 设置每个单元格样式和高度
for (row, col), cell in table.get_celld().items():

    cell.set_edgecolor("#D9E2F3")
    cell.set_linewidth(0.8)

    if row == 0:
        cell.set_height(header_height)
        cell.set_facecolor("#1F4E78")
        cell.set_text_props(
            color="white",
            weight="bold",
            fontsize=12,
            va="center",
            ha="center"
        )
    else:
        cell.set_height(body_heights[row - 1])

        if row % 2 == 0:
            cell.set_facecolor("#F3F6FA")
        else:
            cell.set_facecolor("white")

        # 第一列居中，其余列左对齐更易读
        if col == 0:
            cell.set_text_props(
                color="black",
                fontsize=9.5,
                va="center",
                ha="center"
            )
        else:
            cell.set_text_props(
                color="black",
                fontsize=9.2,
                va="center",
                ha="left"
            )

# 调整图像边距，减少空白
plt.subplots_adjust(
    left=0.01,
    right=0.99,
    top=0.94,
    bottom=0.01
)

png_save_path = os.path.join(output_dir, "模型评价总结表_优化版.png")
plt.savefig(png_save_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
plt.show()


# ============================================================
# 11. 额外生成简洁版 PNG，适合放论文正文
# ============================================================
simple_df = summary_df[
    summary_df["评价维度"].isin([
        "模型选择依据",
        "分类准确性",
        "类别区分能力",
        "泛化能力",
        "鲁棒性",
        "参数敏感性",
        "特征解释能力",
        "工程应用价值"
    ])
][["评价维度", "关键结果", "评价结论"]].copy()

simple_wrap_widths = {
    "评价维度": 7,
    "关键结果": 34,
    "评价结论": 36
}

for col in simple_df.columns:
    simple_df[col] = simple_df[col].apply(lambda x: wrap_chinese_text(x, simple_wrap_widths[col]))

simple_row_line_counts = []

for _, row in simple_df.iterrows():
    max_lines = max(str(row[col]).count("\n") + 1 for col in simple_df.columns)
    simple_row_line_counts.append(max_lines)

simple_base_height = 1.2
simple_line_height = 0.34
simple_fig_height = simple_base_height + sum([max(2.1, n * simple_line_height) for n in simple_row_line_counts])

fig, ax = plt.subplots(figsize=(16, simple_fig_height))
ax.axis("off")

fig.suptitle(
    "模型综合评价简表",
    fontsize=20,
    fontweight="bold",
    y=0.985
)

simple_table_bbox = [0.01, 0.01, 0.98, 0.93]

simple_table = ax.table(
    cellText=simple_df.values,
    colLabels=simple_df.columns,
    cellLoc="center",
    colLoc="center",
    loc="center",
    bbox=simple_table_bbox,
    colWidths=[0.16, 0.42, 0.42]
)

simple_table.auto_set_font_size(False)

header_units = 1.2
body_units = [max(1.6, n * 0.60) for n in simple_row_line_counts]
total_units = header_units + sum(body_units)
available_height = simple_table_bbox[3]

header_height = available_height * header_units / total_units
body_heights = [available_height * u / total_units for u in body_units]

for (row, col), cell in simple_table.get_celld().items():

    cell.set_edgecolor("#D9E2F3")
    cell.set_linewidth(0.8)

    if row == 0:
        cell.set_height(header_height)
        cell.set_facecolor("#1F4E78")
        cell.set_text_props(
            color="white",
            weight="bold",
            fontsize=12,
            va="center",
            ha="center"
        )
    else:
        cell.set_height(body_heights[row - 1])

        if row % 2 == 0:
            cell.set_facecolor("#F3F6FA")
        else:
            cell.set_facecolor("white")

        if col == 0:
            cell.set_text_props(
                color="black",
                fontsize=9.8,
                va="center",
                ha="center"
            )
        else:
            cell.set_text_props(
                color="black",
                fontsize=9.4,
                va="center",
                ha="left"
            )

plt.subplots_adjust(
    left=0.01,
    right=0.99,
    top=0.94,
    bottom=0.01
)

simple_png_save_path = os.path.join(output_dir, "模型综合评价简表_优化版.png")
plt.savefig(simple_png_save_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
plt.show()


# ============================================================
# 12. 输出结果
# ============================================================
print("\n模型评价总结表已生成：")
print(excel_save_path)
print(csv_save_path)
print(png_save_path)
print(simple_png_save_path)

print("\n模型评价总结表预览：")
print(summary_df)