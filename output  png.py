# -*- coding: utf-8 -*-

import os
import math
import pandas as pd
import matplotlib.pyplot as plt
import textwrap

# ===============================
# 1. 设置中文字体，防止中文乱码
# ===============================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===============================
# 2. 文件路径设置
# ===============================
# 你的预测结果表路径
excel_path = r"结果表\SVM未知工件预测结果表.xlsx"

# 如果你想读 csv，也可以改成：
# excel_path = r"结果表\SVM未知工件预测结果表.csv"

# 输出图片文件夹
output_dir = "结果图"
os.makedirs(output_dir, exist_ok=True)


# ===============================
# 3. 工具函数：自动换行
# ===============================
def wrap_text(text, width=10):
    """
    让单元格文字自动换行，避免太长时挤在一起。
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


# ===============================
# 4. 读取预测结果表
# ===============================
try:
    if excel_path.lower().endswith(".xlsx"):
        df = pd.read_excel(excel_path)
    elif excel_path.lower().endswith(".csv"):
        df = pd.read_csv(excel_path, encoding="utf-8-sig")
    else:
        raise ValueError("文件格式不支持，请使用 .xlsx 或 .csv 文件。")

    print("成功读取预测结果表：")
    print(df.head())

except FileNotFoundError:
    print("错误：未找到预测结果表，请检查 excel_path 是否正确。")
    raise

except Exception as e:
    print("读取文件失败：", e)
    raise


# ===============================
# 5. 可选：格式美化
# 概率类字段统一保留4位小数
# ===============================
prob_cols = ["A类概率", "B类概率", "C类概率", "最大预测概率"]

for col in prob_cols:
    if col in df.columns:
        df[col] = df[col].apply(lambda x: round(float(x), 4) if pd.notna(x) else x)

# 如果没有“置信度判断”，但有“最大预测概率”，可自动补一列
if "置信度判断" not in df.columns and "最大预测概率" in df.columns:
    def confidence_level(prob):
        if prob >= 0.90:
            return "高置信度"
        elif prob >= 0.70:
            return "中等置信度"
        else:
            return "低置信度"

    df["置信度判断"] = df["最大预测概率"].apply(confidence_level)


# ===============================
# 6. 将DataFrame渲染为PNG表格
# 支持自动分页
# ===============================
def dataframe_to_png_pages(
    dataframe,
    output_dir,
    base_filename="SVM未知工件预测结果表",
    rows_per_page=12
):
    """
    将 DataFrame 分页保存为 PNG 表格图片。
    rows_per_page: 每页显示多少行，可自行调节。
    """

    total_rows = len(dataframe)
    total_pages = math.ceil(total_rows / rows_per_page)

    saved_paths = []

    for page in range(total_pages):
        start_idx = page * rows_per_page
        end_idx = min((page + 1) * rows_per_page, total_rows)

        page_df = dataframe.iloc[start_idx:end_idx].copy()

        # 为了图片显示效果，对字符串进行换行
        display_df = page_df.copy()

        # 每列可设置不同换行宽度
        wrap_width_map = {
            "工件编号": 10,
            "预测类别": 6,
            "A类概率": 10,
            "B类概率": 10,
            "C类概率": 10,
            "最大预测概率": 10,
            "置信度判断": 8
        }

        for col in display_df.columns:
            width = wrap_width_map.get(col, 10)
            display_df[col] = display_df[col].apply(lambda x: wrap_text(x, width))

        # 统计每一行需要多少行文本
        row_line_counts = []
        for _, row in display_df.iterrows():
            max_lines = max(str(row[col]).count("\n") + 1 for col in display_df.columns)
            row_line_counts.append(max_lines)

        # 动态调整画布高度
        base_height = 1.2
        per_row_height = 0.55
        fig_height = base_height + sum(max(1.2, n * per_row_height) for n in row_line_counts)

        # 根据列数决定宽度
        fig_width = max(12, len(display_df.columns) * 2.1)

        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        ax.axis("off")

        title_text = "SVM未知工件预测结果表"
        if total_pages > 1:
            title_text += f"（第{page + 1}页，共{total_pages}页）"

        fig.suptitle(
            title_text,
            fontsize=18,
            fontweight="bold",
            y=0.985
        )

        # 表格区域尽量铺满
        table_bbox = [0.01, 0.01, 0.98, 0.92]

        # 可根据你的列进行列宽比例调节
        col_widths = []
        for col in display_df.columns:
            if col == "工件编号":
                col_widths.append(0.16)
            elif col == "预测类别":
                col_widths.append(0.12)
            elif col in ["A类概率", "B类概率", "C类概率"]:
                col_widths.append(0.12)
            elif col == "最大预测概率":
                col_widths.append(0.14)
            elif col == "置信度判断":
                col_widths.append(0.14)
            else:
                col_widths.append(0.14)

        # 归一化列宽
        total_width = sum(col_widths)
        col_widths = [w / total_width for w in col_widths]

        table = ax.table(
            cellText=display_df.values,
            colLabels=display_df.columns,
            cellLoc="center",
            colLoc="center",
            loc="center",
            bbox=table_bbox,
            colWidths=col_widths
        )

        table.auto_set_font_size(False)

        # 计算动态行高
        header_units = 1.2
        body_units = [max(1.2, n * 0.7) for n in row_line_counts]
        total_units = header_units + sum(body_units)
        available_height = table_bbox[3]

        header_height = available_height * header_units / total_units
        body_heights = [available_height * u / total_units for u in body_units]

        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor("#D9E2F3")
            cell.set_linewidth(0.8)

            if row == 0:
                cell.set_height(header_height)
                cell.set_facecolor("#1F4E78")
                cell.set_text_props(
                    color="white",
                    weight="bold",
                    fontsize=11,
                    va="center",
                    ha="center"
                )
            else:
                cell.set_height(body_heights[row - 1])

                if row % 2 == 0:
                    cell.set_facecolor("#F3F6FA")
                else:
                    cell.set_facecolor("white")

                cell.set_text_props(
                    color="black",
                    fontsize=10,
                    va="center",
                    ha="center"
                )

        plt.subplots_adjust(
            left=0.01,
            right=0.99,
            top=0.94,
            bottom=0.01
        )

        # 保存文件
        if total_pages == 1:
            save_path = os.path.join(output_dir, f"{base_filename}.png")
        else:
            save_path = os.path.join(output_dir, f"{base_filename}_第{page + 1}页.png")

        plt.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
        plt.close()

        saved_paths.append(save_path)
        print(f"已保存：{save_path}")

    return saved_paths


# ===============================
# 7. 调用函数生成 PNG
# ===============================
saved_files = dataframe_to_png_pages(
    dataframe=df,
    output_dir=output_dir,
    base_filename="SVM未知工件预测结果表",
    rows_per_page=12   # 你可以改成 10、12、15
)

print("\n全部PNG图片生成完成：")
for f in saved_files:
    print(f)