# -*- coding: utf-8 -*-

import pandas as pd
import matplotlib.pyplot as plt
import os

# ===============================
# 1. 设置中文字体，防止中文乱码
# ===============================
plt.rcParams['font.sans-serif'] = ['SimHei']      # 显示中文
plt.rcParams['axes.unicode_minus'] = False        # 正常显示负号

# ===============================
# 2. 设置 Excel 文件路径
# ===============================
file_path = r"SpecData.xlsx"

# 如果你的 Excel 不在当前代码文件夹下，请写完整路径，例如：
# file_path = r"C:\Users\windows 11\Desktop\SpecData.xlsx"

# ===============================
# 3. 设置输出文件夹
# ===============================
output_dir = "结果图"
os.makedirs(output_dir, exist_ok=True)

table_dir = "结果表"
os.makedirs(table_dir, exist_ok=True)

# ===============================
# 4. 设置三个类别对应的 sheet 名称
# ===============================
sheet_info = {
    "A类工件": "A类",
    "B类工件": "B类",
    "C类工件": "C类"
}

# ===============================
# 5. 读取数据并计算均值曲线
# ===============================
mean_data = {}

try:
    excel_file = pd.ExcelFile(file_path)
    print("Excel 中的工作表名称：")
    print(excel_file.sheet_names)

    for sheet_name, class_label in sheet_info.items():

        # 读取当前类别的数据
        df = pd.read_excel(file_path, sheet_name=sheet_name)

        # 第一列一般是工件编号，后面 155 列是检测数据
        feature_data = df.iloc[:, 1:]

        # 转换为数值型，避免 Excel 中存在文本导致计算错误
        feature_data = feature_data.apply(pd.to_numeric, errors="coerce")

        # 计算每个检测位置的平均值
        mean_values = feature_data.mean(axis=0)

        mean_data[class_label] = mean_values

        print(f"{class_label} 数据读取完成，样本数：{df.shape[0]}，检测位置数：{feature_data.shape[1]}")

    # ===============================
    # 6. 整理均值结果表
    # ===============================
    mean_df = pd.DataFrame(mean_data)

    # 将检测位置改成 1 到 155，方便作图和论文描述
    mean_df.insert(0, "检测位置", range(1, len(mean_df) + 1))

    # 保存均值数据表
    mean_table_path = os.path.join(table_dir, "三类工件均值曲线数据表.xlsx")
    mean_csv_path = os.path.join(table_dir, "三类工件均值曲线数据表.csv")

    mean_df.to_excel(mean_table_path, index=False)
    mean_df.to_csv(mean_csv_path, index=False, encoding="utf-8-sig")

    print("\n三类工件均值曲线数据表前10行：")
    print(mean_df.head(10))

    # ===============================
    # 7. 绘制三类工件均值曲线
    # ===============================
    plt.figure(figsize=(12, 6))

    x = mean_df["检测位置"]

    plt.plot(x, mean_df["A类"], marker='o', markersize=3, linewidth=1.8, label="A类工件")
    plt.plot(x, mean_df["B类"], marker='s', markersize=3, linewidth=1.8, label="B类工件")
    plt.plot(x, mean_df["C类"], marker='^', markersize=3, linewidth=1.8, label="C类工件")

    plt.title("A、B、C 三类工件在155个检测位置上的均值曲线", fontsize=16)
    plt.xlabel("检测位置", fontsize=13)
    plt.ylabel("平均检测值", fontsize=13)

    plt.legend(fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()

    # ===============================
    # 8. 保存图片
    # ===============================
    save_path = os.path.join(output_dir, "三类工件均值曲线.png")
    plt.savefig(save_path, dpi=300)

    plt.show()

    print("\n三类工件均值曲线已保存：")
    print(save_path)

    print("\n均值曲线数据表已保存：")
    print(mean_table_path)
    print(mean_csv_path)

except FileNotFoundError:
    print("错误：未找到 Excel 文件，请检查 file_path 是否正确。")

except ValueError as e:
    print("错误：sheet 名称可能不一致。")
    print("请检查 Excel 中是否存在以下工作表：A类工件、B类工件、C类工件")
    print("具体错误信息：", e)

except Exception as e:
    print("程序运行出错：")
    print(e)