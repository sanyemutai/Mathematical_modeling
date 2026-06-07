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
# 2. 修改为你的数据文件路径
# ===============================
file_path = r"SpecData.xlsx"

# 如果你的 Excel 不在当前代码文件夹下，请写完整路径，例如：
# file_path = r"C:\Users\windows 11\Desktop\SpecData.xlsx"

# ===============================
# 3. 设置三个已知类别工作表名称
# ===============================
sheet_names = {
    "A类工件": "A类",
    "B类工件": "B类",
    "C类工件": "C类"
}

# ===============================
# 4. 读取数据并统计样本数量
# ===============================
class_counts = {}

try:
    excel_file = pd.ExcelFile(file_path)
    print("Excel 中的工作表名称：")
    print(excel_file.sheet_names)

    for sheet_name, class_label in sheet_names.items():
        data = pd.read_excel(file_path, sheet_name=sheet_name)

        # 每一行代表一个工件样本
        sample_count = data.shape[0]

        class_counts[class_label] = sample_count

    print("\n三类工件样本数量统计：")
    for class_label, count in class_counts.items():
        print(f"{class_label}: {count} 个样本")

except FileNotFoundError:
    print("错误：未找到 Excel 文件，请检查 file_path 是否正确。")
    exit()

except ValueError as e:
    print("错误：工作表名称可能不一致。")
    print("请检查 Excel 中的 sheet 名称是否为：A类工件、B类工件、C类工件")
    print("具体错误信息：", e)
    exit()

# ===============================
# 5. 绘制类别分布柱状图
# ===============================
labels = list(class_counts.keys())
counts = list(class_counts.values())

plt.figure(figsize=(8, 6))

bars = plt.bar(labels, counts, width=0.55)

plt.title("A、B、C 三类工件样本数量分布图", fontsize=16)
plt.xlabel("工件类别", fontsize=13)
plt.ylabel("样本数量", fontsize=13)

# 在柱子上方标出具体数量
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        str(int(height)),
        ha='center',
        va='bottom',
        fontsize=12
    )

plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()

# ===============================
# 6. 保存图片
# ===============================
output_dir = "结果图"
os.makedirs(output_dir, exist_ok=True)

save_path = os.path.join(output_dir, "类别分布图.png")
plt.savefig(save_path, dpi=300)

plt.show()

print(f"\n类别分布图已保存到：{save_path}")