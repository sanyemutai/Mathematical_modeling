# -*- coding: utf-8 -*-

import pandas as pd
import matplotlib.pyplot as plt
import os

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ===============================
# 1. 设置中文字体，防止中文乱码
# ===============================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===============================
# 2. 设置 Excel 文件路径
# ===============================
file_path = r"SpecData.xlsx"

# 如果 Excel 不在当前代码文件夹下，请写完整路径，例如：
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
# 5. 读取并合并 A、B、C 三类数据
# ===============================
all_data_list = []
all_label_list = []
all_id_list = []

try:
    excel_file = pd.ExcelFile(file_path)
    print("Excel 中的工作表名称：")
    print(excel_file.sheet_names)

    for sheet_name, class_label in sheet_info.items():

        # 读取当前 sheet
        df = pd.read_excel(file_path, sheet_name=sheet_name)

        # 第一列为工件编号
        ids = df.iloc[:, 0]

        # 后 155 列为检测数据
        feature_data = df.iloc[:, 1:]

        # 转换为数值型
        feature_data = feature_data.apply(pd.to_numeric, errors="coerce")

        # 缺失值处理：用当前列均值填充
        feature_data = feature_data.fillna(feature_data.mean())

        all_data_list.append(feature_data)
        all_label_list.extend([class_label] * df.shape[0])
        all_id_list.extend(ids.tolist())

        print(f"{class_label} 数据读取完成：样本数 = {df.shape[0]}，特征数 = {feature_data.shape[1]}")

    # 合并所有类别数据
    X = pd.concat(all_data_list, axis=0, ignore_index=True)
    y = pd.Series(all_label_list, name="工件类别")
    ids = pd.Series(all_id_list, name="工件编号")

    print("\n合并后数据规模：")
    print("样本数量：", X.shape[0])
    print("特征数量：", X.shape[1])

    # ===============================
    # 6. 数据标准化
    # ===============================
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ===============================
    # 7. PCA 降维到二维
    # ===============================
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    explained_var = pca.explained_variance_ratio_

    print("\nPCA 方差解释率：")
    print(f"第一主成分 PC1：{explained_var[0] * 100:.2f}%")
    print(f"第二主成分 PC2：{explained_var[1] * 100:.2f}%")
    print(f"累计解释率：{explained_var.sum() * 100:.2f}%")

    # ===============================
    # 8. 保存 PCA 降维结果表
    # ===============================
    pca_result = pd.DataFrame({
        "工件编号": ids,
        "工件类别": y,
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1]
    })

    pca_table_path = os.path.join(table_dir, "PCA二维降维结果表.xlsx")
    pca_csv_path = os.path.join(table_dir, "PCA二维降维结果表.csv")

    pca_result.to_excel(pca_table_path, index=False)
    pca_result.to_csv(pca_csv_path, index=False, encoding="utf-8-sig")

    # 保存方差解释率
    variance_df = pd.DataFrame({
        "主成分": ["PC1", "PC2", "累计"],
        "方差解释率": [
            explained_var[0],
            explained_var[1],
            explained_var.sum()
        ],
        "百分比": [
            f"{explained_var[0] * 100:.2f}%",
            f"{explained_var[1] * 100:.2f}%",
            f"{explained_var.sum() * 100:.2f}%"
        ]
    })

    variance_path = os.path.join(table_dir, "PCA方差解释率表.xlsx")
    variance_df.to_excel(variance_path, index=False)

    # ===============================
    # 9. 绘制 PCA 二维散点图
    # ===============================
    plt.figure(figsize=(9, 7))

    markers = {
        "A类": "o",
        "B类": "s",
        "C类": "^"
    }

    for class_label in ["A类", "B类", "C类"]:
        subset = pca_result[pca_result["工件类别"] == class_label]

        plt.scatter(
            subset["PC1"],
            subset["PC2"],
            label=f"{class_label}工件",
            marker=markers[class_label],
            s=65,
            alpha=0.8,
            edgecolors="black"
        )

    plt.title("A、B、C 三类工件 PCA 二维散点图", fontsize=16)
    plt.xlabel(f"第一主成分 PC1（解释率：{explained_var[0] * 100:.2f}%）", fontsize=13)
    plt.ylabel(f"第二主成分 PC2（解释率：{explained_var[1] * 100:.2f}%）", fontsize=13)

    plt.legend(fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()

    # ===============================
    # 10. 保存图片
    # ===============================
    save_path = os.path.join(output_dir, "PCA二维散点图.png")
    plt.savefig(save_path, dpi=300)

    plt.show()

    print("\nPCA 二维散点图已保存：")
    print(save_path)

    print("\nPCA 降维结果表已保存：")
    print(pca_table_path)
    print(pca_csv_path)

    print("\nPCA 方差解释率表已保存：")
    print(variance_path)

except FileNotFoundError:
    print("错误：未找到 Excel 文件，请检查 file_path 是否正确。")

except ValueError as e:
    print("错误：sheet 名称可能不一致。")
    print("请检查 Excel 中是否存在以下工作表：A类工件、B类工件、C类工件")
    print("具体错误信息：", e)

except Exception as e:
    print("程序运行出错：")
    print(e)