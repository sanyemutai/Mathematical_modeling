# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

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
table_dir = "结果表"

os.makedirs(output_dir, exist_ok=True)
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

try:
    excel_file = pd.ExcelFile(file_path)
    print("Excel 中的工作表名称：")
    print(excel_file.sheet_names)

    for sheet_name, class_label in sheet_info.items():

        df = pd.read_excel(file_path, sheet_name=sheet_name)

        # 第一列为工件编号，后面 155 列为检测数据
        feature_data = df.iloc[:, 1:]

        # 转换为数值型，防止 Excel 中存在文本格式
        feature_data = feature_data.apply(pd.to_numeric, errors="coerce")

        # 缺失值处理：用每一列均值填充
        feature_data = feature_data.fillna(feature_data.mean())

        all_data_list.append(feature_data)
        all_label_list.extend([class_label] * df.shape[0])

        print(f"{class_label} 数据读取完成：样本数 = {df.shape[0]}，特征数 = {feature_data.shape[1]}")

    # 合并数据
    X = pd.concat(all_data_list, axis=0, ignore_index=True)
    y = np.array(all_label_list)

    print("\n合并后数据规模：")
    print("总样本数：", X.shape[0])
    print("特征数量：", X.shape[1])

    # ===============================
    # 6. 建立 GBDT 模型
    # ===============================
    gbdt_model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )

    # ===============================
    # 7. 五折交叉验证，查看 GBDT 稳定性
    # ===============================
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scores = cross_val_score(
        gbdt_model,
        X,
        y,
        cv=cv,
        scoring="accuracy"
    )

    print("\nGBDT 五折交叉验证准确率：")
    print(scores)
    print(f"平均准确率：{scores.mean():.4f}")
    print(f"准确率标准差：{scores.std():.4f}")

    # ===============================
    # 8. 使用全部已知样本训练 GBDT
    # 用于计算最终特征重要性
    # ===============================
    gbdt_model.fit(X, y)

    importances = gbdt_model.feature_importances_

    # ===============================
    # 9. 整理全部特征重要性表
    # ===============================
    feature_names = X.columns.tolist()

    importance_df = pd.DataFrame({
        "检测位置原始列名": feature_names,
        "检测位置编号": range(1, len(feature_names) + 1),
        "特征重要性": importances
    })

    # 按特征重要性降序排序
    importance_df = importance_df.sort_values(
        by="特征重要性",
        ascending=False
    ).reset_index(drop=True)

    # 增加排名
    importance_df.insert(0, "重要性排名", range(1, len(importance_df) + 1))

    # 增加百分比形式
    importance_df["特征重要性占比"] = importance_df["特征重要性"] / importance_df["特征重要性"].sum()
    importance_df["特征重要性占比"] = importance_df["特征重要性占比"].apply(lambda x: f"{x * 100:.4f}%")

    print("\nGBDT Top20 重要检测位置：")
    print(importance_df.head(20))

    # ===============================
    # 10. 提取 Top20 特征
    # ===============================
    top20_df = importance_df.head(20).copy()

    # 为了横向柱状图从上到下显示第1名到第20名，需要反转顺序
    top20_plot_df = top20_df.iloc[::-1]

    # ===============================
    # 11. 保存特征重要性表
    # ===============================
    all_importance_path = os.path.join(table_dir, "GBDT_全部特征重要性表.xlsx")
    top20_importance_path = os.path.join(table_dir, "GBDT_Top20特征重要性表.xlsx")

    importance_df.to_excel(all_importance_path, index=False)
    top20_df.to_excel(top20_importance_path, index=False)

    importance_df.to_csv(
        os.path.join(table_dir, "GBDT_全部特征重要性表.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    top20_df.to_csv(
        os.path.join(table_dir, "GBDT_Top20特征重要性表.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    # ===============================
    # 12. 绘制 Top20 特征重要性横向柱状图
    # ===============================
    plt.figure(figsize=(10, 8))

    y_labels = [
        f"位置{int(pos)}"
        for pos in top20_plot_df["检测位置编号"]
    ]

    bars = plt.barh(
        y_labels,
        top20_plot_df["特征重要性"]
    )

    plt.title("GBDT Top20 重要检测位置特征重要性图", fontsize=16)
    plt.xlabel("特征重要性", fontsize=13)
    plt.ylabel("检测位置", fontsize=13)

    plt.grid(axis="x", linestyle="--", alpha=0.5)

    # 在柱子右侧标注数值
    for bar in bars:
        width = bar.get_width()
        plt.text(
            width,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.4f}",
            va="center",
            ha="left",
            fontsize=10
        )

    plt.tight_layout()

    top20_fig_path = os.path.join(output_dir, "GBDT_Top20特征重要性图.png")
    plt.savefig(top20_fig_path, dpi=300)
    plt.show()

    # ===============================
    # 13. 额外绘制全部 155 个检测位置的重要性曲线
    # ===============================
    position_importance_df = importance_df.sort_values(
        by="检测位置编号",
        ascending=True
    )

    plt.figure(figsize=(12, 6))

    plt.plot(
        position_importance_df["检测位置编号"],
        position_importance_df["特征重要性"],
        marker="o",
        markersize=3,
        linewidth=1.5
    )

    plt.title("GBDT 全部检测位置特征重要性分布图", fontsize=16)
    plt.xlabel("检测位置编号", fontsize=13)
    plt.ylabel("特征重要性", fontsize=13)

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    all_fig_path = os.path.join(output_dir, "GBDT_全部检测位置特征重要性分布图.png")
    plt.savefig(all_fig_path, dpi=300)
    plt.show()

    # ===============================
    # 14. 输出保存路径
    # ===============================
    print("\nGBDT 特征重要性结果已保存：")
    print(top20_fig_path)
    print(all_fig_path)
    print(top20_importance_path)
    print(all_importance_path)

except FileNotFoundError:
    print("错误：未找到 Excel 文件，请检查 file_path 是否正确。")

except ValueError as e:
    print("错误：sheet 名称可能不一致。")
    print("请检查 Excel 中是否存在以下工作表：A类工件、B类工件、C类工件")
    print("具体错误信息：", e)

except Exception as e:
    print("程序运行出错：")
    print(e)