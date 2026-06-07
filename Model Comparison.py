# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier

# ===============================
# 1. 设置中文字体，防止中文乱码
# ===============================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===============================
# 2. 设置 Excel 文件路径
# ===============================
file_path = r"SpecData.xlsx"

# 如果 Excel 不在当前代码文件夹下，请使用完整路径，例如：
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

        # 转换为数值型
        feature_data = feature_data.apply(pd.to_numeric, errors="coerce")

        # 缺失值处理：用当前列均值填充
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
    # 6. 定义五折交叉验证
    # ===============================
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # ===============================
    # 7. 定义模型
    # 注意：
    # LDA、KNN、SVM 对数据尺度敏感，因此加入标准化
    # GBDT 是树模型，不强制标准化
    # ===============================
    models = {
        "LDA": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearDiscriminantAnalysis())
        ]),

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ]),

        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                C=2.0,
                gamma=0.01,
                probability=True,
                random_state=42
            ))
        ]),

        "GBDT": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )
    }

    # ===============================
    # 8. 五折交叉验证并记录结果
    # ===============================
    result_list = []
    fold_result_dict = {}

    for model_name, model in models.items():

        scores = cross_val_score(
            model,
            X,
            y,
            cv=cv,
            scoring="accuracy"
        )

        fold_result_dict[model_name] = scores

        result = {
            "模型名称": model_name,
            "第1折准确率": scores[0],
            "第2折准确率": scores[1],
            "第3折准确率": scores[2],
            "第4折准确率": scores[3],
            "第5折准确率": scores[4],
            "平均准确率": scores.mean(),
            "准确率标准差": scores.std()
        }

        result_list.append(result)

        print(f"\n{model_name} 五折交叉验证结果：")
        print("每折准确率：", scores)
        print("平均准确率：", scores.mean())
        print("准确率标准差：", scores.std())

    # ===============================
    # 9. 生成模型比较表
    # ===============================
    result_df = pd.DataFrame(result_list)

    # 按平均准确率从高到低排序
    result_df = result_df.sort_values(by="平均准确率", ascending=False)

    print("\n模型比较表：")
    print(result_df)

    # ===============================
    # 10. 保存模型比较表
    # ===============================
    excel_save_path = os.path.join(table_dir, "模型比较表_五折交叉验证.xlsx")
    csv_save_path = os.path.join(table_dir, "模型比较表_五折交叉验证.csv")

    result_df.to_excel(excel_save_path, index=False)
    result_df.to_csv(csv_save_path, index=False, encoding="utf-8-sig")

    print("\n模型比较表已保存：")
    print(excel_save_path)
    print(csv_save_path)

    # ===============================
    # 11. 绘制模型平均准确率比较柱状图
    # ===============================
    plt.figure(figsize=(9, 6))

    bars = plt.bar(
        result_df["模型名称"],
        result_df["平均准确率"],
        width=0.55
    )

    plt.title("LDA、KNN、SVM、GBDT模型五折交叉验证准确率比较", fontsize=15)
    plt.xlabel("分类模型", fontsize=13)
    plt.ylabel("平均准确率", fontsize=13)

    plt.ylim(0, 1.05)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    # 在柱子上标注准确率
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.01,
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontsize=12
        )

    plt.tight_layout()

    bar_save_path = os.path.join(output_dir, "模型平均准确率比较图.png")
    plt.savefig(bar_save_path, dpi=300)
    plt.show()

    print("\n模型平均准确率比较图已保存：")
    print(bar_save_path)

    # ===============================
    # 12. 绘制五折准确率折线图
    # ===============================
    plt.figure(figsize=(10, 6))

    fold_numbers = [1, 2, 3, 4, 5]

    for model_name, scores in fold_result_dict.items():
        plt.plot(
            fold_numbers,
            scores,
            marker="o",
            linewidth=2,
            label=model_name
        )

    plt.title("四种模型五折交叉验证准确率变化图", fontsize=15)
    plt.xlabel("交叉验证折数", fontsize=13)
    plt.ylabel("准确率", fontsize=13)

    plt.xticks(fold_numbers)
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=12)

    plt.tight_layout()

    line_save_path = os.path.join(output_dir, "模型五折准确率变化图.png")
    plt.savefig(line_save_path, dpi=300)
    plt.show()

    print("\n模型五折准确率变化图已保存：")
    print(line_save_path)

except FileNotFoundError:
    print("错误：未找到 Excel 文件，请检查 file_path 是否正确。")

except ValueError as e:
    print("错误：sheet 名称可能不一致。")
    print("请检查 Excel 中是否存在以下工作表：A类工件、B类工件、C类工件")
    print("具体错误信息：", e)

except Exception as e:
    print("程序运行出错：")
    print(e)