# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC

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

try:
    # ===============================
    # 5. 读取并合并 A、B、C 三类数据
    # ===============================
    excel_file = pd.ExcelFile(file_path)

    print("Excel 中的工作表名称：")
    print(excel_file.sheet_names)

    all_data_list = []
    all_label_list = []

    for sheet_name, class_label in sheet_info.items():

        df = pd.read_excel(file_path, sheet_name=sheet_name)

        # 第一列为工件编号，后面 155 列为检测数据
        feature_data = df.iloc[:, 1:]

        # 转换为数值型
        feature_data = feature_data.apply(pd.to_numeric, errors="coerce")

        all_data_list.append(feature_data)
        all_label_list.extend([class_label] * df.shape[0])

        print(f"{class_label} 数据读取完成：样本数 = {df.shape[0]}，特征数 = {feature_data.shape[1]}")

    X = pd.concat(all_data_list, axis=0, ignore_index=True)
    y = np.array(all_label_list)

    print("\n合并后数据规模：")
    print("总样本数：", X.shape[0])
    print("特征数量：", X.shape[1])

    # ===============================
    # 6. 设置五折交叉验证
    # ===============================
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # ===============================
    # 7. 定义一个计算 SVM 准确率的函数
    # ===============================
    def evaluate_svm(C=1.0, gamma="scale", kernel="rbf"):
        """
        使用五折交叉验证计算 SVM 平均准确率和标准差
        """

        svm_model = Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            ("svm", SVC(
                kernel=kernel,
                C=C,
                gamma=gamma,
                probability=False,
                random_state=42
            ))
        ])

        scores = cross_val_score(
            svm_model,
            X,
            y,
            cv=cv,
            scoring="accuracy"
        )

        return scores.mean(), scores.std(), scores

    # ==================================================
    # 8. C 参数敏感性分析
    # 固定 gamma = scale，观察 C 变化对准确率的影响
    # ==================================================
    C_values = [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 50, 100]

    C_result_list = []

    print("\n" + "=" * 60)
    print("开始进行 C 参数敏感性分析")
    print("=" * 60)

    for C in C_values:

        mean_acc, std_acc, scores = evaluate_svm(
            C=C,
            gamma="scale",
            kernel="rbf"
        )

        C_result_list.append({
            "C参数": C,
            "第1折准确率": scores[0],
            "第2折准确率": scores[1],
            "第3折准确率": scores[2],
            "第4折准确率": scores[3],
            "第5折准确率": scores[4],
            "平均准确率": mean_acc,
            "准确率标准差": std_acc
        })

        print(f"C = {C:<6} 五折准确率 = {np.round(scores, 4)} 平均准确率 = {mean_acc:.4f}")

    C_result_df = pd.DataFrame(C_result_list)

    C_table_path = os.path.join(table_dir, "SVM_C参数敏感性分析表.xlsx")
    C_result_df.to_excel(C_table_path, index=False)

    # 绘制 C 参数敏感性分析图
    plt.figure(figsize=(9, 6))

    plt.errorbar(
        C_result_df["C参数"],
        C_result_df["平均准确率"],
        yerr=C_result_df["准确率标准差"],
        marker="o",
        linewidth=2,
        capsize=5
    )

    plt.xscale("log")
    plt.title("SVM模型C参数敏感性分析图", fontsize=16)
    plt.xlabel("惩罚参数 C（对数坐标）", fontsize=13)
    plt.ylabel("五折交叉验证平均准确率", fontsize=13)
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.5)

    for i in range(len(C_result_df)):
        plt.text(
            C_result_df["C参数"].iloc[i],
            C_result_df["平均准确率"].iloc[i] + 0.015,
            f"{C_result_df['平均准确率'].iloc[i]:.4f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.tight_layout()

    C_fig_path = os.path.join(output_dir, "SVM_C参数敏感性分析图.png")
    plt.savefig(C_fig_path, dpi=300)
    plt.show()

    # ==================================================
    # 9. gamma 参数敏感性分析
    # 固定 C = 1，观察 gamma 变化对准确率的影响
    # ==================================================
    gamma_values = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1]

    gamma_result_list = []

    print("\n" + "=" * 60)
    print("开始进行 gamma 参数敏感性分析")
    print("=" * 60)

    for gamma in gamma_values:

        mean_acc, std_acc, scores = evaluate_svm(
            C=1.0,
            gamma=gamma,
            kernel="rbf"
        )

        gamma_result_list.append({
            "gamma参数": gamma,
            "第1折准确率": scores[0],
            "第2折准确率": scores[1],
            "第3折准确率": scores[2],
            "第4折准确率": scores[3],
            "第5折准确率": scores[4],
            "平均准确率": mean_acc,
            "准确率标准差": std_acc
        })

        print(f"gamma = {gamma:<8} 五折准确率 = {np.round(scores, 4)} 平均准确率 = {mean_acc:.4f}")

    gamma_result_df = pd.DataFrame(gamma_result_list)

    gamma_table_path = os.path.join(table_dir, "SVM_gamma参数敏感性分析表.xlsx")
    gamma_result_df.to_excel(gamma_table_path, index=False)

    # 绘制 gamma 参数敏感性分析图
    plt.figure(figsize=(9, 6))

    plt.errorbar(
        gamma_result_df["gamma参数"],
        gamma_result_df["平均准确率"],
        yerr=gamma_result_df["准确率标准差"],
        marker="o",
        linewidth=2,
        capsize=5
    )

    plt.xscale("log")
    plt.title("SVM模型gamma参数敏感性分析图", fontsize=16)
    plt.xlabel("核函数参数 gamma（对数坐标）", fontsize=13)
    plt.ylabel("五折交叉验证平均准确率", fontsize=13)
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.5)

    for i in range(len(gamma_result_df)):
        plt.text(
            gamma_result_df["gamma参数"].iloc[i],
            gamma_result_df["平均准确率"].iloc[i] + 0.015,
            f"{gamma_result_df['平均准确率'].iloc[i]:.4f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.tight_layout()

    gamma_fig_path = os.path.join(output_dir, "SVM_gamma参数敏感性分析图.png")
    plt.savefig(gamma_fig_path, dpi=300)
    plt.show()

    # ==================================================
    # 10. C-gamma 联合敏感性分析
    # 生成二维热力图
    # ==================================================
    C_grid = [0.1, 0.5, 1, 2, 5, 10, 50]
    gamma_grid = [0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5]

    heatmap_result = np.zeros((len(gamma_grid), len(C_grid)))
    joint_result_list = []

    print("\n" + "=" * 60)
    print("开始进行 C-gamma 联合敏感性分析")
    print("=" * 60)

    for i, gamma in enumerate(gamma_grid):
        for j, C in enumerate(C_grid):

            mean_acc, std_acc, scores = evaluate_svm(
                C=C,
                gamma=gamma,
                kernel="rbf"
            )

            heatmap_result[i, j] = mean_acc

            joint_result_list.append({
                "C参数": C,
                "gamma参数": gamma,
                "第1折准确率": scores[0],
                "第2折准确率": scores[1],
                "第3折准确率": scores[2],
                "第4折准确率": scores[3],
                "第5折准确率": scores[4],
                "平均准确率": mean_acc,
                "准确率标准差": std_acc
            })

            print(f"C = {C:<6} gamma = {gamma:<8} 平均准确率 = {mean_acc:.4f}")

    joint_result_df = pd.DataFrame(joint_result_list)

    joint_table_path = os.path.join(table_dir, "SVM_C_gamma联合敏感性分析表.xlsx")
    joint_result_df.to_excel(joint_table_path, index=False)

    # 保存热力图矩阵表
    heatmap_df = pd.DataFrame(
        heatmap_result,
        index=[f"gamma={g}" for g in gamma_grid],
        columns=[f"C={c}" for c in C_grid]
    )

    heatmap_table_path = os.path.join(table_dir, "SVM_C_gamma联合敏感性热力图矩阵.xlsx")
    heatmap_df.to_excel(heatmap_table_path)

    # 绘制 C-gamma 热力图
    plt.figure(figsize=(10, 7))

    im = plt.imshow(
        heatmap_result,
        interpolation="nearest",
        aspect="auto"
    )

    plt.colorbar(im, label="五折交叉验证平均准确率")

    plt.title("SVM模型C-gamma联合敏感性分析热力图", fontsize=16)
    plt.xlabel("惩罚参数 C", fontsize=13)
    plt.ylabel("核函数参数 gamma", fontsize=13)

    plt.xticks(
        ticks=np.arange(len(C_grid)),
        labels=[str(c) for c in C_grid]
    )

    plt.yticks(
        ticks=np.arange(len(gamma_grid)),
        labels=[str(g) for g in gamma_grid]
    )

    # 在热力图中标注准确率
    for i in range(len(gamma_grid)):
        for j in range(len(C_grid)):
            plt.text(
                j,
                i,
                f"{heatmap_result[i, j]:.4f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if heatmap_result[i, j] < 0.75 else "black"
            )

    plt.tight_layout()

    heatmap_fig_path = os.path.join(output_dir, "SVM_C_gamma联合敏感性分析热力图.png")
    plt.savefig(heatmap_fig_path, dpi=300)
    plt.show()

    # ==================================================
    # 11. 输出最优参数组合
    # ==================================================
    best_row = joint_result_df.sort_values(
        by="平均准确率",
        ascending=False
    ).iloc[0]

    print("\nSVM参数敏感性分析完成。")
    print("\nC-gamma 联合分析中的最优参数组合：")
    print(f"C = {best_row['C参数']}")
    print(f"gamma = {best_row['gamma参数']}")
    print(f"平均准确率 = {best_row['平均准确率']:.4f}")
    print(f"准确率标准差 = {best_row['准确率标准差']:.4f}")

    # 保存最优参数结果
    best_param_df = pd.DataFrame([{
        "最优C参数": best_row["C参数"],
        "最优gamma参数": best_row["gamma参数"],
        "平均准确率": best_row["平均准确率"],
        "准确率标准差": best_row["准确率标准差"]
    }])

    best_param_path = os.path.join(table_dir, "SVM参数敏感性最优参数表.xlsx")
    best_param_df.to_excel(best_param_path, index=False)

    # ==================================================
    # 12. 输出保存路径
    # ==================================================
    print("\n生成的图像文件：")
    print(C_fig_path)
    print(gamma_fig_path)
    print(heatmap_fig_path)

    print("\n生成的结果表：")
    print(C_table_path)
    print(gamma_table_path)
    print(joint_table_path)
    print(heatmap_table_path)
    print(best_param_path)

except FileNotFoundError:
    print("错误：未找到 Excel 文件，请检查 file_path 是否正确。")

except ValueError as e:
    print("错误：sheet 名称可能不一致。")
    print("请检查 Excel 中是否存在以下工作表：A类工件、B类工件、C类工件")
    print("具体错误信息：", e)

except Exception as e:
    print("程序运行出错：")
    print(e)