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

# ===============================
# 5. 鲁棒性实验参数
# ===============================
delete_rates = [0.00, 0.05, 0.10, 0.15]   # 随机删除比例
repeat_times = 20                         # 每个比例重复实验次数
random_seed = 42

# ===============================
# 6. 定义随机删除检测数据函数
# ===============================
def randomly_delete_data(X, delete_rate, random_state=None):
    """
    随机删除检测数据。

    参数：
    X: DataFrame，检测特征矩阵
    delete_rate: 删除比例，例如 0.05 表示随机删除 5% 的检测数据
    random_state: 随机种子

    返回：
    X_deleted: 删除部分数据后的 DataFrame，缺失位置用 NaN 表示
    """

    rng = np.random.default_rng(random_state)

    X_deleted = X.copy()

    # 总检测数据个数 = 样本数 × 特征数
    total_values = X_deleted.shape[0] * X_deleted.shape[1]

    # 需要删除的数据个数
    delete_num = int(total_values * delete_rate)

    if delete_num == 0:
        return X_deleted

    # 随机选择需要删除的位置
    delete_indices = rng.choice(
        total_values,
        size=delete_num,
        replace=False
    )

    # 将一维索引转换成二维行列索引
    row_indices, col_indices = np.unravel_index(
        delete_indices,
        X_deleted.shape
    )

    # 将对应位置设置为缺失值
    X_deleted_values = X_deleted.values.astype(float)
    X_deleted_values[row_indices, col_indices] = np.nan

    X_deleted = pd.DataFrame(
        X_deleted_values,
        columns=X.columns
    )

    return X_deleted


try:
    # ===============================
    # 7. 读取并合并 A、B、C 三类数据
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
    # 8. 建立 SVM 模型
    # 注意：
    # SimpleImputer 用于填补随机删除后产生的缺失值
    # StandardScaler 用于标准化
    # SVM 是最终分类模型
    # ===============================
    svm_model = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=2.0,
            gamma=0.01,
            probability=True,
            random_state=42
        ))
    ])

    # ===============================
    # 9. 五折交叉验证设置
    # ===============================
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # ===============================
    # 10. 开始鲁棒性实验
    # ===============================
    robustness_results = []
    all_repeat_results = []

    for delete_rate in delete_rates:

        repeat_scores = []

        print("\n" + "=" * 60)
        print(f"当前随机删除比例：{delete_rate * 100:.0f}%")
        print("=" * 60)

        for repeat in range(repeat_times):

            current_seed = random_seed + repeat + int(delete_rate * 1000)

            # 随机删除部分检测数据
            X_deleted = randomly_delete_data(
                X,
                delete_rate=delete_rate,
                random_state=current_seed
            )

            # 五折交叉验证
            scores = cross_val_score(
                svm_model,
                X_deleted,
                y,
                cv=cv,
                scoring="accuracy"
            )

            mean_score = scores.mean()
            repeat_scores.append(mean_score)

            all_repeat_results.append({
                "随机删除比例": delete_rate,
                "随机删除比例百分比": f"{delete_rate * 100:.0f}%",
                "重复实验编号": repeat + 1,
                "第1折准确率": scores[0],
                "第2折准确率": scores[1],
                "第3折准确率": scores[2],
                "第4折准确率": scores[3],
                "第5折准确率": scores[4],
                "本次五折平均准确率": mean_score
            })

            print(
                f"第 {repeat + 1:02d} 次实验："
                f"五折准确率 = {np.round(scores, 4)}，"
                f"平均准确率 = {mean_score:.4f}"
            )

        repeat_scores = np.array(repeat_scores)

        robustness_results.append({
            "随机删除比例": delete_rate,
            "随机删除比例百分比": f"{delete_rate * 100:.0f}%",
            "重复次数": repeat_times,
            "平均准确率": repeat_scores.mean(),
            "准确率标准差": repeat_scores.std(),
            "最高准确率": repeat_scores.max(),
            "最低准确率": repeat_scores.min()
        })

    # ===============================
    # 11. 整理鲁棒性分析结果表
    # ===============================
    robustness_df = pd.DataFrame(robustness_results)
    repeat_df = pd.DataFrame(all_repeat_results)

    print("\n鲁棒性分析汇总结果：")
    print(robustness_df)

    # 保存结果表
    robustness_summary_path = os.path.join(
        table_dir,
        "SVM鲁棒性分析汇总表.xlsx"
    )

    repeat_detail_path = os.path.join(
        table_dir,
        "SVM鲁棒性分析重复实验明细表.xlsx"
    )

    robustness_df.to_excel(robustness_summary_path, index=False)
    repeat_df.to_excel(repeat_detail_path, index=False)

    robustness_df.to_csv(
        os.path.join(table_dir, "SVM鲁棒性分析汇总表.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    repeat_df.to_csv(
        os.path.join(table_dir, "SVM鲁棒性分析重复实验明细表.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    # ===============================
    # 12. 绘制鲁棒性分析图
    # ===============================
    x = robustness_df["随机删除比例"] * 100
    y_mean = robustness_df["平均准确率"]
    y_std = robustness_df["准确率标准差"]

    plt.figure(figsize=(9, 6))

    plt.errorbar(
        x,
        y_mean,
        yerr=y_std,
        marker="o",
        linewidth=2,
        capsize=5,
        label="SVM平均准确率"
    )

    plt.title("SVM模型鲁棒性分析图", fontsize=16)
    plt.xlabel("随机删除检测数据比例 / %", fontsize=13)
    plt.ylabel("五折交叉验证平均准确率", fontsize=13)

    plt.xticks(x)
    plt.ylim(0, 1.05)

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=12)

    # 在点上标注准确率
    for i in range(len(x)):
        plt.text(
            x.iloc[i],
            y_mean.iloc[i] + 0.015,
            f"{y_mean.iloc[i]:.4f}",
            ha="center",
            va="bottom",
            fontsize=11
        )

    plt.tight_layout()

    robustness_fig_path = os.path.join(
        output_dir,
        "SVM鲁棒性分析图.png"
    )

    plt.savefig(robustness_fig_path, dpi=300)
    plt.show()

    # ===============================
    # 13. 额外绘制箱线图
    # 用于展示重复实验准确率波动
    # ===============================
    boxplot_data = []

    for delete_rate in delete_rates:
        scores_for_rate = repeat_df[
            repeat_df["随机删除比例"] == delete_rate
        ]["本次五折平均准确率"].values

        boxplot_data.append(scores_for_rate)

    plt.figure(figsize=(9, 6))

    plt.boxplot(
        boxplot_data,
        labels=[f"{rate * 100:.0f}%" for rate in delete_rates],
        showmeans=True
    )

    plt.title("SVM鲁棒性重复实验准确率箱线图", fontsize=16)
    plt.xlabel("随机删除检测数据比例", fontsize=13)
    plt.ylabel("五折交叉验证平均准确率", fontsize=13)

    plt.ylim(0, 1.05)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()

    boxplot_fig_path = os.path.join(
        output_dir,
        "SVM鲁棒性分析箱线图.png"
    )

    plt.savefig(boxplot_fig_path, dpi=300)
    plt.show()

    # ===============================
    # 14. 输出保存路径
    # ===============================
    print("\nSVM鲁棒性分析结果已保存：")
    print(robustness_fig_path)
    print(boxplot_fig_path)
    print(robustness_summary_path)
    print(repeat_detail_path)

except FileNotFoundError:
    print("错误：未找到 Excel 文件，请检查 file_path 是否正确。")

except ValueError as e:
    print("错误：sheet 名称可能不一致。")
    print("请检查 Excel 中是否存在以下工作表：A类工件、B类工件、C类工件")
    print("具体错误信息：", e)

except Exception as e:
    print("程序运行出错：")
    print(e)