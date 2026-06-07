# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import roc_curve, auc, roc_auc_score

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

class_labels = ["A类", "B类", "C类"]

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

        df = pd.read_excel(file_path, sheet_name=sheet_name)

        # 第一列为工件编号
        ids = df.iloc[:, 0]

        # 后面 155 列为检测数据
        feature_data = df.iloc[:, 1:]

        # 转换为数值型
        feature_data = feature_data.apply(pd.to_numeric, errors="coerce")

        # 缺失值处理：用每一列均值填充
        feature_data = feature_data.fillna(feature_data.mean())

        all_data_list.append(feature_data)
        all_label_list.extend([class_label] * df.shape[0])
        all_id_list.extend(ids.tolist())

        print(f"{class_label} 数据读取完成：样本数 = {df.shape[0]}，特征数 = {feature_data.shape[1]}")

    # 合并数据
    X = pd.concat(all_data_list, axis=0, ignore_index=True)
    y = np.array(all_label_list)

    print("\n合并后数据规模：")
    print("总样本数：", X.shape[0])
    print("特征数量：", X.shape[1])

    # ===============================
    # 6. 标签二值化
    # 多分类 ROC 使用 One-vs-Rest 思想
    # ===============================
    y_bin = label_binarize(y, classes=class_labels)

    print("\n标签二值化结果维度：")
    print(y_bin.shape)

    # ===============================
    # 7. 建立 SVM 模型
    # 注意：
    # ROC 曲线需要预测概率，因此 probability=True
    # SVM 对数据尺度敏感，因此必须标准化
    # ===============================
    svm_model = Pipeline([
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
    # 8. 五折交叉验证，得到每个样本的预测概率
    # cross_val_predict 得到的是验证折上的预测概率
    # 比直接训练集预测更严谨
    # ===============================
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    y_score = cross_val_predict(
        svm_model,
        X,
        y,
        cv=cv,
        method="predict_proba"
    )

    print("\nSVM 五折交叉验证预测概率矩阵维度：")
    print(y_score.shape)

    # ===============================
    # 9. 计算每一类的 ROC 曲线和 AUC
    # ===============================
    fpr = {}
    tpr = {}
    roc_auc = {}

    for i, class_name in enumerate(class_labels):
        fpr[class_name], tpr[class_name], _ = roc_curve(y_bin[:, i], y_score[:, i])
        roc_auc[class_name] = auc(fpr[class_name], tpr[class_name])

    # ===============================
    # 10. 计算 micro-average ROC
    # micro-average 会把所有类别样本展开后整体计算
    # ===============================
    fpr["micro"], tpr["micro"], _ = roc_curve(y_bin.ravel(), y_score.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    # ===============================
    # 11. 计算 macro-average ROC
    # macro-average 先对每个类别算 ROC，再平均
    # ===============================
    all_fpr = np.unique(np.concatenate([
        fpr[class_name] for class_name in class_labels
    ]))

    mean_tpr = np.zeros_like(all_fpr)

    for class_name in class_labels:
        mean_tpr += np.interp(all_fpr, fpr[class_name], tpr[class_name])

    mean_tpr /= len(class_labels)

    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    # ===============================
    # 12. 输出 AUC 结果
    # ===============================
    print("\nSVM 多分类 ROC-AUC 结果：")
    for class_name in class_labels:
        print(f"{class_name} AUC = {roc_auc[class_name]:.4f}")

    print(f"micro-average AUC = {roc_auc['micro']:.4f}")
    print(f"macro-average AUC = {roc_auc['macro']:.4f}")

    # 也可以直接用 sklearn 计算整体多分类 AUC
    macro_auc_score = roc_auc_score(
        y_bin,
        y_score,
        average="macro",
        multi_class="ovr"
    )

    micro_auc_score = roc_auc_score(
        y_bin,
        y_score,
        average="micro",
        multi_class="ovr"
    )

    print("\nsklearn 计算得到的整体 AUC：")
    print(f"Macro AUC = {macro_auc_score:.4f}")
    print(f"Micro AUC = {micro_auc_score:.4f}")

    # ===============================
    # 13. 保存 AUC 结果表
    # ===============================
    auc_result_df = pd.DataFrame({
        "类别": class_labels + ["micro-average", "macro-average"],
        "AUC": [
            roc_auc["A类"],
            roc_auc["B类"],
            roc_auc["C类"],
            roc_auc["micro"],
            roc_auc["macro"]
        ]
    })

    auc_table_path = os.path.join(table_dir, "SVM多分类ROC_AUC结果表.xlsx")
    auc_csv_path = os.path.join(table_dir, "SVM多分类ROC_AUC结果表.csv")

    auc_result_df.to_excel(auc_table_path, index=False)
    auc_result_df.to_csv(auc_csv_path, index=False, encoding="utf-8-sig")

    # ===============================
    # 14. 保存每个样本的预测概率
    # ===============================
    prob_result_df = pd.DataFrame({
        "工件编号": all_id_list,
        "真实类别": y,
        "A类预测概率": y_score[:, 0],
        "B类预测概率": y_score[:, 1],
        "C类预测概率": y_score[:, 2]
    })

    prob_table_path = os.path.join(table_dir, "SVM五折交叉验证预测概率表.xlsx")
    prob_result_df.to_excel(prob_table_path, index=False)

    # ===============================
    # 15. 绘制 SVM 多分类 ROC 曲线
    # ===============================
    plt.figure(figsize=(9, 7))

    # 三个类别的 ROC 曲线
    for class_name in class_labels:
        plt.plot(
            fpr[class_name],
            tpr[class_name],
            linewidth=2,
            label=f"{class_name} ROC曲线，AUC = {roc_auc[class_name]:.4f}"
        )

    # micro-average 曲线
    plt.plot(
        fpr["micro"],
        tpr["micro"],
        linestyle="--",
        linewidth=2,
        label=f"micro-average ROC曲线，AUC = {roc_auc['micro']:.4f}"
    )

    # macro-average 曲线
    plt.plot(
        fpr["macro"],
        tpr["macro"],
        linestyle=":",
        linewidth=2.5,
        label=f"macro-average ROC曲线，AUC = {roc_auc['macro']:.4f}"
    )

    # 随机分类参考线
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.5,
        label="随机分类参考线"
    )

    plt.title("SVM多分类ROC曲线（One-vs-Rest）", fontsize=16)
    plt.xlabel("假正率 FPR", fontsize=13)
    plt.ylabel("真正率 TPR", fontsize=13)

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right", fontsize=10)

    plt.tight_layout()

    roc_fig_path = os.path.join(output_dir, "SVM多分类ROC曲线.png")
    plt.savefig(roc_fig_path, dpi=300)
    plt.show()

    # ===============================
    # 16. 保存 ROC 曲线点数据
    # ===============================
    roc_points_list = []

    for key in class_labels + ["micro", "macro"]:
        temp_df = pd.DataFrame({
            "曲线类型": key,
            "FPR": fpr[key],
            "TPR": tpr[key]
        })
        roc_points_list.append(temp_df)

    roc_points_df = pd.concat(roc_points_list, axis=0, ignore_index=True)

    roc_points_path = os.path.join(table_dir, "SVM多分类ROC曲线点数据.xlsx")
    roc_points_df.to_excel(roc_points_path, index=False)

    # ===============================
    # 17. 输出保存路径
    # ===============================
    print("\nSVM多分类ROC相关结果已保存：")
    print(roc_fig_path)
    print(auc_table_path)
    print(auc_csv_path)
    print(prob_table_path)
    print(roc_points_path)

except FileNotFoundError:
    print("错误：未找到 Excel 文件，请检查 file_path 是否正确。")

except ValueError as e:
    print("错误：sheet 名称可能不一致。")
    print("请检查 Excel 中是否存在以下工作表：A类工件、B类工件、C类工件")
    print("具体错误信息：", e)

except Exception as e:
    print("程序运行出错：")
    print(e)