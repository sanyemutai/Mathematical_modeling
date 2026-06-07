# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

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
    # 6. 建立 SVM 模型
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
    # 7. 五折交叉验证预测
    # 注意：
    # cross_val_predict 得到的是每个样本在验证折上的预测结果
    # 比直接训练后预测训练集更加严谨
    # ===============================
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    y_pred = cross_val_predict(
        svm_model,
        X,
        y,
        cv=cv
    )

    # ===============================
    # 8. 计算准确率与混淆矩阵
    # ===============================
    acc = accuracy_score(y, y_pred)

    cm = confusion_matrix(
        y,
        y_pred,
        labels=class_labels
    )

    print("\nSVM 五折交叉验证整体准确率：")
    print(f"{acc:.4f}")

    print("\nSVM 混淆矩阵：")
    print(cm)

    print("\nSVM 分类报告：")
    report_text = classification_report(
        y,
        y_pred,
        labels=class_labels,
        target_names=class_labels,
        digits=4
    )
    print(report_text)

    # ===============================
    # 9. 保存混淆矩阵表格
    # ===============================
    cm_df = pd.DataFrame(
        cm,
        index=[f"真实_{label}" for label in class_labels],
        columns=[f"预测_{label}" for label in class_labels]
    )

    cm_table_path = os.path.join(table_dir, "SVM混淆矩阵表.xlsx")
    cm_csv_path = os.path.join(table_dir, "SVM混淆矩阵表.csv")

    cm_df.to_excel(cm_table_path)
    cm_df.to_csv(cm_csv_path, encoding="utf-8-sig")

    # 保存分类报告
    report_dict = classification_report(
        y,
        y_pred,
        labels=class_labels,
        target_names=class_labels,
        digits=4,
        output_dict=True
    )

    report_df = pd.DataFrame(report_dict).transpose()

    report_path = os.path.join(table_dir, "SVM分类报告.xlsx")
    report_df.to_excel(report_path)

    # 保存每个样本的真实类别和预测类别
    pred_result_df = pd.DataFrame({
        "工件编号": all_id_list,
        "真实类别": y,
        "预测类别": y_pred,
        "是否预测正确": y == y_pred
    })

    pred_result_path = os.path.join(table_dir, "SVM交叉验证预测结果表.xlsx")
    pred_result_df.to_excel(pred_result_path, index=False)

    # ===============================
    # 10. 绘制原始数量混淆矩阵
    # ===============================
    plt.figure(figsize=(7, 6))

    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(f"SVM混淆矩阵\n五折交叉验证准确率：{acc:.4f}", fontsize=15)
    plt.colorbar()

    tick_marks = np.arange(len(class_labels))
    plt.xticks(tick_marks, class_labels, fontsize=12)
    plt.yticks(tick_marks, class_labels, fontsize=12)

    plt.xlabel("预测类别", fontsize=13)
    plt.ylabel("真实类别", fontsize=13)

    # 在每个格子中写入数字
    threshold = cm.max() / 2

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                fontsize=14,
                color="white" if cm[i, j] > threshold else "black"
            )

    plt.tight_layout()

    cm_fig_path = os.path.join(output_dir, "SVM混淆矩阵.png")
    plt.savefig(cm_fig_path, dpi=300)
    plt.show()

    # ===============================
    # 11. 绘制归一化混淆矩阵
    # 每一行表示该真实类别下预测到各类别的比例
    # ===============================
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(7, 6))

    plt.imshow(cm_normalized, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("SVM归一化混淆矩阵", fontsize=15)
    plt.colorbar()

    plt.xticks(tick_marks, class_labels, fontsize=12)
    plt.yticks(tick_marks, class_labels, fontsize=12)

    plt.xlabel("预测类别", fontsize=13)
    plt.ylabel("真实类别", fontsize=13)

    threshold = cm_normalized.max() / 2

    for i in range(cm_normalized.shape[0]):
        for j in range(cm_normalized.shape[1]):
            plt.text(
                j,
                i,
                f"{cm_normalized[i, j]:.2%}",
                ha="center",
                va="center",
                fontsize=13,
                color="white" if cm_normalized[i, j] > threshold else "black"
            )

    plt.tight_layout()

    cm_norm_fig_path = os.path.join(output_dir, "SVM归一化混淆矩阵.png")
    plt.savefig(cm_norm_fig_path, dpi=300)
    plt.show()

    # ===============================
    # 12. 输出保存路径
    # ===============================
    print("\nSVM混淆矩阵相关结果已保存：")
    print(cm_table_path)
    print(cm_csv_path)
    print(report_path)
    print(pred_result_path)
    print(cm_fig_path)
    print(cm_norm_fig_path)

except FileNotFoundError:
    print("错误：未找到 Excel 文件，请检查 file_path 是否正确。")

except ValueError as e:
    print("错误：sheet 名称可能不一致。")
    print("请检查 Excel 中是否存在以下工作表：A类工件、B类工件、C类工件")
    print("具体错误信息：", e)

except Exception as e:
    print("程序运行出错：")
    print(e)