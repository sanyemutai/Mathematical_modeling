# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

# ===============================
# 1. 设置 Excel 文件路径
# ===============================
file_path = r"SpecData.xlsx"

# 如果 Excel 不在当前代码文件夹下，请写完整路径，例如：
# file_path = r"C:\Users\windows 11\Desktop\SpecData.xlsx"

# ===============================
# 2. 设置输出文件夹
# ===============================
table_dir = "结果表"
os.makedirs(table_dir, exist_ok=True)

# ===============================
# 3. 设置已知类别 sheet 名称
# ===============================
known_sheet_info = {
    "A类工件": "A类",
    "B类工件": "B类",
    "C类工件": "C类"
}

# ===============================
# 4. 设置未知工件 sheet 名称
# ===============================
unknown_sheet_name = "未知类型工件"

class_labels = ["A类", "B类", "C类"]

try:
    # ===============================
    # 5. 查看 Excel 中的工作表名称
    # ===============================
    excel_file = pd.ExcelFile(file_path)

    print("Excel 中的工作表名称：")
    print(excel_file.sheet_names)

    # ===============================
    # 6. 读取 A、B、C 三类已知工件数据
    # ===============================
    train_data_list = []
    train_label_list = []

    train_feature_means = None
    feature_columns = None

    for sheet_name, class_label in known_sheet_info.items():

        df = pd.read_excel(file_path, sheet_name=sheet_name)

        # 第一列为工件编号，后面为155个检测位置
        feature_data = df.iloc[:, 1:]

        # 保存特征列名，确保未知工件特征顺序一致
        if feature_columns is None:
            feature_columns = feature_data.columns.tolist()

        # 转换为数值型
        feature_data = feature_data.apply(pd.to_numeric, errors="coerce")

        train_data_list.append(feature_data)
        train_label_list.extend([class_label] * df.shape[0])

        print(f"{class_label} 读取完成：样本数 = {df.shape[0]}，特征数 = {feature_data.shape[1]}")

    # 合并训练数据
    X_train = pd.concat(train_data_list, axis=0, ignore_index=True)
    y_train = np.array(train_label_list)

    # ===============================
    # 7. 缺失值处理
    # 注意：
    # 这里使用训练集每一列的均值填充
    # 未知样本也必须使用训练集均值填充，不能单独用未知样本均值
    # ===============================
    train_feature_means = X_train.mean()
    X_train = X_train.fillna(train_feature_means)

    print("\n训练集数据规模：")
    print("训练样本数：", X_train.shape[0])
    print("特征数量：", X_train.shape[1])

    # ===============================
    # 8. 读取未知类型工件数据
    # ===============================
    unknown_df = pd.read_excel(file_path, sheet_name=unknown_sheet_name)

    unknown_ids = unknown_df.iloc[:, 0]
    X_unknown = unknown_df.iloc[:, 1:]

    # 转换为数值型
    X_unknown = X_unknown.apply(pd.to_numeric, errors="coerce")

    # 保证未知数据列顺序与训练数据一致
    X_unknown = X_unknown[feature_columns]

    # 用训练集均值填充未知样本缺失值
    X_unknown = X_unknown.fillna(train_feature_means)

    print("\n未知工件数据读取完成：")
    print("未知工件数量：", X_unknown.shape[0])
    print("特征数量：", X_unknown.shape[1])

    # ===============================
    # 9. 建立最终 SVM 模型
    # SVM 必须进行标准化
    # ===============================
    svm_final_model = Pipeline([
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
    # 10. 使用全部已知样本训练最终模型
    # ===============================
    svm_final_model.fit(X_train, y_train)

    print("\nSVM最终模型训练完成。")

    # ===============================
    # 11. 对未知工件进行预测
    # ===============================
    unknown_pred = svm_final_model.predict(X_unknown)

    unknown_proba = svm_final_model.predict_proba(X_unknown)

    # 获取模型内部类别顺序
    model_classes = svm_final_model.named_steps["svm"].classes_

    print("\nSVM模型类别顺序：")
    print(model_classes)

    # ===============================
    # 12. 整理预测概率
    # 防止模型类别顺序与 class_labels 不一致
    # ===============================
    proba_df = pd.DataFrame(
        unknown_proba,
        columns=[f"{cls}概率" for cls in model_classes]
    )

    # 按 A类、B类、C类 的顺序重新排列概率列
    for cls in class_labels:
        col_name = f"{cls}概率"
        if col_name not in proba_df.columns:
            proba_df[col_name] = 0.0

    proba_df = proba_df[[f"{cls}概率" for cls in class_labels]]

    # ===============================
    # 13. 生成未知工件预测结果表
    # ===============================
    result_df = pd.DataFrame({
        "工件编号": unknown_ids,
        "预测类别": unknown_pred
    })

    result_df = pd.concat([result_df, proba_df], axis=1)

    # 增加最大预测概率，方便判断置信度
    result_df["最大预测概率"] = result_df[
        ["A类概率", "B类概率", "C类概率"]
    ].max(axis=1)

    # 增加置信度说明
    def confidence_level(prob):
        if prob >= 0.90:
            return "高置信度"
        elif prob >= 0.70:
            return "中等置信度"
        else:
            return "低置信度"

    result_df["置信度判断"] = result_df["最大预测概率"].apply(confidence_level)

    # 概率保留四位小数
    for col in ["A类概率", "B类概率", "C类概率", "最大预测概率"]:
        result_df[col] = result_df[col].round(4)

    print("\n未知工件预测结果：")
    print(result_df)

    # ===============================
    # 14. 保存预测结果表
    # ===============================
    excel_save_path = os.path.join(table_dir, "SVM未知工件预测结果表.xlsx")
    csv_save_path = os.path.join(table_dir, "SVM未知工件预测结果表.csv")

    result_df.to_excel(excel_save_path, index=False)
    result_df.to_csv(csv_save_path, index=False, encoding="utf-8-sig")

    print("\n未知工件预测结果表已保存：")
    print(excel_save_path)
    print(csv_save_path)

    # ===============================
    # 15. 统计未知工件预测类别数量
    # ===============================
    pred_count = result_df["预测类别"].value_counts().reindex(class_labels, fill_value=0)

    pred_count_df = pd.DataFrame({
        "预测类别": pred_count.index,
        "工件数量": pred_count.values
    })

    count_save_path = os.path.join(table_dir, "未知工件预测类别数量统计表.xlsx")
    pred_count_df.to_excel(count_save_path, index=False)

    print("\n未知工件预测类别数量统计：")
    print(pred_count_df)

    print("\n未知工件预测类别数量统计表已保存：")
    print(count_save_path)

except FileNotFoundError:
    print("错误：未找到 Excel 文件，请检查 file_path 是否正确。")

except ValueError as e:
    print("错误：sheet 名称可能不一致。")
    print("请检查 Excel 中是否存在以下工作表：A类工件、B类工件、C类工件、未知类型工件")
    print("具体错误信息：", e)

except KeyError as e:
    print("错误：未知工件的特征列与训练数据特征列不一致。")
    print("请检查四个 sheet 中的检测位置列名是否一致。")
    print("具体错误信息：", e)

except Exception as e:
    print("程序运行出错：")
    print(e)