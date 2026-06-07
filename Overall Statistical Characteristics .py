# -*- coding: utf-8 -*-# -*- coding: utf-8 -*-

import pandas as pd
import os

# ===============================
# 1. 设置 Excel 文件路径
# ===============================
file_path = r"SpecData.xlsx"

# 如果 Excel 不在当前代码文件夹下，请使用完整路径，例如：
# file_path = r"C:\Users\windows 11\Desktop\SpecData.xlsx"

# ===============================
# 2. 设置输出文件夹
# ===============================
output_dir = "结果表"
os.makedirs(output_dir, exist_ok=True)

# ===============================
# 3. 设置三个类别对应的 sheet 名称
# ===============================
sheet_info = {
    "A类工件": "A类",
    "B类工件": "B类",
    "C类工件": "C类"
}

# ===============================
# 4. 读取数据并计算统计特征
# ===============================
overall_stats_list = []
position_stats_list = []

try:
    excel_file = pd.ExcelFile(file_path)
    print("Excel 中的工作表名称：")
    print(excel_file.sheet_names)

    for sheet_name, class_label in sheet_info.items():

        # 读取当前类别数据
        df = pd.read_excel(file_path, sheet_name=sheet_name)

        # 第一列一般为工件编号，后面 155 列为检测数据
        id_column = df.columns[0]
        feature_data = df.iloc[:, 1:]

        # 确保检测数据全部转为数值型
        feature_data = feature_data.apply(pd.to_numeric, errors="coerce")

        # ===============================
        # 4.1 计算每一类整体统计特征
        # ===============================
        all_values = feature_data.values.flatten()

        overall_stats = {
            "工件类别": class_label,
            "样本数量": df.shape[0],
            "检测位置数量": feature_data.shape[1],
            "总体均值": pd.Series(all_values).mean(),
            "总体标准差": pd.Series(all_values).std(),
            "总体最大值": pd.Series(all_values).max(),
            "总体最小值": pd.Series(all_values).min()
        }

        overall_stats_list.append(overall_stats)

        # ===============================
        # 4.2 计算每个检测位置的统计特征
        # ===============================
        for col in feature_data.columns:
            position_stats = {
                "工件类别": class_label,
                "检测位置": col,
                "均值": feature_data[col].mean(),
                "标准差": feature_data[col].std(),
                "最大值": feature_data[col].max(),
                "最小值": feature_data[col].min()
            }

            position_stats_list.append(position_stats)

    # ===============================
    # 5. 转换为 DataFrame
    # ===============================
    overall_stats_df = pd.DataFrame(overall_stats_list)
    position_stats_df = pd.DataFrame(position_stats_list)

    # ===============================
    # 6. 保存结果表
    # ===============================
    overall_save_path = os.path.join(output_dir, "三类工件总体统计特征表.xlsx")
    position_save_path = os.path.join(output_dir, "三类工件155个检测位置统计特征表.xlsx")

    overall_stats_df.to_excel(overall_save_path, index=False)
    position_stats_df.to_excel(position_save_path, index=False)

    # 同时保存 CSV，方便后续查看
    overall_stats_df.to_csv(
        os.path.join(output_dir, "三类工件总体统计特征表.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    position_stats_df.to_csv(
        os.path.join(output_dir, "三类工件155个检测位置统计特征表.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    # ===============================
    # 7. 打印结果预览
    # ===============================
    print("\n三类工件总体统计特征表：")
    print(overall_stats_df)

    print("\n155个检测位置统计特征表前10行：")
    print(position_stats_df.head(10))

    print("\n统计特征表已保存：")
    print(overall_save_path)
    print(position_save_path)

except FileNotFoundError:
    print("错误：未找到 Excel 文件，请检查 file_path 是否正确。")

except ValueError as e:
    print("错误：sheet 名称可能不一致。")
    print("请检查 Excel 中是否存在以下工作表：A类工件、B类工件、C类工件")
    print("具体错误信息：", e)

except Exception as e:
    print("程序运行出错：")
    print(e)