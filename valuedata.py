'''
@Project ：tjjm 
@File    ：valuedata.py
@Author  ：EEPE
@Date    ：2026/4/1 19:44 
@Description ：用于构建水平和垂直两个方向的 数值向量  在4.5加入两个向量，将所有型号数据集统一起来
'''
import os
import numpy as np
import pandas as pd
from scipy.fft import fft
from scipy.stats import kurtosis, skew
import re

# ==========================================
# 1. 配置路径
# ==========================================
# 源数据路径
source_folder = 'E:/mycode/ml/nn/tjjm/XJTU-SY_Bearing_Datasets/40Hz10kN/Bearing3_5'
# 结果保存路径
result_folder = './results/multidata/Bearing3_5'

# 采样率 (XJTU-SY 数据集通常是 25600 Hz)
fs = 25600


# ==========================================
# 自动解析工况参数的函数
# ==========================================
def get_operating_conditions(path):
    """
    从路径中提取转速(Hz)和载荷(kN)4
    例如：.../35Hz12kN/... -> 返回 [35.0, 12.0]
    """
    # 获取上一级目录名 (例如 '35Hz12kN')
    parent_dir = os.path.basename(os.path.dirname(path))

    # 使用正则表达式提取数字
    match = re.match(r'(\d+(?:\.\d+)?)Hz(\d+(?:\.\d+)?)kN', parent_dir)

    if match:
        freq = float(match.group(1))
        load = float(match.group(2))
        return [freq, load]
    else:
        print(f"警告: 无法解析工况，默认填充 0")
        return [0.0, 0.0]


# 获取当前数据集的工况向量 (例如 [35.0, 12.0])
condition_vector = get_operating_conditions(source_folder)
print(f"检测到工况参数: 频率={condition_vector[0]}Hz, 载荷={condition_vector[1]}kN")

# 创建保存目录
os.makedirs(result_folder, exist_ok=True)


# ==========================================
# 2. 定义特征提取函数
# ==========================================
def extract_features(signal, condition_vec):
    """
    输入: 一维信号数组
    输出: 14维特征向量 (7个时域 + 7个频域)
    """
    features = []

    # --- A. 时域特征 (7个) ---

    # 1. 均方根 (反映能量)
    rms = np.sqrt(np.mean(np.square(signal)))
    features.append(rms)

    # 2. 峰值 (反映最大冲击)
    peak = np.max(np.abs(signal))
    features.append(peak)

    # 3. 峭度 (反映冲击敏感度，轴承故障早期非常灵敏)
    # fisher=False 返回标准峭度定义
    kurt = kurtosis(signal, fisher=False)
    features.append(kurt)

    # 4. 偏度 (反映波形不对称性)
    sk = skew(signal)
    features.append(sk)

    # 5. 波形指标 (无量纲)
    mean_abs = np.mean(np.abs(signal))
    shape_factor = rms / mean_abs if mean_abs != 0 else 0
    features.append(shape_factor)

    # 6. 峰值指标 (无量纲)
    crest_factor = peak / rms if rms != 0 else 0
    features.append(crest_factor)

    # 7. 脉冲指标 (无量纲)
    impulse_factor = peak / mean_abs if mean_abs != 0 else 0
    features.append(impulse_factor)

    # --- B. 频域特征 (7个) ---
    # 快速傅里叶变换
    n = len(signal)
    yf = fft(signal)
    # 取前半部分频谱 (0 ~ fs/2)
    yf = 2.0 / n * np.abs(yf[0:n // 2])
    xf = np.linspace(0.0, fs / 2, n // 2)

    # 为了防止除以0，给分母加一个极小值
    sum_yf = np.sum(yf)
    if sum_yf == 0: sum_yf = 1e-10

    # 8. 重心频率 (频率重心)
    fc = np.sum(xf * yf) / sum_yf
    features.append(fc)

    # 9. 均方频率
    msf = np.sum((xf ** 2) * yf) / sum_yf
    features.append(msf)

    # 10. 频率均方根
    rmsf = np.sqrt(msf)
    features.append(rmsf)

    # 11. 频率方差
    vf = np.sum(((xf - fc) ** 2) * yf) / sum_yf
    features.append(vf)

    # 12. 频率标准差
    stdf = np.sqrt(vf)
    features.append(stdf)

    # 13. 谱峭度 (频域的能量分布集中度)
    # 注意：这里简化计算，严格谱峭度需要更复杂的算法，这里用频域峭度近似
    # 将频谱 yf 视为信号计算峭度
    kurt_f = kurtosis(yf, fisher=False)
    features.append(kurt_f)

    # 14. 谱偏度
    skew_f = skew(yf)
    features.append(skew_f)

    # ==========================================
    # 新增：拼接工况特征
    # ==========================================
    # 将 [频率, 载荷] 添加到特征列表末尾
    features.extend(condition_vec)

    return np.array(features)


# ==========================================
# 3. 主循环处理
# ==========================================
print(f"正在处理文件夹: {source_folder} ...")

# 获取所有CSV文件并按文件名排序
files = sorted(os.listdir(source_folder), key=lambda x: int(os.path.splitext(x)[0]))

# 用于存储所有数据的列表（可选，如果你想最后合并成一个大表）
all_features_h = []
all_features_v = []
file_names = []

for filename in files:
    if filename.endswith('.csv'):
        csv_path = os.path.join(source_folder, filename)
        file_id = os.path.splitext(filename)[0]

        try:
            # 读取CSV
            df = pd.read_csv(csv_path)

            # 假设第1列是水平振动，第2列是垂直振动
            # 请根据实际CSV表头调整，例如 df['Horizontal']
            signal_h = df.iloc[:, 0].values
            signal_v = df.iloc[:, 1].values

            # 提取特征
            features_h = extract_features(signal_h, condition_vector)
            features_v = extract_features(signal_v, condition_vector)

            # ==========================================
            # 修改点：构建 h 和 v 的子文件夹路径
            # ==========================================

            # 1. 构建水平(h)文件夹路径，例如: ./results/Bearing1_1/1/h
            dir_h = os.path.join(result_folder, file_id, 'h')
            os.makedirs(dir_h, exist_ok=True)  # 自动创建文件夹

            # 2. 构建垂直(v)文件夹路径，例如: ./results/Bearing1_1/1/v
            dir_v = os.path.join(result_folder, file_id, 'v')
            os.makedirs(dir_v, exist_ok=True)  # 自动创建文件夹

            # 3. 保存路径 (文件名统一为 文件名.npy，方便对应)
            save_path_h = os.path.join(dir_h, f"{file_id}.npy")
            save_path_v = os.path.join(dir_v, f"{file_id}.npy")

            # 4. 执行保存
            np.save(save_path_h, features_h)
            np.save(save_path_v, features_v)

            print(f"已处理: {file_id} -> h: {features_h.shape}, v: {features_v.shape}")

            print("-" * 30)
            print("处理完成！文件已按 h/v 分类保存。")

            # 收集数据用于生成总表
            all_features_h.append(features_h)
            all_features_v.append(features_v)
            file_names.append(file_id)

        except Exception as e:
            print(f"处理文件 {filename} 时出错: {e}")

# ==========================================
# 4. 生成汇总 CSV (方便查看趋势)
# ==========================================
# 将所有特征合并成一个大矩阵
# 形状: (文件数量, 14)
final_matrix_h = np.array(all_features_h)
final_matrix_v = np.array(all_features_v)

# 保存为 CSV 以便用 Excel 查看
df_h = pd.DataFrame(final_matrix_h, index=file_names)
df_v = pd.DataFrame(final_matrix_v, index=file_names)

# 添加列名
col_names = ['RMS', 'Peak', 'Kurtosis', 'Skewness', 'ShapeFactor', 'CrestFactor', 'ImpulseFactor',
             'FreqCenter', 'MSF', 'RMSFreq', 'VarFreq', 'StdFreq', 'SpecKurt', 'SpecSkew', 'Speed_Hz', 'Load_kN']
df_h.columns = col_names
df_v.columns = col_names

# 保存
summary_path_h = os.path.join(result_folder, 'summary_features_H.csv')
summary_path_v = os.path.join(result_folder, 'summary_features_V.csv')

df_h.to_csv(summary_path_h)
df_v.to_csv(summary_path_v)

print("-" * 30)
print("处理完成！")
print(f"单文件特征保存在: {result_folder} (格式: .npy)")
print(f"汇总趋势表保存在: {summary_path_h} 和 {summary_path_v}")