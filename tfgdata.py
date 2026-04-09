'''
@Project ：tjjm 
@File    ：tfgdata.py
@Author  ：EEPE
@Date    ：2026/4/1 15:22 
@Description ：用于构建水平和垂直两个方向的 时频图 数据集
                最终版：生成适合深度学习的高质量时频图
                    1. 修正频率轴方向（低频在下）
                    2. 裁剪时间轴边缘（去除边界效应）
                    3. 去除所有坐标轴和白边（生成纯纹理图）
'''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pywt
import os

# ==========================================
# 1. 配置路径与参数
# ==========================================
source_folder = 'E:/mycode/ml/nn/tjjm/XJTU-SY_Bearing_Datasets/40Hz10kN/Bearing3_5'
result_root = './results/multidata/Bearing3_5'
fs = 25600

# 小波参数
scales = np.arange(1, 128)
wavelet = 'cmor1.5-1.0'  # 修正后的参数

# 频率显示范围 (0 - 4000Hz)
f_limit = 4000


# ==========================================
# 2. 定义绘图函数 (高质量版)
# ==========================================
def save_cwt_image(signal, save_path):
    """
    生成并保存纯净的时频图（无坐标轴，无白边）
    """
    # 1. 执行连续小波变换
    coefficients, frequencies = pywt.cwt(signal, scales, wavelet, sampling_period=1 / fs)

    # 2. 数据预处理
    # 取模值
    power = np.abs(coefficients)

    # 【关键步骤】裁剪时间轴边缘，去除边界效应
    # 只保留中间 90% 的数据 (从 5% 到 95%)
    time_len = power.shape[1]
    start_idx = int(time_len * 0.05)
    end_idx = int(time_len * 0.95)
    power_cropped = power[:, start_idx:end_idx]

    # 计算对应的时间轴 (裁剪后的)
    t = np.linspace(0, len(signal) / fs, time_len)
    t_cropped = t[start_idx:end_idx]

    # 3. 绘图
    plt.figure(figsize=(4, 4), dpi=100)  # 设置图片大小，4x3 英寸，100 dpi -> 400x400 像素

    plt.imshow(power_cropped,
               extent=[t_cropped[0], t_cropped[-1], 0, f_limit],
               aspect='auto',
               cmap='jet',
               origin='lower')  # origin='lower' 保证频率从下往上增加

    # 去除所有多余元素
    plt.axis('off')  # 关闭坐标轴
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)  # 去除白边
    plt.margins(0, 0)  # 去除边距

    # 5. 保存图片
    plt.savefig(save_path, dpi=100, pad_inches=0)
    plt.close()


# ==========================================
# 3. 主循环处理
# ==========================================
print(f"正在处理文件夹: {source_folder} ...")

files = sorted(os.listdir(source_folder), key=lambda x: int(os.path.splitext(x)[0]))
processed_count = 0

for filename in files:
    if filename.endswith('.csv'):
        csv_path = os.path.join(source_folder, filename)
        file_id = os.path.splitext(filename)[0]

        # 目标文件夹
        target_folder = os.path.join(result_root, file_id)
        dir_h = os.path.join(target_folder, 'h')
        dir_v = os.path.join(target_folder, 'v')

        os.makedirs(dir_h, exist_ok=True)
        os.makedirs(dir_v, exist_ok=True)

        try:
            df = pd.read_csv(csv_path)
            signal_h = df.iloc[:, 0].values
            signal_v = df.iloc[:, 1].values

            # 生成图片
            save_path_h = os.path.join(dir_h, f"{file_id}.png")
            save_path_v = os.path.join(dir_v, f"{file_id}.png")

            save_cwt_image(signal_h, save_path_h)
            save_cwt_image(signal_v, save_path_v)

            processed_count += 1
            if processed_count % 50 == 0:
                print(f"已处理: {processed_count} 个文件...")

        except Exception as e:
            print(f"处理文件 {filename} 时出错: {e}")

print("-" * 30)
print(f"处理完成！共生成 {processed_count * 2} 张图片。")
print(f"结果保存在: {result_root}")