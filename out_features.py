import numpy as np
import pandas as pd
import scipy.io
import os
from scipy.fft import fft, fftfreq


# ==================== 特征提取函数 ====================
def compute_features(signal, fs=1000.0, band=(0, 200)):
    """
    输入信号（1D numpy数组），输出11个特征的字典
    band: 频带范围 (f1, f2) Hz
    """
    if signal is None or len(signal) == 0:
        raise ValueError("输入信号为空")
    
    N = len(signal)
    if N < 4:
        raise ValueError(f"信号长度过短 ({N})，至少需要4个采样点")
    
    # ----- 时域特征 -----
    mean_val = np.mean(signal)
    std_val = np.std(signal)
    # 变异系数：防止均值为0时除零
    if abs(mean_val) < 1e-12:
        cv_val = 0.0
    else:
        cv_val = (std_val / abs(mean_val)) * 100.0
    rms_val = np.sqrt(np.mean(signal ** 2))
    max_abs_val = np.max(np.abs(signal))
    
    # 偏度和峰度：防止标准差过小时除零
    if std_val < 1e-12:
        skewness = 0.0
        kurtosis = 0.0
    else:
        skewness = np.mean((signal - mean_val) ** 3) / (std_val ** 3)
        kurtosis = np.mean((signal - mean_val) ** 4) / (std_val ** 4) - 3.0

    # ----- 频域特征 -----
    # FFT，取单边频谱（振幅谱）
    X = fft(signal)
    freqs = fftfreq(N, 1 / fs)
    # 只取正频率（包括0，但不包括Nyquist如果N偶？），简单取freqs>=0
    pos_mask = freqs >= 0
    freqs_pos = freqs[pos_mask]
    X_pos = X[pos_mask]
    amplitudes = np.abs(X_pos)  # 振幅谱（非平方）

    # 主频：排除直流分量（索引0），取幅值最大对应的频率
    if len(amplitudes) > 1:
        idx_main = np.argmax(amplitudes[1:]) + 1  # 跳过直流
        main_freq = freqs_pos[idx_main]
        main_amp = amplitudes[idx_main]
    else:
        main_freq = 0.0
        main_amp = 0.0

    # 频谱能量（使用能量密度，与信号长度无关：除以 N^2）
    spectrum_energy = np.sum(amplitudes ** 2) / (N ** 2)

    # 频带能量 [f1, f2]（使用能量密度，与信号长度无关）
    f1, f2 = band
    band_mask = (freqs_pos > f1) & (freqs_pos <= f2)
    band_point_count = np.sum(band_mask)
    if band_point_count > 0:
        band_energy = np.sum(amplitudes[band_mask] ** 2) / (N ** 2)
    else:
        band_energy = 0.0

    # 倍频比 R = A(2*f0) / A(f0)，其中f0为主频
    if main_freq > 0 and main_freq * 2 < fs / 2:
        # 找到最接近 2*main_freq 的频率点
        target_freq = 2 * main_freq
        idx_2f = np.argmin(np.abs(freqs_pos - target_freq))
        amp_2f = amplitudes[idx_2f]
        harmonic_ratio = amp_2f / (main_amp + 1e-12)
    else:
        harmonic_ratio = 0.0  # 无法计算时赋0

    features = {
        'mean': mean_val,
        'std': std_val,
        'cv': cv_val,
        'rms': rms_val,
        'max_abs': max_abs_val,
        'skewness': skewness,
        'kurtosis': kurtosis,
        'main_freq': main_freq,
        'harmonic_ratio': harmonic_ratio,
        'spectrum_energy': spectrum_energy,
        'band_energy': band_energy
    }
    return features


# ==================== 主程序 ====================
if __name__ == "__main__":
    # 路径配置（请根据实际情况修改）
    base_dir = r'D:\PyCharm 2025.2.3\PROJECTS\zhuanzi\data'
    train_mat_dir = os.path.join(base_dir, '1')  # 存放 s00.mat ... s40.mat
    test_mat_dir = os.path.join(base_dir, '2')  # 存放 test1.mat ... test12.mat
    output_dir = os.path.join(base_dir, 'features')  # 输出CSV的目录
    os.makedirs(output_dir, exist_ok=True)

    # ----- 处理训练集（附件1）-----
    train_files = ['s00', 's10', 's20', 's30', 's40']
    train_labels = ['正常', '故障状态1', '故障状态2', '故障状态3', '故障状态4']
    train_rows = []
    for fname, label in zip(train_files, train_labels):
        mat_path = os.path.join(train_mat_dir, fname + '.mat')
        if not os.path.exists(mat_path):
            print(f"警告：{mat_path} 不存在，跳过")
            continue
        mat_data = scipy.io.loadmat(mat_path)
        # 查找信号变量（可能是 fname 本身，也可能是 's1'，我们尝试常见名称）
        var_candidates = [fname, 's1', 's', 'data']
        signal = None
        for var in var_candidates:
            if var in mat_data:
                signal = mat_data[var].flatten()
                break
        if signal is None:
            # 自动取第一个非__变量
            for key in mat_data:
                if not key.startswith('__') and isinstance(mat_data[key], np.ndarray):
                    signal = mat_data[key].flatten()
                    break
        if signal is None:
            print(f"无法从 {mat_path} 中读取信号，跳过")
            continue

        features = compute_features(signal, fs=1000.0, band=(0, 200))
        features['sample_id'] = fname
        features['label'] = label
        train_rows.append(features)

    df_train = pd.DataFrame(train_rows)
    train_csv_path = os.path.join(output_dir, 'train_features.csv')
    df_train.to_csv(train_csv_path, index=False, encoding='utf-8-sig')
    print(f"训练集特征已保存至：{train_csv_path}")

    # ----- 处理测试集（附件2）-----
    test_rows = []
    for i in range(1, 13):
        mat_path = os.path.join(test_mat_dir, f'test{i}.mat')
        if not os.path.exists(mat_path):
            print(f"警告：{mat_path} 不存在，跳过")
            continue
        mat_data = scipy.io.loadmat(mat_path)
        # 测试文件中变量可能是 tt1, tt2 或 test1, test2 等
        signal = None
        for key in mat_data:
            if not key.startswith('__') and isinstance(mat_data[key], np.ndarray):
                signal = mat_data[key].flatten()
                break
        if signal is None:
            print(f"无法从 {mat_path} 中读取信号，跳过")
            continue

        features = compute_features(signal, fs=1000.0, band=(0, 200))
        features['sample_id'] = f'test{i}'
        test_rows.append(features)

    df_test = pd.DataFrame(test_rows)
    test_csv_path = os.path.join(output_dir, 'test_features.csv')
    df_test.to_csv(test_csv_path, index=False, encoding='utf-8-sig')
    print(f"测试集特征已保存至：{test_csv_path}")

    print("\n完成！请检查输出文件。")