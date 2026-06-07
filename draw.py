import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os

# ==================== 设置中文字体 ====================
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# ==================== 配置路径 ====================
FEATURES_DIR = r'D:\PyCharm 2025.2.3\PROJECTS\zhuanzi\data\features'
RESULTS_DIR = r'D:\PyCharm 2025.2.3\PROJECTS\zhuanzi\results'

# 必须与 main.py 中使用的特征列保持一致（11个特征）
FEATURE_COLS = ['mean', 'std', 'cv', 'rms', 'max_abs',
                'skewness', 'kurtosis', 'main_freq', 'harmonic_ratio',
                'spectrum_energy', 'band_energy']
LABEL_ORDER = ['正常', '故障状态1', '故障状态2', '故障状态3', '故障状态4']

def draw_pca():
    print("正在加载数据并绘制 PCA 图...")

    # 1. 加载原始特征数据
    df_train = pd.read_csv(os.path.join(FEATURES_DIR, 'train_features.csv'))
    df_test = pd.read_csv(os.path.join(FEATURES_DIR, 'test_features.csv'))

    X_train = df_train[FEATURE_COLS].values
    y_train = df_train['label'].values
    X_test = df_test[FEATURE_COLS].values
    sample_ids = df_test['sample_id'].values

    # 2. 重新进行标准化（与 main.py 一致）
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. 获取预测结果（如果结果文件存在则读取，否则简单预测）
    result_files = [f for f in os.listdir(RESULTS_DIR) if f.startswith('diagnosis_result')]
    y_pred = None
    if result_files:
        # 读取最新的结果文件中的预测标签
        latest_file = sorted(result_files)[-1]
        with open(os.path.join(RESULTS_DIR, latest_file), 'r', encoding='utf-8') as f:
            lines = f.readlines()
            # 简单解析：跳过表头，读取样本编号和诊断状态
            preds = {}
            for line in lines[2:]: # 从第三行开始是数据
                if line.strip() and '\t' in line:
                    parts = line.strip().split('\t')
                    if len(parts) == 2 and parts[0].startswith('test'):
                        preds[parts[0]] = parts[1]
            if len(preds) == 12:
                y_pred = [preds.get(f'test{i}', '未知') for i in range(1, 13)]

    if y_pred is None:
        # 如果没有结果文件，暂时用占位符
        y_pred = ['预测结果'] * 12

    # 4. 合并数据进行 PCA
    X_all = np.vstack([X_train_scaled, X_test_scaled])
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_all)

    # 5. 绘图
    plt.figure(figsize=(12, 9))

    # 画训练集（五角星标记）
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    for i, label in enumerate(LABEL_ORDER):
        idx = [j for j, l in enumerate(y_train) if l == label]
        if idx:
            plt.scatter(X_pca[idx, 0], X_pca[idx, 1],
                        c=[colors[i]], label=f'训练: {label}', s=200, marker='*', edgecolors='black', zorder=5)

    # 画测试集（圆形标记）
    for i, pred in enumerate(y_pred):
        # 根据预测结果找对应的颜色
        color_idx = LABEL_ORDER.index(pred) if pred in LABEL_ORDER else 0
        plt.scatter(X_pca[5+i, 0], X_pca[5+i, 1],
                    c=[colors[color_idx]], label=f'{sample_ids[i]}: {pred}', alpha=0.7, s=100, zorder=4)
        # 在点旁边标注样本编号
        plt.text(X_pca[5+i, 0] + 0.1, X_pca[5+i, 1] + 0.1, f'test{i+1}', 
                 fontsize=8, ha='left', va='bottom', zorder=6)

    plt.title('PCA可视化：训练集与测试集分布', fontsize=14)
    plt.xlabel(f'第一主成分 PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    plt.ylabel(f'第二主成分 PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    save_path = os.path.join(RESULTS_DIR, 'pca_result.png')
    plt.savefig(save_path, dpi=300)
    print(f"✅ PCA 可视化图已保存至: {save_path}")
    plt.show()

if __name__ == "__main__":
    draw_pca()
