import pandas as pd
import numpy as np

train_path = r'D:\PyCharm 2025.2.3\PROJECTS\zhuanzi\data\features\train_features.csv'
test_path = r'D:\PyCharm 2025.2.3\PROJECTS\zhuanzi\data\features\test_features.csv'

EXPECTED_FEATURES = [
    'mean', 'std', 'cv', 'rms', 'max_abs',
    'skewness', 'kurtosis', 'main_freq', 'harmonic_ratio',
    'spectrum_energy', 'band_energy'
]

print("=" * 60)
print("振动信号特征提取检验报告")
print("=" * 60)

df_train = pd.read_csv(train_path)
df_test = pd.read_csv(test_path)

print("\n【1. 基本信息检查】")
print(f"训练集形状: {df_train.shape}")
print(f"测试集形状: {df_test.shape}")
print(f"期望特征数量: {len(EXPECTED_FEATURES)}")
print(f"实际特征数量: {len([c for c in df_train.columns if c not in ['sample_id', 'label']])}")

print("\n训练集列名:", list(df_train.columns))
print("测试集列名:", list(df_test.columns))

missing_features = [f for f in EXPECTED_FEATURES if f not in df_train.columns]
if missing_features:
    print(f"\n⚠️ 缺失特征: {missing_features}")
else:
    print(f"\n✓ 所有期望特征均已提取")

num_cols = [c for c in df_train.columns if c not in ['sample_id', 'label']]
num_cols_test = [c for c in df_test.columns if c != 'sample_id']

print("\n【2. 数据质量检查】")
print("训练集缺失值:")
null_counts = df_train[num_cols].isnull().sum()
if null_counts.sum() == 0:
    print("  ✓ 无缺失值")
else:
    print(null_counts[null_counts > 0])

print("\n训练集无穷值检查:")
inf_mask = df_train[num_cols].isin([np.inf, -np.inf])
if not inf_mask.any().any():
    print("  ✓ 无无穷值")
else:
    print(f"  ⚠️ 发现无穷值位于: {inf_mask.any()[inf_mask.any()].index.tolist()}")

print("\n测试集缺失值:")
null_counts_test = df_test[num_cols_test].isnull().sum()
if null_counts_test.sum() == 0:
    print("  ✓ 无缺失值")
else:
    print(null_counts_test[null_counts_test > 0])

print("\n【3. 特征统计摘要】")
print("-" * 60)
print(f"{'特征名':<18} {'最小值':>12} {'最大值':>12} {'均值':>12} {'标准差':>12}")
print("-" * 60)
for col in num_cols:
    vals = df_train[col]
    print(f"{col:<18} {vals.min():>12.6e} {vals.max():>12.6e} {vals.mean():>12.6e} {vals.std():>12.6e}")
print("-" * 60)

print("\n【4. 异常值检测（训练集）】")
print("检测标准: 特征值超出 均值±3倍标准差 范围")
anomaly_cols = []
for col in num_cols:
    mean_val = df_train[col].mean()
    std_val = df_train[col].std()
    if std_val > 0:
        lower = mean_val - 3 * std_val
        upper = mean_val + 3 * std_val
        anomaly_count = ((df_train[col] < lower) | (df_train[col] > upper)).sum()
        if anomaly_count > 0:
            print(f"  {col}: {anomaly_count} 个异常值 (范围: [{lower:.4e}, {upper:.4e}])")
            anomaly_cols.append(col)
if not anomaly_cols:
    print("  ✓ 未检测到明显异常值")

print("\n【5. 训练集与测试集分布对比】")
print("-" * 60)
print(f"{'特征名':<18} {'训练均值':>12} {'测试均值':>12} {'比值':>8} {'状态':<6}")
print("-" * 60)
for col in num_cols:
    train_mean = df_train[col].mean()
    test_mean = df_test[col].mean()
    ratio = test_mean / (train_mean + 1e-12)
    if 0.1 <= ratio <= 10:
        status = "✓"
    else:
        status = "⚠️"
    print(f"{col:<18} {train_mean:>12.4e} {test_mean:>12.4e} {ratio:>8.4f} {status}")
print("-" * 60)

print("\n【6. 特征有效性验证】")
for col in num_cols:
    vals = df_train[col]
    if np.abs(vals.mean()) < 1e-10 and np.abs(vals.std()) < 1e-10:
        print(f"  ⚠️ {col}: 几乎为零，可能无效")
    elif vals.std() == 0:
        print(f"  ⚠️ {col}: 标准差为零，无区分度")
    else:
        print(f"  ✓ {col}: 有效")

print("\n" + "=" * 60)
print("检验完成")
print("=" * 60)