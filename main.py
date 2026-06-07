import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, LeaveOneOut
from datetime import datetime
import os

# ==================== 配置 ====================
FEATURES_DIR = r'D:\PyCharm 2025.2.3\PROJECTS\zhuanzi\data\features'
RESULTS_DIR = r'D:\PyCharm 2025.2.3\PROJECTS\zhuanzi\results'
THRESHOLD = -0.5          # 决策值阈值（域适应后决策值可能为负）

# 特征列名（使用全部11个特征，频谱能量已修复）
FEATURE_COLS = ['mean', 'std', 'cv', 'rms', 'max_abs', 
                'skewness', 'kurtosis', 'main_freq', 'harmonic_ratio',
                'spectrum_energy', 'band_energy']

LABEL_ORDER = ['正常', '故障状态1', '故障状态2', '故障状态3', '故障状态4']

# ==================== 加载数据 ====================
def load_data():
    train_path = os.path.join(FEATURES_DIR, 'train_features.csv')
    test_path = os.path.join(FEATURES_DIR, 'test_features.csv')
    
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    
    X_train = df_train[FEATURE_COLS].values
    y_train = df_train['label'].values
    X_test = df_test[FEATURE_COLS].values
    sample_ids = df_test['sample_id'].values
    
    print(f"训练集: {X_train.shape}, 标签: {y_train.shape}")
    print(f"测试集: {X_test.shape}, 样本ID: {sample_ids}")
    return X_train, y_train, X_test, sample_ids

# ==================== 应用其它故障阈值 ====================
def apply_other_fault_threshold(decision_vals, y_pred, threshold):
    final_results = []
    for i, dec in enumerate(decision_vals):
        max_dec = np.max(dec)
        if max_dec < threshold:
            final_results.append('其它故障')
        else:
            final_results.append(y_pred[i])
    return final_results

# ==================== 交叉验证评估 ====================
def cross_validate_svm(X, y):
    if len(X) < 2:
        raise ValueError("样本数量过少，无法进行交叉验证")
    
    loo = LeaveOneOut()
    svm_cv = SVC(kernel='rbf', C=0.1, gamma='scale', decision_function_shape='ovr')
    y_pred_cv = cross_val_predict(svm_cv, X, y, cv=loo)
    accuracy = np.mean(y_pred_cv == y)
    return y_pred_cv, accuracy

# ==================== 保存结果到文件 ====================
def save_results(sample_ids, final_results, decision_vals, y_train, y_pred, svm):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(RESULTS_DIR, f"diagnosis_result_{timestamp}.txt")

    with open(filename, 'w', encoding='utf-8') as f:
        # 写入诊断结果表
        f.write("诊断结果表\n")
        f.write("样本编号\t诊断状态\n")
        for sid, res in zip(sample_ids, final_results):
            f.write(f"{sid}\t{res}\n")

        # 决策值矩阵
        f.write("\n决策值矩阵 (12行 × 5列): [正常, 故障状态1, 故障状态2, 故障状态3, 故障状态4]\n")
        f.write("样本编号\t" + "\t".join(LABEL_ORDER) + "\n")
        for i, sid in enumerate(sample_ids):
            dec_str = "\t".join([f"{x:.4f}" for x in decision_vals[i]])
            f.write(f"{sid}\t{dec_str}\n")

        # 【新增】分类置信度分析（替代留一法）
        f.write("\n模型性能评估 (基于决策边界的置信度分析)\n")
        f.write("注：由于训练集仅为5个样本，传统交叉验证失效，此处采用间隔(Margin)分析。\n")
        f.write(f"{'样本编号':<10} {'预测类别':<10} {'最高决策值':<12} {'次高决策값':<12} {'置信间隔':<12} {'可靠性评估'}\n")
        
        for i, sid in enumerate(sample_ids):
            decs = decision_vals[i]
            # 找出最高和次高的决策值
            sorted_decs = np.sort(decs)[::-1]
            max_val = sorted_decs[0]
            second_max_val = sorted_decs[1]
            margin = max_val - second_max_val
            
            # 简单评估逻辑
            reliability = "高" if margin > 1.0 else ("中" if margin > 0.5 else "低")
            
            f.write(f"{sid:<10} {final_results[i]:<10} {max_val:<12.4f} {second_max_val:<12.4f} {margin:<12.4f} {reliability}\n")

        # 参数记录
        f.write("\n参数设置\n")
        f.write(f"SVM核函数: RBF, C={svm.C}, gamma={svm.gamma}, decision_function_shape='{svm.decision_function_shape}'\n")
        f.write(f"其它故障检测阈值: {THRESHOLD}\n")
        f.write(f"特征标准化: 已对{len(FEATURE_COLS)}个特征做Z-score标准化\n")

    print(f"结果已保存至: {filename}")
    return filename

# ==================== 主函数 ====================
def main():
    print("="*60)
    print("转子系统故障诊断 SVM (直接标准化版)")
    print("="*60)
    
    # 1. 加载数据
    X_train_raw, y_train, X_test_raw, sample_ids = load_data()
    
    # 【调试】检查训练标签
    print(f"\n【调试】训练标签: {y_train}")
    print(f"【调试】唯一标签: {np.unique(y_train)}")
    
    # 【调试】检查原始特征形状
    print(f"【调试】原始训练特征形状: {X_train_raw.shape}")
    print(f"【调试】原始测试特征形状: {X_test_raw.shape}")
    
    # 2. 标准化
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    
    # 【调试】检查标准化后的数据
    print(f"\n【调试】标准化后训练集前2行:")
    print(X_train[:2])
    print(f"【调试】训练集均值: {X_train.mean(axis=0)}")
    print(f"【调试】训练集标准差: {X_train.std(axis=0)}")
    print(f"【调试】测试集均值: {X_test.mean(axis=0)}")
    print(f"【调试】测试集标准差: {X_test.std(axis=0)}")
    
    print(f"\n标准化后特征统计:")
    print(f"  训练集 - 均值范围: [{X_train.mean(axis=0).min():.2e}, {X_train.mean(axis=0).max():.2e}]")
    print(f"  训练集 - 标准差范围: [{X_train.std(axis=0).min():.2e}, {X_train.std(axis=0).max():.2e}]")
    print(f"  测试集 - 均值范围: [{X_test.mean(axis=0).min():.2e}, {X_test.mean(axis=0).max():.2e}]")
    print(f"  测试集 - 标准差范围: [{X_test.std(axis=0).min():.2e}, {X_test.std(axis=0).max():.2e}]")
    
    # 3. 训练SVM 
    svm = SVC(kernel='rbf', C=5.0, gamma=0.2, decision_function_shape='ovr')
    svm.fit(X_train, y_train)
    
    # 4. 预测
    y_pred = svm.predict(X_test)
    decision_vals = svm.decision_function(X_test)
    
    # 【调试】检查决策值
    print(f"\n【调试】决策值矩阵形状: {decision_vals.shape}")
    print(f"【调试】决策值前3行:")
    print(decision_vals[:3])
    print(f"【调试】预测结果: {y_pred}")

    # 5. 阈值判定其它故障
    final_results = apply_other_fault_threshold(decision_vals, y_pred, THRESHOLD)

    # 6. 输出结果
    print("\n最终诊断结果:")
    for sid, res in zip(sample_ids, final_results):
        print(f"  {sid}: {res}")
    
    # 7. 保存结果
    save_results(sample_ids, final_results, decision_vals, y_train, y_pred, svm)
    print("\n主程序执行完毕。")

if __name__ == "__main__":
    main()