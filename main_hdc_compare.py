

import os
import time
import pickle
import argparse
import random
import numpy as np
import pandas as pd
from tqdm import tqdm

# 化学与机器学习库
from rdkit import Chem
import deepchem as dc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
import sklearn.metrics
from scipy.special import softmax
from sklearn.preprocessing import normalize

# 导入 2026 年最新 SOTA 连续图超维编码器 (根据你的环境确认是否已安装)
from hyper_fingerprints import Encoder

# =====================================================================
# 1. Iterative Feedback HDC Regressor (Inspired by RegHD)
# =====================================================================
class IterativeFeedbackHDRegressor:
    """
    纯正的经典 HDC 迭代反馈回归器 
    - 采用多模型聚类 (Cluster Hypervectors) 解决 Isotropy Trap
    - 基于余弦相似度的 Softmax 置信度加权
    - 误差反馈微调 (Iterative Delta Rule)
    """
    def __init__(self, num_models=4, learning_rate=0.005, cluster_lr=0.05, epochs=100):
        self.num_models = num_models       
        self.learning_rate = learning_rate 
        self.cluster_lr = cluster_lr       
        self.epochs = epochs               
        
    def fit(self, X, y):
        N, D = X.shape
        # 初始化 K 个回归模型向量
        self.models = np.zeros((self.num_models, D))
        
        # 初始化 K 个聚类中心向量 (从训练集中随机抽取异质样本作为初始锚点)
        if self.num_models > 1:
            init_idx = np.random.choice(N, self.num_models, replace=False)
            self.clusters = X[init_idx].copy()
        else:
            self.clusters = np.zeros((1, D))
            
        # 迭代反馈训练
        for epoch in range(self.epochs):
            # 每次 epoch 随机打乱数据，防止顺序偏差
            perm = np.random.permutation(N)
            X_shuffled = X[perm]
            y_shuffled = np.array(y)[perm]
            
            for i in range(N):
                sample = X_shuffled[i]
                target = y_shuffled[i]
                
                if self.num_models > 1:
                    # 1. 计算余弦相似度并转化为置信度 (Softmax)
                    norms = np.linalg.norm(self.clusters, axis=1) * np.linalg.norm(sample) + 1e-8
                    sims = np.dot(self.clusters, sample) / norms
                    weights = softmax(sims)
                    
                    # 2. 加权预测
                    preds = np.dot(self.models, sample)
                    y_pred = np.sum(weights * preds)
                    
                    # 3. 误差反馈更新 (回归模型)
                    error = target - y_pred
                    for k in range(self.num_models):
                        self.models[k] += self.learning_rate * error * weights[k] * sample
                        
                    # 4. 聚类向量更新 (将最相似的中心拉向当前样本)
                    best_k = np.argmax(sims)
                    self.clusters[best_k] += self.cluster_lr * (sample - self.clusters[best_k])
                else:
                    # 单模型退化版
                    y_pred = np.dot(self.models[0], sample)
                    error = target - y_pred
                    self.models[0] += self.learning_rate * error * sample
                    
        return self

    def predict(self, X):
        N = X.shape[0]
        preds_out = np.zeros(N)
        for i in range(N):
            sample = X[i]
            if self.num_models > 1:
                norms = np.linalg.norm(self.clusters, axis=1) * np.linalg.norm(sample) + 1e-8
                sims = np.dot(self.clusters, sample) / norms
                weights = softmax(sims)
                preds = np.dot(self.models, sample)
                preds_out[i] = np.sum(weights * preds)
            else:
                preds_out[i] = np.dot(self.models[0], sample)
        return preds_out

# =====================================================================
# 2. Helper Functions
# =====================================================================
def clean_dataset(X, Y):
    X_clean, Y_clean, X_bad, Y_bad = [], [], [], []
    for x, y in zip(X, Y):
        x_clean = str(x).strip()
        try:
            mol = Chem.MolFromSmiles(x_clean)
            if mol is not None:
                X_clean.append(x_clean)
                Y_clean.append(y)
            else:
                X_bad.append(x)
                Y_bad.append(y)
        except:
            X_bad.append(x)
            Y_bad.append(y)
    return (X_clean, Y_clean, X_bad, Y_bad)

def train_test_split_scaffold(X, Y, data_HV, test_size=0.20, random_state=10):
    frac_valid = test_size / 2
    frac_test = test_size / 2
    frac_train = 1 - test_size
    
    splitter = dc.splits.ScaffoldSplitter()
    dataset = dc.data.NumpyDataset(X=np.array(X), ids=X)
    train_idxs, valid_idxs, test_idxs = splitter.split(dataset, frac_train=frac_train, frac_valid=frac_valid, frac_test=frac_test)
    
    X_tr, Y_tr, X_te, Y_te = [], [], [], []
    for idx in train_idxs:
        X_tr.append(data_HV[idx])
        Y_tr.append(Y[idx])
    for idx in valid_idxs:
        X_te.append(data_HV[idx])
        Y_te.append(Y[idx])
    for idx in test_idxs:
        X_te.append(data_HV[idx])
        Y_te.append(Y[idx])
        
    return (X_tr, X_te, Y_tr, Y_te)

# =====================================================================
# 3. Main Execution
# =====================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Comparative Analysis: Solver vs Iterative HDC')
    
    # Dataset args
    parser.add_argument('--dataset_file', default='https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv', type=str)
    parser.add_argument('--target', default='measured log solubility in mols per litre', type=str)
    parser.add_argument('--mols', default='smiles', type=str)
    
    # Encoder args (HDF)
    parser.add_argument('--dim', default=512, type=int)
    parser.add_argument('--depth', default=3, type=int)
    
    # General Evaluation args
    parser.add_argument('--iterations', default=5, type=int, help="Number of seeded cross-validation runs (n>=5)")
    parser.add_argument('--test_size', default=20, type=int)
    parser.add_argument('--split_type', default="random", type=str, choices=["scaffold", "random"])   
    
    # **核心对比参数**：选择使用 解析求解器 还是 迭代反馈
    parser.add_argument('--model_type', default="iterative", type=str, choices=["solver", "iterative"], 
                        help="Choose the regression paradigm: 'solver' (RidgeCV/FLASH-style) or 'iterative' (RegHD-style)")
    
    # Iterative Feedback 特有超参数 (Hyperparameter Optimization)
    parser.add_argument('--num_models', default=4, type=int, help="Number of cluster models to escape Isotropy Trap")
    parser.add_argument('--epochs', default=100, type=int, help="Training epochs for iterative method")
    parser.add_argument('--lr', default=0.005, type=float, help="Learning rate for iterative method")
    
    args, _ = parser.parse_known_args()

    print("\n" + "="*65)
    print(f"🚀 Running Comparative HDC Framework (Target: {args.split_type.upper()} split)")
    print(f"   Encoder      : HDF (Dim: {args.dim}, Depth: {args.depth}, Normalize: TRUE)")
    print(f"   Decoder Model: {args.model_type.upper()}")
    if args.model_type == "iterative":
        print(f"   Iterative Params: K={args.num_models}, Epochs={args.epochs}, LR={args.lr}")
    print("="*65 + "\n")

    # 加载清洗数据
    dataset = pd.read_csv(args.dataset_file, sep=',', header=0)
    X_raw, Y_raw = list(dataset[args.mols].values), list(dataset[args.target].values)
    X_clean, Y_clean, _, _ = clean_dataset(X_raw, Y_raw)
    print(f"✅ Cleaned data size: {len(X_clean)} valid molecules.\n")

    metrics_dict = {"r2_list": [], "rmse_list": [], "mae_list": [], "random_states": [], "time_list": []}
    max_r2 = -float('inf') 
    best_solver = None

    # 开始交叉验证
    for iteration in range(args.iterations):
        random_state = random.randint(0, 10000)
        
        # [核心1] HDF 图编码 (必须开启 normalize 阻止连续图卷积特征爆炸)
        enc = Encoder(dimension=args.dim, depth=args.depth, seed=random_state, backend="auto", normalize=True)
        data_HV = enc.encode(X_clean)
        
        # 数据集划分
        if args.split_type.lower() == "scaffold":
            X_tr, X_te, Y_tr, Y_te = train_test_split_scaffold(X_clean, Y_clean, data_HV, test_size=args.test_size/100, random_state=random_state)
        else:
            X_tr, X_te, Y_tr, Y_te = train_test_split(data_HV, Y_clean, test_size=args.test_size/100, random_state=random_state)
            
        X_tr, X_te = np.array(X_tr), np.array(X_te)
        
        # [护城河] 缩放 X 和 Y
        # 不缩放 Y 会导致 Iterative 模型的 Delta Rule 梯度爆炸 (NaN)
        x_scaler = StandardScaler()
        X_tr = x_scaler.fit_transform(X_tr)
        X_te = x_scaler.transform(X_te)

        X_tr = normalize(X_tr, norm='l2')
        X_te = normalize(X_te, norm='l2')
        
        y_scaler = StandardScaler()
        Y_tr_scaled = y_scaler.fit_transform(np.array(Y_tr).reshape(-1, 1)).flatten()
        
        start_time = time.time()
        
        # [核心2] 选择回归范式 (The Core Comparison)
        if args.model_type == "solver":
            # Solver-based / Optimization-driven (解析解)
            alphas = np.logspace(-1, 6, 50)
            model = RidgeCV(alphas=alphas)
            model.fit(X_tr, Y_tr_scaled)
            Y_pred_scaled = model.predict(X_te)
            
        elif args.model_type == "iterative":
            # Iterative Feedback-driven (反馈迭代)
            model = IterativeFeedbackHDRegressor(
                num_models=args.num_models, 
                learning_rate=args.lr, 
                cluster_lr=args.lr * 10,  # 聚类通常需要大一点的步伐
                epochs=args.epochs
            )
            model.fit(X_tr, Y_tr_scaled)
            Y_pred_scaled = model.predict(X_te)
            
        run_time = time.time() - start_time
        
        # 逆缩放回到真实的溶解度空间计算物理误差
        Y_pred = y_scaler.inverse_transform(Y_pred_scaled.reshape(-1, 1)).flatten()
        
        # 计算评估指标
        r2 = sklearn.metrics.r2_score(Y_te, Y_pred)
        rmse = np.sqrt(sklearn.metrics.mean_squared_error(Y_te, Y_pred))
        mae = sklearn.metrics.mean_absolute_error(Y_te, Y_pred)
        
        print(f"Iter {iteration+1:02d} | R²: {r2:7.4f} | RMSE: {rmse:7.4f} | Time: {run_time:5.2f}s")
        
        if r2 > max_r2:
            max_r2 = r2
            best_solver = model
        
        metrics_dict["r2_list"].append(r2)
        metrics_dict["rmse_list"].append(rmse)
        metrics_dict["mae_list"].append(mae)
        metrics_dict["random_states"].append(random_state)
        metrics_dict["time_list"].append(run_time)
        
    # 打印最终统计学结果 (用于 Mann-Whitney U test)
    print("\n" + "="*65)
    print(f"📊 Final Validation Results: HDF + {args.model_type.upper()}")
    print("-" * 65)
    print(f"   Avg R²    : {np.mean(metrics_dict['r2_list']):.4f} ± {np.std(metrics_dict['r2_list']):.4f}")
    print(f"   Avg RMSE  : {np.mean(metrics_dict['rmse_list']):.4f} ± {np.std(metrics_dict['rmse_list']):.4f}")
    print(f"   Avg MAE   : {np.mean(metrics_dict['mae_list']):.4f} ± {np.std(metrics_dict['mae_list']):.4f}")
    print(f"   Avg Time  : {np.mean(metrics_dict['time_list']):.2f}s per run")
    print("="*65)

    # 自动保存 (按不同策略和参数分别建文件名，防止覆盖)
    file_suffix = f"HDF_{args.model_type}_{args.dim}dim_{args.split_type}"
    if args.model_type == "iterative":
        file_suffix += f"_K{args.num_models}_Ep{args.epochs}"
        
    os.makedirs("./outputs", exist_ok=True) 
    os.makedirs("./models", exist_ok=True)  
    
    with open(f'./outputs/metrics_{file_suffix}.p', 'wb') as f:
        pickle.dump(metrics_dict, f)
    with open(f'./models/best_model_{file_suffix}.p', 'wb') as f:
        pickle.dump(best_solver, f)
        
    print(f"\n📂 Checkpoints successfully saved using suffix: {file_suffix}")