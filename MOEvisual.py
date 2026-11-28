# -*- coding: utf-8 -*-
"""
整合程序：先使用强化学习（REINFORCE）进行无泄露数据修补，再使用贝叶斯深度神经网络进行分类。
所有随机种子固定，全部使用PyTorch（GPU），保证结果完全可复现。
增加功能：可视化损失/准确率曲线、参数统计、训练/测试时间统计，以及三种融合策略下的t-SNE特征可视化。
"""

from __future__ import absolute_import, division, print_function
import os
import random
import warnings
import argparse
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, classification_report)
from sklearn.manifold import TSNE
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.distributions import Normal

# ========================== 环境设置 ==========================
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # 使用第一块GPU，可修改或删除
os.environ['PYTHONHASHSEED'] = '42'

# ========================== 固定随机种子 ==========================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

warnings.filterwarnings('ignore')


# ==================== 第一部分：PyTorch REINFORCE 数据修补模块 ====================
class PolicyNetwork(nn.Module):
    """策略网络：输入状态（原始特征+掩码），输出对应原始特征维度的均值和标准差"""

    def __init__(self, state_dim, output_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, output_dim)
        self.log_std_head = nn.Parameter(torch.zeros(output_dim))

    def forward(self, x):
        h = self.net(x)
        mean = torch.tanh(self.mean_head(h))  # 输出范围(-1,1)
        log_std = self.log_std_head.clamp(-5, 2)
        std = torch.exp(log_std)
        return mean, std


class RLDataImputer:
    """强化学习（REINFORCE）数据修补器，使用PyTorch，支持GPU"""

    def __init__(self, hidden_dim=64, lr=1e-3, epochs=5000, seed=SEED, device='cuda'):
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.device = device
        self.policy = None
        self.optimizer = None
        self.dim = None

    def fit(self, X_train):
        X = torch.from_numpy(X_train.copy()).float().to(self.device)
        mask = (~torch.isnan(X)).float()
        X[torch.isnan(X)] = 0.0
        self.dim = X.shape[1]

        states = torch.cat([X, mask], dim=1)  # shape: (n_samples, 2*dim)

        self.policy = PolicyNetwork(states.shape[1], self.dim, self.hidden_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.lr)

        torch.manual_seed(self.seed)

        for epoch in tqdm(range(self.epochs), desc="RL插补训练(REINFORCE)"):
            mean, std = self.policy(states)
            dist = Normal(mean, std)

            with torch.no_grad():
                actions = mean + std * torch.randn_like(mean)

            imputed = mask * X + (1 - mask) * actions
            reward = -torch.mean((X - imputed) ** 2, dim=1, keepdim=True)

            log_prob = dist.log_prob(actions).sum(dim=1, keepdim=True)
            loss = -torch.mean(log_prob * reward)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            if (epoch + 1) % 1000 == 0:
                with torch.no_grad():
                    mean_reward = reward.mean().item()
                print(f"Epoch {epoch + 1}, Loss: {loss.item():.6f}, Mean Reward: {mean_reward:.4f}")

    def transform(self, X):
        X = torch.from_numpy(X.copy()).float().to(self.device)
        mask = (~torch.isnan(X)).float()
        X[torch.isnan(X)] = 0.0
        states = torch.cat([X, mask], dim=1)
        with torch.no_grad():
            mean, _ = self.policy(states)
        imputed = mask * X + (1 - mask) * mean
        return imputed.cpu().numpy()


def impute_data_with_rl(input_csv, output_csv, test_size=0.2, device='cuda'):
    """执行无泄露数据修补，返回修补后的完整DataFrame及训练/测试索引"""
    print("=" * 60)
    print("【100%可复现】强化学习(REINFORCE) 无泄露数据修补 (PyTorch GPU)")
    print("=" * 60)

    full_data = pd.read_csv(input_csv)
    features = full_data.iloc[:, :-1]
    labels = full_data.iloc[:, -1]
    feat_names = features.columns

    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=test_size, random_state=SEED, stratify=labels
    )

    rl_imputer = RLDataImputer(epochs=5000, seed=SEED, device=device)
    rl_imputer.fit(X_train.values)

    X_train_rl = rl_imputer.transform(X_train.values)
    X_test_rl = rl_imputer.transform(X_test.values)

    X_train_rl = pd.DataFrame(X_train_rl, columns=feat_names, index=X_train.index)
    X_test_rl = pd.DataFrame(X_test_rl, columns=feat_names, index=X_test.index)

    df_rl_imputed = pd.concat([X_train_rl, X_test_rl]).loc[full_data.index]
    df_rl_imputed[full_data.columns[-1]] = labels.values
    df_rl_imputed.to_csv(output_csv, index=False)
    print(f"✅ RL修补完成！输出文件：{output_csv}")

    train_idx = X_train.index.tolist()
    test_idx = X_test.index.tolist()
    return df_rl_imputed, train_idx, test_idx


# ==================== 第二部分：贝叶斯深度神经网络模型（GPU） ====================
class BayesianLinear(nn.Module):
    def __init__(self, in_features, out_features, prior_sigma=1.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features).normal_(0, 0.02))
        self.weight_logsigma = nn.Parameter(torch.Tensor(out_features, in_features).normal_(-3, 0.1))
        self.bias_mu = nn.Parameter(torch.Tensor(out_features).normal_(0, 0.02))
        self.bias_logsigma = nn.Parameter(torch.Tensor(out_features).normal_(-3, 0.1))
        self.prior_sigma = prior_sigma

    def forward(self, x):
        weight_sigma = torch.exp(self.weight_logsigma)
        bias_sigma = torch.exp(self.bias_logsigma)
        eps_w = torch.randn_like(self.weight_mu)
        eps_b = torch.randn_like(self.bias_mu)
        weight = self.weight_mu + weight_sigma * eps_w
        bias = self.bias_mu + bias_sigma * eps_b
        return F.linear(x, weight, bias)

    def kl_loss(self):
        weight_prior = torch.distributions.Normal(0, self.prior_sigma)
        bias_prior = torch.distributions.Normal(0, self.prior_sigma)
        weight_post = torch.distributions.Normal(self.weight_mu, torch.exp(self.weight_logsigma))
        bias_post = torch.distributions.Normal(self.bias_mu, torch.exp(self.bias_logsigma))
        kl_w = torch.distributions.kl_divergence(weight_post, weight_prior).sum()
        kl_b = torch.distributions.kl_divergence(bias_post, bias_prior).sum()
        return kl_w + kl_b


class KANLayer(nn.Module):
    """KAN层：基于B样条的Kolmogorov-Arnold网络"""

    def __init__(self, in_dim, out_dim, num_knots=5, spline_order=3):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_knots = num_knots
        self.spline_order = spline_order
        self.num_basis = num_knots + spline_order - 1
        self.coeffs = nn.Parameter(torch.Tensor(out_dim, in_dim, self.num_basis))
        nn.init.xavier_uniform_(self.coeffs)
        grid_uniform = torch.linspace(-1, 1, num_knots)
        self.register_buffer('grid', torch.cat([
            grid_uniform.new_full((spline_order,), grid_uniform[0]),
            grid_uniform,
            grid_uniform.new_full((spline_order,), grid_uniform[-1])
        ]))

    def b_spline_basis(self, x):
        batch, in_dim = x.shape
        grid = self.grid.to(x.device)
        x_clamped = torch.clamp(x, grid[0], grid[-1])
        basis = torch.zeros(batch, in_dim, len(grid) - 1, device=x.device)
        for i in range(len(grid) - 1):
            basis[..., i] = ((x_clamped >= grid[i]) & (x_clamped < grid[i + 1])).float()
        for k in range(1, self.spline_order + 1):
            new_basis = torch.zeros(batch, in_dim, len(grid) - k - 1, device=x.device)
            for i in range(len(grid) - k - 1):
                denom1 = grid[i + k] - grid[i]
                denom2 = grid[i + k + 1] - grid[i + 1]
                coeff1 = (x_clamped - grid[i]) / denom1 if denom1 > 0 else 0
                coeff2 = (grid[i + k + 1] - x_clamped) / denom2 if denom2 > 0 else 0
                new_basis[..., i] = coeff1 * basis[..., i] + coeff2 * basis[..., i + 1]
            basis = new_basis
        return basis

    def forward(self, x):
        batch, in_dim = x.shape
        basis = self.b_spline_basis(x)
        output = torch.einsum('bid,oid->bo', basis, self.coeffs)
        return output


class KAN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_knots=5, spline_order=3):
        super().__init__()
        self.layer1 = KANLayer(in_dim, hidden_dim, num_knots, spline_order)
        self.layer2 = KANLayer(hidden_dim, out_dim, num_knots, spline_order)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = self.layer2(x)
        return x


class Expert(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)


class MetaNet(nn.Module):
    def __init__(self, total_input_dim, num_experts, hidden_dim=32):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(total_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_experts),
            nn.Softmax(dim=1)
        )

    def forward(self, all_features_concat):
        return self.fc(all_features_concat)


class MoEMetaFusion(nn.Module):
    def __init__(self, modal_dims, expert_out_dim=64, meta_hidden=32):
        super().__init__()
        self.num_experts = len(modal_dims)
        self.experts = nn.ModuleList([Expert(d, output_dim=expert_out_dim) for d in modal_dims])
        total_input_dim = sum(modal_dims)
        self.meta_net = MetaNet(total_input_dim, self.num_experts, meta_hidden)
        self.output_dim = expert_out_dim

    def forward(self, modal_list):
        all_feats = torch.cat(modal_list, dim=1)
        weights = self.meta_net(all_feats)
        expert_outputs = torch.stack([expert(modal_list[i]) for i, expert in enumerate(self.experts)], dim=1)
        fused = (weights.unsqueeze(-1) * expert_outputs).sum(dim=1)
        return fused, weights


class BayesianPINN(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=32):
        super().__init__()
        self.bayes1 = BayesianLinear(input_dim, hidden_dim)
        self.bayes2 = BayesianLinear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = F.relu(self.bayes1(x))
        x = self.dropout(x)
        x = F.relu(self.bayes2(x))
        return x

    def kl_loss(self):
        return self.bayes1.kl_loss() + self.bayes2.kl_loss()


def physics_residual(features):
    if features.shape[0] < 2:
        return torch.tensor(0.0, device=features.device)
    return features.var(dim=0).mean()


class MoEBayesianKANModel(nn.Module):
    def __init__(self, modal_dims, fusion_out=64, bayes_hidden=64, bayes_out=32, kan_hidden=32):
        super().__init__()
        self.modal_dims = modal_dims
        self.fusion = MoEMetaFusion(modal_dims, expert_out_dim=fusion_out)
        self.bayesian_pinn = BayesianPINN(fusion_out, bayes_hidden, bayes_out)
        self.kan_classifier = KAN(bayes_out, kan_hidden, 2, num_knots=5, spline_order=3)

    def forward(self, modal_list, return_features=False):
        fused, weights = self.fusion(modal_list)
        features = self.bayesian_pinn(fused)
        logits = self.kan_classifier(features)
        if return_features:
            return logits, features, weights
        return logits, weights

    def kl_loss(self):
        return self.bayesian_pinn.kl_loss()

    # ---------- 新增：提取不同融合策略下的特征（用于t-SNE）----------
    def get_fusion_features(self, modal_list, fusion_type='meta_moe'):
        """
        根据融合策略提取贝叶斯网络输出前的特征向量（即fused后的特征）
        fusion_type:
            'concat': 直接拼接所有模态原始特征（无专家，无元学习）
            'moe': 等权重组合专家输出（均匀门控）
            'meta_moe': 元学习门控组合专家输出（当前模型）
        """
        with torch.no_grad():
            if fusion_type == 'concat':
                # 直接拼接原始模态特征
                all_feats = torch.cat(modal_list, dim=1)
                # 为了维度一致，需要将拼接特征映射到与fused相同维度（fusion_out）
                if not hasattr(self, '_concat_proj'):
                    # 动态创建投影层（只在第一次调用时初始化）
                    self._concat_proj = nn.Linear(all_feats.shape[1], self.fusion.output_dim).to(all_feats.device)
                fused = self._concat_proj(all_feats)
            elif fusion_type == 'moe':
                # 等权重专家融合
                expert_outputs = torch.stack([expert(modal_list[i]) for i, expert in enumerate(self.fusion.experts)],
                                             dim=1)
                weights = torch.ones(expert_outputs.shape[0], expert_outputs.shape[1], device=expert_outputs.device) / \
                          expert_outputs.shape[1]
                fused = (weights.unsqueeze(-1) * expert_outputs).sum(dim=1)
            elif fusion_type == 'meta_moe':
                # 原有元学习门控融合
                fused, _ = self.fusion(modal_list)
            else:
                raise ValueError(f"Unknown fusion_type: {fusion_type}")
            features = self.bayesian_pinn(fused)
        return features.cpu().numpy()


# ==================== 数据集类 ====================
class MyDataset(Dataset):
    def __init__(self, df, modal_cols, scalers=None, fit_scaler=False):
        self.labels = df['label'].values.astype(np.int64)
        self.modal_data = []
        self.modal_dims = []
        for name, cols in modal_cols.items():
            if isinstance(cols, tuple):
                data = df.iloc[:, cols[0]:cols[1]].values.astype(np.float32)
            else:
                data = df.iloc[:, cols].values.astype(np.float32)
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
            self.modal_data.append(data)
            self.modal_dims.append(data.shape[1])
            print(f"模态 {name} 特征维度: {data.shape[1]}")

        self.scalers = []
        for i in range(len(self.modal_data)):
            if fit_scaler:
                scaler = StandardScaler()
                self.modal_data[i] = scaler.fit_transform(self.modal_data[i])
                self.scalers.append(scaler)
            else:
                scaler = scalers[i]
                self.modal_data[i] = scaler.transform(self.modal_data[i])
            self.modal_data[i] = np.nan_to_num(self.modal_data[i])
        self.num_samples = len(self.labels)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        modal_list = [torch.tensor(self.modal_data[i][idx], dtype=torch.float32)
                      for i in range(len(self.modal_data))]
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return modal_list, label


def collate_fn(batch):
    modal_lists, labels = zip(*batch)
    num_modals = len(modal_lists[0])
    batch_modals = []
    for i in range(num_modals):
        batch_modals.append(torch.stack([m[i] for m in modal_lists], dim=0))
    labels = torch.stack(labels, dim=0)
    return batch_modals, labels


# ==================== 训练函数（返回历史记录，GPU） ====================
def train_model(model, train_loader, val_loader, epochs=200, lr=1e-3, device='cuda',
                lambda_phys=0.01, lambda_kl=0.001, patience=30):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    criterion = nn.CrossEntropyLoss()

    best_auc = 0.0
    patience_counter = 0
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_acc': [],
        'val_auc': [],
        'epoch_times': []
    }

    for epoch in range(epochs):
        start_epoch = time.time()

        model.train()
        total_loss = 0
        total_ce = 0
        total_phys = 0
        total_kl = 0

        for modal_list, labels in train_loader:
            modal_list = [m.to(device) for m in modal_list]
            labels = labels.to(device)

            logits, weights = model(modal_list)
            ce_loss = criterion(logits, labels)

            _, features, _ = model(modal_list, return_features=True)
            phys_loss = physics_residual(features)
            kl_loss = model.kl_loss()

            loss = ce_loss + lambda_phys * phys_loss + lambda_kl * kl_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            total_ce += ce_loss.item()
            total_phys += phys_loss.item()
            total_kl += kl_loss.item()

        avg_train_loss = total_loss / len(train_loader)

        # 验证
        model.eval()
        all_preds, all_labels, all_probs = [], [], []
        val_loss = 0
        with torch.no_grad():
            for modal_list, labels in val_loader:
                modal_list = [m.to(device) for m in modal_list]
                labels = labels.to(device)
                logits, _ = model(modal_list)
                loss = criterion(logits, labels)
                val_loss += loss.item()
                probs = F.softmax(logits, dim=1)
                preds = logits.argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        val_acc = accuracy_score(all_labels, all_preds)
        val_auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.5

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)
        history['val_auc'].append(val_auc)

        epoch_time = time.time() - start_epoch
        history['epoch_times'].append(epoch_time)

        print(f"Epoch {epoch + 1}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}, "
              f"val_acc={val_acc:.4f}, val_auc={val_auc:.4f}, time={epoch_time:.2f}s")

        scheduler.step(val_auc)

        if val_auc > best_auc:
            best_auc = val_auc
            patience_counter = 0
            torch.save(model.state_dict(), "best_model.pth")
            print(f"  -> 保存最佳模型 (AUC={val_auc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"早停于 epoch {epoch + 1}，最佳 AUC {best_auc:.4f}")
                break

    print(f"训练完成。最佳验证 AUC: {best_auc:.4f}")
    model.load_state_dict(torch.load("best_model.pth"))
    model.to(device)
    model.eval()
    return model, history


# ==================== 绘图函数 ====================
def plot_training_history(history, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    epochs = len(history['train_loss'])
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.plot(range(1, epochs + 1), history['train_loss'], label='Train Loss')
    plt.plot(range(1, epochs + 1), history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 3, 2)
    plt.plot(range(1, epochs + 1), history['val_acc'], label='Val Accuracy', color='green')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Validation Accuracy')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 3, 3)
    plt.plot(range(1, epochs + 1), history['val_auc'], label='Val AUC', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.title('Validation AUC')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_history.png'), dpi=300)
    plt.close()
    print(f"训练曲线已保存至: {os.path.join(save_dir, 'training_history.png')}")


def visualize_tsne(features_dict, labels, save_dir):
    """
    features_dict: dict, key为融合策略名称，value为特征矩阵 (n_samples, feat_dim)
    labels: 真实标签
    """
    os.makedirs(save_dir, exist_ok=True)
    # 设置 t-SNE 参数（固定随机种子保证可复现）
    tsne = TSNE(n_components=2, random_state=SEED, perplexity=30, n_iter=1000)

    n_methods = len(features_dict)
    fig, axes = plt.subplots(1, n_methods, figsize=(5 * n_methods, 4))
    if n_methods == 1:
        axes = [axes]

    for ax, (name, feats) in zip(axes, features_dict.items()):
        print(f"正在对 {name} 进行 t-SNE 降维...")
        feats_2d = tsne.fit_transform(feats)
        # 绘制散点图，按真实标签着色
        scatter = ax.scatter(feats_2d[:, 0], feats_2d[:, 1], c=labels, cmap='coolwarm', alpha=0.7, s=10)
        ax.set_title(f"Fusion: {name}")
        ax.set_xlabel("t-SNE dimension 1")
        ax.set_ylabel("t-SNE dimension 2")
        ax.legend(*scatter.legend_elements(), title="Label")
        ax.grid(True)

    plt.tight_layout()
    save_path = os.path.join(save_dir, 'tsne_comparison.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"t-SNE 对比图已保存至: {save_path}")


# ==================== 主程序 ====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_csv', type=str, default='all_feat_with_label特征.csv',
                        help='原始含缺失值的CSV文件')
    parser.add_argument('--output_rl', type=str, default='%100无泄露RL修补_结果.csv',
                        help='RL修补输出文件')
    parser.add_argument('--test_size', type=float, default=0.2, help='测试集比例')
    parser.add_argument('--val_size', type=float, default=0.1, help='验证集比例（从训练集中划分）')
    parser.add_argument('--output_dir', type=str, default='results', help='输出目录（保存曲线等）')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'],
                        help='设备选择，默认cuda')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    # -------------------- 第一步：数据修补（无泄露） --------------------
    imputed_df, train_idx, test_idx = impute_data_with_rl(
        input_csv=args.input_csv,
        output_csv=args.output_rl,
        test_size=args.test_size,
        device=device
    )

    # -------------------- 第二步：准备模型数据 --------------------
    modal_cols = {
        'app': (0, 26),  # 前26列为app特征
        'sms': (26, 37),  # 27-37列为短信特征
        'voc': (37, 46),  # 38-46列为通话特征
        'user': (46, 55)  # 47-55列为用户画像特征
    }

    train_df = imputed_df.loc[train_idx].reset_index(drop=True)
    test_df = imputed_df.loc[test_idx].reset_index(drop=True)

    train_indices, val_indices = train_test_split(
        np.arange(len(train_df)), test_size=args.val_size,
        random_state=SEED, stratify=train_df['label'].values
    )
    train_set_df = train_df.iloc[train_indices].reset_index(drop=True)
    val_set_df = train_df.iloc[val_indices].reset_index(drop=True)

    train_dataset = MyDataset(train_set_df, modal_cols, fit_scaler=True)
    val_dataset = MyDataset(val_set_df, modal_cols, scalers=train_dataset.scalers, fit_scaler=False)
    test_dataset = MyDataset(test_df, modal_cols, scalers=train_dataset.scalers, fit_scaler=False)

    modal_dims = train_dataset.modal_dims
    print("模态维度:", modal_dims)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)

    # -------------------- 第三步：模型训练与评估（GPU） --------------------
    model = MoEBayesianKANModel(
        modal_dims=modal_dims,
        fusion_out=128,
        bayes_hidden=64,
        bayes_out=16,
        kan_hidden=32
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"模型大小: {total_params / 1e6:.2f} MParams")

    train_start_time = time.time()
    model, history = train_model(model, train_loader, val_loader,
                                 epochs=50, lr=1e-3, device=device,
                                 lambda_phys=0.01, lambda_kl=0.001, patience=25)
    total_train_time = time.time() - train_start_time
    avg_epoch_time = np.mean(history['epoch_times']) if history['epoch_times'] else 0
    print(f"\n总训练时间: {total_train_time:.2f} 秒")
    print(f"平均每轮训练时间: {avg_epoch_time:.2f} 秒 (共 {len(history['epoch_times'])} 轮)")

    plot_training_history(history, args.output_dir)

    test_start_time = time.time()
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for modal_list, labels in test_loader:
            modal_list = [m.to(device) for m in modal_list]
            labels = labels.to(device)
            logits, _ = model(modal_list)
            probs = F.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
    test_infer_time = time.time() - test_start_time

    print("\n=== 测试集评估结果（加权指标） ===")
    weighted_acc = accuracy_score(all_labels, all_preds)
    weighted_prec = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    weighted_rec = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    auc = roc_auc_score(all_labels, all_probs)
    print(f"加权准确率: {weighted_acc:.8f}, 加权精确率: {weighted_prec:.8f}, "
          f"加权召回率: {weighted_rec:.8f}, 加权F1: {weighted_f1:.8f}, AUC: {auc:.8f}")
    print(f"\n测试集总推理时间: {test_infer_time:.8f} 秒")
    print("\n分类报告:")
    print(classification_report(all_labels, all_preds, target_names=['非诈骗', '诈骗']))

    # -------------------- 第四步：t-SNE 可视化（三种融合策略） --------------------
    print("\n开始提取三种融合策略下的特征用于 t-SNE...")
    # 收集整个测试集的所有模态列表和标签
    all_modal_lists = []
    all_test_labels = []
    for modal_list, labels in test_loader:
        modal_list_gpu = [m.to(device) for m in modal_list]
        all_modal_lists.append(modal_list_gpu)
        all_test_labels.extend(labels.numpy())
    # 将所有batch的模态数据合并
    merged_modal_list = []
    for i in range(len(modal_dims)):
        merged_modal_list.append(torch.cat([batch[i] for batch in all_modal_lists], dim=0))

    # 定义三种策略
    fusion_types = ['concat', 'moe', 'meta_moe']
    names = {
        'concat': 'Simple Concatenation',
        'moe': 'Uniform MoE',
        'meta_moe': 'Meta-Learning MoE (Proposed)'
    }
    features_dict = {}
    for ftype in fusion_types:
        feats = model.get_fusion_features(merged_modal_list, fusion_type=ftype)
        features_dict[names[ftype]] = feats
        print(f"  {names[ftype]} 特征形状: {feats.shape}")

    # 调用 t-SNE 可视化
    visualize_tsne(features_dict, np.array(all_test_labels), args.output_dir)


if __name__ == '__main__':
    main()