# MoE–Bayesian–KAN 电信诈骗识别框架

（Meta-Gated MoE Fusion + Bayesian PINN + KAN Classifier，PyTorch / GPU 实现）

面向运营商级通信行为特征表（App 使用、短信、通话、用户画像四类模态）的二分类建模框架，用于识别疑似电信诈骗号码。整条流水线全部由 PyTorch 在 GPU 上完成，随机种子、数据划分、插补与采样过程全部固定，同一份数据与同一台机器上可逐位复现。

---

## 1. 项目定位

与常见的"堆模块"式实现不同，本仓库把每个模块放在它真正起作用的位置，并分别提供对应消融脚本以支撑"模块是否有效"的验证：

| 环节 | 作用 | 对应脚本 |
| --- | --- | --- |
| REINFORCE 数据修补 | 在训练集上学习缺失维度的条件分布，避免用全表统计量造成标签/测试集泄漏 | 主脚本内置 |
| 元学习门控 MoE 融合 | 为 App / 短信 / 通话 / 用户画像四类模态各配一个专家，由元网络按样本动态加权 | 主脚本内置 |
| 贝叶斯特征提取（Bayesian + 特征方差正则） | 权重后验采样（重参数化 + KL），同时用特征方差项约束表示紧致度 | 主脚本内置 |
| KAN 分类头 | 以 B 样条基函数替代固定激活，提升特征到决策边界的非线性拟合能力 | 主脚本内置 |

> 说明：仓库中的 `physics_residual` 是对融合特征的方差施加惩罚（`features.var(dim=0).mean()`），属于**物理启发的正则项**，不是 PDE 残差。文中一律按"特征方差正则"表述，避免与严格意义的 PINN 混淆。

---

## 2. 环境要求

- Python 3.10 – 3.12（已在 3.12.11 上验证）
- 支持 CUDA 的 GPU（代码默认 `cuda`，无卡时自动回落到 `cpu`，但 REINFORCE 插补的 5000 轮迭代在 CPU 上非常慢）
- 依赖清单见 `requirements1.txt`

关键版本约束只有一条需要留意：`scikit-learn` 必须 < 1.5。`MOEvisual.py` / `PINNvisua.py` 中的 t-SNE 使用 `n_iter=1000` 参数，该参数在 sklearn 1.5 起被 `max_iter` 取代并会触发告警/报错。

## 3. 安装

```bash
# 建议先建虚拟环境
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate

# GPU 版 PyTorch（torch 2.6.0 官方 Linux 轮子默认即 cu124）
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# 其余依赖
pip install -r requirements1.txt
```

验证安装：

```bash
python -c "import torch, sklearn, pandas, numpy, matplotlib, tqdm; \
print(torch.__version__, torch.cuda.is_available(), sklearn.__version__)"
```

---

## 4. 数据说明

样例数据为 `all_feat_with_label特征.csv`，UTF-8 编码，首行为表头。

| 项目 | 取值 |
| --- | --- |
| 样本数 | 6106 |
| 特征列 / 总列数 | 55 / 56（最后一列 `label` 为标签） |
| 标签 | `0`（非诈骗）= 4144，`1`（诈骗）= 1962（约 1:2.1，轻度不平衡） |
| 缺失情况 | 1530 行存在缺失，共 7062 个缺失单元（约 2.1% 单元格） |

四类模态按列索引切分（`modal_cols`，定义在各脚本 `main()` 内）：

| 模态 | 列区间（左闭右开） | 维度 | 内容 |
| --- | --- | --- | --- |
| `app` | `(0, 26)` | 26 | App 安装/使用类特征（`opposite_count`、`imeis`、`voccalltype1` 等） |
| `sms` | `(26, 37)` | 11 | 短信量与短信时段类特征（`sms_count`、`sms_nunique`、`sms_rate` 等） |
| `voc` | `(37, 46)` | 9 | 通话行为类特征（`calltype_*`、`hour_mode*`、`day_mode*`） |
| `user` | `(46, 55)` | 9 | 用户画像/消费类特征（`busi_count`、`flow_*`、`arpu_*`） |

列顺序若被改动，需同步修改脚本中的 `modal_cols`，否则模态会错位。

### 数据划分（防泄漏设计）

1. 先按 `label` 分层切分：训练 80% / 测试 20%（`test_size=0.2`）；
2. 再在**训练集内部**分层切出 10% 作为验证集（`val_size=0.1`）。

最终约为 **72% / 8% / 20%**（≈4397 / 488 / 1221 条）。三个关键约束：

- REINFORCE 插补器只在训练集上 `fit`，验证/测试集仅 `transform`；
- `StandardScaler` 只在训练集上 `fit`，验证/测试复用同一组 scaler；
- 行索引在切分后保留（`impute_data_with_rl` 返回 `train_idx` / `test_idx`），插补结果按原索引回填，避免拼接顺序错乱。

---

## 5. 运行

主实验（完整模型）：

```bash
python MMMAIN-GPU.py \
  --input_csv "all_feat_with_label特征.csv" \
  --output_rl "%100无泄露RL修补_结果.csv" \
  --output_dir results \
  --device cuda
```

常用参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--input_csv` | `all_feat_with_label特征.csv` | 含缺失值的原始 CSV |
| `--output_rl` | `%100无泄露RL修补_结果.csv` | RL 插补后的完整数据落盘路径 |
| `--test_size` | `0.2` | 测试集比例 |
| `--val_size` | `0.1` | 从训练集内再切出的验证集比例 |
| `--output_dir` | `results` | 曲线、模型权重输出目录 |
| `--device` | `cuda` | `cuda` / `cpu`；无 GPU 时自动回落 |

训练配置（`MMMAIN-GPU.py` 内写死，改需编辑源码）：`epochs=100`、`lr=1e-3`、`AdamW(weight_decay=1e-4)`、`batch_size=32`、`lambda_phys=0.01`、`lambda_kl=0.001`、`patience=25`（按验证 AUC 早停）、梯度裁剪 `1.0`、`ReduceLROnPlateau(factor=0.5, patience=5)`。

---

## 6. 脚本清单

### 主程序

| 文件 | 内容 |
| --- | --- |
| `MMMAIN-GPU.py` | 完整流水线：REINFORCE 插补 → 元门控 MoE 融合 → 贝叶斯特征（含方差正则 + KL）→ KAN 分类 → 评估与曲线。`fusion_out=64, bayes_hidden=64, bayes_out=32, kan_hidden=32`，训练 100 epoch |

### 消融实验

| 文件 | 去掉的部分 | 剩余结构 | 备注 |
| --- | --- | --- | --- |
| `-data imputaton.py` | 整个 REINFORCE 插补 + tqdm | 贝叶斯 + 方差正则 + MoE + KAN | 输入数据**必须是已补全的 CSV**；用于验证"插补模块贡献" |
| `-MOE.py` | 元学习门控 MoE | 四模态直接 `torch.cat` 后接贝叶斯 + KAN（`BayesianKANModel`） | 用于验证"门控融合 vs 朴素拼接" |
| `-PINN.py` | 特征方差正则项 | 损失退化为 `CE + λ_kl·KL` | 用于验证"方差正则贡献"，训练 50 epoch |
| `-kan.py` | 特征方差正则项 | 同上，损失 `CE + λ_kl·KL` | 与 `-PINN.py` 实现等价（逐行 diff 只差注释），保留其一即可 |

### 鲁棒性与可视化

| 文件 | 内容 |
| --- | --- |
| `nosize.py` | 噪声鲁棒性实验：插补只做一次，随后在**训练集**上按 0% / 5% / 10% / 15% 比例注入高斯噪声（`mean=10, std=500`），验证集与测试集保持干净；每个比例重新拟合 scaler、重训模型（50 epoch），结果汇总到 `summary_noise_exp.csv` |
| `MOEvisual.py` | 融合策略对比的 t-SNE：`concat`（拼接后线性投影对齐维度）、`moe`（专家等权平均）、`meta_moe`（元门控，本方案），三图并排输出 `tsne_comparison.png` |
| `PINNvisua.py` | 特征提取器对比的 t-SNE：`PureBayesian`、`PurePINN`（普通 MLP + 方差正则）、`BayesianPINN`（本方案）三分支共用同一融合输入，输出 `tsne_feature_visual.png`，默认采样 1000 条（`--tsne_sample`） |

> 注意：`-kan.py` 若要承担"KAN 消融"的角色，当前实现并不成立——它只删了方差正则，分类头仍是 KAN。真正的 KAN 消融需把 `kan_classifier` 换成同维度 MLP 分类头。

### 其余文件

| 文件 | 说明 |
| --- | --- |
| `all_feat_with_label特征.csv` | 样例数据集 |
| `requirements1.txt` | 依赖清单（本文档配套） |
| `README.md` | 本文档 |

---

## 7. 模型结构

```
输入 x：[app(26) | sms(11) | voc(9) | user(9)]
   │  每模态独立 StandardScaler（fit 仅在训练集）
   ▼
① MoEMetaFusion
   Expert_i: Linear→ReLU→Dropout(0.2)→Linear，输出 64 维
   MetaNet: 拼接(x)→Linear(32)→ReLU→Linear(4)→Softmax → 门控权重 w
   fused = Σ w_i · Expert_i(x_i)          # 64 维
   ▼
② BayesianPINN（本方案为贝叶斯 + 方差正则）
   BayesianLinear(64→64)→ReLU→Dropout(0.2)→BayesianLinear(64→32)→ReLU
   BayesianLinear: μ、logσ 为可学习参数，前向 w = μ + exp(logσ)·ε，ε~N(0,1)
   每层 KL(q(w)‖N(0,1)) 求和，作为 kl_loss
   ▼
③ KAN 分类头
   KANLayer(32→32)→ReLU→KANLayer(32→2)
   每层为每个 (输入维, 输出维) 学习一组 B 样条系数，grid 固定 [-1,1]、
   num_knots=5、spline_order=3（三次样条），输出 2 类 logits
```

损失函数：

\[
\mathcal{L} = \mathcal{L}_{CE} + \lambda_{phys}\cdot \operatorname{mean}\big(\operatorname{Var}(\mathbf{h})\big) + \lambda_{kl}\cdot \mathrm{KL}
\]

其中 \(\mathbf{h}\) 为贝叶斯分支输出特征，\(\lambda_{phys}=0.01\)、\(\lambda_{kl}=0.001\)（`nosize.py` 中 `bayes_out` 改为 16、`epochs=50`，其余同主脚本）。

REINFORCE 插补（`RLDataImputer`）：

- 状态 `s = [x_obs ⊕ mask]`（`2·d` 维，缺失位置先置 0）；
- 策略 `π(a|s) = N(μ_θ(s), σ_θ(s))`，`μ` 经 `tanh` 限幅到 (-1,1)，`logσ` 限幅 [-5, 2]；
- 动作 `a` 仅作用于缺失维度，观测维度原样保留：`x_imp = mask·x + (1-mask)·a`；
- 奖励 `r = -MSE(x, x_imp)`，损失 `-E[log π(a|s)·r]`，5000 轮，`lr=1e-3`，`Adam`；
- 推理阶段取策略均值 `μ` 作为填补值（不采样），保证确定性。

---

## 8. 输出与评估

主脚本运行后在 `--output_dir` 下生成：

| 文件 | 内容 |
| --- | --- |
| `training_history.png` | 三联图：训练/验证 Loss、验证 Accuracy、验证 AUC（300 dpi） |
| `best_model.pth` | 验证 AUC 最优的权重（脚本内写死在当前工作目录） |
| `%100无泄露RL修补_结果.csv` | 插补后的完整数据（与原表同索引、同列序） |

`nosize.py` 额外生成 `training_history_noise_{0,5,10,15}.png`、`model_noise_{0,5,10,15}.pth` 与 `summary_noise_exp.csv`（字段：`noise_ratio`、`train_time_sec`、`test_infer_time_sec`、`val_best_auc`、`test_weighted_acc`、`test_weighted_prec`、`test_weighted_rec`、`test_weighted_f1`、`test_auc`）。

评估指标统一在**测试集**上计算（`average='weighted'`，`zero_division=0`）：Accuracy、Weighted Precision、Weighted Recall、Weighted F1、AUC（正类概率），并打印 `classification_report`（`target_names=['非诈骗','诈骗']`）。同时输出总参数量、可训练参数量、模型体积（MParams）、总训练时间、平均每 epoch 时间、测试集总推理时间。

由于数据与划分固定，各脚本的输出可直接横向对比，作为论文表格中的消融行。

---

## 9. 可复现性

- `SEED = 42`，同步作用于 `random`、`numpy`、`torch`、`torch.cuda`；
- `cudnn.deterministic = True`、`cudnn.benchmark = False`、`PYTHONHASHSEED=42`；
- 数据划分、噪声采样、t-SNE 采样、`DataLoader` 的 `worker_init_fn` 均绑定同一随机源；
- 贝叶斯分支含随机采样，理论上不保证逐位一致，但同种子下指标波动通常在千分位以内。

---

## 10. 已知问题与改进建议

1. **插补奖励的方向性偏差**：`reward = -MSE(x, x_imp)` 中 `x` 在缺失位置已被置 0，因此缺失维度的填补值会被拉向 0，而非该维度的条件均值。建议改为只在观测维度上计算重构误差，或引入掩码加权的负对数似然奖励。
2. **主脚本每步前向两次**：`model(modal_list)` 与 `model(modal_list, return_features=True)` 各调一次，贝叶斯分支每次重采样权重，导致 `ce_loss` 与 `phys_loss` 用的不是同一组采样权重，且耗时翻倍。建议改为单次前向返回 `logits, features, weights`。
3. **`physics_residual` 语义**：本质是特征方差惩罚，与偏微分方程残差无关；论文中若称 PINN 需补上真正的物理/领域约束（例如按通话时长的守恒或单调性约束）。
4. **`best_model.pth` 落在工作目录**：多脚本并发或切换 `--output_dir` 时会互相覆盖，`-MOE.py` 已改为传入 `best_model_path`，其余脚本建议统一。
5. **模态切分依赖列位置**：列顺序变动会静默错位，建议改为按列名列表切分。
6. **`-kan.py` 与 `-PINN.py` 重复**：两者实现一致，建议合并；若需 KAN 消融，应替换分类头。
7. **t-SNE 的 `n_iter`**：sklearn ≥ 1.5 会失效，升级库时需改为 `max_iter`。
8. **类别不平衡**：正类占比 32%，当前仅用 `CrossEntropyLoss`；如需提升召回，可加 `class_weight` 或 focal loss，并在报告中同时给出少数类 P/R/F1。

---

## 11. 目录结构

```
.
├── MMMAIN-GPU.py              # 主程序（完整模型）
├── -data imputaton.py         # 消融：去掉 RL 插补
├── -MOE.py                    # 消融：去掉元门控 MoE（改朴素拼接）
├── -PINN.py                   # 消融：去掉特征方差正则
├── -kan.py                    # 消融：同 -PINN.py（实现等价，待整理）
├── nosize.py                  # 实验：训练集高斯噪声鲁棒性（0/5/10/15%）
├── MOEvisual.py               # 可视化：三种融合策略 t-SNE 对比
├── PINNvisua.py               # 可视化：Bayes / PINN / BayesPINN 特征 t-SNE
├── all_feat_with_label特征.csv # 数据集（6106×56）
├── requirements1.txt          # 依赖清单
└── README.md                  # 本文档
```

运行产物（`results/`、`results_noise_exp/`、`best_model.pth`、插补 CSV）不入库。

> （注：部分内容由豆包 AI 生成）