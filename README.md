# MoE–Bayesian–KAN Telecom Fraud Identification Framework

(Meta-Gated MoE Fusion + Bayesian PINN + KAN Classifier, PyTorch / GPU Implementation)

A binary classification modeling framework for carrier-grade communication behavior feature tables (four modalities: App usage, SMS, calls, and user profile), used to identify suspected telecom fraud numbers. The entire pipeline is completed by PyTorch on GPU. Random seeds, data splits, imputation, and sampling processes are all fixed, so it is bitwise reproducible on the same data and the same machine.

---

## 1. Project Positioning

Unlike common "module-stacking" implementations, this repository places each module where it actually takes effect and provides corresponding ablation scripts to support validation of "whether the module is effective":

| Stage | Role | Corresponding Script |
| --- | --- | --- |
| REINFORCE data imputation | Learns conditional distributions of missing dimensions on the training set, avoiding label/test-set leakage caused by using full-table statistics | Built into the main script |
| Meta-learning gated MoE fusion | Assigns one expert to each of the four modalities—App / SMS / calls / user profile—and dynamically weights them per sample via a meta-network | Built into the main script |
| Bayesian feature extraction (Bayesian + feature variance regularization) | Weight posterior sampling (reparameterization + KL), while using a feature variance term to constrain representation compactness | Built into the main script |
| KAN classification head | Replaces fixed activations with B-spline basis functions, improving nonlinear fitting from features to decision boundary | Built into the main script |

> Note: `physics_residual` in the repository applies a penalty to the variance of fused features (`features.var(dim=0).mean()`). It is a **physics-inspired regularization term**, not a PDE residual. Throughout this document, it is referred to as "feature variance regularization" to avoid confusion with PINN in the strict sense.

---

## 2. Environment Requirements

- Python 3.10 – 3.12 (verified on 3.12.11)
- CUDA-enabled GPU (the code defaults to `cuda` and automatically falls back to `cpu` when no GPU is available, but the 5000 iterations of REINFORCE imputation are very slow on CPU)
- Dependency list: see `requirements1.txt`

There is only one key version constraint to note: `scikit-learn` must be < 1.5. The t-SNE in `MOEvisual.py` / `PINNvisua.py` uses the `n_iter=1000` parameter. This parameter was replaced by `max_iter` starting from sklearn 1.5 and will trigger warnings/errors.

## 3. Installation

```bash
# Recommended to create a virtual environment first
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate

# GPU version of PyTorch (torch 2.6.0 official Linux wheel defaults to cu124)
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# Other dependencies
pip install -r requirements1.txt
```

Verify installation:

```bash
python -c "import torch, sklearn, pandas, numpy, matplotlib, tqdm; \
print(torch.__version__, torch.cuda.is_available(), sklearn.__version__)"
```

---

## 4. Data Description

The sample data is `all_feat_with_label特征.csv`, UTF-8 encoded, with a header row.

| Item | Value |
| --- | --- |
| Number of samples | 6106 |
| Feature columns / total columns | 55 / 56 (the last column `label` is the label) |
| Labels | `0` (non-fraud) = 4144, `1` (fraud) = 1962 (about 1:2.1, mildly imbalanced) |
| Missingness | 1530 rows contain missing values, with 7062 missing cells in total (about 2.1% of cells) |

The four modalities are split by column index (`modal_cols`, defined in each script's `main()`):

| Modality | Column interval (left-closed, right-open) | Dimension | Content |
| --- | --- | --- | --- |
| `app` | `(0, 26)` | 26 | App installation/usage features (`opposite_count`, `imeis`, `voccalltype1`, etc.) |
| `sms` | `(26, 37)` | 11 | SMS volume and SMS time-period features (`sms_count`, `sms_nunique`, `sms_rate`, etc.) |
| `voc` | `(37, 46)` | 9 | Call behavior features (`calltype_*`, `hour_mode*`, `day_mode*`) |
| `user` | `(46, 55)` | 9 | User profile/consumption features (`busi_count`, `flow_*`, `arpu_*`) |

If the column order is changed, `modal_cols` in the scripts must be updated accordingly; otherwise the modalities will be misaligned.

### Data Split (Leakage-Prevention Design)

1. First, split by `label` with stratification: training 80% / test 20% (`test_size=0.2`);
2. Then, within the **training set**, stratify and hold out 10% as the validation set (`val_size=0.1`).

The final ratio is approximately **72% / 8% / 20%** (≈4397 / 488 / 1221 samples). Three key constraints:

- The REINFORCE imputer is `fit` only on the training set; validation/test sets are only `transform`ed;
- `StandardScaler` is `fit` only on the training set; validation/test sets reuse the same scaler;
- Row indices are retained after splitting (`impute_data_with_rl` returns `train_idx` / `test_idx`), and imputation results are backfilled by original index to avoid concatenation-order issues.

---

## 5. Running

Main experiment (full model):

```bash
python MMMAIN-GPU.py \
  --input_csv "all_feat_with_label特征.csv" \
  --output_rl "%100无泄露RL修补_结果.csv" \
  --output_dir results \
  --device cuda
```

Common parameters:

| Parameter | Default | Description |
| --- | --- | --- |
| `--input_csv` | `all_feat_with_label特征.csv` | Raw CSV containing missing values |
| `--output_rl` | `%100无泄露RL修补_结果.csv` | Path to save the complete data after RL imputation |
| `--test_size` | `0.2` | Test set ratio |
| `--val_size` | `0.1` | Ratio of validation set further split from the training set |
| `--output_dir` | `results` | Output directory for curves and model weights |
| `--device` | `cuda` | `cuda` / `cpu`; automatically falls back when no GPU is available |

Training configuration (hardcoded in `MMMAIN-GPU.py`; edit source code to change): `epochs=100`, `lr=1e-3`, `AdamW(weight_decay=1e-4)`, `batch_size=32`, `lambda_phys=0.01`, `lambda_kl=0.001`, `patience=25` (early stopping by validation AUC), gradient clipping `1.0`, `ReduceLROnPlateau(factor=0.5, patience=5)`.

---

## 6. Script List

### Main Program

| File | Content |
| --- | --- |
| `MMMAIN-GPU.py` | Full pipeline: REINFORCE imputation → meta-gated MoE fusion → Bayesian features (including variance regularization + KL) → KAN classification → evaluation and curves. `fusion_out=64, bayes_hidden=64, bayes_out=32, kan_hidden=32`, trained for 100 epochs |

### Ablation Experiments

| File | Removed Part | Remaining Structure | Notes |
| --- | --- | --- | --- |
| `-data imputaton.py` | Entire REINFORCE imputation + tqdm | Bayesian + variance regularization + MoE + KAN | Input data **must be a completed CSV**; used to verify "contribution of the imputation module" |
| `-MOE.py` | Meta-learning gated MoE | Four modalities directly `torch.cat` then Bayesian + KAN (`BayesianKANModel`) | Used to verify "gated fusion vs. naive concatenation" |
| `-PINN.py` | Feature variance regularization term | Loss degenerates to `CE + λ_kl·KL` | Used to verify "contribution of variance regularization"; trained for 50 epochs |
| `-kan.py` | Feature variance regularization term | Same as above; loss `CE + λ_kl·KL` | Implementation-equivalent to `-PINN.py` (line-by-line diff differs only in comments); keeping only one is sufficient |

### Robustness and Visualization

| File | Content |
| --- | --- |
| `nosize.py` | Noise robustness experiment: imputation is performed only once, then Gaussian noise (`mean=10, std=500`) is injected into the **training set** at ratios of 0% / 5% / 10% / 15%; validation and test sets remain clean; the scaler is refit and the model retrained for each ratio (50 epochs); results are summarized in `summary_noise_exp.csv` |
| `MOEvisual.py` | t-SNE for fusion strategy comparison: `concat` (linear projection after concatenation to align dimensions), `moe` (equal-weight averaging of experts), `meta_moe` (meta-gated, this scheme); three plots side by side output `tsne_comparison.png` |
| `PINNvisua.py` | t-SNE for feature extractor comparison: `PureBayesian`, `PurePINN` (ordinary MLP + variance regularization), `BayesianPINN` (this scheme); the three branches share the same fusion input and output `tsne_feature_visual.png`; by default samples 1000 records (`--tsne_sample`) |

> Note: If `-kan.py` is intended to play the role of "KAN ablation", the current implementation does not hold—it only removes variance regularization, and the classification head is still KAN. A true KAN ablation requires replacing `kan_classifier` with an MLP classification head of the same dimension.

### Other Files

| File | Description |
| --- | --- |
| `all_feat_with_label特征.csv` | Sample dataset |
| `requirements1.txt` | Dependency list (companion to this document) |
| `README.md` | This document |

---

## 7. Model Architecture

```
Input x: [app(26) | sms(11) | voc(9) | user(9)]
   │  Independent StandardScaler per modality (fit only on training set)
   ▼
① MoEMetaFusion
   Expert_i: Linear→ReLU→Dropout(0.2)→Linear, outputs 64 dimensions
   MetaNet: concat(x)→Linear(32)→ReLU→Linear(4)→Softmax → gate weights w
   fused = Σ w_i · Expert_i(x_i)          # 64 dimensions
   ▼
② BayesianPINN (this scheme is Bayesian + variance regularization)
   BayesianLinear(64→64)→ReLU→Dropout(0.2)→BayesianLinear(64→32)→ReLU
   BayesianLinear: μ and logσ are learnable parameters; forward w = μ + exp(logσ)·ε, ε~N(0,1)
   KL(q(w)‖N(0,1)) per layer is summed as kl_loss
   ▼
③ KAN classification head
   KANLayer(32→32)→ReLU→KANLayer(32→2)
   Each layer learns a set of B-spline coefficients for each (input dim, output dim);
   grid fixed to [-1,1], num_knots=5, spline_order=3 (cubic spline);
   outputs 2-class logits
```

Loss function:

\[
\mathcal{L} = \mathcal{L}_{CE} + \lambda_{phys}\cdot \operatorname{mean}\big(\operatorname{Var}(\mathbf{h})\big) + \lambda_{kl}\cdot \mathrm{KL}
\]

where \(\mathbf{h}\) is the output feature of the Bayesian branch, \(\lambda_{phys}=0.01\), \(\lambda_{kl}=0.001\) (`nosize.py` changes `bayes_out` to 16 and `epochs=50`, with the rest the same as the main script).

REINFORCE imputation (`RLDataImputer`):

- State `s = [x_obs ⊕ mask]` (`2·d` dimensions; missing positions are first set to 0);
- Policy `π(a|s) = N(μ_θ(s), σ_θ(s))`; `μ` is clipped to (-1,1) via `tanh`, and `logσ` is clipped to [-5, 2];
- Action `a` acts only on missing dimensions; observed dimensions are preserved as-is: `x_imp = mask·x + (1-mask)·a`;
- Reward `r = -MSE(x, x_imp)`; loss `-E[log π(a|s)·r]`; 5000 rounds, `lr=1e-3`, `Adam`;
- During inference, the policy mean `μ` is used as the imputation value (no sampling) to ensure determinism.

---

## 8. Outputs and Evaluation

After running, the main script generates the following under `--output_dir`:

| File | Content |
| --- | --- |
| `training_history.png` | Three-panel plot: training/validation Loss, validation Accuracy, validation AUC (300 dpi) |
| `best_model.pth` | Weights with the best validation AUC (hardcoded in the current working directory in the script) |
| `%100无泄露RL修补_结果.csv` | Complete data after imputation (same index and column order as the original table) |

`nosize.py` additionally generates `training_history_noise_{0,5,10,15}.png`, `model_noise_{0,5,10,15}.pth`, and `summary_noise_exp.csv` (fields: `noise_ratio`, `train_time_sec`, `test_infer_time_sec`, `val_best_auc`, `test_weighted_acc`, `test_weighted_prec`, `test_weighted_rec`, `test_weighted_f1`, `test_auc`).

Evaluation metrics are uniformly computed on the **test set** (`average='weighted'`, `zero_division=0`): Accuracy, Weighted Precision, Weighted Recall, Weighted F1, AUC (positive-class probability), and `classification_report` is printed (`target_names=['非诈骗','诈骗']`). It also outputs total parameter count, trainable parameter count, model size (MParams), total training time, average time per epoch, and total inference time on the test set.

Because the data and splits are fixed, the outputs of each script can be directly compared horizontally and used as ablation rows in paper tables.

---

## 9. Reproducibility

- `SEED = 42`, applied simultaneously to `random`, `numpy`, `torch`, and `torch.cuda`;
- `cudnn.deterministic = True`, `cudnn.benchmark = False`, `PYTHONHASHSEED=42`;
- Data splitting, noise sampling, t-SNE sampling, and `DataLoader`'s `worker_init_fn` are all bound to the same random source;
- The Bayesian branch contains random sampling, so bitwise consistency is theoretically not guaranteed, but under the same seed, metric fluctuations are usually within the thousandths.

---

## 10. Known Issues and Improvement Suggestions

1. **Directional bias in imputation reward**: In `reward = -MSE(x, x_imp)`, `x` has already been set to 0 at missing positions, so imputed values for missing dimensions are pulled toward 0 rather than the conditional mean of that dimension. It is recommended to compute reconstruction error only on observed dimensions, or introduce a mask-weighted negative log-likelihood reward.
2. **The main script performs two forward passes per step**: `model(modal_list)` and `model(modal_list, return_features=True)` are each called once. The Bayesian branch resamples weights each time, so `ce_loss` and `phys_loss` do not use the same set of sampled weights, and runtime doubles. It is recommended to change to a single forward pass returning `logits, features, weights`.
3. **Semantics of `physics_residual`**: It is essentially a feature variance penalty and has nothing to do with PDE residuals; if the paper calls it PINN, true physical/domain constraints need to be added (e.g., conservation or monotonicity constraints based on call duration).
4. **`best_model.pth` lands in the working directory**: When multiple scripts run concurrently or `--output_dir` is switched, they may overwrite each other. `-MOE.py` has already been changed to pass in `best_model_path`; other scripts are recommended to be unified.
5. **Modality splitting depends on column positions**: Changes in column order will silently cause misalignment; it is recommended to split by column-name lists.
6. **`-kan.py` and `-PINN.py` are duplicated**: The two implementations are identical and should be merged; if KAN ablation is needed, the classification head should be replaced.
7. **t-SNE's `n_iter`**: It will fail on sklearn ≥ 1.5; when upgrading the library, change it to `max_iter`.
8. **Class imbalance**: The positive class accounts for 32%, and currently only `CrossEntropyLoss` is used; to improve recall, `class_weight` or focal loss can be added, and minority-class P/R/F1 should also be reported.

---

## 11. Directory Structure

```
.
├── MMMAIN-GPU.py              # Main program (full model)
├── -data imputaton.py         # Ablation: remove RL imputation
├── -MOE.py                    # Ablation: remove meta-gated MoE (use naive concatenation)
├── -PINN.py                   # Ablation: remove feature variance regularization
├── -kan.py                    # Ablation: same as -PINN.py (implementation-equivalent, to be cleaned up)
├── nosize.py                  # Experiment: Gaussian noise robustness on training set (0/5/10/15%)
├── MOEvisual.py               # Visualization: t-SNE comparison of three fusion strategies
├── PINNvisua.py               # Visualization: t-SNE of Bayes / PINN / BayesPINN features
├── all_feat_with_label特征.csv # Dataset (6106×56)
├── requirements1.txt          # Dependency list
└── README.md                  # This document
```

Runtime artifacts (`results/`, `results_noise_exp/`, `best_model.pth`, imputed CSV) are not committed.
