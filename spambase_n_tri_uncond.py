import copy
import urllib.request
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score


# ---------------------------------------------------------
# 1. Reproducibility & Deterministic Initialization
# ---------------------------------------------------------
def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def init_weights_fixed(model: nn.Module, device, seed: int = 4):
    """Consistent non-constant initialization across CV folds."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, generator=gen)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


# ---------------------------------------------------------
# 2. Load UCI Spambase Dataset
# ---------------------------------------------------------

import urllib.request
import numpy as np

def load_spambase():
    """
    Loads the UCI Spambase binary classification dataset (N=4601, d=57).
    Labels: 1.0 = spam, 0.0 = non-spam.
    """
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/spambase/spambase.data"
    rows_X, rows_y = [], []

    with urllib.request.urlopen(url) as response:
        for line in response.read().decode("utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            # Columns 0..56 are continuous features; column 57 is 1 (spam) or 0 (not spam)
            rows_X.append([float(val) for val in parts[:-1]])
            rows_y.append(float(parts[-1].strip()))

    X = np.array(rows_X, dtype=np.float32)
    y = np.array(rows_y, dtype=np.float32)

    non_const_mask = X.std(axis=0) > 1e-8
    X = X[:, non_const_mask]
    return X, y

# ---------------------------------------------------------
# 3. Similarity Matrix (S) & Square-Root Correlation Loss
# ---------------------------------------------------------
def build_normalized_similarity(X: torch.Tensor, gamma: float, k: int | None = None) -> torch.Tensor:
    """
    Constructs symmetric degree-normalized similarity matrix S = D^{-1/2} A D^{-1/2}.
    If gamma == 0.0 and k is None, returns Identity I (reduces to standard BCE).
    """
    N = X.shape[0]
    if gamma < 0:
        return torch.eye(N, device=X.device, dtype=X.dtype)

    dist_sq = torch.cdist(X, X, p=2.0).pow(2)
    A = torch.exp(-gamma * dist_sq)

    A = torch.tril(A)

    #     Symmetric degree normalization
    deg = A.sum(dim=1).clamp(min=1e-12)
    deg_inv_sqrt = deg.pow(-0.5)
    S = A * deg_inv_sqrt.unsqueeze(1) * deg_inv_sqrt.unsqueeze(0)
    return S

class SqrtPatternCorrelationLoss(nn.Module):
    def __init__(self, class_conditional: bool = True, eps: float = 1e-8):
        super().__init__()
        self.class_conditional = class_conditional
        self.eps = eps
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        logits_flat = logits.view(-1)
        targets_flat = targets.view(-1).float()
        N = logits_flat.shape[0]

        base_loss = self.bce(logits_flat, targets_flat)
        v = torch.sqrt(torch.clamp(base_loss, min=0.0) + self.eps)

        if not self.class_conditional:
            loss = torch.dot(v, torch.mv(S, v))
        else:
            mask_pos = (targets_flat == 1.0).float()
            mask_neg = (targets_flat == 0.0).float()

            v_pos = v * mask_pos
            v_neg = v * mask_neg

            loss = torch.dot(v_pos, torch.mv(S, v_pos)) + torch.dot(v_neg, torch.mv(S, v_neg))

        return loss / N

import urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score


# 1. Zero-Dependency UCI Spambase Loader (N=4601, d=57)
def load_spambase():
    """
    Loads UCI Spambase dataset (N=4601, d=57).
    Target:
      1.0 = Spam     (1813 samples, 39.4%)
      0.0 = Non-spam (2788 samples, 60.6%)
    """
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/spambase/spambase.data"
    with urllib.request.urlopen(url, timeout=15) as response:
        lines = response.read().decode("utf-8").strip().splitlines()

    data = np.array(
        [[float(val) for val in line.strip().split(",")] for line in lines if line.strip()],
        dtype=np.float32,
    )
    # Log1p-compress skewed word/char frequencies and capital run-length features
    X = np.log1p(np.maximum(data[:, :57], 0.0))
    y = data[:, 57].astype(np.float32)
    return X, y


# 2. Zelnik-Perona Adaptive Mutual k-NN Similarity Matrix (Mini-Batch S_B)
@torch.no_grad()
def build_adaptive_similarity(X: torch.Tensor, k: int = 15, self_tune_k: int = 7) -> torch.Tensor:
    B = X.size(0)
    dist = torch.cdist(X, X, p=2.0)
    dist.fill_diagonal_(0.0)

    k_local = min(self_tune_k, B - 1)
    sigma = torch.topk(dist, k=k_local + 1, largest=False).values[:, -1].clamp_min(1e-6)
    A = torch.exp(-(dist ** 2) / (sigma[:, None] * sigma[None, :]))

    k_nn = min(k, B - 1)
    topk_idx = torch.topk(A, k=k_nn + 1, largest=True).indices
    mask = torch.zeros_like(A, dtype=torch.bool)
    mask.scatter_(1, topk_idx, True)
    mask = mask & mask.T
    mask.fill_diagonal_(True)
    A = A * mask.float()

    deg_inv_sqrt = A.sum(dim=1).clamp_min(1e-8).rsqrt()
    return A * deg_inv_sqrt[:, None] * deg_inv_sqrt[None, :]


# 3. Square-Root Pattern Correlation Loss
class SqrtCorrelationBCE(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        per_sample_bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        v = torch.sqrt(per_sample_bce + self.eps)
        return (v @ S @ v) / logits.size(0)


# 4. Deterministic Residual Tabular Network for Spambase (57 -> 64 -> 32 -> 1 + Linear Skip)
class Net(nn.Module):
    def __init__(self, in_features: int = 57, hidden1: int = 64, hidden2: int = 32):
        super().__init__()
        self.linear_skip = nn.Linear(in_features, 1)
        self.nonlinear = nn.Sequential(
            nn.Linear(in_features, hidden1),
            nn.SiLU(),
            nn.Linear(hidden1, hidden2),
            nn.SiLU(),
            nn.Linear(hidden2, 1),
        )
        nn.init.zeros_(self.nonlinear[-1].weight)
        nn.init.zeros_(self.nonlinear[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.linear_skip(x) + self.nonlinear(x)).squeeze(-1)


def train_and_evaluate(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    use_corr_loss: bool = True,
    gamma: float = 0.1,
    k: int | None = 10,
    epochs: int = 400,
    lr: float = 5e-3,
    weight_decay: float = 1e-3,
    seed: int = 42,
    device: torch.device = torch.device("cuda"),
):
    # Fit scaler strictly on training split
    scaler = StandardScaler()
    X_tr_scaled = torch.tensor(scaler.fit_transform(X_tr), dtype=torch.float32, device=device)
    X_va_scaled = torch.tensor(scaler.transform(X_va), dtype=torch.float32, device=device)
    
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32, device=device)

    model = Net(in_features=X_tr.shape[1])
    init_weights_fixed(model, device=device, seed=seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if use_corr_loss:
        S_tr = build_normalized_similarity(X_tr_scaled, gamma=gamma, k=k)
        torch.set_printoptions(precision=17, sci_mode=False, linewidth=120)
        criterion = SqrtPatternCorrelationLoss(class_conditional=False, eps=1e-8)
    else:
        criterion = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(X_tr_scaled).view(-1)
        if use_corr_loss:
            loss = criterion(logits, y_tr_t, S_tr)
        else:
            loss = criterion(logits, y_tr_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(X_va_scaled).view(-1)
        preds = (torch.sigmoid(val_logits) >= 0.5).cpu().numpy().astype(np.float32)

    acc = accuracy_score(y_va, preds)
    #    print(f'VAL ACC = {acc}, gamma = {gamma}')
    f1 = f1_score(y_va, preds)
    return acc, f1


# ---------------------------------------------------------
# 5. Nested Cross-Validation Benchmark
# ---------------------------------------------------------

import time

def run_nested_cv(seed):
    #    set_seed(time.time_ns() % (2**32))
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y = load_spambase()
    print(f"Loaded Spambase: N={X.shape[0]}, features={X.shape[1]} | Device={device}\n")

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    # Hyperparameter grid for S matrix
    param_grid = [
        {"gamma": 1E6, "k": None},     # EYE, BCE loss
        {"gamma": 0.50, "k": None},    # Full dense RBF
        {"gamma": 0.10, "k": None},    # Full dense RBF
        {"gamma": 0.05, "k": None},    # Full dense RBF
        {"gamma": 0.01, "k": None},    # Full dense RBF
        {"gamma": 0.0050, "k": None},  # Full dense RBF
        {"gamma": 0.0010, "k": None},  # Full dense RBF
        {"gamma": 0.0005, "k": None},  # Full dense RBF
        {"gamma": 0.0001, "k": None},  # Full dense RBF
    ]


    bce_accs, bce_f1s = [], []
    corr_accs, corr_f1s = [], []

    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        # 1. Evaluate Standard BCE Baseline
        acc_bce, f1_bce = train_and_evaluate(
            X_train, y_train, X_test, y_test, use_corr_loss=False, seed=seed + fold_idx, device=device
        )
        bce_accs.append(acc_bce)
        bce_f1s.append(f1_bce)

        # 2. Inner CV to select best (gamma, k) for Sqrt Pattern Correlation Loss
        best_score = -1.0
        best_params = param_grid[0]

        for params in param_grid:
            inner_scores = []
            for in_tr_idx, in_va_idx in inner_cv.split(X_train, y_train):
                in_acc, _ = train_and_evaluate(
                    X_train[in_tr_idx],
                    y_train[in_tr_idx],
                    X_train[in_va_idx],
                    y_train[in_va_idx],
                    use_corr_loss=True,
                    gamma=params["gamma"],
                    k=params["k"],
                    seed=seed + fold_idx,
                    device=device,
                )
                inner_scores.append(in_acc)

            mean_inner = np.mean(inner_scores)
            if mean_inner > best_score:
                best_score = mean_inner
                best_params = params
                #                 print(f'FOLD: {fold_idx}, BEST UPDATED: Accuracy {best_score}, gamma = {params["gamma"]}')

        # Retrain on full outer training fold with best hyperparameters
        acc_corr, f1_corr = train_and_evaluate(
            X_train,
            y_train,
            X_test,
            y_test,
            use_corr_loss=True,
            gamma=best_params["gamma"],
            k=best_params["k"],
            seed=seed + fold_idx,
            device=device,
        )
        corr_accs.append(acc_corr)
        corr_f1s.append(f1_corr)

        print(
            f"Fold {fold_idx} | BCE Acc: {acc_bce:.4f} (F1: {f1_bce:.4f}) | "
            f"SqrtCorr Acc: {acc_corr:.4f} (F1: {f1_corr:.4f}) [best={best_params}]"
        )

    print("\n" + "=" * 65)
    print(f"Standard BCE Loss       -> Accuracy: {np.mean(bce_accs):.4f} ± {np.std(bce_accs):.4f} | F1: {np.mean(bce_f1s):.4f}")
    print(f"Sqrt Correlation Loss   -> Accuracy: {np.mean(corr_accs):.4f} ± {np.std(corr_accs):.4f} | F1: {np.mean(corr_f1s):.4f}")
    print("=" * 65)

    return np.mean(bce_accs), np.mean(corr_accs)

import sys
if __name__ == "__main__":
    seed = int(sys.argv[1])
    meanBCE = 0
    meanCorr = 0

    BCE, Corr = run_nested_cv(seed)
    meanBCE += BCE
    meanCorr += Corr
    BCE, Corr = run_nested_cv(seed+1)
    meanBCE += BCE
    meanCorr += Corr
    BCE, Corr = run_nested_cv(seed+2)
    meanBCE += BCE
    meanCorr += Corr

    print("Mean BCE accuracy = ", meanBCE / 3)
    print("Mean Corr accuracy = ", meanCorr / 3)
    
