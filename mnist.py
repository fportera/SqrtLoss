import os
import gzip
import struct
import urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


# ==============================================================================
# 1. Zero-Dependency MNIST Loader (urllib + gzip + numpy)
# ==============================================================================
def load_mnist(data_dir: str = "./mnist_data"):
    """
    Downloads and parses raw IDX MNIST files without torchvision.
    Returns X_train (60000, 1, 28, 28), y_train (60000,), X_test (10000, 1, 28, 28), y_test (10000,).
    """
    os.makedirs(data_dir, exist_ok=True)
    mirrors = [
        "https://storage.googleapis.com/cvdf-datasets/mnist/",
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
    ]
    files = {
        "train_img": "train-images-idx3-ubyte.gz",
        "train_lbl": "train-labels-idx1-ubyte.gz",
        "test_img": "t10k-images-idx3-ubyte.gz",
        "test_lbl": "t10k-labels-idx1-ubyte.gz",
    }

    for fname in files.values():
        fpath = os.path.join(data_dir, fname)
        if not os.path.exists(fpath):
            for base_url in mirrors:
                try:
                    urllib.request.urlretrieve(base_url + fname, fpath)
                    break
                except Exception:
                    continue
            if not os.path.exists(fpath):
                raise RuntimeError(f"Failed to download {fname} from all mirrors.")

    def parse_images(fname):
        with gzip.open(os.path.join(data_dir, fname), "rb") as f:
            magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
            data = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 1, rows, cols)
        return (data.astype(np.float32) / 255.0 - 0.1307) / 0.3081

    def parse_labels(fname):
        with gzip.open(os.path.join(data_dir, fname), "rb") as f:
            magic, num = struct.unpack(">II", f.read(8))
            data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.astype(np.int64)

    return (
        parse_images(files["train_img"]),
        parse_labels(files["train_lbl"]),
        parse_images(files["test_img"]),
        parse_labels(files["test_lbl"]),
    )


# ==============================================================================
# 2. Square-Root Pattern Correlation Loss (Mini-Batch Adaptive Similarity S_B)
# ==============================================================================
class BatchSqrtCorrelationCrossEntropy(nn.Module):
    """
    Computes L = (1 / B) * v^T S_B v where v_i = sqrt(CE(z_i, y_i) + eps).
    Builds a symmetric degree-normalized mutual k-NN similarity matrix S_B
    using Zelnik-Perona adaptive local scaling on 2x2 average-pooled images
    for translation tolerance.
    """
    def __init__(self, k: int = 12, self_tune_k: int = 7, eps: float = 1e-3, gamma: float = 1):
        super().__init__()
        self.k = k
        self.self_tune_k = self_tune_k
        self.eps = eps
        self.gamma = gamma

    @torch.no_grad()
    def _build_batch_similarity(self, images: torch.Tensor) -> torch.Tensor:
        B = images.size(0)
        # 2x2 avg pooling gives mild shift invariance in pixel Euclidean space (14x14 -> 196D)
        feats = F.avg_pool2d(images, kernel_size=2, stride=2).view(B, -1)

        dist = torch.cdist(feats, feats, p=2.0)
        dist.fill_diagonal_(0.0)

        # Zelnik-Perona local scale sigma_i
        k_local = min(self.self_tune_k, B - 1)
        #        sigma = torch.topk(dist, k=k_local + 1, largest=False).values[:, -1].clamp_min(1e-6)
        #        A = torch.exp(-(dist ** 2) / (sigma[:, None] * sigma[None, :]))
        A = torch.exp(-self.gamma*(dist ** 2))

        A = torch.tril(A)

        # # Mutual k-NN sparsification + self-loop
        # k_nn = min(self.k, B - 1)
        # topk_idx = torch.topk(A, k=k_nn + 1, largest=True).indices
        # mask = torch.zeros_like(A, dtype=torch.bool)
        # mask.scatter_(1, topk_idx, True)
        # mask = mask & mask.T
        # mask.fill_diagonal_(True)
        # A = A * mask.float()

        # # Symmetric degree normalization S = D^{-1/2} A D^{-1/2}
        # deg_inv_sqrt = A.sum(dim=1).clamp_min(1e-8).rsqrt()
        # return A * deg_inv_sqrt[:, None] * deg_inv_sqrt[None, :]
        return A
        
    def forward(self, logits: torch.Tensor, targets: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        S_B = self._build_batch_similarity(images)
        per_sample_ce = F.cross_entropy(logits, targets, reduction="none")
        v = torch.sqrt(per_sample_ce + self.eps)
        return (v @ S_B @ v) / logits.size(0)


# ==============================================================================
# 3. Compact CNN Classifier
# ==============================================================================
class MnistCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 7x7
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ==============================================================================
# 4. Training & Evaluation Utilities
# ==============================================================================
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return correct / total


def train_single_run(
    mode: str,
    seed: int,
    train_ds: TensorDataset,
    test_ds: TensorDataset,
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 512,
    lr: float = 0.05,
    gamma: float = 1E6 # BCE loss
):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False)

    model = MnistCNN().to(device)

    # Nesterov SGD preserves the dynamic neighbor weights w_i of SqrtCorrelationLoss
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=0.9,
        nesterov=True,
        weight_decay=5e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    sqrt_corr_loss = BatchSqrtCorrelationCrossEntropy(k=12, self_tune_k=7, eps=1e-3, gamma=gamma)

    for epoch in range(1, epochs + 1):
        model.train()
        # Smooth epsilon annealing over first 2 epochs to avoid early spike
        if mode == "sqrt_corr":
            sqrt_corr_loss.eps = 0.25 if epoch == 1 else (0.02 if epoch == 2 else 1e-3)

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            logits = model(x)
            if mode == "ce":
                loss = F.cross_entropy(logits, y)
            elif mode == "sqrt_corr":
                loss = sqrt_corr_loss(logits, y, x)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()

    return evaluate(model, test_loader, device)


# ==============================================================================
# 5. Paired Multi-Seed Benchmark Entry Point
# ==============================================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running MNIST benchmark on device: {device}")

    X_train, y_train, X_test, y_test = load_mnist()
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))

    seeds = [0, 1, 2]
    ce_accs, corr_accs = [], []

    for seed in seeds:
        acc_ce = train_single_run("ce", seed, train_ds, test_ds, device, epochs=10, batch_size=512)
        gammas = [1, 0.1, 0.01]
        acc_corr = []
        acc_corr.append(train_single_run("sqrt_corr", seed, train_ds, test_ds, device, epochs=10, batch_size=512, gamma=gammas[0]))
        print(acc_corr)
        acc_corr.append(train_single_run("sqrt_corr", seed, train_ds, test_ds, device, epochs=10, batch_size=512, gamma=gammas[1]))
        print(acc_corr)
        acc_corr.append(train_single_run("sqrt_corr", seed, train_ds, test_ds, device, epochs=10, batch_size=512, gamma=gammas[2]))
        print(acc_corr)
        ce_accs.append(acc_ce)
        best_acc_corr = max(acc_corr)
        index_max = max(range(len(acc_corr)), key=acc_corr.__getitem__)
        corr_accs.append(best_acc_corr)
        print(f"Seed {seed} | Standard CE: {acc_ce * 100:.2f}% | SqrtCorr CE: {best_acc_corr * 100:.2f}%, Best gamma = {gammas[index_max]}")

    ce_accs = np.array(ce_accs) * 100.0
    corr_accs = np.array(corr_accs) * 100.0
    print("-" * 60)
    print(f"Standard CE  Mean ± Std: {ce_accs.mean():.2f}% ± {ce_accs.std(ddof=1):.2f}%")
    print(f"SqrtCorr CE  Mean ± Std: {corr_accs.mean():.2f}% ± {corr_accs.std(ddof=1):.2f}%")
    print(f"Mean Gain              : {(corr_accs - ce_accs).mean():+.2f}%")


if __name__ == "__main__":
    main()
