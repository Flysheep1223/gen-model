"""通用小工具：随机种子、设备选择、保存图片、画图。"""

from __future__ import annotations

import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 不弹窗，直接把图存成文件
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import save_image


def set_seed(seed: int) -> None:
    """固定所有随机源，保证每次运行结果可以复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """自动挑选算力设备：CUDA 显卡 > Apple 芯片 (MPS) > CPU。"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# 图片保存
# ---------------------------------------------------------------------------
def save_image_grid(tensor: torch.Tensor, path: str | Path, nrow: int, pad: int = 2) -> None:
    """把一个批次的图片拼成网格并保存。

    tensor: 形状 [N, 1, 28, 28]，取值范围 [0, 1]
    nrow  : 每行放几张
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(tensor.detach().cpu(), str(path), nrow=nrow, pad_value=1.0, padding=pad)


# ---------------------------------------------------------------------------
# 画图（损失曲线、隐空间散点图）
# ---------------------------------------------------------------------------
# 中文字体候选列表：按顺序找到哪个就用哪个
_CJK_FONT_CANDIDATES = [
    "Hiragino Sans GB",   # macOS
    "PingFang SC",        # macOS
    "Microsoft YaHei",    # Windows
    "SimHei",             # Windows
    "Noto Sans CJK SC",   # Linux
    "WenQuanYi Micro Hei",
]


def setup_chinese_font() -> bool:
    """尝试让 matplotlib 显示中文。成功返回 True；失败返回 False（此时调用方应改用英文标签）。"""
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in _CJK_FONT_CANDIDATES:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False  # 负号正常显示
            return True
    return False


def plot_history(history: dict[str, list[float]], path: str | Path, beta: float) -> None:
    """画训练曲线。

    history 的每个 value 都是一个 list，下标就是 epoch。
    左图：总损失（训练 / 测试），右图：测试集上把总损失拆成“重构项 + β·KL 项”。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    zh = setup_chinese_font()
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], marker="o", label="训练集" if zh else "train")
    ax.plot(epochs, history["test_loss"], marker="s", label="测试集" if zh else "test")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss (nats)")
    ax.set_title("总损失 = 重构项 + β·KL 项" if zh else "Total loss = recon + beta * KL")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(epochs, history["test_recon"], marker="o", label="重构项 (BCE)" if zh else "recon (BCE)")
    ax.plot(epochs, [beta * k for k in history["test_kl"]], marker="^", label="β·KL 项" if zh else "beta * KL")
    ax.plot(epochs, history["test_kl"], marker="x", linestyle="--", label="KL（未乘 β）" if zh else "KL (raw)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss (nats)")
    ax.set_title("测试集损失拆解" if zh else "Test loss breakdown")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_latent_space(
    mu: np.ndarray,
    labels: np.ndarray,
    path: str | Path,
    epoch: int | None = None,
) -> None:
    """把测试集每个样本的隐向量均值 μ 画成散点图，按数字类别上色。

    - 隐空间维度 ≥ 2 时，只画前两个维度。维度更高时，这只是“投影到前两维”的局部视图。
    - 这里画的是每个样本分布的均值 μ（也就是分布的中心），没有画方差。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    zh = setup_chinese_font()

    fig, ax = plt.subplots(figsize=(7, 6.5))
    # 画在原点为圆心、半径 3 的参考圆：标准正态下约 99.7% 的点落在 3σ 内（按单维算）
    theta = np.linspace(0, 2 * np.pi, 200)
    for r, ls in ((1.0, ":"), (2.0, "--")):
        (line,) = ax.plot(r * np.cos(theta), r * np.sin(theta), color="gray", linestyle=ls, linewidth=1)
        line.set_label(f"r = {r:g}" + ("（参考圆）" if zh else ""))
    ax.legend(loc="upper right", fontsize=9)

    scatter = ax.scatter(mu[:, 0], mu[:, 1], c=labels, cmap="tab10", s=4, alpha=0.55, linewidths=0)
    cbar = fig.colorbar(scatter, ax=ax, ticks=range(10), pad=0.02)
    cbar.set_label("数字类别" if zh else "digit")
    ax.axhline(0, color="k", linewidth=0.6)
    ax.axvline(0, color="k", linewidth=0.6)
    ax.set_xlabel("μ 的第 1 维" if zh else "mu[0]")
    ax.set_ylabel("μ 的第 2 维" if zh else "mu[1]")
    title = "测试集在隐空间中的位置（每个点 = 一张图的均值 μ）" if zh else "Latent means (test set)"
    if epoch is not None:
        title += f"  epoch {epoch}"
    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
