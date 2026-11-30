"""训练入口。

用法示例：
    uv run vae-train                                   # CelebA 人脸，默认参数（卷积网络，64×64，隐空间 128 维）
    uv run vae-train --epochs 50 --scheduler cosine    # 训练到收敛：学习率降到接近 0，损失走平
    uv run vae-train --beta 4                          # β-VAE
    uv run vae-train --epochs 1 --limit-batches 20     # 快速跑通检查
    uv run vae-train --dataset mnist                   # 换成 MNIST 手写数字（全连接网络，隐空间 20 维）
    uv run vae-train --dataset mnist --latent-dim 2    # 隐空间 2 维，方便画出散点图
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import DATASETS, get_loaders
from .losses import vae_loss
from .model import VAE
from .utils import get_device, plot_history, plot_latent_space, save_image_grid, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="训练一个 VAE（MNIST / CelebA）")
    p.add_argument("--dataset", type=str, default="celeba", choices=list(DATASETS), help="数据集（默认 celeba）")
    p.add_argument("--epochs", type=int, default=10, help="训练轮数")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=None, help="学习率（默认取数据集的推荐值）")
    p.add_argument("--latent-dim", type=int, default=None, help="隐空间维度（= μ 和 log σ² 的长度）")
    p.add_argument("--arch", type=str, default=None, choices=["mlp", "conv"], help="网络结构（默认取数据集的推荐值）")
    p.add_argument("--img-size", type=int, default=None, help="图片边长（默认取数据集的推荐值）")
    p.add_argument("--hidden", type=int, nargs="+", default=[512, 256], help="仅 mlp：编码器隐藏层宽度")
    p.add_argument("--base-channels", type=int, default=32, help="仅 conv：第一层卷积的通道数，之后逐层翻倍")
    p.add_argument("--beta", type=float, default=1.0, help="KL 项的权重，>1 即 β-VAE")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--patience",
        type=int,
        default=0,
        help="早停：测试损失连续 N 个 epoch 没有改善就停止训练（0 = 不早停，跑满 --epochs）",
    )
    p.add_argument("--min-delta", type=float, default=2.0, help="测试损失至少下降多少，才算“有改善”")
    p.add_argument(
        "--scheduler",
        type=str,
        default="none",
        choices=["none", "plateau", "cosine"],
        help="none = 学习率固定；plateau = 测试损失几轮不降就把学习率减半；cosine = 按 --epochs 从 lr 余弦衰减到接近 0",
    )
    p.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="从已有 checkpoint 加载模型权重继续训练（优化器状态重新开始，历史记录也重新记）",
    )
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--out-dir", type=str, default=None, help="默认 outputs/<数据集名>")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--num-workers", type=int, default=None, help="数据加载进程数（默认 celeba=4, mnist=0）")
    p.add_argument("--max-images", type=int, default=None, help="只用前 N 张图训练（调试用）")
    p.add_argument(
        "--limit-batches",
        type=int,
        default=None,
        help="每个 epoch 只跑前 N 个 batch（调试用，正式训练不要设）",
    )
    args = p.parse_args()

    # 没显式指定的参数，用数据集的默认值补齐
    info = DATASETS[args.dataset]
    defaults = {
        "lr": info["lr"],
        "latent_dim": info["latent_dim"],
        "arch": info["arch"],
        "img_size": info["img_size"],
        "num_workers": 0 if args.dataset == "mnist" else 4,
        "out_dir": f"outputs/{args.dataset}",
    }
    for key, val in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, val)
    return args


@torch.no_grad()
def evaluate(
    model: VAE,
    loader: DataLoader,
    device: torch.device,
    beta: float,
    limit_batches: int | None = None,
) -> dict:
    """在测试集上算一遍损失，同时收集每个样本的 (μ, 标签) 用来画隐空间散点图。"""
    model.eval()
    total = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
    n_batches = 0
    all_mu, all_labels = [], []

    for i, (x, y) in enumerate(loader):
        if limit_batches is not None and i >= limit_batches:
            break
        x = x.to(device)
        recon, mu, logvar = model(x)
        loss, recon_term, kl_term = vae_loss(recon, x.view(x.size(0), -1), mu, logvar, beta)
        total["loss"] += loss.item()
        total["recon"] += recon_term.item()
        total["kl"] += kl_term.item()
        n_batches += 1
        all_mu.append(mu.cpu().numpy())
        all_labels.append(y.numpy())

    return {
        "loss": total["loss"] / n_batches,
        "recon": total["recon"] / n_batches,
        "kl": total["kl"] / n_batches,
        "mu": np.concatenate(all_mu),
        "labels": np.concatenate(all_labels),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = get_device() if args.device == "auto" else torch.device(args.device)
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    ckpt_dir = out_dir / "checkpoints"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader = get_loaders(
        args.dataset,
        args.data_dir,
        args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        max_images=args.max_images,
    )
    n_train = len(train_loader.dataset)  # type: ignore[arg-type]
    n_pixels = DATASETS[args.dataset]["in_channels"] * args.img_size**2

    model_config = {
        "arch": args.arch,
        "img_size": args.img_size,
        "in_channels": DATASETS[args.dataset]["in_channels"],
        "latent_dim": args.latent_dim,
        "hidden_dims": list(args.hidden),
        "base_channels": args.base_channels,
    }
    model = VAE(**model_config).to(device)
    if args.init_from:
        prev = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(prev["model_state_dict"])
        print(f"已从 {args.init_from} 加载权重（之前训练了 {prev['epoch']} 个 epoch）")
    optimizer = Adam(model.parameters(), lr=args.lr)
    # 可选：测试损失连续 4 个 epoch 没有下降，就把学习率乘 0.5（最低降到 1e-6）。
    # 思路：训练后期步子太大会在最优点附近来回晃，把步子变小才能继续往下走。
    # cosine：学习率从 lr 沿余弦曲线平滑降到 1e-6，总共走 --epochs 步。
    # 后期学习率接近 0，损失就会真正“走平”，而不是在最优点附近来回晃 —— 这才叫收敛。
    if args.scheduler == "plateau":
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6)
    elif args.scheduler == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    else:
        scheduler = None
    n_params = sum(p.numel() for p in model.parameters())

    print(
        f"数据集: {args.dataset}（{n_train:,} 张训练图，{n_pixels:,} 像素/张）| 设备: {device}\n"
        f"网络: {args.arch}，参数量 {n_params:,} | 隐空间维度: {args.latent_dim} | β: {args.beta} | lr: {args.lr}"
    )
    if args.arch == "conv":
        print(model)

    # 固定一小批测试图片：每个 epoch 都重构同一批，方便前后对比“有没有学得更好”
    vis_x, _ = next(iter(test_loader))
    vis_x = vis_x[:16].to(device)
    labeled = DATASETS[args.dataset]["labeled"]

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_recon": [],
        "train_kl": [],
        "test_loss": [],
        "test_recon": [],
        "test_kl": [],
    }
    best_test_loss = float("inf")
    best_epoch = 0
    epochs_since_improve = 0  # 距离上一次“有改善”过了几个 epoch

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for i, (x, _) in enumerate(pbar):
            if args.limit_batches is not None and i >= args.limit_batches:
                break

            x = x.to(device)
            target = x.view(x.size(0), -1)  # [B, C, H, W] → [B, C*H*W]

            # ---- 前向 ----
            recon, mu, logvar = model(x)
            loss, recon_term, kl_term = vae_loss(recon, target, mu, logvar, args.beta)

            # ---- 反向 ----
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running["loss"] += loss.item()
            running["recon"] += recon_term.item()
            running["kl"] += kl_term.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.1f}", kl=f"{kl_term.item():.2f}")

        train_stats = {k: v / n_batches for k, v in running.items()}
        test_stats = evaluate(model, test_loader, device, args.beta, args.limit_batches)
        elapsed = time.time() - t0

        for key in ("loss", "recon", "kl"):
            history[f"train_{key}"].append(train_stats[key])
            history[f"test_{key}"].append(test_stats[key])
        print(
            f"epoch {epoch:3d} | {elapsed:5.1f}s | "
            f"训练 loss {train_stats['loss']:.1f} = {train_stats['recon']:.1f} + {args.beta:g}×{train_stats['kl']:.2f} | "
            f"测试 loss {test_stats['loss']:.1f} = {test_stats['recon']:.1f} + {args.beta:g}×{test_stats['kl']:.2f}"
            f" | lr {optimizer.param_groups[0]['lr']:.1e}",
            flush=True,
        )
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(test_stats["loss"])  # 这一种要看测试损失来决定降不降
        elif scheduler is not None:
            scheduler.step()  # 余弦退火只看轮数

        # ---- 保存可视化 ----
        model.eval()
        with torch.no_grad():
            recon_vis, _, _ = model(vis_x)
        recon_vis = recon_vis.view(-1, *model.img_shape)
        # 上排 = 原图，下排 = 重构图
        save_image_grid(torch.cat([vis_x, recon_vis]), fig_dir / f"recon_epoch{epoch:02d}.png", nrow=vis_x.size(0))
        # 从先验 N(0, I) 采样生成的“新”图
        save_image_grid(model.generate(64, device), fig_dir / f"sample_epoch{epoch:02d}.png", nrow=8)
        # 隐空间散点图：需要类别标签来上色，所以只对 MNIST 画
        if labeled and args.latent_dim >= 2:
            plot_latent_space(test_stats["mu"], test_stats["labels"], fig_dir / f"latent_epoch{epoch:02d}.png", epoch)

        # ---- 保存 checkpoint ----
        # 权重统一转成 CPU 张量再保存：否则在 MPS/CUDA 上训练出的文件，
        # 拿到没有对应硬件的机器上加载会出错。
        ckpt = {
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "model_config": model_config,
            "dataset": args.dataset,
            "epoch": epoch,
            "args": vars(args),
            "history": history,
        }
        torch.save(ckpt, ckpt_dir / "last.pt")

        # ---- 判断是否“有改善”，以及要不要早停 ----
        # 有改善 = 测试损失比历史最好还低至少 min_delta（这点余量是为了过滤随机波动）。
        improved = test_stats["loss"] < best_test_loss - args.min_delta
        if improved:
            best_test_loss = test_stats["loss"]
            best_epoch = epoch
            epochs_since_improve = 0
            torch.save(ckpt, ckpt_dir / "best.pt")
        else:
            epochs_since_improve += 1

        if args.patience and epochs_since_improve >= args.patience:
            print(
                f"\n早停：测试损失已连续 {args.patience} 个 epoch 没有下降超过 {args.min_delta}，"
                f"认为已收敛。最好的一轮是 epoch {best_epoch}（测试 loss {best_test_loss:.1f}）。",
                flush=True,
            )
            break

    plot_history(history, fig_dir / "history.png", args.beta)
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(
        f"\n完成，共训练 {len(history['train_loss'])} 个 epoch，最好是 epoch {best_epoch}"
        f"（测试 loss {best_test_loss:.1f}）。\n图表在 {fig_dir}/，模型在 {ckpt_dir}/（last.pt / best.pt）"
    )


if __name__ == "__main__":
    main()
