"""用训练好的 VAE 生成图片。

用法示例：
    uv run vae-sample                                             # 默认加载 outputs/celeba/checkpoints/best.pt
    uv run vae-sample --checkpoint outputs/mnist/checkpoints/best.pt --out-dir outputs/mnist/samples
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .data import get_loaders
from .model import VAE
from .utils import get_device, save_image_grid, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="加载 checkpoint 并生成图片")
    p.add_argument("--checkpoint", type=str, default="outputs/celeba/checkpoints/best.pt")
    p.add_argument("--out-dir", type=str, default=None, help="默认 outputs/<数据集名>/samples")
    p.add_argument("--n", type=int, default=64, help="从先验采样的图片数量")
    p.add_argument("--steps", type=int, default=9, help="插值的步数（含首尾）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--img-size", type=int, default=None, help="仅 CelebA 需要：和训练时一致的图片边长")
    args = p.parse_args()
    if args.out_dir is None:
        args.out_dir = str(Path(args.checkpoint).resolve().parent.parent / "samples")
    return args


def load_model(checkpoint: str | Path, device: torch.device) -> tuple[VAE, dict]:
    """根据 checkpoint 里保存的模型配置重建网络，再加载权重。"""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = VAE(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def interpolate(model: VAE, x0: torch.Tensor, x1: torch.Tensor, steps: int) -> torch.Tensor:
    """在两张图片之间做线性插值，展示隐空间是“连续”的。

    做法：分别编码得到两个分布的均值 μ0、μ1，在 μ 之间取 steps 个等距点，再逐个解码。
    如果隐空间学得好，中间的图片会从 x0 平滑地“变形”成 x1；
    普通自编码器在两个点之间取样，解出来往往是乱码（中间是“洞”）。
    """
    mu0, _ = model.encode(x0)
    mu1, _ = model.encode(x1)
    t = torch.linspace(0, 1, steps, device=x0.device).view(steps, 1)  # [steps, 1]
    z = mu0 * (1 - t) + mu1 * t  # [steps, latent_dim]
    return model.decode(z).view(-1, *model.img_shape)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, ckpt = load_model(args.checkpoint, device)
    dataset = ckpt.get("dataset", "celeba")
    img_size = ckpt["model_config"].get("img_size")
    print(f"已加载 {args.checkpoint}（{dataset}，训练了 {ckpt['epoch']} 个 epoch），设备: {device}")

    # 1) 从先验 N(0, I) 采样 → 解码
    samples = model.generate(args.n, device)
    save_image_grid(samples, out_dir / "from_prior.png", nrow=8)
    print(f"从先验采样 {args.n} 张 → {out_dir / 'from_prior.png'}")

    # 2) 在隐空间里做插值
    _, test_loader = get_loaders(dataset, args.data_dir, batch_size=512, img_size=img_size)
    x, y = next(iter(test_loader))
    x, y = x.to(device), y.to(device)
    if len(torch.unique(y)) > 1:
        # 有类别标签（MNIST）：挑前 4 个不同的数字，两两相邻的做插值：0→1、1→2、2→3
        idx = [torch.nonzero(y == d)[0].item() for d in range(4)]
    else:
        # 没有类别标签（CelebA）：随机挑 4 张人脸
        idx = torch.randperm(x.size(0), device=device)[:4].tolist()
    rows = [interpolate(model, x[k : k + 1], x[j : j + 1], args.steps) for k, j in zip(idx[:-1], idx[1:])]
    save_image_grid(torch.cat(rows), out_dir / "interpolation.png", nrow=args.steps)
    print(f"隐空间插值 → {out_dir / 'interpolation.png'}")


if __name__ == "__main__":
    main()
