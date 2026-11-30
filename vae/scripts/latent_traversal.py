"""隐变量遍历实验：固定其它隐变量，只改变其中一个，看生成的人脸怎么变。

思路：
  隐向量 z 有 latent_dim 个分量。先让所有分量都取 0（标准正态的均值，也就是“最典型”的位置），
  然后只把第 i 个分量换成 10 个均匀分布在 [-3, 3] 上的值（标准正态下 99.7% 的概率落在 ±3σ 内），
  其它分量保持不变，解码 10 次，排成一行对比。

  问题是 128 个维度里该看哪一个？—— 全部试一遍：
  对每个维度，比较它在 -3 和 +3 时解码出的两张图差多少（差异越大 = 这个维度越“有用”），
  按差异从大到小排序，把最有影响的几个维度画出来。

用法：
    uv run python scripts/latent_traversal.py                       # 默认用 outputs/celeba/checkpoints/best.pt
    uv run python scripts/latent_traversal.py --top 10              # 画影响最大的 10 个维度
    uv run python scripts/latent_traversal.py --dims 5 37           # 指定要看哪些维度
    uv run python scripts/latent_traversal.py --anchor 0            # 以第 0 张测试人脸为基准（而不是全 0）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vae.data import get_loaders  # noqa: E402
from vae.model import VAE  # noqa: E402
from vae.utils import get_device, setup_chinese_font  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="隐变量遍历实验")
    p.add_argument("--checkpoint", type=str, default="outputs/celeba/checkpoints/best.pt")
    p.add_argument("--out-dir", type=str, default=None, help="默认 outputs/<数据集>/traversal")
    p.add_argument("--steps", type=int, default=10, help="取几个值（生成几次）")
    p.add_argument("--range", type=float, default=3.0, help="取值范围 [-range, +range]，单位是标准差 σ")
    p.add_argument("--top", type=int, default=8, help="画影响最大的前几个维度")
    p.add_argument("--dims", type=int, nargs="+", default=None, help="直接指定维度编号（从 0 开始），忽略 --top")
    p.add_argument(
        "--anchor",
        type=int,
        default=None,
        help="以第 N 张测试图片的 μ 作为“其它变量”的取值；不填则其它变量全部固定为 0",
    )
    p.add_argument("--skip-stats", action="store_true", help="跳过“在测试集上统计每个维度的使用情况”这一步")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--data-dir", type=str, default="data")
    args = p.parse_args()
    if args.out_dir is None:
        args.out_dir = str(Path(args.checkpoint).resolve().parent.parent / "traversal")
    return args


@torch.no_grad()
def decode_with(model: VAE, base_z: torch.Tensor, dim: int, values) -> torch.Tensor:
    """其它维度保持 base_z 的值不动，只把第 dim 维依次换成 values 里的数，解码。返回 [len(values), C, H, W]。"""
    z = base_z.repeat(len(values), 1)  # [N, latent_dim]，每一行都是 base_z 的拷贝
    z[:, dim] = torch.as_tensor(values, dtype=z.dtype, device=z.device)
    return model.decode(z).view(-1, *model.img_shape)


@torch.no_grad()
def scan_dimensions(model: VAE, base_z: torch.Tensor, radius: float) -> np.ndarray:
    """对每个维度，比较它在 -radius 和 +radius 时解码结果的差异（逐像素差的均方根）。"""
    n_dims = model.latent_dim
    z_neg = base_z.repeat(n_dims, 1)
    z_pos = base_z.repeat(n_dims, 1)
    z_neg[torch.arange(n_dims), torch.arange(n_dims)] = -radius
    z_pos[torch.arange(n_dims), torch.arange(n_dims)] = +radius
    img_neg = model.decode(z_neg)
    img_pos = model.decode(z_pos)
    return ((img_neg - img_pos) ** 2).mean(dim=1).sqrt().cpu().numpy()


@torch.no_grad()
def collect_stats(model: VAE, loader, device: torch.device, max_batches: int = 8) -> dict[str, np.ndarray]:
    """把一批测试图片编码，统计每个隐维度在真实数据上是怎么被使用的。

    - |μ| 的平均值：越大，说明编码器越常把信息放在这个维度上
    - σ² 的平均值：越接近 0，说明这个维度越“确定”（几乎没有随机性）
    - 每个维度的 KL：这个维度对总 KL 的贡献，≈0 表示这个维度基本没被用到（“坍缩”了）
    """
    mus, logvars = [], []
    for i, (x, _) in enumerate(loader):
        if i >= max_batches:
            break
        mu, logvar = model.encode(x.to(device))
        mus.append(mu.cpu().numpy())
        logvars.append(logvar.cpu().numpy())
    mu = np.concatenate(mus)
    logvar = np.concatenate(logvars)
    kl_per_dim = -0.5 * (1 + logvar - mu**2 - np.exp(logvar)).mean(axis=0)  # 对样本取平均 → [latent_dim]
    return {"abs_mu": np.abs(mu).mean(axis=0), "var": np.exp(logvar).mean(axis=0), "kl": kl_per_dim}


def main() -> None:
    args = parse_args()
    torch.manual_seed(0)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = VAE(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()  # 很重要：关掉 BatchNorm 的训练模式，否则同一张图每次解码结果都不一样
    dataset = ckpt.get("dataset", "celeba")
    n_dims = model.latent_dim
    print(f"模型: {args.checkpoint}（{dataset}，训练了 {ckpt['epoch']} 个 epoch，隐空间 {n_dims} 维），设备: {device}")

    # ---- 1. 确定“其它变量”固定成什么 ----
    loader = None
    if args.anchor is not None or not args.skip_stats:
        loader = get_loaders(dataset, args.data_dir, batch_size=256, img_size=model.img_size)[1]
    if args.anchor is None:
        base_z = torch.zeros(1, n_dims, device=device)  # 全 0：标准正态的中心
        print("基准：其它隐变量全部固定为 0")
    else:
        x, _ = next(iter(loader))
        with torch.no_grad():
            base_z, _ = model.encode(x[args.anchor : args.anchor + 1].to(device))  # 用这张图的 μ 作基准
        print(f"基准：以第 {args.anchor} 张测试图片的 μ 作为其它隐变量的取值")

    # ---- 2. 逐个维度扫描：哪个维度影响大 ----
    influence = scan_dimensions(model, base_z, args.range)
    order = np.argsort(-influence)  # 从大到小的维度编号

    stats = None
    if not args.skip_stats:
        stats = collect_stats(model, loader, device)
        print(f"\n在测试图片上，平均每个样本的 KL = {stats['kl'].sum():.1f}，"
              f"其中 KL < 0.01（几乎没被用到）的维度有 {(stats['kl'] < 0.01).sum()} 个 / 共 {n_dims} 个")

    print("\n各维度的影响力排行（前 15 名）：")
    header = "排名  维度   影响力" + ("    平均|μ|   平均σ²    该维度KL" if stats else "")
    print(header)
    for rank, d in enumerate(order[:15], 1):
        line = f"{rank:4d}  {d:4d}   {influence[d]:.4f}"
        if stats:
            line += f"   {stats['abs_mu'][d]:7.3f}   {stats['var'][d]:6.3f}   {stats['kl'][d]:8.3f}"
        print(line)

    # ---- 3. 选出要画的维度，生成遍历图 ----
    dims = args.dims if args.dims else [int(d) for d in order[: args.top]]
    values = np.linspace(-args.range, args.range, args.steps)  # 10 个均匀的值
    print(f"\n维度 {dims}，每个维度在 [{-args.range:g}, {args.range:g}] 上均匀取 {args.steps} 个值：")
    print("  " + "  ".join(f"{v:+.2f}" for v in values))

    rows = [decode_with(model, base_z, d, values).cpu() for d in dims]
    for d, row in zip(dims, rows):
        save_image(row, str(out_dir / f"traversal_dim{d:03d}.png"), nrow=args.steps, pad_value=1.0, padding=2)

    # 带标注的总图：每一行是一个维度，列标题是该维度取的值
    zh = setup_chinese_font()
    cell = 1.5  # 每张图在画布上的大小（英寸）
    left = 1.6  # 左侧留给行标题的宽度
    top, bottom = 0.35, 0.3  # 上方放列标题，下方放总说明
    n_rows, n_cols = len(rows), args.steps
    fig = plt.figure(figsize=(left + n_cols * cell, top + bottom + n_rows * cell))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, left + n_cols * cell)
    ax.set_ylim(n_rows * cell + bottom, -top)  # y 轴向下，第 0 行在最上面
    ax.axis("off")
    for r, (d, row) in enumerate(zip(dims, rows)):
        for c in range(n_cols):
            ax.imshow(row[c].permute(1, 2, 0).numpy(), extent=(left + c * cell, left + (c + 1) * cell, (r + 1) * cell, r * cell))
        label = f"维度 {d}" + (f"\n影响力 {influence[d]:.3f}" if args.dims is None else "")
        ax.text(left - 0.15, (r + 0.5) * cell, label, ha="right", va="center", fontsize=10)
    for c, v in enumerate(values):
        ax.text(left + (c + 0.5) * cell, -0.05, f"{v:+.1f}σ", ha="center", va="bottom", fontsize=10)
    ax.text(
        left + n_cols * cell / 2,
        n_rows * cell + 0.1,
        ("其它隐变量固定" + ("为第 %d 张图的 μ" % args.anchor if args.anchor is not None else "为 0") + "，只改变一个维度的取值")
        if zh
        else "latent traversal",
        ha="center",
        va="top",
        fontsize=11,
    )
    fig.savefig(out_dir / "traversal.png", dpi=100)
    plt.close(fig)
    print(f"\n总图 → {out_dir / 'traversal.png'}，每个维度的单行图 → {out_dir}/traversal_dimXXX.png")


if __name__ == "__main__":
    main()
