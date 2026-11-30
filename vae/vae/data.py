"""数据加载：CelebA（名人人脸，默认）和 MNIST（手写数字）。

两个数据集的 loader 接口一致：每次迭代返回 (图片, 标签)。
- 图片：[B, C, H, W]，float，取值 [0, 1]
- 标签：CelebA 没有类别标签，统一返回 0；MNIST 是数字 0~9
"""

from __future__ import annotations

from pathlib import Path

import io

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

# 每个数据集的“默认配置”。train.py 里没显式指定的参数会从这里取。
DATASETS = {
    #        输入通道  图片边长  有无类别标签  默认网络  默认学习率  默认隐空间维度
    "mnist": {"in_channels": 1, "img_size": 28, "labeled": True, "arch": "mlp", "lr": 1e-3, "latent_dim": 20},
    "celeba": {"in_channels": 3, "img_size": 64, "labeled": False, "arch": "conv", "lr": 2e-4, "latent_dim": 128},
}


# ---------------------------------------------------------------------------
# MNIST
# ---------------------------------------------------------------------------
# ToTensor() 做两件事：把 [0, 255] 的像素转成 [0, 1] 的 float，并变成 [1, 28, 28] 的张量。
MNIST_TRANSFORM = transforms.ToTensor()


def get_mnist_loaders(
    root: str | Path = "data",
    batch_size: int = 128,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """返回 (训练集 loader, 测试集 loader)。首次运行会自动下载 MNIST 到 root 目录。"""
    root = Path(root)
    train_set = datasets.MNIST(root=root, train=True, download=True, transform=MNIST_TRANSFORM)
    test_set = datasets.MNIST(root=root, train=False, download=True, transform=MNIST_TRANSFORM)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,  # 训练集每轮打乱
        num_workers=num_workers,
        drop_last=True,  # 丢掉最后不满一个 batch 的样本，保证每个 batch 大小一致
    )
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader


# ---------------------------------------------------------------------------
# CelebA
# ---------------------------------------------------------------------------
# CelebA 的原图是 178×218 的对齐人脸，四周有大片背景。
# 训练前做的预处理：先中间裁成正方形 178×178（保住脸），再缩到 64×64（训练更快）。
def celeba_transform(img_size: int = 64) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.CenterCrop(178),
            transforms.Resize(img_size, antialias=True),
            transforms.ToTensor(),  # [0, 255] → [0, 1]，形状 [3, 64, 64]
        ]
    )


class CelebAFromParquet(Dataset):
    """从本地 parquet 文件读取 CelebA 图片。

    数据用 `uv run python scripts/download_celeba.py` 下载（见该脚本）。
    为了读取快，初始化时把所有图片的 JPEG 压缩字节一次性读进内存（5 万张约 400MB），
    __getitem__ 里再解码成图片 —— 解码是有开销的，所以训练时建议 --num-workers 4。
    """

    def __init__(self, parquet_dir: str | Path, transform=None, max_images: int | None = None):
        import pyarrow.parquet as pq  # 延迟导入：只用 MNIST 的话不需要装 pyarrow

        self.transform = transform
        files = sorted(Path(parquet_dir).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(
                f"{parquet_dir} 下没有找到 .parquet 文件，请先运行: uv run python scripts/download_celeba.py"
            )

        self.images: list[bytes] = []
        for f in files:
            table = pq.read_table(f, columns=["image"])
            for item in table.column("image"):  # 每一项是 {'bytes': ..., 'path': ...}
                self.images.append(item["bytes"].as_py())
            print(f"读取 {f.name}: 累计 {len(self.images)} 张")
        if max_images is not None:
            self.images = self.images[:max_images]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img = Image.open(io.BytesIO(self.images[idx])).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, 0  # 没有类别标签，统一返回 0


# ---------------------------------------------------------------------------
# 统一入口
# ---------------------------------------------------------------------------
def get_loaders(
    name: str = "celeba",
    root: str | Path = "data",
    batch_size: int = 128,
    img_size: int | None = None,
    num_workers: int = 0,
    max_images: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    """按名字返回 (训练集 loader, 测试集 loader)。

    img_size   : 不传就用该数据集的默认边长
    max_images : 只用前 N 张图（想快速跑通时很有用，正式训练不要设）
    """
    if name == "mnist":
        return get_mnist_loaders(root, batch_size, num_workers)

    if name == "celeba":
        img_size = img_size or DATASETS["celeba"]["img_size"]
        full = CelebAFromParquet(Path(root) / "celeba", celeba_transform(img_size))

        # 最后 2000 张留作“测试集”，不参与训练；其余（最多 max_images 张）用来训练
        n_total = len(full)
        n_train = n_total - 2000
        if max_images is not None:
            n_train = min(n_train, max_images)
        train_set = torch.utils.data.Subset(full, range(0, n_train))
        test_set = torch.utils.data.Subset(full, range(n_total - 2000, n_total))

        train_loader = DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            drop_last=True,
            persistent_workers=num_workers > 0,  # 每个 epoch 复用 worker，省去反复启动的开销
        )
        test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        return train_loader, test_loader

    raise ValueError(f"未知数据集 {name!r}，可选: {list(DATASETS)}")
