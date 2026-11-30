# gen-model

生成模型学习项目：每个模型一个文件夹，用 PyTorch 从零实现，代码里写了详细的中文注释，方便对照着学。

配套笔记（原理推导）：[VAE 从零开始](https://icnm1n4zuu9q.feishu.cn/wiki/RKMjwCN1ziqRbXke8oOcqSvcnBh)

## 模型列表

| 模型 | 状态 | 一句话说明 | 代码 |
|---|---|---|---|
| VAE（变分自编码器） | 已完成 | 让编码器输出一个正态分布，并用 KL 散度把它拉向 N(0, I)，从而可以直接从隐空间采样生成图片 | [vae/](vae/) |

## 怎么运行

每个模型文件夹都是一个独立的 [uv](https://docs.astral.sh/uv/) 项目，依赖互不干扰。

```bash
cd vae                 # 进入某个模型的文件夹
uv sync                # 创建虚拟环境并安装依赖
uv run vae-train --help
```

国内下载 PyPI 慢的话，可以先换镜像源：

```bash
export UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
```

所有训练脚本都会自动挑选算力设备，优先级是 CUDA 显卡 > Apple 芯片（MPS）> CPU。

## 目录约定

以后每加一个模型，都按同样的结构放：

```
gen-model/
├── README.md              本文件：所有模型的总览
└── <模型名>/               一个独立的 uv 项目
    ├── README.md          这个模型的原理、用法、实验结果
    ├── pyproject.toml     依赖声明
    ├── uv.lock            依赖锁定
    ├── <模型名>/           源码包
    ├── scripts/           数据下载、可视化、实验脚本
    ├── assets/            README 里展示用的图片（入库）
    ├── data/              数据集（不入库，体积大）
    └── outputs/           训练输出：模型权重、图表（不入库）
```

几点约定：

- **注释用中文**，写清“为什么这样写”，而不只是“这行在做什么”。
- **数据集和训练输出不入库**，用 README 里的命令可以重新生成。
- **实验结论配上可复现的命令**。
