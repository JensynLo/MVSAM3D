# MVSAM3D

从同一物体的多张标定图像生成一个 3D Gaussian Splatting（3DGS）模型。每个视角提供图像、前景掩码和相机参数，推理脚本将融合结果写入 `fused.ply`。

[运行指南](MVSAM/README.md) · [算法设计与实验结果](MVSAM/docs/plan.md) · [研究背景](MVSAM/docs/background.md)

## 融合方法

SAM 3D 为每个视角生成稀疏体素结构和 SLat 特征。项目利用 DA3 深度、相机位姿和前景掩码完成配准，在统一坐标系中进行融合。

| 方法 | 如何融合 | 入口 |
|---|---|---|
| 生成后融合 | 在参考网格上按可见性和距离选择视角，加权融合体素特征。可加载补全网络处理未观测区域。 | [fuse()](MVSAM/sam3d2gs/fusion/model.py) |
| 循环内融合 | 多个视角共享一个 SLat。每个去噪步骤将各视角预测的速度映射回参考网格，加权后执行一次 Euler 更新。 | [slat_inloop()](MVSAM/sam3d2gs/fusion/inloop.py) |

[推理脚本](MVSAM/scripts/test.py)使用生成后融合。要比较循环内融合的权重策略和共享结构实验，请参阅[实验代码](MVSAM/experiments/inloop_variants_20261013/)。

## 快速验证

使用 Python 3.11。从仓库根目录进入 `MVSAM/`，后续命令均在该目录执行。以下测试无需下载模型权重或数据集。没有 CUDA 时，ICP 测试会报告跳过。

```bash
cd MVSAM
python3.11 -m venv "$HOME/.venvs/mvsam-test"
source "$HOME/.venvs/mvsam-test/bin/activate"
python -m pip install -r requirements-test.txt
python -m pytest -q tests/test_core.py tests/test_abo.py tests/test_inloop.py tests/test_submission.py
```

## 用自己的图像推理

在配好 CUDA、SAM 3D Objects 和 Depth Anything 3 的模型环境中运行。参考实现和权重需另行准备，路径可通过 `SAM3D_REFERENCE`、`SAM3D_CKPTS`、`DA3_ROOT`、`DA3_PYLIB` 和 `DA3_WEIGHTS` 设置。详见[路径配置](MVSAM/sam3d2gs/paths.py)和[运行依赖](MVSAM/requirements.txt)。

准备至少两个视角。在输入目录 `my_object/` 中放置图像、掩码和 `views.json`。下面的矩阵仅用于展示格式，请替换成每张图像对应的标定值。

```json
{
  "views": [
    {
      "image": "left.png",
      "mask": "left_mask.png",
      "K": [[800, 0, 319.5], [0, 800, 239.5], [0, 0, 1]],
      "w2c": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 2], [0, 0, 0, 1]]
    },
    {
      "image": "right.png",
      "mask": "right_mask.png",
      "K": [[800, 0, 319.5], [0, 800, 239.5], [0, 0, 1]],
      "w2c": [[1, 0, 0, -0.2], [0, 1, 0, 0], [0, 0, 1, 2], [0, 0, 0, 1]]
    }
  ]
}
```

- `image` 和 `mask` 的路径相对于输入目录。掩码灰度值大于 127 的像素属于前景。图像含 alpha 通道时可省略 `mask`。
- `K` 是以像素为单位的 3×3 内参矩阵，像素中心位于整数坐标。
- `w2c` 是从世界坐标到相机坐标的 4×4 变换矩阵，采用 OpenCV 约定，x 向右、y 向下、z 向前。

```bash
XFORMERS_DISABLED=1 python scripts/test.py --input my_object --out runs/demo --singles
```

输出包括融合模型 `runs/demo/fused.ply` 和各视角的 `single_0.ply`、`single_1.ply`。如有训练好的补全网络，在命令末尾添加 `--ckpt runs/exp/last.pt`。

## 训练与评估

| 任务 | 入口 |
|---|---|
| 配置数据集和训练参数 | [ABO 配置](MVSAM/configs/abo_train.yaml) · [数据接口](MVSAM/sam3d2gs/data/types.py) |
| 缓存单视角结果 | [cache_views.py](MVSAM/scripts/cache_views.py) |
| 训练补全网络 | [train.py](MVSAM/scripts/train.py) |
| 对比单视角、规则融合和学习式融合 | [eval.py](MVSAM/scripts/eval.py) |
| 查看融合树和渲染结果 | [monitor.py](MVSAM/scripts/monitor.py) · [监控页面](MVSAM/web/monitor.html) |

GitHub 默认分支为 `main`。训练平台默认从独立分支 `github/mvsam` 检出代码。GitLab 使用单独配置。提交前可用以下命令离线检查请求，实际拉取权限和工作目录需要在平台上验证。

```bash
python scripts/tp_submit.py cache --config configs/abo_train.yaml --shards 1 --dry-run
```

完整的训练、评估和监控命令见 [MVSAM 运行指南](MVSAM/README.md)。
