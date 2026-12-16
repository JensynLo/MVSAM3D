# MVSAM

多视角 SAM 3D 融合：把带 GT 位姿的 n 张图（常为单侧拍摄）生成一个完整物体的 3DGS。设计见 `docs/plan.md`，背景与此前实验见 `docs/background.md`。

1. 每个视角单独跑 SAM 3D 前向，得到 64³ 粗占用和每个活跃体素的 8 维 SLat feature。
2. 用 DA3 深度和多视角 mask 配准，把各视角对齐到世界坐标。
3. 在参考立方体里逐体素融合：
   - 看得到的体素，按可见性取最近 k 个视角加权；
   - 没有任何视角看到的体素，由补全网络猜 feature。这是唯一需要训练的部分。
4. 用冻结的高斯解码器把融合结果解码成 3DGS。

## 代码

| 位置 | 内容 |
|---|---|
| `sam3d2gs/data/types.py` | 数据要求：`View`（图、mask、K、w2c，可选深度）与 `ObjectRecord`（一组视角）；`ObjectSource` 适配器接口 |
| `sam3d2gs/data/abo.py` | ABO 适配器（数据集专用的逻辑只在这里）；新数据集照此写一个并在 `data/__init__.py` 注册 |
| `sam3d2gs/data/samplers.py` | 划分输入视角和监督视角：`NearestSampler`（单侧最近 n 个）、`FixedSampler` |
| `sam3d2gs/data/cache.py` | 读各视角前向缓存的训练数据集 |
| `sam3d2gs/sam3d/runner.py` | 封装只读的 SAM 3D 参考代码：stage 1、stage 2、可微的高斯解码 |
| `sam3d2gs/depth/da3.py` | GT 位姿下的 DA3-GIANT 深度 |
| `sam3d2gs/geometry/` | 位姿 → 世界、mask 配准（24 种立方体旋转）、可见性、雕刻 |
| `sam3d2gs/fusion/` | `ViewModel` 与 `fuse()`、补全网络 `CompletionNet` |
| `sam3d2gs/render.py` | 世界坐标高斯、gsplat 渲染、`.ply` / `.splat` 导出 |
| `sam3d2gs/monitor.py` | 融合树 monitor（L0 / L0r / L1 / L2 / ALL） |

## 脚本

```bash
# 在 remoteGPU 或训练任务里运行（sam3d 环境，XFORMERS_DISABLED=1）
python scripts/cache_views.py --config configs/abo_train.yaml --split train --shard 0/8   # 各视角前向缓存
python scripts/train.py  --config configs/abo_train.yaml --out=/data/.../runs/<exp>        # 训练
python scripts/eval.py   --config configs/abo_train.yaml --ckpt <ckpt> --out <dir>         # val 物体：单视角 / 无网络 / 有网络
python scripts/test.py   --input <dir with views.json> --ckpt <ckpt> --out <dir>           # 任意输入 → fused.ply
python scripts/monitor.py --config configs/monitor_abo.yaml --ckpt <ckpt|none> --out <dir> # 单次 monitor
python tests/test_core.py                                                                   # 单元测试

# 在 mac 上运行
python3 scripts/tp_submit.py cache --config configs/abo_train.yaml --split train --shards 8
python3 scripts/tp_submit.py train --config configs/abo_train.yaml --exp <exp>   # 同时在 remoteGPU 启动 watch_monitor
bash scripts/open_monitor.sh 8790                                                 # 隧道（本地 18790）+ 出结果时自动打开网页
```

`tp` 需要公司网络，`tp_submit.py` 把命令发到 tmux 窗口 `MVSAM:4` 里执行（`--tmux` 可改）。

## 训练过程中的 monitor

1. `train.py` 每 `monitor_every` 步（默认 500）存一份 `step_XXXXXX.pt`，并写 `runs/<exp>/monitor/step_XXXXXX/REQUEST`。
2. remoteGPU 上的 `watch_monitor.py`（由 `tp_submit.py train` 或 `scripts/start_watch.sh` 启动）发现请求后：
   - 先等到有足够的空闲显存和容器内存；
   - 对 `configs/monitor_abo.yaml` 里的每个物体构建融合树，每个节点都导出 3DGS、各评估视角的渲染图和指标；
   - 同时在 `127.0.0.1:8790` 提供网页。
3. mac 上 `open_monitor.sh` 建 ssh 隧道（本地端口默认取远端端口 + 10000，即 `http://127.0.0.1:18790/`），出现第一个结果时自动打开浏览器，之后每出现一个新 step 发一条通知。

不随 ckpt 变化的部分（L0、L0r、GT）只导出一次，放在 `monitor/_static/`。各视角前向结果缓存在 `monitor/_views/`。每个 step 只写融合节点。

## 路径（可用环境变量覆盖，见 `sam3d2gs/paths.py`）

| 内容 | 路径 |
|---|---|
| SAM 3D 参考代码与权重 | `/data/datasets/jinsen/SAM3D2GS/SAM-3D-Objects`（`ckpts/` 软链到 `/data/datasets/sam3d/checkpoints/hf`） |
| DA3 | `/data/datasets/jinsen/SAM3D2GS/third_party/{Depth-Anything-3,pylib,ckpts/DA3-GIANT-1.1}` |
| 缓存 | `/data/datasets/jinsen/SAM3D2GS/cache/abo/<obj>/pool.npz` |
| 训练输出 | `/data/datasets/jinsen/SAM3D2GS/runs/<exp>/` |
| remoteGPU 上部署的代码 | `/data/datasets/jinsen/SAM3D2GS/code`（`start_watch.sh` 用 `git archive HEAD` 覆盖） |

remoteGPU 容器重建后，先跑 `bash scripts/setup_remote.sh`。
