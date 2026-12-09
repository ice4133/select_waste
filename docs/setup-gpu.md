# GPU 环境配置与运行

本文对应 [`main-gpu.ipynb`](../main-gpu.ipynb) 和 [`gpu/require.txt`](gpu/require.txt)。使用名为 `learning` 的 conda 环境，Python 3.11、PaddlePaddle GPU 3.3.1。以下以 Linux x86_64、NVIDIA GPU、Bash 为目标，所有项目命令均在项目根目录执行。

GPU 版沿用 CPU 版的训练参数，只更换 Paddle 发行包和默认设备。两份依赖清单的其他直接依赖版本一致；GPU 完整训练需要在目标服务器验证，本地 CPU 环境的检查不等同于 GPU 验证。CPU 配置见 [setup-cpu.md](setup-cpu.md)。

## 1. 检查服务器

```bash
uname -m
nvidia-smi
```

确认架构为 `x86_64`，并能看到分配给你的 NVIDIA 显卡和 `Driver Version`。如果 `nvidia-smi` 失败，应先处理服务器或容器的 GPU 可见性，再安装 Python 依赖。

本文提供以下官方安装源（按显卡架构和驱动版本选择）：

| 安装包 | Linux 驱动版本要求 | 适用说明 | 官方源 |
|---|---|---|---|
| CUDA 12.9 | ≥ `575.57.08`（推荐 575+） | **RTX 50 系列（如 RTX 5060，Blackwell / `sm_120` 架构）推荐** | `https://www.paddlepaddle.org.cn/packages/stable/cu129/` |
| CUDA 13.0 | ≥ `580.65.06` | RTX 50 系列（驱动已支持 CUDA 13.0 时可选） | `https://www.paddlepaddle.org.cn/packages/stable/cu130/` |
| CUDA 12.6 | ≥ `550.54.14` | RTX 30/40 系列等较早期 CUDA 12 显卡 | `https://www.paddlepaddle.org.cn/packages/stable/cu126/` |
| CUDA 11.8 | ≥ `450.80.02` | 旧驱动环境 | `https://www.paddlepaddle.org.cn/packages/stable/cu118/` |

这些是驱动的最低要求，仍需确认具体显卡架构受到所选安装包支持；新架构显卡不能仅凭驱动版本选择旧 CUDA 包。RTX 5060 等 RTX 50 系列显卡必须使用 `cu129` 或 `cu130` 构建，勿使用 `cu126`/`cu118`；也可对照[飞桨官方安装页面](https://www.paddlepaddle.org.cn/install/quick)确认最新支持情况。

安装包按驱动能力选择，`nvidia-smi` 显示的 CUDA 版本不是本地已安装 Toolkit 的版本。官方 pip 安装会提供运行依赖，通常无需另外用 conda 安装 `cudatoolkit` 或手动配置 `LD_LIBRARY_PATH`。驱动要求及依赖说明见[官方 PaddleX 安装文档](https://paddlepaddle.github.io/PaddleX/latest/installation/paddlepaddle_install.html)和[官方 Linux 安装文档](https://www.paddlepaddle.org.cn/documentation/docs/zh/3.3/install/pip/linux-pip.html)。

## 2. 准备项目和数据

将下面的路径替换为服务器上的实际项目路径：

```bash
cd /你的项目路径/select_waste
```

确认项目中至少有：

```text
main-gpu.ipynb
docs/gpu/require.txt
data/train.zip
data/test.zip
```

数据使用课程提供的原始压缩包，不需要提前解压。无需上传本地 `work/`：Notebook 会自动创建目录、准备数据、提取特征并训练。首次运行需要联网下载约 71 MB 的 Paddle 官方 ResNet18 权重。

若数据不在默认目录，先设置：

```bash
export SW_TRAIN_ZIP=/你的数据路径/train.zip
export SW_TEST_ZIP=/你的数据路径/test.zip
```

## 3. 创建 conda 环境

服务器已有可用 conda 时无需重新安装 Miniconda。

```bash
conda create -n learning python=3.11 pip -y
conda activate learning

python --version
which python
python -m pip install --upgrade pip
```

如果已有 Python 3.11 的 `learning` 环境，跳过创建命令，直接激活。

## 4. 安装依赖

以下几套命令按服务器驱动和显卡架构选择一套执行。清单同时包含 GPU Paddle、科学计算和 Jupyter 依赖；`--extra-index-url` 用于补充对应 CUDA 版本的官方源。

### CUDA 12.9（RTX 50 系列，如 RTX 5060 推荐）

```bash
python -m pip install -r docs/gpu/require.txt \
  --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu129/

python -m pip check
```

### CUDA 13.0（RTX 50 系列且驱动支持 CUDA 13.0）

```bash
python -m pip install -r docs/gpu/require.txt \
  --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu130/

python -m pip check
```

### CUDA 12.9（本机 RTX 5060）

RTX 50 系列使用此构建。已有同版本的其他 CUDA 构建时需要重新安装：

```bash
python -m pip install --upgrade --force-reinstall paddlepaddle-gpu==3.3.1 \
  -i https://www.paddlepaddle.org.cn/packages/stable/cu129/
python -m pip check
```

### CUDA 12.6

```bash
python -m pip install -r docs/gpu/require.txt \
  --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/

python -m pip check
```

### CUDA 11.8

```bash
python -m pip install -r docs/gpu/require.txt \
  --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu118/

python -m pip check
```

**不要在 GPU 环境中执行 `pip install -r require.txt` 或安装 `docs/cpu/require.txt`**，它们会安装 CPU 版 `paddlepaddle`。

如果已有环境装过 CPU 版，或者需要切换 CUDA 构建，应先卸载两种 Paddle 发行包，再执行选定的安装命令。仅修改安装源再重复安装同版本，pip 可能会沿用已安装的构建。

```bash
python -m pip uninstall -y paddlepaddle paddlepaddle-gpu
```

两种发行包都提供 `paddle` 模块，不应同时安装。上面的清理命令用于切换环境；新建干净环境可跳过。

## 5. 注册内核并验证 GPU

```bash
python -m ipykernel install --user \
  --name learning \
  --display-name "Python (learning)"
```

下面的检查不读取数据，也不启动项目训练：

```bash
python - <<'PY'
import os
import numpy
import pandas
import sklearn
import matplotlib
import tqdm
import paddle
from PIL import Image

print("Paddle 版本:", paddle.__version__)
print("CUDA 支持:", paddle.is_compiled_with_cuda())
print("可见 GPU 数量:", paddle.device.cuda.device_count())
assert paddle.is_compiled_with_cuda(), "当前不是 GPU 版 PaddlePaddle"
assert paddle.device.cuda.device_count() > 0, "当前进程没有可见 GPU"

device = os.environ.get("SW_DEVICE", "gpu:0")
assert device == "gpu" or device.startswith("gpu:"), "GPU 检查请设置 SW_DEVICE=gpu:0 或其他有效 GPU 编号"
paddle.set_device(device)
x = paddle.randn([256, 256])
print("实际设备:", paddle.get_device())
print("计算设备:", (x @ x).place)
paddle.utils.run_check()
PY
```

应看到 Paddle `3.3.1`、CUDA 支持 `True`、GPU 数量大于 `0`，计算设备包含 `gpu`，且安装检查成功。依赖安装成功不代表 GPU 可用，请完成此检查后再训练。

## 6. 运行 Notebook

每次新开终端后，重新激活环境并进入项目根目录：

```bash
conda activate learning
cd /你的项目路径/select_waste
export SW_DEVICE=gpu:0
```

默认使用当前进程可见的第一块 GPU。选择以下任意一种方式。

### VS Code / Jupyter

在远程 VS Code 中打开 `main-gpu.ipynb`，选择服务器上的 `Python (learning)` 内核，重启内核后从上到下全部运行。若服务器已有 Jupyter 页面，直接使用该页面并选择同一内核。

需要自行启动 JupyterLab 时，在上述环境中执行：

```bash
jupyter lab main-gpu.ipynb --no-browser --ip=127.0.0.1 --port=8888
```

可通过平台提供的代理访问；自行连接的 SSH 服务器可在**本地电脑**另开终端建立转发，再打开服务器输出的带 token 的地址：

```bash
ssh -N -L 8888:127.0.0.1:8888 你的用户名@服务器地址
```

### 终端

```bash
set -o pipefail
jupyter nbconvert --to script --stdout main-gpu.ipynb | python -u
```

终端会显示文本进度条；此方式将结果写入 `work/`，不会将执行输出写回 Notebook。

## 7. 选择 GPU 与调整参数

程序当前是单 GPU 训练。服务器有多张卡时，选择其中一张即可；不会自动使用所有 GPU。

例如，未额外限制可见设备时选择第二张卡：

```bash
export SW_DEVICE=gpu:1
```

也可以将物理第二张卡映射为当前进程唯一可见的 GPU：

```bash
export CUDA_VISIBLE_DEVICES=1
export SW_DEVICE=gpu:0
```

上面两种选卡方式选一种使用。使用 `CUDA_VISIBLE_DEVICES` 后，`SW_DEVICE` 编号针对映射后的可见设备；在调度平台或容器中优先沿用管理员分配的可见设备。

其他参数：

| 环境变量 | 默认值 | 含义 |
|---|---|---|
| `SW_DEVICE` | `gpu:0` | 可见 GPU 的设备编号 |
| `SW_BATCH_SIZE` | `16` | D 方案图像训练与推理的批量大小 |
| `SW_THREADS` | `4` | CPU 计算线程数 |
| `SW_FINETUNE_EPOCHS` | `16` | D 方案微调轮数，另有默认 2 轮分类头预热 |
| `SW_RESUME` | `1` | D 方案在参数和数据匹配时，从轮次检查点续跑 |
| `SW_TRAIN_ZIP` | `data/train.zip` | 原始训练数据路径 |
| `SW_TEST_ZIP` | `data/test.zip` | 原始测试数据路径 |

保持原训练参数运行：

```bash
export SW_BATCH_SIZE=16
export SW_FINETUNE_EPOCHS=16
export SW_RESUME=1
```

显存不足时，可尝试减小 D 方案批量：

```bash
export SW_BATCH_SIZE=8
```

冻结特征提取的批量大小由 Notebook `Config.feature_batch_size` 控制，默认 `32`；若在该阶段显存不足，需要修改这一项。`SW_BATCH_SIZE` 不控制冻结特征提取。

希望 D 方案从头训练时设置 `export SW_RESUME=0`；完成后可设置 `export SW_RESUME=1` 恢复续跑。A/B/C 分类头每次都会重新训练。

环境变量应在启动 Jupyter 或训练进程前设置。修改后重启内核；在另一个终端设置变量不会影响已运行的 Jupyter 服务。修改训练参数、设备或数据会改变 D 方案的续跑签名，不能保证接续旧检查点。

## 8. 输出与常见问题

| 路径 | 内容 |
|---|---|
| `work/outputs/dataset/` | 清洗后的图片 |
| `work/outputs/weights/` | 预训练权重 |
| `work/outputs/features/` | 冻结特征缓存 |
| `work/outputs/finetune_run/` | 训练历史、检查点、指标、图表和最终模型 |
| `work/result.txt` | 最终 400 行预测，图片名和标签以 Tab 分隔 |

全部训练与全量重训完成后才会更新预测文件。CPU 和 GPU Notebook 使用相同输出路径，请分别在各自的项目副本中运行，避免覆盖结果。

- **找不到 GPU 版安装包**：确认 Python 为 3.11、架构为 x86_64，且安装命令包含所选 CUDA 的官方源。
- **CUDA 支持为 `False`**：检查是否混装了 CPU 版，按第 4 节卸载并重新安装。
- **GPU 数量为 `0` 或设备编号无效**：检查平台分配、容器 GPU 映射、`CUDA_VISIBLE_DEVICES` 和 `SW_DEVICE`。
- **提示 GPU 架构不支持 / no kernel image**：按具体显卡型号选择官方支持的 CUDA 构建，不能仅靠更换 `SW_DEVICE` 解决。
- **缺少 CUDA / cuDNN 动态库**：先检查完整的 pip 安装是否成功及 `pip check` 结果，再检查服务器预设的动态库路径是否干扰环境。
- **数据或权重读取失败**：确认 ZIP 路径和联网能力。无法联网时，按报错中的官方 URL 下载权重到 `work/outputs/weights/resnet18.pdparams`，代码会校验 SHA-256。
- **图表中文显示为方框**：系统安装 Noto Sans CJK SC 等受支持的中文字体后，重新启动内核。

PaddlePaddle GPU 3.3.1 的安装命令还可参考[飞桨官方 FastDeploy 文档](https://paddlepaddle.github.io/FastDeploy/zh/get_started/installation/nvidia_gpu/)中的 Paddle 安装部分；本项目不需要安装 FastDeploy。

### 训练 ZIP 局部损坏

Notebook 会跳过无法读取或解码的训练图片，并将路径和错误写入 `work/outputs/data_issues.json`，这些图片不参与训练。当前训练包有 158 个损坏条目，建议从课程来源重新下载完整训练包后再做正式实验。测试包的 400 张图片仍要求完整，读取失败会停止，避免生成不完整提交。
