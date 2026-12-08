# CPU 环境配置与运行

本文对应 [`main-cpu.ipynb`](../main-cpu.ipynb) 和 [`cpu/require.txt`](cpu/require.txt)。使用 conda 创建名为 `learning` 的 Python 3.11 环境，通过 pip 安装项目依赖。以下命令适用于 Linux / Bash，均在项目根目录执行。

直接依赖固定为本地 `learning` 环境检查时使用的版本；这不是包含所有间接依赖的锁文件。GPU 配置见 [setup-gpu.md](setup-gpu.md)。

## 1. 准备项目和数据

将下面的路径替换为实际项目路径：

```bash
cd /你的项目路径/select_waste
```

需要的目录结构：

```text
select_waste/
├── main-cpu.ipynb
├── main-gpu.ipynb
├── docs/
│   ├── setup-cpu.md
│   ├── setup-gpu.md
│   ├── cpu/require.txt
│   └── gpu/require.txt
└── data/
    ├── train.zip
    └── test.zip
```

数据使用课程提供的原始压缩包，不需要提前解压。从零运行不需要任何已有的 `work/` 文件；Notebook 会自动创建目录、清洗和划分数据、提取特征、训练模型并导出预测。首次运行需要联网下载约 71 MB 的 Paddle 官方 ResNet18 权重。

如果数据位于其他位置，可在启动 Jupyter 或终端训练前设置：

```bash
export SW_TRAIN_ZIP=/你的数据路径/train.zip
export SW_TEST_ZIP=/你的数据路径/test.zip
```

## 2. 创建 conda 环境

前提是已经安装并初始化 conda；已有可用 conda 时无需重新安装 Miniconda。

```bash
conda create -n learning python=3.11 pip -y
conda activate learning

python --version
which python
python -m pip install --upgrade pip
```

如果已有 Python 3.11 的 `learning` 环境，跳过创建命令，直接激活。`which python` 应指向该 conda 环境。

## 3. 安装依赖

新建环境直接执行：

```bash
python -m pip install -r docs/cpu/require.txt
python -m pip check
```

根目录的 `require.txt` 是同一份 CPU 清单的兼容入口，`python -m pip install -r require.txt` 与上面的安装方式等效。

若在已有环境中从 GPU 版切换为 CPU 版，先清理两种 Paddle 发行包，再重新安装。两种包都提供 `paddle` 模块，不应共存：

```bash
python -m pip uninstall -y paddlepaddle paddlepaddle-gpu
python -m pip install -r docs/cpu/require.txt
python -m pip check
```

## 4. 注册内核并验证

```bash
python -m ipykernel install --user \
  --name learning \
  --display-name "Python (learning)"
```

下面的检查不读取数据，也不启动训练：

```bash
python - <<'PY'
import numpy
import pandas
import sklearn
import matplotlib
import tqdm
import paddle
from PIL import Image

print("Paddle 版本:", paddle.__version__)
print("CUDA 支持:", paddle.is_compiled_with_cuda())
paddle.set_device("cpu")
x = paddle.randn([256, 256])
print("实际设备:", paddle.get_device())
print("计算设备:", (x @ x).place)
paddle.utils.run_check()
PY
```

应看到 Paddle 版本 `3.3.1`、实际设备 `cpu`，以及安装检查成功的提示。按本文安装 CPU 版时，CUDA 支持应为 `False`。

## 5. 运行 Notebook

每次新开终端后，重新激活环境并进入项目根目录：

```bash
conda activate learning
cd /你的项目路径/select_waste
export SW_DEVICE=cpu
```

选择以下任意一种方式。

### VS Code / Jupyter

在 VS Code 中打开 `main-cpu.ipynb`，选择 `Python (learning)` 内核，重启内核后从上到下全部运行。若使用 JupyterLab，在设置好上述环境变量的终端启动：

```bash
jupyter lab main-cpu.ipynb
```

### 终端

```bash
set -o pipefail
jupyter nbconvert --to script --stdout main-cpu.ipynb | python -u
```

终端会显示文本进度条；此方式将结果写入 `work/`，不会将执行输出写回 Notebook。

## 6. 可选运行参数

在启动 Jupyter 或训练进程前设置。若已经打开内核，修改环境变量后需要重启内核；在其他终端设置变量不会影响已经运行的 Jupyter 服务。

| 环境变量 | 默认值 | 含义 |
|---|---|---|
| `SW_DEVICE` | `cpu` | Paddle 运行设备 |
| `SW_THREADS` | `4` | CPU 计算线程数 |
| `SW_BATCH_SIZE` | `16` | D 方案图像训练与推理的批量大小 |
| `SW_FINETUNE_EPOCHS` | `16` | D 方案微调轮数，另有默认 2 轮分类头预热 |
| `SW_RESUME` | `1` | D 方案在参数和数据匹配时，从轮次检查点续跑 |
| `SW_TRAIN_ZIP` | `data/train.zip` | 原始训练数据路径 |
| `SW_TEST_ZIP` | `data/test.zip` | 原始测试数据路径 |

例如调整线程和批量大小：

```bash
export SW_THREADS=4
export SW_BATCH_SIZE=16
```

若希望 D 方案重新训练：

```bash
export SW_RESUME=0
```

这不会删除旧文件，仍可复用通过校验的数据和冻结特征缓存；A/B/C 分类头每次都会重新训练。之后需要恢复续跑时设置 `export SW_RESUME=1`。如果需要连缓存也重新生成，可以在全新的项目副本中不携带 `work/`，再按本文运行。

## 7. 输出与常见问题

| 路径 | 内容 |
|---|---|
| `work/outputs/dataset/` | 清洗后的图片 |
| `work/outputs/weights/` | 预训练权重 |
| `work/outputs/features/` | 冻结特征缓存 |
| `work/outputs/finetune_run/` | 训练历史、检查点、指标、图表和最终模型 |
| `work/result.txt` | 最终 400 行预测，图片名和标签以 Tab 分隔 |

所有训练与全量重训完成后才会更新预测文件。CPU 和 GPU Notebook 使用相同输出路径，请分别在各自的项目副本中运行，避免覆盖结果。

- **找不到 ZIP**：确认当前目录是项目根目录，或设置 `SW_TRAIN_ZIP` / `SW_TEST_ZIP`。
- **找不到 Python 包**：确认 Notebook 选择了 `Python (learning)`，且依赖安装在 `conda activate learning` 后的环境里。
- **权重下载失败**：按 Notebook 报错给出的官方 URL，将权重下载至 `work/outputs/weights/resnet18.pdparams`；代码仍会校验 SHA-256。
- **图表中文显示为方框**：系统需要安装 Notebook 支持的中文字体，如 Noto Sans CJK SC；字体不通过 pip 安装。

Paddle 的系统要求可参考[官方 Linux 安装文档](https://www.paddlepaddle.org.cn/documentation/docs/zh/3.3/install/pip/linux-pip.html)。
