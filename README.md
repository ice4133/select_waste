# 基于 PaddlePaddle 的生活垃圾图像分类

面向课程垃圾分类比赛的图像分类项目，使用 ImageNet 预训练 ResNet18 识别 40 类生活垃圾。项目提供 CPU 和 GPU 两个 Notebook，包含数据清洗、对照实验、分阶段微调、模型评估和预测导出的完整流程。

## 实现思路

- **数据处理**：校验图片、按内容去重、删除标签冲突样本，并按类别划分训练集、验证集和保留评估集。
- **对照实验**：基于冻结的 ResNet18 特征，比较普通交叉熵、类别平衡和大类辅助分类三种方案。
- **分阶段微调**：先预热分类层，再微调最后一组残差块，结合数据增强、标签平滑和验证早停。
- **评估与导出**：根据验证集选择方案和轮数，在保留评估集上评估，再用全部清洗数据重训，导出 400 条测试预测。

两个 Notebook 均可独立运行，不依赖项目中的 `.py` 文件。D 方案微调支持按轮次保存检查点和断点续训。

## 环境与运行入口

统一使用 conda 环境 `learning`、Python 3.11 和 PaddlePaddle 3.3.1。根据运行设备选择对应文档：

| 运行方式 | Notebook | 配置文档 | 依赖清单 |
|---|---|---|---|
| CPU | [main-cpu.ipynb](main-cpu.ipynb) | [CPU 环境配置](docs/setup-cpu.md) | [cpu/require.txt](docs/cpu/require.txt) |
| NVIDIA GPU | [main-gpu.ipynb](main-gpu.ipynb) | [GPU 环境配置](docs/setup-gpu.md) | [gpu/require.txt](docs/gpu/require.txt) |

配置文档包含创建环境、安装依赖、注册内核、验证设备及运行命令。根目录的 `require.txt` 是 CPU 依赖的兼容入口；GPU 环境请按 GPU 文档安装，避免混装两种 Paddle 发行包。

## 项目结构

```text
select_waste/
├── main-cpu.ipynb          # CPU 运行入口
├── main-gpu.ipynb          # GPU 运行入口
├── 3437279.ipynb           # 原始题目说明
├── README.md
├── require.txt            # CPU 依赖兼容入口
├── docs/
│   ├── setup-cpu.md
│   ├── setup-gpu.md
│   ├── cpu/require.txt
│   └── gpu/require.txt
├── data/
│   ├── train.zip           # 课程提供的原始训练数据
│   └── test.zip            # 课程提供的原始测试数据
└── work/                  # 运行时自动生成，已加入 .gitignore
```

## 准备数据与开始运行

将课程提供的 `train.zip`、`test.zip` 放入 `data/`，无需提前解压。也可以通过 `SW_TRAIN_ZIP`、`SW_TEST_ZIP` 指定其他路径。

从零运行无需准备 `work/` 中的任何文件。首次运行需要联网下载 Paddle 官方 ResNet18 预训练权重；后续会校验并复用有效缓存。

完成对应环境配置后，在项目根目录激活环境：

```bash
conda activate learning
```

CPU 运行：

```bash
export SW_DEVICE=cpu
jupyter lab main-cpu.ipynb
```

GPU 运行：

```bash
export SW_DEVICE=gpu:0
jupyter lab main-gpu.ipynb
```

打开后选择 **Python (learning)** 内核，从上到下全部运行。使用 VS Code 时，直接打开对应 Notebook 并选择同一内核即可。服务器访问、终端运行和参数调整见对应配置文档。

## 运行结果

训练历史、模型、评估指标和图表保存在 `work/outputs/finetune_run/`，最终预测导出为 `work/result.txt`：共 400 行，每行包含图片名和 0—39 的整数标签，以 Tab 分隔，无表头。

预测文件在全部训练与全量重训完成后更新。实验指标以实际运行结果为准，官方测试成绩需要提交平台评测。CPU 与 GPU Notebook 使用相同输出路径，请在不同项目副本中分别运行，以免覆盖结果。

## 课程与提交要求

1. 算法不限于机器学习或深度学习。
2. 可自建模型或使用飞桨套件；使用预训练模型时，须针对任务进行专门优化，可选择加入数据增强。
3. 提交内容应包含代码和 Markdown 说明，体现完整的项目思路，并按科技文献格式组织：摘要、算法介绍、实验设计与结果分析、结论及心得。
4. 提交内容会进行 AIGC 检查和查重。

提交时按课程要求选择对应 Notebook 并保留实际执行输出；平台要求预测文件时，另行提交 `work/result.txt`。

