# 轻量级 ViT 的跨图块交互与平移敏感性

图像平移一个完整图块后，模型会更容易答对吗？在 CIFAR-10 上，循环位移从 3 增加到 4 像素时，**15 次训练的一致率都上升了，准确率却都下降了**。对采用整图预卷积的 M2，重复原来错误答案的比例增加了 2.61 个百分点。

这个仓库提供五种模型的实现、训练与评估脚本、验证集干预实验，以及可离线复算的 742.5 万个类别预测。安装 NumPy 后即可核查主要结果，无需 GPU、权重或图像数据。

![五种模型在循环平移与均值填充下的测试准确率和预测一致率，横轴为移动像素数](docs/shifts.png)

## 快速核验

以下命令都从仓库根目录执行，建议使用 Python 3.11 的独立环境。

```bash
git clone https://github.com/Fatalove/vit-patch-shift.git
cd vit-patch-shift
python -m pip install "numpy>=1.26,<3"
python reproduce/reproduce.py
```

末行应输出 `PASS`。程序先检验[归档文件摘要](reproduce/checksums.json)，然后从保存的预测复算分类、平移与错误转移指标，并汇总验证集干预记录。完成安装后可以断网运行。

需要逐条件 CSV、三张汇总表和七幅 PDF 图时，再运行以下命令。

```bash
python -m pip install -r experiments/requirements-report.txt
python experiments/report.py --archive reproduce/data
```

结果写入 `experiments/outputs/archive/`。其中 `tables/table1.csv` 给出参数量、计算量和三种子统计，`tables/table2.csv` 与 `tables/table3.csv` 分别对应词元置换和边界填充。公开归档用合成图演示分块，不分发 CIFAR-10 原图。其余图表来自模型结构与真实记录。

## 模型与结果

输入为 32×32 RGB 图像。五种模型都使用 4×4 非重叠投影、64 个词元、可学习绝对位置、4 层 Pre-LN 编码器、4 个注意力头和全局平均池化。嵌入宽度为 128，前馈隐藏宽度为 256。

|模型|投影前的 3×3 卷积|前馈分支逐通道卷积|参数量|原图 Top-1|平移 Top-1|一致率|降幅（百分点）|
|---|---|---|---:|---:|---:|---:|---:|
|M0|无|无|545,930|74.66%|71.50%|75.67%|3.16|
|M1|块内|无|573,002|68.84%|65.24%|71.62%|3.60|
|M2|整图|无|573,002|70.87%|67.58%|73.48%|3.29|
|M3|无|有|556,170|**76.22%**|**73.45%**|**77.45%**|**2.77**|
|M4|整图|有|583,242|74.92%|71.82%|77.04%|3.10|

表中为三个训练种子的测试均值。平移列汇总循环平移 1–3 像素、上下左右共 12 个条件。准确率对照真值，一致率对照模型的原图预测，降幅等于原图准确率减平移准确率。差值使用未舍入数值计算。

![输入卷积可访问的跨块像素及编码器前馈分支中的局部混合](docs/architecture.png)

- **邻域访问。** M1 与 M2 共享相同的初始化、输入顺序和计算预算。整图卷积允许读取邻块并减少内部零填充。M2 相对 M1 的原图准确率提高 2.03 个百分点，小幅循环平移一致率提高 1.87 个百分点。
- **计算投入。** M3 在前馈网络内加入局部混合，相对 M0 每图多用 589,824 次乘累加，原图准确率提高 1.56 个百分点。联合改造的 M4 仍低于 M3。
- **预测转移。** 对 M2，3 到 4 像素之间由正确转回原错误的净增量为 1,968 次，由其他错误转回原错误的净增量为 1,164 次。以 10,000 张图 × 4 方向 × 3 种子为分母，分别贡献 1.64 和 0.97 个百分点。按模型、种子和方向拆分，60 组中有 56 组呈现一致率升、准确率降。

## 从头运行实验

训练使用 [CIFAR-10 Python 版](https://www.cs.toronto.edu/~kriz/cifar.html) 和 CUDA。原实验使用 Python 3.11、PyTorch 2.7.1、torchvision 0.22.1、CUDA 11.8 与 4 GB RTX 3050 Laptop GPU。请按硬件选用匹配的 PyTorch 构建。以下先安装依赖、检查设备，并预览任务列表。

```bash
python -m pip install -r experiments/requirements.txt
python experiments/check_models.py
python experiments/run.py fit --dry-run
python experiments/run.py test --dry-run
python experiments/run.py probe --dry-run
```

下列命令会实际运行实验。首次训练通过 torchvision 下载数据，也可提前放入 `experiments/data/cifar-10-batches-py/`。每一步成功后再运行下一步。

```bash
python experiments/run.py fit
python experiments/run.py test
python experiments/run.py probe
python experiments/report.py
```

训练和测试写入 `experiments/runs/fit/` 与 `experiments/runs/test/`。训练入口要求输出目录尚不存在，整批命令不自动断点续跑。只运行个别任务时，可进入 `experiments/` 后按 `--dry-run` 打印的命令执行。探针使用新训练的权重，在验证集每类前 30 张上运行。新实验汇总写入 `experiments/outputs/experiment/`，与归档复算结果分开。

**训练协议。** 分层划分种子 20261228，训练、验证、测试各 45,000、5,000、10,000 张。每种模型以种子 42、43、44 分别训练 30 轮，批量 64。训练增强仅随机水平翻转。AdamW 峰值学习率 0.0005，前 10% 步数预热后余弦衰减，权重衰减 0.05，标签平滑 0.1，梯度范数上限 1，CUDA 混合精度。按验证集原图准确率选最佳轮次，并列取最早。不同设备和库版本可能产生数值差异。

## 代码与数据索引

|入口|用途|
|---|---|
|[模型定义](experiments/vit/models.py) · [协议与 MAC](experiments/vit/protocol.py) · [训练评估](experiments/vit/experiment.py)|正式实验的核心实现|
|[任务列表](experiments/run.py) · [单次入口](experiments/train_eval.py)|按固定顺序运行 15 组训练与测试|
|[置换探针](experiments/scripts/probe.py) · [填充干预](experiments/scripts/padding.py)|区分输入边界、绝对位置和编码器零填充的作用|
|[轻量复算](reproduce/reproduce.py) · [完整统计](experiments/scripts/analyze.py) · [绘图](experiments/scripts/figures.py)|从同一批记录核对主要数值、分方向转移和图表|
|[归档输入](reproduce/data) · [离线测试](tests/test_archive.py)|类别矩阵、逐轮日志、计算量、验证干预与异常检查|

`evidence.npz` 包含 `valids`、`vallabels`、`testids`、`testlabels` 及形如 `testM2_s42` 的 30 个矩阵。每行对应一张图像。第 0 列是原图，1–16 列是循环平移，17–32 列是均值填充。每种协议按位移 1、2、3、4 依次展开，方向顺序为右、左、下、上。统计时先在同一训练种子内配对，再跨种子计算均值及样本标准差。

## 验证与范围

```bash
python experiments/verify_protocol.py
python -m unittest discover -s tests -v
```

发布前已将全部预测和 450 行训练记录与原工程逐组核对，完成离线数值复算、990 个条件汇总、七幅图重绘、文件损坏检查及五个模型的 CUDA 合成输入检查。完整训练与测试的复现实验沿用历史记录，本次发布只预览了相应任务列表。请使用常规 Python 模式运行，以保留部分模型和协议检查所需的断言。

公开版保留原模型与评估逻辑，新增归档校验、离线测试、分层依赖和合成示意图。仓库不含技术报告、模型权重、优化器断点或完整图像集。绘图字体子集及来源见 [SIL Open Font License](experiments/fonts/OFL.txt)。
