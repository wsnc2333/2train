# Food-11 分类训练

## Ubuntu 命令行准备

将仓库克隆或上传到服务器后，在项目根目录执行（无需 VNC）：

```bash
bash setup_ubuntu.sh --download
source .venv/bin/activate
python script/train.py --smoke-test
python script/train.py
```

脚本支持 Ubuntu x86_64、Python 3.10–3.13。默认检测 NVIDIA 驱动，在项目内
创建 `.venv`，安装 PyTorch 2.7.1、torchvision 0.22.1 和其他依赖。
驱动显示 CUDA >= 12.8 时选择 cu128，否则要求至少 11.8 并选择 cu118。
这是保守的自动选择规则；显卡是否支持最终以实际前向/反向检查为准。
脚本不升级驱动、不安装 CUDA Toolkit。缺少系统 Python / venv 时通过 apt
补齐，普通用户可能需要输入 sudo 密码。Python 包安装到 `.venv`；已有环境
会复用，并按指定版本调整依赖。实际版本保存到 `tmp/ubuntu-environment.txt`。

脚本验证 JPEG 解码、数据增强、模型前向/反向和 TensorBoard 写入，不开始正式训练。
仅配置环境：`bash setup_ubuntu.sh`。仅用 CPU：`bash setup_ubuntu.sh --cpu`。
指定已有 Python：`PYTHON_BIN=/usr/bin/python3.11 bash setup_ubuntu.sh`。

## 命令行下载数据

配置环境后，可独立下载：

```bash
source .venv/bin/activate
python download_food11.py
```

使用 Kaggle 官方 `kagglehub.dataset_download("vermaavi/food11")`，整理到
`data/food11/{training,validation,evaluation}`。不额外复制嵌套的重复划分；
Kaggle 缓存仍占磁盘空间。建议为环境、数据和缓存预留至少 15 GB 空间。
自动检查图片数量（9866 / 3430 / 3347）、文件名标签和完整解码。
已有 `data/food11` 时只检查，不覆盖。

如果 Kaggle 要求认证，在终端输入已有的 Kaggle API token：

```bash
python -c "import kagglehub; kagglehub.login()"
python download_food11.py
```

开发时旧 REST 直链在本机返回 404，未完成新的全量下载；脚本使用官方客户端。
若服务器也不能访问源站，可将此前下载的数据通过 scp 上传；认证不能保证修复 404。
以下在 Windows 本地终端的项目根目录执行：

```powershell
scp -P 25520 -r data/food11 vipuser@223.109.239.11:~/food11-upload
```

然后在 Ubuntu 项目根目录执行：

```bash
source .venv/bin/activate
python download_food11.py --source ~/food11-upload
```

## TensorBoard

服务器项目根目录的另一个终端：

```bash
source .venv/bin/activate
tensorboard --logdir runs --host 127.0.0.1 --port 6006
```

本地终端建立转发后访问 `http://127.0.0.1:16006`：

```bash
ssh -p 25520 -L 16006:127.0.0.1:6006 vipuser@223.109.239.11
```

模型保存在 `checkpoints/<运行名称>/`。

## 实验 A：降低学习率并余弦衰减

同步新版 `script/train.py` 后，在服务器执行：

```bash
cd ~/2train
source .venv/bin/activate
python script/train.py \
  --resume checkpoints/resnet18_20261204_151233_251195/last_checkpoint.pth \
  --experiment-a \
  --epochs 90
```

从第 60 轮完整断点恢复模型、AdamW 动量与随机状态，第 61–90 轮共新增 30 轮。
恢复优化器后再将学习率覆盖为 0.0003，并按 epoch 余弦下降；第 90 轮实际使用
0.00001。其余设置沿用断点，并核对当前增强、验证预处理和 batch size 是否一致。
省略 `--epochs` 时，实验 A 默认在所给断点上新增 30 轮。

日志和模型另存到 `runs/experiment_a_resnet18_<时间>/` 和
`checkpoints/experiment_a_resnet18_<时间>/`，原目录不变。新目录的 `best_model.pth`
是新增轮数中的最佳权重；原实验 78.66% 的最佳权重仍在原目录，最终比较两者。
`config.json` 记录父实验路径、原最佳准确率、调度器参数。
终端和 TensorBoard 的 `LearningRate` 都记录该轮实际使用的学习率。

实验 A 若中断，使用新目录的完整断点恢复；不要再次加 `--experiment-a`，否则会
另开实验并重置衰减计划：

```bash
python script/train.py --resume checkpoints/experiment_a_resnet18_实际时间/last_checkpoint.pth
```

普通恢复会读取原定的目标轮数和调度器状态。对于已有余弦实验，不允许普通恢复时
改变目标轮数，避免无意改变实验或使学习率在最低点后反弹。

## 验证集分析（课件任务点 5）

在项目根目录运行，替换为本次训练的实际权重路径：

```bash
python script/analyze.py --checkpoint checkpoints/你的运行目录/best_model.pth
```

自动选择 GPU，也可加 `--device cpu`。使用模型训练时相同的验证预处理、
`eval()` 和 `inference_mode()`；不更新模型、不使用随机训练增强。
支持最佳权重和完整断点，推荐 `best_model.pth`。当前复用的 `construct.py`
会同时创建训练、验证数据集，因此须保留项目的 training 和 validation 目录。

结果保存在独立的 `reports/<运行名称>/`：

- `metrics.json`：验证损失、准确率、macro/weighted F1 及本次分析信息。
- `confusion_matrix.png` / `.csv`：混淆矩阵原始数量；行是真实类别，列是预测类别。
- `confusion_matrix_normalized.png`：按真实类别归一化，对角线是各类别召回率。
- `per_class.csv`：每类样本量、precision、recall、F1；零分母时记为 0。
- `predictions.csv`：全部验证样本的文件名、真实/预测标签、softmax 分数与是否正确。
- `mistakes.csv`：按预测分数降序排列的全部错例。
- `mistakes.png`：最多 16 张高分错例，展示模型实际看到的预处理图片。

同时写入 `runs/analysis_<运行名称>/`，现有 TensorBoard 可查看标量和图片。
单次分析只有一个标量点，不形成训练曲线。预测分数不等同于经过校准的正确概率。
这里的 `predictions.csv` 是验证集分析文件，不是任务点 6 的测试集 `ans_ours.csv`。

## 测试集准确率

模型确定后，在项目根目录运行（服务器现有运行目录示例）：

```bash
python script/test.py --checkpoint checkpoints/resnet18_20261204_151233_251195/best_model.pth
```

`test.py` 固定评估 `data/food11/evaluation`，复用分析脚本的固定预处理与
指标计算。文件名中的 0–10 类别编号是真实标签，只参与指标计算，不输入模型。
当前版本数据应有 3347 张测试图片。缺少标签的其他测试集不能直接用此脚本算准确率。
支持 `--device cpu`、`--batch-size 32`、`--num-workers 0`，以及完整断点文件。

终端显示测试损失、准确率和各类别指标；报告保存到 `reports/evaluation_.../`，
文件种类与验证分析一致。TensorBoard 运行目录以 `analysis_evaluation_` 开头，
指标使用 `Test/accuracy` 等标签，避免与验证结果混淆。原有 `analyze.py` 仍评估验证集。
调参依据验证集，测试结果用于最终报告；测试预测明细为报告中的 `predictions.csv`，
此入口不生成提交格式尚未确认的 `ans_ours.csv`。

## 官方参考

- [PyTorch 安装命令](https://pytorch.org/get-started/previous-versions/)
- [KaggleHub 下载与认证](https://github.com/Kaggle/kagglehub)
