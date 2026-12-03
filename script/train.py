import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import random
import time

import torch
import torch.nn as nn
import torch.optim as optim

if __package__:
    from .model import FoodResNet18
else:
    from model import FoodResNet18


# 1. 超参数设置：先保持已有基准，后续根据验证曲线调整。
EPOCHS = 20
LR = 0.001
NUM_CLASSES = 11
WEIGHT_DECAY = 0.01  # 显式保留原先 AdamW 的默认值，便于实验比较。
DROPOUT = 0.2
SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_epoch(model, loader, criterion, device, optimizer=None):
    """有 optimizer 时训练，否则验证；指标均按实际样本数量统计。"""
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, total = 0.0, 0, 0

    # 验证时同时关闭梯度记录，并切换模型的评估行为。
    with torch.set_grad_enabled(training):
        for batch_index, (images, labels) in enumerate(loader, start=1):
            images = images.to(device)
            labels = labels.to(device)
            if training:
                # 清除之前的梯度。
                optimizer.zero_grad(set_to_none=True)

            # 前向传播、计算损失；CrossEntropyLoss 直接接收 logits。
            outputs = model(images)
            loss = criterion(outputs, labels)
            if not torch.isfinite(loss).item():
                raise RuntimeError("损失出现 NaN/Inf，请检查输入和学习率。")
            if training:
                # 反向传播并更新模型参数。
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            loss_sum += loss.item() * batch_size
            correct += (outputs.detach().argmax(dim=1) == labels).sum().item()
            total += batch_size
            if batch_index % 50 == 0:
                phase = "Train" if training else "Validation"
                print(f"  {phase}: {batch_index}/{len(loader)} batches", flush=True)

    if total == 0:
        raise ValueError("DataLoader 没有返回任何样本。")
    return {"loss": loss_sum / total, "accuracy": correct / total}


def save_checkpoint(value, path):
    """先写临时文件再替换，减少保存中断时损坏已有检查点的风险。"""
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description="Food-11 ResNet-18 training")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help="总训练轮数；续训时也是总轮数，而非额外轮数")
    parser.add_argument("--resume", type=Path, help="从 last_checkpoint.pth 恢复训练")
    parser.add_argument("--smoke-test", action="store_true",
                        help="仅用少量样本运行一轮，检查训练、日志与保存流程")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs 必须大于 0")
    if args.smoke_test and args.resume:
        parser.error("--smoke-test 不能与 --resume 同时使用")

    # 延迟导入：导入 train.py 不启动训练，也不要求立即安装 TensorBoard。
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ModuleNotFoundError as exc:
        if exc.name != "tensorboard":
            raise
        raise SystemExit("缺少 TensorBoard，请在当前环境执行：python -m pip install tensorboard") from exc

    if __package__:
        from .construct import train_loader, val_loader, train_transform, val_transform
    else:
        from construct import train_loader, val_loader, train_transform, val_transform

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        config = dict(checkpoint["config"])
        if config["smoke_test"]:
            parser.error("短测检查点仅用于检查流程，请重新启动正式实验")
    else:
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
        prefix = "smoke" if args.smoke_test else "resnet18"
        config = {
            "run_name": f"{prefix}_{stamp}", "lr": LR,
            "weight_decay": WEIGHT_DECAY, "num_classes": NUM_CLASSES,
            "dropout": DROPOUT, "seed": SEED, "smoke_test": args.smoke_test,
            "pretrained": False,
            "train_transform": repr(train_transform),
            "val_transform": repr(val_transform),
            "torch_version": str(torch.__version__),
        }
    config["epochs"] = 1 if args.smoke_test else args.epochs

    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    # 固定种子有助于比较；不承诺不同设备、软件版本间逐位复现。

    if args.smoke_test:
        from torch.utils.data import DataLoader, Subset
        # 每类各取两张，覆盖全部标签；短测结果不代表模型准确率。
        def small_loader(loader, shuffle):
            indices = []
            for label in range(NUM_CLASSES):
                indices.extend([i for i, y in enumerate(loader.dataset.labels) if y == label][:2])
            return DataLoader(Subset(loader.dataset, indices), batch_size=4,
                              shuffle=shuffle, num_workers=0)
        train_loader = small_loader(train_loader, True)
        val_loader = small_loader(val_loader, False)

    config.update({"batch_size": train_loader.batch_size,
                   "train_samples": len(train_loader.dataset),
                   "val_samples": len(val_loader.dataset), "device": str(device)})

    # 2. 初始化模型：不加载预训练参数，训练全部网络参数。
    model = FoodResNet18(num_classes=config["num_classes"], dropout=config["dropout"]).to(device)
    # 3. 定义损失函数。
    criterion = nn.CrossEntropyLoss()
    # 4. 定义优化器；暂时保持固定学习率作为基准。
    optimizer = optim.AdamW(model.parameters(), lr=config["lr"],
                           weight_decay=config["weight_decay"])
    start_epoch, best_acc = 0, -1.0  # 即使首轮准确率为 0，也保存最佳模型。
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch, best_acc = checkpoint["epoch"], checkpoint["best_acc"]
        torch.set_rng_state(checkpoint["torch_rng_state"])
        random.setstate(checkpoint["python_rng_state"])
        cuda_states = checkpoint["cuda_rng_states"]
        if device.type == "cuda" and len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        if start_epoch >= config["epochs"]:
            parser.error(f"检查点已完成 {start_epoch} 轮，请设置更大的 --epochs")

    # 每个实验使用独立目录；续训沿用原实验编号和日志曲线。
    run_name = config["run_name"]
    log_dir = PROJECT_ROOT / "runs" / run_name
    checkpoint_dir = PROJECT_ROOT / "checkpoints" / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (checkpoint_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    # 如果从较早的检查点恢复，隐藏日志中超出该检查点的旧记录。
    writer = SummaryWriter(str(log_dir), purge_step=start_epoch + 1 if checkpoint else None)
    print(f"Device: {device}\nLogs: {log_dir}\nCheckpoints: {checkpoint_dir}", flush=True)
    try:
        writer.add_text("Experiment/config", "```json\n" + json.dumps(config, ensure_ascii=False, indent=2) + "\n```", start_epoch)
        writer.add_text("Model/structure", "```text\n" + str(model) + "\n```", start_epoch)

        # 5. 训练循环，每轮结束后执行验证并记录曲线。
        for epoch in range(start_epoch, config["epochs"]):
            started = time.perf_counter()
            train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
            # 6. 验证模型：固定预处理，不更新参数。
            val_metrics = run_epoch(model, val_loader, criterion, device)
            elapsed = time.perf_counter() - started
            step = epoch + 1
            for phase, metrics in (("train", train_metrics), ("validation", val_metrics)):
                writer.add_scalar(f"Loss/{phase}", metrics["loss"], step)
                writer.add_scalar(f"Accuracy/{phase}", metrics["accuracy"], step)
            # 准确率存为 0~1；目前学习率固定，曲线为水平线是正常的。
            writer.add_scalar("LearningRate", optimizer.param_groups[0]["lr"], step)
            writer.add_scalar("Time/epoch_seconds", elapsed, step)
            writer.flush()

            print(f"Epoch [{step}/{config['epochs']}] "
                  f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['accuracy']:.2%} | "
                  f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.2%} | "
                  f"{elapsed:.1f}s", flush=True)

            # 7. 最佳权重用于预测；完整的最新检查点用于断点续训。
            if val_metrics["accuracy"] > best_acc:
                best_acc = val_metrics["accuracy"]
                save_checkpoint(model.state_dict(), checkpoint_dir / "best_model.pth")
            save_checkpoint({
                "epoch": step, "best_acc": best_acc, "config": config,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_metrics": train_metrics, "val_metrics": val_metrics,
                "torch_rng_state": torch.get_rng_state(),
                "python_rng_state": random.getstate(),
                "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            }, checkpoint_dir / "last_checkpoint.pth")
    finally:
        writer.close()

    print(f"Best validation accuracy: {best_acc:.2%}", flush=True)


# Windows 下多进程数据加载需要主入口保护；导入此文件不会启动训练。
if __name__ == "__main__":
    main()
