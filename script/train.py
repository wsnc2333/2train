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
EXPERIMENT_A_LR = 0.0003
EXPERIMENT_A_MIN_LR = 0.00001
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


def configure_scheduler(optimizer, config, checkpoint, new_experiment):
    """必须在恢复优化器之后调用，防止旧状态覆盖实验 A 的新学习率。"""
    if new_experiment:
        for group in optimizer.param_groups:
            group["lr"] = config["lr"]
            group["initial_lr"] = config["lr"]
    if config.get("scheduler", "constant") == "constant":
        return None
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["scheduler_t_max"], eta_min=config["min_lr"])
    if not new_experiment:
        state = checkpoint.get("scheduler_state_dict") if checkpoint else None
        if state is None:
            raise ValueError("余弦续训断点缺少调度器状态，不能准确恢复")
        scheduler.load_state_dict(state)
    return scheduler


def main():
    parser = argparse.ArgumentParser(description="Food-11 ResNet-18 training")
    parser.add_argument("--epochs", type=int,
                        help="总训练轮数；新训练默认 20，普通续训默认沿用断点目标轮数")
    parser.add_argument("--resume", type=Path, help="从 last_checkpoint.pth 恢复训练")
    parser.add_argument("--experiment-a", action="store_true",
                        help="从断点另开实验 A：恢复优化器后覆盖 LR=0.0003，余弦降至 0.00001；默认再训 30 轮")
    parser.add_argument("--smoke-test", action="store_true",
                        help="仅用少量样本运行一轮，检查训练、日志与保存流程")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs 必须大于 0")
    if args.smoke_test and args.resume:
        parser.error("--smoke-test 不能与 --resume 同时使用")
    if args.experiment_a and not args.resume:
        parser.error("--experiment-a 必须与 --resume 一起使用")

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
        if "optimizer_state_dict" not in checkpoint:
            parser.error("续训需要完整 last_checkpoint.pth，不能使用仅含权重的 best_model.pth")
        config = dict(checkpoint["config"])
        if config["smoke_test"]:
            parser.error("短测检查点仅用于检查流程，请重新启动正式实验")
        # 保持对照条件一致，不悄悄采用后来改过的增强或批次大小。
        current_settings = {"train_transform": repr(train_transform),
                            "val_transform": repr(val_transform),
                            "batch_size": train_loader.batch_size}
        for key, value in current_settings.items():
            if key in config and config[key] != value:
                parser.error(f"当前 {key} 与断点不同，请恢复原设置后续训")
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
    if args.experiment_a:
        target_epoch = args.epochs if args.epochs is not None else checkpoint["epoch"] + 30
        extra_epochs = target_epoch - checkpoint["epoch"]
        if extra_epochs < 2:
            parser.error("实验 A 至少需要新增两轮，以覆盖余弦学习率的两个端点")
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
        config.update({
            "parent_run_name": config["run_name"],
            "parent_checkpoint": str(args.resume.resolve()),
            "parent_best_acc": checkpoint["best_acc"],
            "start_epoch": checkpoint["epoch"],
            "run_name": f"experiment_a_resnet18_{stamp}",
            "lr": EXPERIMENT_A_LR, "min_lr": EXPERIMENT_A_MIN_LR,
            "scheduler": "cosine", "scheduler_end_epoch": target_epoch,
            # 第一个新增 epoch 用 3e-4，最后一个新增 epoch 用 1e-5。
            "scheduler_t_max": extra_epochs - 1,
            "epochs": target_epoch,
        })
    else:
        config["epochs"] = 1 if args.smoke_test else (
            args.epochs if args.epochs is not None else config.get("epochs", EPOCHS))
        if config.get("scheduler") == "cosine" and config["epochs"] != config["scheduler_end_epoch"]:
            parser.error("恢复余弦实验应沿用原目标轮数；改变训练预算请用 --experiment-a 另开实验")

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
    # 4. 恢复 AdamW 动量等状态后，实验 A 再单独修改学习率。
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

    scheduler = configure_scheduler(optimizer, config, checkpoint, args.experiment_a)
    if args.experiment_a:
        # 新目录中的 best 只比较新增轮数，原实验的最佳权重保留在原目录。
        best_acc = -1.0

    # 普通续训沿用编号；实验 A 生成独立编号，不写入父实验目录。
    run_name = config["run_name"]
    log_dir = PROJECT_ROOT / "runs" / run_name
    checkpoint_dir = PROJECT_ROOT / "checkpoints" / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=not args.experiment_a)
    (checkpoint_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    # 如果从较早的检查点恢复，隐藏日志中超出该检查点的旧记录。
    writer = SummaryWriter(str(log_dir), purge_step=start_epoch + 1 if checkpoint and not args.experiment_a else None)
    print(f"Device: {device}\nLogs: {log_dir}\nCheckpoints: {checkpoint_dir}", flush=True)
    if args.experiment_a:
        print(f"Experiment A: epochs {start_epoch + 1}–{config['epochs']}, "
              f"LR {config['lr']:.6g} -> {config['min_lr']:.6g}; "
              f"parent best validation: {config['parent_best_acc']:.2%}", flush=True)
    try:
        writer.add_text("Experiment/config", "```json\n" + json.dumps(config, ensure_ascii=False, indent=2) + "\n```", start_epoch)
        writer.add_text("Model/structure", "```text\n" + str(model) + "\n```", start_epoch)

        # 5. 训练循环，每轮结束后执行验证并记录曲线。
        for epoch in range(start_epoch, config["epochs"]):
            started = time.perf_counter()
            epoch_lr = optimizer.param_groups[0]["lr"]
            train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
            # 6. 验证模型：固定预处理，不更新参数。
            val_metrics = run_epoch(model, val_loader, criterion, device)
            elapsed = time.perf_counter() - started
            step = epoch + 1
            for phase, metrics in (("train", train_metrics), ("validation", val_metrics)):
                writer.add_scalar(f"Loss/{phase}", metrics["loss"], step)
                writer.add_scalar(f"Accuracy/{phase}", metrics["accuracy"], step)
            # 记录这一轮真正使用的学习率，而非下一轮的学习率。
            writer.add_scalar("LearningRate", epoch_lr, step)
            writer.add_scalar("Time/epoch_seconds", elapsed, step)
            writer.flush()

            print(f"Epoch [{step}/{config['epochs']}] "
                  f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['accuracy']:.2%} | "
                  f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.2%} | "
                  f"LR: {epoch_lr:.6g} | {elapsed:.1f}s", flush=True)

            # 7. 最佳权重用于预测；完整的最新检查点用于断点续训。
            if val_metrics["accuracy"] > best_acc:
                best_acc = val_metrics["accuracy"]
                save_checkpoint(model.state_dict(), checkpoint_dir / "best_model.pth")
            if scheduler is not None and step < config["scheduler_end_epoch"]:
                scheduler.step()
            save_checkpoint({
                "epoch": step, "best_acc": best_acc, "config": config,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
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
