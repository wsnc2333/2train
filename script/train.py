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
from torchvision.transforms import v2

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


def run_epoch(model, loader, criterion, device, optimizer=None, mixup=None):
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

            if training and mixup is not None:
                # MixUp 在 batch 上同时混合图片与标签，而不是放进单张图片的 transform。
                # 标签由 [B] 变为 [B, num_classes]，每行是一组类别权重。
                images, labels = mixup(images, labels)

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
            predictions = outputs.detach().argmax(dim=1)
            if training and mixup is not None:
                # 混合图片没有唯一硬标签：按预测类别对应的混合权重计分。
                # 例如 0.8*A + 0.2*B，预测 A 得 0.8 分；不能与普通准确率直接比较。
                correct += labels.gather(1, predictions[:, None]).sum().item()
            else:
                correct += (predictions == labels).sum().item()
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
    """必须在恢复优化器之后调用，防止旧状态覆盖新实验的学习率。"""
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
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--resume", type=Path, help="从 last_checkpoint.pth 恢复训练")
    sources.add_argument("--init-weights", type=Path,
                         help="实验 C：加载自己训练的 best_model.pth；同目录需有 config.json")
    experiments = parser.add_mutually_exclusive_group()
    experiments.add_argument("--experiment-a", action="store_true",
                        help="从断点另开实验 A：恢复优化器后覆盖 LR=0.0003，余弦降至 0.00001；默认再训 30 轮")
    experiments.add_argument("--experiment-b", action="store_true",
                        help="从断点另开实验 B：沿用 A 的学习率计划，仅训练损失增加 label_smoothing=0.1；默认再训 30 轮")
    experiments.add_argument("--experiment-c", action="store_true",
                        help="从最佳权重另开实验 C：MixUp alpha=0.2，重新建立 AdamW，LR 0.0001 -> 0.00001；默认新训 20 轮")
    parser.add_argument("--smoke-test", action="store_true",
                        help="仅用少量样本运行一轮，检查训练、日志与保存流程")
    args = parser.parse_args()
    new_experiment = args.experiment_a or args.experiment_b or args.experiment_c
    experiment_name = "C" if args.experiment_c else ("B" if args.experiment_b else "A")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs 必须大于 0")
    if args.smoke_test and (args.resume or args.init_weights):
        parser.error("--smoke-test 不能与 --resume / --init-weights 同时使用")
    if (args.experiment_a or args.experiment_b) and not args.resume:
        parser.error("--experiment-a / --experiment-b 必须与 --resume 一起使用")
    if args.experiment_c != bool(args.init_weights):
        parser.error("--experiment-c 必须与 --init-weights 一起使用；中断续训只传 --resume")

    # 延迟导入：导入 train.py 不直接启动训练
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
    initial_weights = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if "optimizer_state_dict" not in checkpoint:
            parser.error("续训需要完整 last_checkpoint.pth，不能使用仅含权重的 best_model.pth")
        config = dict(checkpoint["config"])
    elif args.init_weights:
        config_path = args.init_weights.parent / "config.json"
        if not config_path.is_file():
            parser.error("--init-weights 同目录缺少 config.json，无法核对模型和数据设置")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        initial_weights = torch.load(args.init_weights, map_location="cpu", weights_only=True)
        if "model_state_dict" in initial_weights:
            parser.error("--init-weights 请指定仅含权重的 best_model.pth")
    if args.resume or args.init_weights:
        if config.get("model", "resnet18") != "resnet18":
            parser.error("此入口只训练 ResNet18；VGG16 请使用 train_VGG16.py")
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
            "pretrained": False, "label_smoothing": 0.0,
            "train_transform": repr(train_transform),
            "val_transform": repr(val_transform),
            "torch_version": str(torch.__version__),
        }
    if args.experiment_c:
        target_epoch = args.epochs if args.epochs is not None else 20
        if target_epoch < 2:
            parser.error("实验 C 至少需要两轮，以覆盖余弦学习率的两个端点")
        parent_run_name = config["run_name"]
        # 最佳权重不含其对应轮次或优化器；C 独立编号 1–20，不冒充从 B 第 90 轮恢复。
        for key in ("parent_best_acc", "parent_checkpoint", "parent_run_name", "start_epoch"):
            config.pop(key, None)
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
        config.update({
            "run_name": f"experiment_c_resnet18_{stamp}",
            "parent_run_name": parent_run_name,
            "parent_checkpoint": str(args.init_weights.resolve()),
            "initialization": "weights_only", "optimizer_reset": True, "start_epoch": 0,
            "lr": 0.0001, "min_lr": 0.00001,
            "mixup_alpha": 0.2, "label_smoothing": config.get("label_smoothing", 0.1),
            "scheduler": "cosine", "scheduler_end_epoch": target_epoch,
            "scheduler_t_max": target_epoch - 1, "epochs": target_epoch,
        })
    elif new_experiment:
        target_epoch = args.epochs if args.epochs is not None else checkpoint["epoch"] + 30
        extra_epochs = target_epoch - checkpoint["epoch"]
        if extra_epochs < 2:
            parser.error("新实验至少需要新增两轮，以覆盖余弦学习率的两个端点")
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
        config.update({
            "parent_run_name": config["run_name"],
            "parent_checkpoint": str(args.resume.resolve()),
            "parent_best_acc": checkpoint["best_acc"],
            "start_epoch": checkpoint["epoch"],
            "run_name": f"experiment_{experiment_name.lower()}_resnet18_{stamp}",
            "label_smoothing": 0.1 if args.experiment_b else 0.0,
            "mixup_alpha": 0.0,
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
            parser.error("恢复余弦实验应沿用原目标轮数；改变训练预算请用 --experiment-a 或 --experiment-b 另开实验")

    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])


    if args.smoke_test:
        from torch.utils.data import DataLoader, Subset
        # 每类各取两张，覆盖全部标签；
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
    if initial_weights is not None:
        model.load_state_dict(initial_weights)
    # 3. 实验 B 只平滑训练标签，减少对训练样本的过度自信。
    # 验证保持普通交叉熵，保证与实验 A 的验证损失可比较；旧断点默认不平滑。
    train_criterion = nn.CrossEntropyLoss(label_smoothing=config.get("label_smoothing", 0.0))
    val_criterion = nn.CrossEntropyLoss()
    mixup = (v2.MixUp(alpha=config["mixup_alpha"], num_classes=config["num_classes"])
             if config.get("mixup_alpha", 0.0) > 0 else None)
    # 4. 恢复 AdamW 动量等状态后，新实验再单独修改学习率。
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

    scheduler = configure_scheduler(optimizer, config, checkpoint, new_experiment)
    if new_experiment:
        # 新目录中的 best 只比较新增轮数，原实验的最佳权重保留在原目录。
        best_acc = -1.0

    # 普通续训沿用编号；新实验生成独立编号，不写入父实验目录。
    run_name = config["run_name"]
    log_dir = PROJECT_ROOT / "runs" / run_name
    checkpoint_dir = PROJECT_ROOT / "checkpoints" / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=not new_experiment)
    (checkpoint_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    # 如果从较早的检查点恢复，隐藏日志中超出该检查点的旧记录。
    writer = SummaryWriter(str(log_dir), purge_step=start_epoch + 1 if checkpoint and not new_experiment else None)
    print(f"Device: {device}\nLogs: {log_dir}\nCheckpoints: {checkpoint_dir}", flush=True)
    if new_experiment:
        parent_info = ("weights only; optimizer reset" if args.experiment_c else
                       f"parent best validation: {config['parent_best_acc']:.2%}")
        print(f"Experiment {experiment_name}: epochs {start_epoch + 1}–{config['epochs']}, "
              f"LR {config['lr']:.6g} -> {config['min_lr']:.6g}; "
              f"label_smoothing: {config['label_smoothing']}; "
              f"MixUp alpha: {config.get('mixup_alpha', 0.0)}; {parent_info}", flush=True)
    try:
        writer.add_text("Experiment/config", "```json\n" + json.dumps(config, ensure_ascii=False, indent=2) + "\n```", start_epoch)
        writer.add_text("Model/structure", "```text\n" + str(model) + "\n```", start_epoch)

        # 5. 训练循环，每轮结束后执行验证并记录曲线。
        for epoch in range(start_epoch, config["epochs"]):
            started = time.perf_counter()
            epoch_lr = optimizer.param_groups[0]["lr"]
            mixup_options = {"mixup": mixup} if mixup is not None else {}
            train_metrics = run_epoch(model, train_loader, train_criterion, device, optimizer, **mixup_options)
            # 6. 验证模型：固定预处理，不更新参数。
            val_metrics = run_epoch(model, val_loader, val_criterion, device)
            elapsed = time.perf_counter() - started
            step = epoch + 1
            for phase, metrics in (("train", train_metrics), ("validation", val_metrics)):
                writer.add_scalar(f"Loss/{phase}", metrics["loss"], step)
                accuracy_tag = "MixUpAccuracy/train" if phase == "train" and mixup is not None else f"Accuracy/{phase}"
                writer.add_scalar(accuracy_tag, metrics["accuracy"], step)
            # 记录这一轮真正使用的学习率，而非下一轮的学习率。
            writer.add_scalar("LearningRate", epoch_lr, step)
            writer.add_scalar("Time/epoch_seconds", elapsed, step)
            writer.flush()

            train_accuracy_name = "MixUp weighted Acc" if mixup is not None else "Acc"
            print(f"Epoch [{step}/{config['epochs']}] "
                  f"Train Loss: {train_metrics['loss']:.4f} {train_accuracy_name}: {train_metrics['accuracy']:.2%} | "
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
