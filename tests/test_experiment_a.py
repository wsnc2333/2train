"""用小型 CPU 模型验证实验分支和中断恢复，不读取或修改真实训练结果。"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from script import train


class TinyModel(nn.Module):
    def __init__(self, num_classes=11, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 8), nn.Dropout(dropout), nn.Linear(8, num_classes))

    def forward(self, images):
        return self.net(images)


class ExperimentATest(unittest.TestCase):
    experiment_flag = "--experiment-a"
    expected_smoothing = 0.0

    def test_branch_and_interrupted_resume(self):
        torch.manual_seed(7)
        random.seed(7)
        loader = DataLoader(TensorDataset(torch.randn(8, 3), torch.arange(8)),
                            batch_size=4, shuffle=True)
        fake = types.ModuleType("script.construct")
        fake.train_loader = fake.val_loader = loader
        fake.train_transform = "train transform"
        fake.val_transform = "validation transform"
        model = TinyModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        train.run_epoch(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"), optimizer)
        source = {"epoch": 60, "best_acc": 0.7866,
                  "config": {"run_name": "parent", "lr": 0.001, "weight_decay": 0.01,
                             "num_classes": 11, "dropout": 0.2, "seed": 7,
                             "smoke_test": False, "epochs": 60, "batch_size": 4,
                             "train_transform": repr(fake.train_transform),
                             "val_transform": repr(fake.val_transform)},
                  "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                  "torch_rng_state": torch.get_rng_state(), "python_rng_state": random.getstate(),
                  "cuda_rng_states": []}
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            parent = base / "parent"
            parent.mkdir()
            original = parent / "last_checkpoint.pth"
            torch.save(source, original)
            torch.save(model.state_dict(), parent / "best_model.pth")
            (parent / "config.json").write_text(json.dumps(source["config"]))
            original_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in parent.iterdir()}

            def invoke(root, checkpoint, new=False):
                arguments = ["train.py", "--resume", str(checkpoint), "--epochs", "63"]
                if new:
                    arguments.append(self.experiment_flag)
                actual_epoch = train.run_epoch

                def checked_epoch(model, loader, criterion, device, optimizer=None):
                    expected = self.expected_smoothing if optimizer is not None else 0.0
                    self.assertEqual(criterion.label_smoothing, expected)
                    return actual_epoch(model, loader, criterion, device, optimizer)

                with patch.object(train, "PROJECT_ROOT", root), patch.object(train, "FoodResNet18", TinyModel), \
                     patch.dict(sys.modules, {"script.construct": fake}), patch.object(sys, "argv", arguments), \
                     patch.object(train, "run_epoch", checked_epoch), \
                     patch("torch.cuda.is_available", return_value=False), contextlib.redirect_stdout(io.StringIO()):
                    train.main()

            full_root = base / "full"
            invoke(full_root, original, new=True)
            full_run = next((full_root / "checkpoints").iterdir())
            full = torch.load(full_run / "last_checkpoint.pth", weights_only=True)
            self.assertEqual(full["config"]["parent_best_acc"], 0.7866)
            self.assertEqual(full["config"]["label_smoothing"], self.expected_smoothing)
            self.assertEqual(full["epoch"], 63)
            self.assertTrue((full_run / "best_model.pth").is_file())
            events = EventAccumulator(str(full_root / "runs" / full_run.name)).Reload()
            learning_rates = [event.value for event in events.Scalars("LearningRate")]
            torch.testing.assert_close(torch.tensor(learning_rates), torch.tensor([0.0003, 0.000155, 0.00001]))
            # 初始两个 batch 的 AdamW 计数保留，再加新增三轮六个 batch。
            state = next(iter(full["optimizer_state_dict"]["state"].values()))
            self.assertEqual(state["step"].item(), 8)

            partial_root = base / "partial"
            actual_run_epoch = train.run_epoch
            training_calls = 0

            def interrupt_after_one_epoch(*args, **kwargs):
                nonlocal training_calls
                if len(args) > 4 and args[4] is not None:
                    training_calls += 1
                    if training_calls == 2:
                        raise RuntimeError("simulated interruption")
                return actual_run_epoch(*args, **kwargs)

            with patch.object(train, "run_epoch", interrupt_after_one_epoch):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    invoke(partial_root, original, new=True)
            partial_run = next((partial_root / "checkpoints").iterdir())
            interrupted = partial_run / "last_checkpoint.pth"
            self.assertEqual(torch.load(interrupted, weights_only=True)["epoch"], 61)
            invoke(partial_root, interrupted)  # 不重复传实验参数，恢复既有调度进度和损失配置。
            resumed = torch.load(interrupted, weights_only=True)
            for key in full["model_state_dict"]:
                torch.testing.assert_close(full["model_state_dict"][key], resumed["model_state_dict"][key], rtol=0, atol=0)
            self.assertEqual(full["scheduler_state_dict"], resumed["scheduler_state_dict"])
            self.assertEqual(full["best_acc"], resumed["best_acc"])
            self.assertEqual(len(list((partial_root / "checkpoints").iterdir())), 1)
            self.assertEqual(original_hashes,
                             {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in parent.iterdir()})

    def test_thirty_epoch_endpoints(self):
        parameter = nn.Parameter(torch.ones(1))
        optimizer = torch.optim.AdamW([parameter], lr=0.001)
        config = {"lr": 0.0003, "min_lr": 0.00001, "scheduler": "cosine", "scheduler_t_max": 29}
        scheduler = train.configure_scheduler(optimizer, config, None, True)
        rates = []
        for step in range(30):
            rates.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            if step < 29:
                scheduler.step()
        self.assertAlmostEqual(rates[0], 0.0003)
        self.assertAlmostEqual(rates[-1], 0.00001)
        self.assertTrue(all(a >= b for a, b in zip(rates, rates[1:])))


class ExperimentBTest(ExperimentATest):
    experiment_flag = "--experiment-b"
    expected_smoothing = 0.1


if __name__ == "__main__":
    unittest.main()
