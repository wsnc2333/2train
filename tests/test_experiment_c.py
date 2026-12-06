"""验证 MixUp 软标签统计、最佳权重初始化与随机状态续训。"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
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


class TinyImageModel(nn.Module):
    def __init__(self, num_classes=11, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(12, num_classes))

    def forward(self, x):
        return self.net(x)


class ExperimentCTest(unittest.TestCase):
    def test_soft_target_accuracy_and_validation(self):
        model = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.eye(2))
        images = torch.tensor([[3., 0.], [0., 3.]])
        loader = DataLoader(TensorDataset(images, torch.tensor([0, 1])), batch_size=2)
        targets = torch.tensor([[0.8, 0.2], [0.3, 0.7]])
        calls = []

        def mixup(x, y):
            calls.append(True)
            return x, targets

        optimizer = torch.optim.SGD(model.parameters(), lr=0.)
        result = train.run_epoch(model, loader, nn.CrossEntropyLoss(label_smoothing=0.1),
                                 'cpu', optimizer, mixup=mixup)
        self.assertAlmostEqual(result['accuracy'], 0.75)
        self.assertAlmostEqual(result['loss'],
                               nn.CrossEntropyLoss(label_smoothing=0.1)(images, targets).item())
        validation = train.run_epoch(model, loader, nn.CrossEntropyLoss(), 'cpu', mixup=mixup)
        self.assertEqual(validation['accuracy'], 1.)
        self.assertEqual(len(calls), 1)  # 验证绝不调用 MixUp。

    def test_weights_only_and_interrupted_resume(self):
        torch.manual_seed(9)
        fake = types.ModuleType('script.construct')
        data = TensorDataset(torch.randn(8, 3, 2, 2), torch.arange(8))
        fake.train_loader = DataLoader(data, batch_size=4, shuffle=True)
        fake.val_loader = DataLoader(data, batch_size=4)
        fake.train_transform = 'training'
        fake.val_transform = 'validation'
        source_model = TinyImageModel()
        source_config = dict(run_name='experiment_b_parent', lr=0.0003, weight_decay=0.01,
                             num_classes=11, dropout=0.2, seed=42, smoke_test=False,
                             pretrained=False, epochs=90, batch_size=4, label_smoothing=0.1,
                             train_transform=repr(fake.train_transform),
                             val_transform=repr(fake.val_transform), scheduler='cosine',
                             scheduler_end_epoch=90, scheduler_t_max=29, min_lr=0.00001,
                             parent_best_acc=0.7866, start_epoch=60)
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            parent = base / 'parent'
            parent.mkdir()
            source = parent / 'best_model.pth'
            torch.save(source_model.state_dict(), source)
            (parent / 'config.json').write_text(json.dumps(source_config), encoding='utf-8')
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in parent.iterdir()}

            def invoke(root, path, new=True, interrupt=False):
                args = ['train.py', '--experiment-c', '--init-weights', str(path), '--epochs', '3'] if new else [
                    'train.py', '--resume', str(path)]
                actual = train.run_epoch
                count = 0

                def observe(model, loader, criterion, device, optimizer=None, mixup=None):
                    nonlocal count
                    if optimizer is not None:
                        count += 1
                        self.assertIsInstance(mixup, train.v2.MixUp)
                        self.assertEqual(mixup.alpha, 0.2)
                        self.assertEqual(criterion.label_smoothing, 0.1)
                        if new and count == 1:
                            self.assertFalse(optimizer.state)
                            for key, value in model.state_dict().items():
                                torch.testing.assert_close(value, source_model.state_dict()[key], rtol=0, atol=0)
                        if interrupt and count == 2:
                            raise RuntimeError('interrupted')
                    else:
                        self.assertIsNone(mixup)
                        self.assertEqual(criterion.label_smoothing, 0.)
                    return actual(model, loader, criterion, device, optimizer, mixup)

                with patch.object(train, 'PROJECT_ROOT', root), patch.object(train, 'FoodResNet18', TinyImageModel), \
                     patch.dict(sys.modules, {'script.construct': fake}), patch.object(sys, 'argv', args), \
                     patch('torch.cuda.is_available', return_value=False), patch.object(train, 'run_epoch', observe), \
                     contextlib.redirect_stdout(io.StringIO()):
                    train.main()

            full_root = base / 'full'
            invoke(full_root, source)
            full_run = next((full_root / 'checkpoints').iterdir())
            full = torch.load(full_run / 'last_checkpoint.pth', weights_only=True)
            self.assertTrue(full_run.name.startswith('experiment_c_resnet18_'))
            self.assertEqual(full['config']['parent_run_name'], 'experiment_b_parent')
            self.assertNotIn('parent_best_acc', full['config'])
            self.assertEqual(full['epoch'], 3)
            self.assertEqual(next(iter(full['optimizer_state_dict']['state'].values()))['step'].item(), 6)
            events = EventAccumulator(str(full_root / 'runs' / full_run.name)).Reload()
            rates = [e.value for e in events.Scalars('LearningRate')]
            torch.testing.assert_close(torch.tensor(rates), torch.tensor([0.0001, 0.000055, 0.00001]))
            self.assertIn('MixUpAccuracy/train', events.Tags()['scalars'])
            self.assertNotIn('Accuracy/train', events.Tags()['scalars'])

            partial_root = base / 'partial'
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                invoke(partial_root, source, interrupt=True)
            partial_run = next((partial_root / 'checkpoints').iterdir())
            saved = partial_run / 'last_checkpoint.pth'
            self.assertEqual(torch.load(saved, weights_only=True)['epoch'], 1)
            invoke(partial_root, saved, new=False)
            resumed = torch.load(saved, weights_only=True)
            for key in full['model_state_dict']:
                torch.testing.assert_close(full['model_state_dict'][key], resumed['model_state_dict'][key], rtol=0, atol=0)
            self.assertEqual(full['scheduler_state_dict'], resumed['scheduler_state_dict'])
            self.assertEqual(full['val_metrics'], resumed['val_metrics'])
            self.assertEqual(full['train_metrics'], resumed['train_metrics'])
            self.assertEqual(hashes, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in parent.iterdir()})


if __name__ == '__main__':
    unittest.main()
