"""Kiểm tra cập nhật trọng số, validation và checkpoint bằng mô hình nhỏ."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from dataset import Dataset
from evaluate import evaluate
from model import Linear
from train import initialize, train


class TrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = dict(
            vocab_size=8, context_length=3, embedding_dim=4,
            num_blocks=1, num_attention_head=2, num_head_dim=2,
            expansion_coef=2, num_hidden_layers=2, layer_norm_epsilon=1e-4,
        )
        self.gpt, self.token, self.position, self.optimizer = initialize(**self.config)
        self.loader = Dataset(list(range(8)), 3).create_dataloader(batch_size=2)

    def test_evaluate_matches_token_mean_and_preserves_state(self) -> None:
        'Test case: 5 mẫu chia batch 2/2/1; loss khớp CE toàn bộ token, giữ trọng số, gradient và chế độ từng module.'
        self.gpt.train()
        self.gpt.blocks[0].norm1.eval()
        self.token.eval()
        modules = (self.gpt, self.token, self.position)
        modes = [(child, child.training) for module in modules for child in module.modules()]
        parameters = [p for module in modules for p in module.parameters()]
        weights = [p.detach().clone() for p in parameters]
        for parameter in parameters:
            parameter.grad = torch.ones_like(parameter)
        x = torch.stack([self.loader.dataset[i][0] for i in range(5)])
        y = torch.stack([self.loader.dataset[i][1] for i in range(5)])
        with torch.no_grad():
            logits = self.gpt(self.token(x) + self.position(torch.arange(3)))
            expected = torch.nn.functional.cross_entropy(logits.reshape(-1, 8), y.reshape(-1))
        actual = evaluate(self.gpt, self.token, self.position, self.loader, "cpu")
        self.assertAlmostEqual(actual, expected.item(), places=5)
        self.assertEqual([child.training for child, _ in modes], [mode for _, mode in modes])
        for parameter, weight in zip(parameters, weights):
            torch.testing.assert_close(parameter, weight, rtol=0, atol=0)
            torch.testing.assert_close(parameter.grad, torch.ones_like(parameter))

    def test_train_stops_and_keeps_best_checkpoint(self) -> None:
        'Test case: 3 update, validation bước 2/3 với loss 3/4; checkpoint giữ bước 2, khôi phục được cả embedding/GPT/AdamW.'
        initial = [p.detach().clone() for p in (self.token.weight, self.position.weight, self.gpt.lm_head.weight)]
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "run" / "best.pt"
            with patch("train.evaluate", side_effect=[3.0, 4.0]) as validation, contextlib.redirect_stdout(io.StringIO()):
                history = train(
                    self.gpt, self.token, self.position, self.optimizer,
                    self.loader, self.loader, "cpu", 3, 2, 2,
                    checkpoint_path, self.config,
                )
            saved = torch.load(checkpoint_path, weights_only=True)
            self.assertEqual(history["global_step"], 3)
            self.assertEqual(validation.call_count, 2)
            self.assertEqual([item["step"] for item in history["train_history"]], [2, 3])
            self.assertEqual([item["step"] for item in history["validation_history"]], [2, 3])
            self.assertEqual(saved["step"], 2)
            self.assertEqual(saved["validation_loss"], 3.0)
            self.assertEqual(saved["config"], {**self.config, "bias": True})
            gpt, token, position, optimizer = initialize(**saved["config"])
            for module, key in ((gpt, "gpt"), (token, "token_embedding"), (position, "position_embedding")):
                module.load_state_dict(saved[key], strict=True)
                for name, value in module.state_dict().items():
                    torch.testing.assert_close(value, saved[key][name])
            optimizer.load_state_dict(saved["optimizer"])
            self.assertTrue(all(state["step"].item() == 2 for state in optimizer.state.values()))
        self.assertTrue(all(state["step"].item() == 3 for state in self.optimizer.state.values()))
        for before, after in zip(initial, (self.token.weight, self.position.weight, self.gpt.lm_head.weight)):
            self.assertFalse(torch.equal(before, after))

    def test_bias_toggle_survives_training_and_checkpoint(self) -> None:
        """Test case: bias bật/tắt đi qua mọi Linear, backward và checkpoint nạp strict khớp logits."""
        for bias in (True, False):
            with self.subTest(bias=bias), tempfile.TemporaryDirectory() as directory:
                config = {**self.config, "bias": bias}
                gpt, token, position, optimizer = initialize(**config)
                for layer in gpt.modules():
                    if isinstance(layer, Linear):
                        self.assertEqual(layer.bias is not None, bias)
                        self.assertEqual("bias" in layer.state_dict(), bias)
                path = Path(directory) / "best.pt"
                with contextlib.redirect_stdout(io.StringIO()):
                    train(gpt, token, position, optimizer, self.loader, self.loader,
                          "cpu", 1, 1, 1, path, self.config)
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in gpt.parameters()))
                saved = torch.load(path, weights_only=True)
                self.assertEqual(saved["config"]["bias"], bias)
                restored, restored_token, restored_position, _ = initialize(**saved["config"])
                for module, key in ((restored, "gpt"), (restored_token, "token_embedding"),
                                    (restored_position, "position_embedding")):
                    module.load_state_dict(saved[key], strict=True)
                x, _ = next(iter(self.loader))
                positions = torch.arange(x.shape[1])
                with torch.no_grad():
                    expected = gpt(token(x) + position(positions))
                    actual = restored(restored_token(x) + restored_position(positions))
                torch.testing.assert_close(actual, expected)

    def test_train_repeats_loader_and_evaluates_final_step_once(self) -> None:
        'Test case: loader 1 batch, max_steps=3, eval_every=3; chạy 3 epoch, đánh giá đúng 1 lần và loss checkpoint khớp đánh giá lại.'
        loader = Dataset([0, 1, 2, 3], 3).create_dataloader(batch_size=2)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            path = Path(directory) / "best.pt"
            history = train(
                self.gpt, self.token, self.position, self.optimizer,
                loader, self.loader, "cpu", 3, 3, 10, path, self.config,
            )
            saved = torch.load(path, weights_only=True)
        self.assertEqual(history["epochs_started"], 3)
        self.assertEqual(len(history["validation_history"]), 1)
        actual = evaluate(self.gpt, self.token, self.position, self.loader, "cpu")
        self.assertAlmostEqual(saved["validation_loss"], actual, places=6)
        self.assertTrue(self.gpt.training)

    def test_empty_loaders_and_invalid_step_settings(self) -> None:
        'Test case: loader rỗng hoặc max_steps/eval_every/log_every không hợp lệ bị từ chối; validation lỗi vẫn khôi phục chế độ.'
        empty = Dataset([], 3).create_dataloader()
        self.gpt.eval()
        with self.assertRaises(ValueError):
            evaluate(self.gpt, self.token, self.position, empty, "cpu")
        self.assertFalse(self.gpt.training)
        with tempfile.TemporaryDirectory() as directory:
            for max_steps, eval_every, log_every in ((0, 1, 1), (1, 0, 1), (1, 1, -1), (True, 1, 1)):
                with self.subTest(settings=(max_steps, eval_every, log_every)), self.assertRaises(ValueError):
                    train(self.gpt, self.token, self.position, self.optimizer,
                          self.loader, self.loader, "cpu", max_steps, eval_every,
                          log_every, Path(directory) / "best.pt", self.config)
            for train_loader, valid_loader in ((empty, self.loader), (self.loader, empty)):
                with self.assertRaises(ValueError):
                    train(self.gpt, self.token, self.position, self.optimizer,
                          train_loader, valid_loader, "cpu", 1, 1, 1,
                          Path(directory) / "best.pt", self.config)


if __name__ == "__main__":
    unittest.main()
