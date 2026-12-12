"""Đối chiếu sai số của Linear, GELU và LayerNorm với PyTorch."""

import unittest
from contextlib import redirect_stdout
from io import StringIO

import torch

from model import GELU, GPT, FeedForward, LayerNorm, Linear, TransformerBlock


class ModelTests(unittest.TestCase):
    def test_linear_matches_pytorch(self) -> None:
        """Test case: [2,10,16] → 64 và [2,10,64] → 16; cùng weight/bias với nn.Linear; atol=1e-5, rtol=1e-4."""
        torch.manual_seed(42)
        for input_dim, output_dim in ((16, 64), (64, 16)):
            with self.subTest(input_dim=input_dim, output_dim=output_dim):
                X = torch.randn(2, 10, input_dim)
                layer = Linear(input_dim, output_dim)
                reference = torch.nn.Linear(input_dim, output_dim)

                with torch.no_grad():
                    # Bias khác 0 để kiểm tra cả phép cộng và broadcasting.
                    layer.bias.copy_(torch.randn_like(layer.bias))
                    reference.weight.copy_(layer.weight)
                    reference.bias.copy_(layer.bias)
                    actual = layer(X)
                    expected = reference(X)

                self.assertEqual(actual.shape, (2, 10, output_dim))
                max_error = (actual - expected).abs().max().item()
                print(f"Sai số lớn nhất Linear {input_dim} → {output_dim}: {max_error:.8g}")
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    def test_gelu_matches_pytorch(self) -> None:
        """Test case: 1.280 giá trị từ -10 đến 10, shape [2,10,64]; so với nn.GELU(approximate='tanh'); atol=1e-5, rtol=1e-4."""
        X = torch.linspace(-10, 10, steps=2 * 10 * 64).reshape(2, 10, 64)
        layer = GELU()
        reference = torch.nn.GELU(approximate="tanh")

        with torch.no_grad():
            actual = layer(X)
            expected = reference(X)

        self.assertEqual(actual.shape, X.shape)
        max_error = (actual - expected).abs().max().item()
        print(f"Sai số lớn nhất GELU: {max_error:.8g}")
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    def test_layer_norm_matches_pytorch(self) -> None:
        """Test case: [2,10,16] ngẫu nhiên/hằng và [2,10,1]; cùng gamma/beta, eps=1e-5 với nn.LayerNorm; atol=1e-5, rtol=1e-4."""
        torch.manual_seed(42)
        cases = (
            ("ngẫu nhiên", torch.randn(2, 10, 16)),
            ("hằng", torch.full((2, 10, 16), 3.0)),
            ("một feature", torch.randn(2, 10, 1)),
        )
        for name, X in cases:
            with self.subTest(case=name):
                layer = LayerNorm(X.shape[-1], epsilon=1e-5)
                reference = torch.nn.LayerNorm(X.shape[-1], eps=layer.epsilon)

                with torch.no_grad():
                    # Kiểm tra affine đã học, không chỉ gamma=1 và beta=0.
                    layer.gama.copy_(torch.randn_like(layer.gama))
                    layer.beta.copy_(torch.randn_like(layer.beta))
                    reference.weight.copy_(layer.gama)
                    reference.bias.copy_(layer.beta)
                    actual = layer(X)
                    expected = reference(X)

                self.assertEqual(actual.shape, X.shape)
                self.assertTrue(torch.isfinite(actual).all().item())
                max_error = (actual - expected).abs().max().item()
                print(f"Sai số lớn nhất LayerNorm ({name}): {max_error:.8g}")
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    def test_feed_forward_matches_pytorch(self) -> None:
        """Test case: FFN 16→64→16 và 3→7→3; cùng weight/bias với nn.Sequential; đối chiếu đầu ra và gradient input/cả 4 tham số, float64, atol=1e-7, rtol=1e-5."""
        torch.manual_seed(42)
        for embedding_dim, expansion_dim in ((16, 64), (3, 7)):
            with self.subTest(embedding_dim=embedding_dim, expansion_dim=expansion_dim):
                layer = FeedForward(embedding_dim, expansion_dim).double()
                reference = torch.nn.Sequential(
                    torch.nn.Linear(embedding_dim, expansion_dim),
                    torch.nn.GELU(approximate="tanh"),
                    torch.nn.Linear(expansion_dim, embedding_dim),
                ).double()

                with torch.no_grad():
                    for index in (0, 2):
                        layer.ffn[index].bias.copy_(torch.randn_like(layer.ffn[index].bias))
                        reference[index].weight.copy_(layer.ffn[index].weight)
                        reference[index].bias.copy_(layer.ffn[index].bias)

                X = torch.randn(2, 10, embedding_dim, dtype=torch.float64, requires_grad=True)
                reference_X = X.detach().clone().requires_grad_()
                actual = layer(X)
                expected = reference(reference_X)

                self.assertEqual(actual.shape, X.shape)
                self.assertTrue(torch.isfinite(actual).all().item())
                torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)
                print(
                    f"Sai số lớn nhất FeedForward {embedding_dim}→{expansion_dim}→{embedding_dim}: "
                    f"{(actual - expected).abs().max().item():.8g}"
                )

                # Cùng gradient từ tầng sau để so sánh backward một cách công bằng.
                upstream = torch.randn_like(actual)
                actual.backward(upstream)
                expected.backward(upstream)
                self.assertIsNotNone(X.grad)
                torch.testing.assert_close(X.grad, reference_X.grad, atol=1e-7, rtol=1e-5)
                for (name, parameter), (_, reference_parameter) in zip(
                    layer.named_parameters(), reference.named_parameters(), strict=True
                ):
                    with self.subTest(parameter=name):
                        self.assertIsNotNone(parameter.grad)
                        self.assertTrue(torch.isfinite(parameter.grad).all().item())
                        torch.testing.assert_close(
                            parameter.grad, reference_parameter.grad, atol=1e-7, rtol=1e-5
                        )

    def test_feed_forward_keeps_tokens_independent(self) -> None:
        """Test case: đầu vào [2,10,16]; đổi token [0,0] không ảnh hưởng token/mẫu khác; xử lý riêng token khớp xử lý cả batch; atol=1e-5, rtol=1e-4."""
        torch.manual_seed(42)
        layer = FeedForward(embedding_dim=16, expansion_dim=64)
        X = torch.randn(2, 10, 16)
        changed_X = X.clone()
        changed_X[0, 0, :] += 5.0

        with torch.no_grad():
            output = layer(X)
            changed_output = layer(changed_X)
            single_token_output = layer(X[0, 0, :])

        torch.testing.assert_close(output[0, 0, :], single_token_output, atol=1e-5, rtol=1e-4)
        other_tokens = torch.ones(X.shape[:2], dtype=torch.bool)
        other_tokens[0, 0] = False
        torch.testing.assert_close(
            output[other_tokens], changed_output[other_tokens], atol=0, rtol=0
        )
        self.assertFalse(torch.allclose(output[0, 0], changed_output[0, 0]))

    def test_transformer_block_steps_match_pytorch(self) -> None:
        """Test case: block Pre-LN [2,10,16], 4 head; cùng trọng số với PyTorch; đối chiếu LN1, Attention, H, LN2, FFN, Y; atol=1e-5, rtol=1e-4."""
        torch.manual_seed(42)
        block = TransformerBlock(16, 4, 4, 4).double()
        X = torch.randn(2, 10, 16, dtype=torch.float64)
        attention = torch.nn.MultiheadAttention(16, 4, bias=False, batch_first=True).double()
        ffn = torch.nn.Sequential(
            torch.nn.Linear(16, 64),
            torch.nn.GELU(approximate="tanh"),
            torch.nn.Linear(64, 16),
        ).double()
        with torch.no_grad():
            # Ghép các projection độc lập của từng head theo thứ tự Q, K, V.
            attention.in_proj_weight.copy_(torch.cat([
                torch.cat([getattr(head, name) for head in block.attention.heads], dim=1).T
                for name in ("W_q", "W_k", "W_v")
            ], dim=0))
            attention.out_proj.weight.copy_(block.attention.W_o.T)
            for index in (0, 2):
                ffn[index].weight.copy_(block.fnn.ffn[index].weight)
                ffn[index].bias.copy_(block.fnn.ffn[index].bias)
            # Tham số khác khởi tạo mặc định để kiểm tra cả affine của hai LN.
            for norm in (block.norm1, block.norm2):
                norm.gama.copy_(torch.randn_like(norm.gama))
                norm.beta.copy_(torch.randn_like(norm.beta))
            ln1 = torch.nn.functional.layer_norm(
                X, (16,), block.norm1.gama, block.norm1.beta, block.norm1.epsilon
            )
            mask = torch.triu(torch.ones(10, 10, dtype=torch.bool), diagonal=1)
            a, _ = attention(ln1, ln1, ln1, attn_mask=mask)
            H = X + a
            ln2 = torch.nn.functional.layer_norm(
                H, (16,), block.norm2.gama, block.norm2.beta, block.norm2.epsilon
            )
            f = ffn(ln2)
            expected = {"LN1": ln1, "Attention": a, "H": H,
                        "LN2": ln2, "FFN": f, "Y": H + f}

            captured = {}
            handles = []
            for name, module in (("LN1", block.norm1), ("Attention", block.attention),
                                 ("LN2", block.norm2), ("FFN", block.fnn)):
                handles.append(module.register_forward_hook(
                    lambda module, args, output, name=name: captured.update({name: output})
                ))
            try:
                captured["Y"] = block(X)
            finally:
                for handle in handles:
                    handle.remove()
            captured["H"] = X + captured["Attention"]

        for name, reference in expected.items():
            with self.subTest(step=name):
                self.assertEqual(captured[name].shape, X.shape)
                self.assertTrue(torch.isfinite(captured[name]).all().item())
                error = (captured[name] - reference).abs().max().item()
                print(f"Sai số lớn nhất TransformerBlock {name}: {error:.8g}")
                torch.testing.assert_close(captured[name], reference, atol=1e-5, rtol=1e-4)

    def test_transformer_block_weights_and_backward(self) -> None:
        """Test case: [2,10,16], FFN 2 lớp ẩn; return_weights trả Y và 4 ma trận [2,10,10], causal/tổng hàng=1; backward có gradient hữu hạn cho input và mọi tham số."""
        torch.manual_seed(42)
        block = TransformerBlock(16, 4, 4, 4, num_hidden_layers=2)
        X = torch.randn(2, 10, 16, requires_grad=True)
        Y, weights = block(X, return_weights=True)
        with torch.no_grad():
            torch.testing.assert_close(Y, block(X))
        self.assertEqual(len(weights), 4)
        for weight in weights:
            self.assertEqual(weight.shape, (2, 10, 10))
            self.assertEqual(torch.count_nonzero(torch.triu(weight, diagonal=1)).item(), 0)
            torch.testing.assert_close(weight.sum(dim=-1), torch.ones(2, 10))
        Y.square().mean().backward()
        self.assertIsNotNone(X.grad)
        self.assertTrue(torch.isfinite(X.grad).all().item())
        for name, parameter in block.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_transformer_block_residual_and_input_shape(self) -> None:
        """Test case: hai nhánh trả 0 thì Y=X và gradient input=1; sửa token tương lai không đổi đầu ra quá khứ; sai rank/feature gây AssertionError."""
        torch.manual_seed(42)
        block = TransformerBlock(16, 4, 4, 4)
        X = torch.randn(2, 10, 16)
        future_X = X.clone()
        future_X[:, 5:, :] = torch.randn_like(future_X[:, 5:, :]) * 3
        with torch.no_grad():
            torch.testing.assert_close(block(X)[:, :5], block(future_X)[:, :5])
            block.attention.W_o.zero_()
            block.fnn.ffn[-1].weight.zero_()
            block.fnn.ffn[-1].bias.zero_()
        X.requires_grad_()
        Y = block(X)
        torch.testing.assert_close(Y, X, atol=0, rtol=0)
        Y.sum().backward()
        torch.testing.assert_close(X.grad, torch.ones_like(X), atol=0, rtol=0)
        for bad_X in (torch.randn(10, 16), torch.randn(2, 10, 8)):
            with self.subTest(shape=tuple(bad_X.shape)):
                with self.assertRaises(AssertionError):
                    block(bad_X)

    def test_gpt_stacks_blocks_in_order(self) -> None:
        """Test case: 1/2/3 block, X=[2,10,16]; logits=[2,10,36] khớp nn.Sequential gồm block/LN cuối/lm_head; mỗi block có tham số riêng."""
        torch.manual_seed(42)
        for num_blocks in (1, 2, 3):
            with self.subTest(num_blocks=num_blocks):
                gpt = GPT(num_blocks, 16, 4, 4, 4, vocab_size=36)
                X = torch.randn(2, 10, 16)
                with torch.no_grad():
                    actual = gpt(X)
                    expected = torch.nn.Sequential(*gpt.blocks, gpt.final_norm, gpt.lm_head)(X)
                self.assertEqual(actual.shape, (2, 10, 36))
                self.assertTrue(torch.isfinite(actual).all().item())
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                self.assertEqual(len(gpt.blocks), num_blocks)
                parameter_ids = [id(p) for block in gpt.blocks for p in block.parameters()]
                self.assertEqual(len(parameter_ids), len(set(parameter_ids)))

    def test_gpt_registers_parameters_and_backward(self) -> None:
        """Test case: 2 block; state_dict lưu/nạp khớp đầu ra; backward có gradient hữu hạn cho input và tham số ở cả hai block."""
        torch.manual_seed(42)
        gpt = GPT(2, 16, 4, 4, 4, vocab_size=36)
        restored = GPT(2, 16, 4, 4, 4, vocab_size=36)
        restored.load_state_dict(gpt.state_dict())
        X = torch.randn(2, 10, 16, requires_grad=True)
        output = gpt(X)
        with torch.no_grad():
            torch.testing.assert_close(output, restored(X), atol=0, rtol=0)
        output.square().mean().backward()
        self.assertIsNotNone(X.grad)
        self.assertTrue(torch.isfinite(X.grad).all().item())
        names = dict(gpt.named_parameters())
        self.assertTrue(any(name.startswith("blocks.0.") for name in names))
        self.assertTrue(any(name.startswith("blocks.1.") for name in names))
        for name, parameter in names.items():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_gpt_debug_and_invalid_block_count(self) -> None:
        """Test case: debug mặc định im lặng; debug=True in đúng 1 dòng/block, không đổi kết quả; num_blocks=0/-1/True/1.5 bị từ chối."""
        torch.manual_seed(42)
        gpt = GPT(2, 16, 4, 4, 4, vocab_size=36)
        X = torch.randn(2, 10, 16)
        quiet, verbose = StringIO(), StringIO()
        with torch.no_grad():
            with redirect_stdout(quiet):
                expected = gpt(X)
            with redirect_stdout(verbose):
                actual = gpt(X, debug=True)
        self.assertEqual(quiet.getvalue(), "")
        self.assertEqual(verbose.getvalue().splitlines(), [
            "Block 1: (2, 10, 16) → (2, 10, 16)",
            "Block 2: (2, 10, 16) → (2, 10, 16)",
        ])
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        for count in (0, -1, True, 1.5):
            with self.subTest(num_blocks=count):
                with self.assertRaisesRegex(AssertionError, "num_blocks"):
                    GPT(count, 16, 4, 4, 4, vocab_size=36)

    def test_gpt_propagates_hidden_layers_and_norm_epsilon(self) -> None:
        """Test case: GPT 2 block, FFN 3 lớp ẩn, epsilon=0.1; kiểm tra mọi FFN và cả 5 LayerNorm; forward/backward hữu hạn, logits=[2,10,36]."""
        torch.manual_seed(42)
        gpt = GPT(2, 16, 4, 4, 4, vocab_size=36,
                  num_hidden_layers=3, layer_norm_epsilon=0.1)
        norms = [module for module in gpt.modules() if isinstance(module, LayerNorm)]
        self.assertEqual(len(norms), 5)
        for norm in norms:
            self.assertEqual(norm.epsilon, 0.1)
            X = torch.full((2, 3, 16), 1.0) + torch.randn(2, 3, 16) * 0.01
            torch.testing.assert_close(
                norm(X), torch.nn.functional.layer_norm(
                    X, (16,), norm.gama, norm.beta, eps=0.1
                ), atol=1e-5, rtol=1e-4
            )
        for block in gpt.blocks:
            self.assertEqual(len(block.fnn.ffn), 7)
            self.assertEqual(sum(isinstance(m, Linear) for m in block.fnn.ffn), 4)
            self.assertEqual(sum(isinstance(m, GELU) for m in block.fnn.ffn), 3)
            self.assertIsInstance(block.fnn.ffn[-1], Linear)
        X = torch.randn(2, 10, 16, requires_grad=True)
        logits = gpt(X)
        self.assertEqual(logits.shape, (2, 10, 36))
        logits.square().mean().backward()
        self.assertTrue(torch.isfinite(X.grad).all().item())
        for parameter in gpt.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_gpt_default_configuration_is_preserved(self) -> None:
        """Test case: cấu hình mặc định khớp num_hidden_layers=1, epsilon=1e-5 với cùng trọng số; block độc lập nhận được epsilon tùy chọn."""
        torch.manual_seed(42)
        implicit = GPT(2, 16, 4, 4, 4, 36)
        explicit = GPT(2, 16, 4, 4, 4, 36,
                       num_hidden_layers=1, layer_norm_epsilon=1e-5)
        explicit.load_state_dict(implicit.state_dict())
        X = torch.randn(2, 10, 16)
        with torch.no_grad():
            torch.testing.assert_close(implicit(X), explicit(X), atol=0, rtol=0)
        self.assertTrue(all(m.epsilon == 1e-5 for m in implicit.modules()
                            if isinstance(m, LayerNorm)))
        block = TransformerBlock(16, 4, 4, 4, num_hidden_layers=2,
                                 layer_norm_epsilon=0.01)
        self.assertEqual(block.norm1.epsilon, 0.01)
        self.assertEqual(block.norm2.epsilon, 0.01)
        self.assertEqual(len(block.fnn.ffn), 5)

    def test_gpt_rejects_invalid_propagated_configuration(self) -> None:
        """Test case: GPT/Block từ chối num_hidden_layers=0/-1/True/1.5 và epsilon=0/-1/NaN/infinity/True."""
        for name, values in (
            ("num_hidden_layers", (0, -1, True, 1.5)),
            ("layer_norm_epsilon", (0, -1, float("nan"), float("inf"), True)),
        ):
            for value in values:
                with self.subTest(parameter=name, value=value):
                    with self.assertRaises(AssertionError):
                        GPT(2, 16, 4, 4, 4, 36, **{name: value})
                    with self.assertRaises(AssertionError):
                        TransformerBlock(16, 4, 4, 4, **{name: value})


if __name__ == "__main__":
    unittest.main()
