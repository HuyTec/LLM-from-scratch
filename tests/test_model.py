"""Đối chiếu sai số của Linear, GELU và LayerNorm với PyTorch."""

import unittest

import torch

from model import GELU, FeedForward, LayerNorm, Linear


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


if __name__ == "__main__":
    unittest.main()
