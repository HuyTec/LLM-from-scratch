"""Kiểm tra pipeline chuẩn bị dữ liệu và artifact token dùng chung."""

import json
import tempfile
import unittest
from pathlib import Path

from prepare import prepare
from tokenizer import Tokenizer


class PrepareTests(unittest.TestCase):
    def test_prepare_writes_and_overwrites_all_artifacts(self) -> None:
        raw_text = "abcdefghij" * 20

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_path = root / "raw.txt"
            processed_dir = root / "processed"
            raw_path.write_text(raw_text, encoding="utf-8")
            processed_dir.mkdir()
            (processed_dir / "tokens.json").write_text("stale", encoding="utf-8")

            summary = prepare(
                raw_path=raw_path,
                processed_dir=processed_dir,
                train_fraction=0.75,
                tokenizer_level="char",
                vocab_size=32,
                log_every=0,
            )

            for filename in (
                "train.txt",
                "validation.txt",
                "tokenizer.json",
                "tokens.json",
            ):
                with self.subTest(filename=filename):
                    self.assertTrue((processed_dir / filename).is_file())

            payload = json.loads(
                (processed_dir / "tokens.json").read_text(encoding="utf-8")
            )
            train_text = (processed_dir / "train.txt").read_text(encoding="utf-8")
            valid_text = (processed_dir / "validation.txt").read_text(encoding="utf-8")
            tokenizer = Tokenizer("", level="char")
            tokenizer.load(processed_dir / "tokenizer.json")

            self.assertEqual(payload["train_fraction"], 0.75)
            self.assertEqual(payload["requested_vocab_size"], 32)
            self.assertLessEqual(payload["vocab_size"], payload["requested_vocab_size"])
            self.assertEqual(len(train_text), 150)
            self.assertEqual(len(valid_text), 50)
            self.assertEqual(len(payload["train_ids"]), len(train_text))
            self.assertEqual(len(payload["validation_ids"]), len(valid_text))
            self.assertEqual(tokenizer.decode(payload["train_ids"]), train_text)
            self.assertEqual(tokenizer.decode(payload["validation_ids"]), valid_text)
            self.assertEqual(summary["vocab_size"], payload["vocab_size"])
            self.assertNotEqual(
                (processed_dir / "tokens.json").read_text(encoding="utf-8"),
                "stale",
            )

    def test_prepare_rejects_invalid_fraction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_path = root / "raw.txt"
            raw_path.write_text("abc", encoding="utf-8")
            for fraction in (0.0, 1.0, -0.1, 1.1):
                with self.subTest(fraction=fraction):
                    with self.assertRaises(ValueError):
                        prepare(raw_path, root / "processed", fraction)

    def test_prepare_rejects_fraction_that_empties_a_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_path = root / "raw.txt"
            raw_path.write_text("ab", encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare(raw_path, root / "processed", 0.01)

    def test_prepare_blocks_split_is_deterministic_and_complete(self) -> None:
        raw_text = "abcdefghij" * 20
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_path = root / "raw.txt"
            processed_dir = root / "processed"
            raw_path.write_text(raw_text, encoding="utf-8")

            prepare(
                raw_path=raw_path,
                processed_dir=processed_dir,
                train_fraction=0.75,
                tokenizer_level="char",
                split_mode="blocks",
                block_size=20,
                split_seed=42,
                log_every=0,
            )
            first_train = (processed_dir / "train.txt").read_text(encoding="utf-8")
            first_valid = (processed_dir / "validation.txt").read_text(encoding="utf-8")
            payload = json.loads((processed_dir / "tokens.json").read_text(encoding="utf-8"))

            prepare(
                raw_path=raw_path,
                processed_dir=processed_dir,
                train_fraction=0.75,
                tokenizer_level="char",
                split_mode="blocks",
                block_size=20,
                split_seed=42,
                log_every=0,
            )
            self.assertEqual(first_train, (processed_dir / "train.txt").read_text(encoding="utf-8"))
            self.assertEqual(first_valid, (processed_dir / "validation.txt").read_text(encoding="utf-8"))
            self.assertEqual(len(first_train) + len(first_valid), len(raw_text))
            self.assertEqual(payload["split_mode"], "blocks")


if __name__ == "__main__":
    unittest.main()
