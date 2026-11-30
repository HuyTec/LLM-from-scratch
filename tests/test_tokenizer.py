"""Behavior checks for BPE learning, inference, and tokenizer persistence."""
import json
from pathlib import Path
import tempfile
import unittest

from tokenizer import Tokenizer, bpe_split, bpe_train


class TokenizerTests(unittest.TestCase):
    def test_learns_and_applies_merges(self):
        vocab, merges = bpe_train("the the garden garden", 100)
        self.assertEqual(merges[:2], [("t", "h"), ("th", "e")])
        self.assertEqual(bpe_split("the garden", vocab, merges), ["the", " ", "garden"])
        tokenizer = Tokenizer("the the garden garden", level="subword")
        self.assertEqual(tokenizer.split_tokens("the garden"), ["the", " ", "garden"])

    def test_vocab_target_includes_unknown(self):
        tokenizer = Tokenizer("the the", level="subword", vocab_size=7)
        self.assertEqual(tokenizer.vocab_size, 7)
        self.assertEqual(tokenizer.merges, [("t", "h"), ("th", "e")])
        self.assertEqual(tokenizer.stoi["<unk>"], 0)

    def test_preserves_whitespace_punctuation_and_unicode(self):
        text = "Xin chào!  Xin chào!\n🌙\t123\n"
        tokenizer = Tokenizer(text, level="subword")
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertEqual("".join(tokenizer.split_tokens(text)), text)

    def test_does_not_merge_across_chunks(self):
        tokenizer = Tokenizer("a a a a!a!a", level="subword")
        self.assertEqual(tokenizer.merges, [])
        self.assertEqual(tokenizer.split_tokens("aa!aa"), ["a", "a", "!", "a", "a"])

    def test_stops_without_repeated_pairs(self):
        for text in ("", "x", "abc"):
            tokenizer = Tokenizer(text, level="subword")
            self.assertEqual(tokenizer.merges, [])
            self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        tokenizer = Tokenizer("the the", level="subword", vocab_size=1)
        self.assertEqual(tokenizer.merges, [])
        self.assertEqual(tokenizer.vocab_size, 5)

    def test_unknown_does_not_change_learned_state(self):
        tokenizer = Tokenizer("the the", level="subword")
        before = (tokenizer.stoi.copy(), tokenizer.merges.copy())
        self.assertEqual(tokenizer.encode("Ω"), [0])
        self.assertEqual((tokenizer.stoi, tokenizer.merges), before)

    def test_save_load_all_modes(self):
        text = "the the 123\nViệt Nam 🌙"
        with tempfile.TemporaryDirectory() as folder:
            for level in ("char", "word", "byte", "subword"):
                with self.subTest(level=level):
                    tokenizer = Tokenizer(text, level=level, vocab_size=80)
                    path = str(Path(folder) / "tokenizer.json")
                    tokenizer.save(path)
                    restored = Tokenizer("")
                    restored.load(path)
                    self.assertEqual(restored.stoi, tokenizer.stoi)
                    self.assertEqual(restored.itos, tokenizer.itos)
                    self.assertEqual(restored.merges, tokenizer.merges)
                    self.assertEqual(restored.target_vocab_size, 80)
                    self.assertEqual(restored.encode(text), tokenizer.encode(text))
                    self.assertEqual(restored.decode(restored.encode(text)), text)

    def test_load_previous_dictionary_format(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.json"
            path.write_text(json.dumps({
                "stoi": {"<unk>": 0, "1": 1},
                "itos": {"0": "<unk>", "1": "1"},
                "unk_token": "<unk>", "level": "char",
            }), encoding="utf-8")
            tokenizer = Tokenizer("")
            tokenizer.load(str(path))
            self.assertEqual(tokenizer.encode("1"), [1])

    def test_invalid_merge_and_configuration(self):
        with self.assertRaises(ValueError):
            bpe_split("the", {"t": 0, "h": 1, "e": 2}, [("t", "h")])
        with self.assertRaises(ValueError):
            Tokenizer("", level="subword", vocab_size=0)
        with self.assertRaises(ValueError):
            Tokenizer("", level="unsupported")


if __name__ == "__main__":
    unittest.main()
