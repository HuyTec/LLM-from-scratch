"""Behavior checks for BPE learning, inference, and tokenizer persistence."""
import json
from pathlib import Path
import tempfile
import unittest

from tokenizer import Tokenizer, _bpe_split_legacy, bpe_split, bpe_train


class TokenizerTests(unittest.TestCase):
    def test_learns_and_applies_merges(self) -> None: #Kiểm tra train và áp dụng các merge ở subword level
        'Test case: text="the the garden garden", vocab_size=100; học merge (t,h), (th,e) và tách "the garden".'
        vocab, merges = bpe_train("the the garden garden", 100)
        self.assertEqual(merges[:2], [("t", "h"), ("th", "e")])
        self.assertEqual(bpe_split("the garden", vocab, merges), ["the", " ", "garden"])
        tokenizer = Tokenizer("the the garden garden", level="subword")
        self.assertEqual(tokenizer.split_tokens("the garden"), ["the", " ", "garden"])

    def test_vocab_target_includes_unknown(self) -> None: #Kiểm tra vocab size có bao gồm unknown token
        'Test case: text="the the", vocab_size=7; từ vựng có 7 token, gồm <unk> ở ID 0.'
        tokenizer = Tokenizer("the the", level="subword", vocab_size=7)
        self.assertEqual(tokenizer.vocab_size, 7)
        self.assertEqual(tokenizer.merges, [("t", "h"), ("th", "e")])
        self.assertEqual(tokenizer.stoi["<unk>"], 0)

    def test_preserves_whitespace_punctuation_and_unicode(self) -> None: #Kiểm tra giữ nguyên whitespace, punctuation và unicode
        'Test case: text="Xin chào!  Xin chào!\\n🌙\\t123\\n"; encode/decode giữ nguyên văn bản.'
        text = "Xin chào!  Xin chào!\n🌙\t123\n"
        tokenizer = Tokenizer(text, level="subword")
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertEqual("".join(tokenizer.split_tokens(text)), text)

    def test_does_not_merge_across_chunks(self) -> None: #Kiểm tra không merge across chunks
        'Test case: train="a a a a!a!a", input="aa!aa"; không merge qua khoảng trắng hoặc dấu câu.'
        tokenizer = Tokenizer("a a a a!a!a", level="subword")
        self.assertEqual(tokenizer.merges, [])
        self.assertEqual(tokenizer.split_tokens("aa!aa"), ["a", "a", "!", "a", "a"])

    def test_can_merge_across_wider_chunk_boundaries(self) -> None:
        """Chunk rộng cho phép BPE học cả khoảng trắng và dấu câu liền kề."""
        tokenizer = Tokenizer(
            "the the, the",
            level="subword",
            vocab_size=30,
            chunk_length=64,
        )
        self.assertEqual(tokenizer.chunk_length, 64)
        self.assertEqual(tokenizer.decode(tokenizer.encode("the the, the")), "the the, the")

    def test_rank_split_matches_legacy_on_small_text(self) -> None:
        """Bản tối ưu giữ kết quả của bản cũ trên một corpus nhỏ."""
        text = "ROMEO: The king, the king!\nNurse: Come here."
        vocab, merges = bpe_train(text, 80, log_every=0, chunk_length=16)
        self.assertEqual(
            bpe_split(text, vocab, merges, chunk_length=16),
            _bpe_split_legacy(text, vocab, merges, chunk_length=16),
        )

    def test_stops_without_repeated_pairs(self) -> None: #Kiểm tra dừng lại khi không còn cặp lặp lại
        'Test case: text="", "x", "abc"; merges=[]; thêm text="the the", vocab_size=1 vẫn giữ 5 token nền.'
        for text in ("", "x", "abc"):
            tokenizer = Tokenizer(text, level="subword")
            self.assertEqual(tokenizer.merges, [])
            self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        tokenizer = Tokenizer("the the", level="subword", vocab_size=1)
        self.assertEqual(tokenizer.merges, [])
        self.assertEqual(tokenizer.vocab_size, 5)

    def test_unknown_does_not_change_learned_state(self) -> None: #`Kiểm tra unknown không thay đổi trạng thái đã học`
        'Test case: train="the the", input="Ω"; trả ID 0 và không đổi vocab/merges.'
        tokenizer = Tokenizer("the the", level="subword")
        before = (tokenizer.stoi.copy(), tokenizer.merges.copy())
        self.assertEqual(tokenizer.encode("Ω"), [0])
        self.assertEqual((tokenizer.stoi, tokenizer.merges), before)

    def test_save_load_all_modes(self) -> None: #Kiểm tra lưu và load ở tất cả các chế độ
        'Test case: text="the the 123\\nViệt Nam 🌙"; lưu/đọc lại char, word, byte, subword với vocab_size=80.'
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
                    self.assertEqual(restored.chunk_length, tokenizer.chunk_length)
                    self.assertEqual(restored.encode(text), tokenizer.encode(text))
                    self.assertEqual(restored.decode(restored.encode(text)), text)

    def test_load_previous_dictionary_format(self) -> None: #Kiểm tra load định dạng từ điển trước đó
        'Test case: JSON cũ: stoi={<unk>:0, 1:1}, itos={0:<unk>, 1:1}; encode("1")=[1].'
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

    def test_invalid_merge_and_configuration(self) -> None: #Kiểm tra merge và cấu hình không hợp lệ
        'Test case: merge (t,h) thiếu token th; vocab_size=0; level="unsupported"; đều gây ValueError.'
        with self.assertRaises(ValueError):
            bpe_split("the", {"t": 0, "h": 1, "e": 2}, [("t", "h")])
        with self.assertRaises(ValueError):
            Tokenizer("", level="subword", vocab_size=0)
        with self.assertRaises(ValueError):
            Tokenizer("", level="unsupported")

    def save_logs(self, logs: object, folder: str | Path) -> str: #Lưu log
        """
        Save logs to a file in the specified folder.
        """
        path = Path(folder) / "logs.json"
        path.write_text(json.dumps(logs, indent=2), encoding="utf-8")
        return str(path)


if __name__ == "__main__":
    unittest.main()
