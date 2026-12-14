"""Kiểm tra số mẫu, cửa sổ next-token và batch của class Dataset."""

import unittest
from contextlib import redirect_stdout
from io import StringIO

import torch
from torch.utils.data import DataLoader

from dataset import Dataset


class DatasetTests(unittest.TestCase):
    def test_length_is_nonnegative(self) -> None:
        'Test case: ids=[], [0,1], [0,1,2], [0,1,2,3], range(8); context=3, stride=1/2/6; số mẫu không âm.'
        cases = [
            # ids, context_length, stride, số mẫu mong đợi
            ([], 3, 1, 0),
            ([0, 1], 3, 1, 0),
            ([0, 1, 2], 3, 1, 0),
            ([0, 1, 2, 3], 3, 1, 1),
            (list(range(8)), 3, 1, 5),
            (list(range(8)), 3, 2, 3),
            (list(range(8)), 3, 6, 1),
        ]
        for ids, context, stride, expected in cases:
            with self.subTest(ids=ids, context=context, stride=stride):
                samples = Dataset(ids, context_length=context, stride=stride)
                self.assertGreaterEqual(samples.__len__(), 0)
                self.assertEqual(len(samples), expected)

    def test_getitem_returns_complete_shifted_windows(self) -> None:
        'Test case: ids=range(6), context=3, stride=1/2/4; X/Y đủ 3 token, Y lệch 1; index=-1 hoặc len và dataset rỗng gây IndexError.'
        cases = [
            (1, [([0, 1, 2], [1, 2, 3]),
                 ([1, 2, 3], [2, 3, 4]),
                 ([2, 3, 4], [3, 4, 5])]),
            (2, [([0, 1, 2], [1, 2, 3]),
                 ([2, 3, 4], [3, 4, 5])]),
            (4, [([0, 1, 2], [1, 2, 3])]),
        ]
        for stride, expected_samples in cases:
            samples = Dataset(list(range(6)), context_length=3, stride=stride)
            self.assertEqual(len(samples), len(expected_samples))
            for index, (expected_x, expected_y) in enumerate(expected_samples):
                with self.subTest(stride=stride, index=index):
                    x, y = samples[index]
                    self.assertEqual(x.shape, torch.Size([3]))
                    self.assertEqual(y.shape, torch.Size([3]))
                    self.assertEqual(x.dtype, torch.long)
                    self.assertEqual(y.dtype, torch.long)
                    self.assertEqual(x.tolist(), expected_x)
                    self.assertEqual(y.tolist(), expected_y)
            for invalid_index in (-1, len(samples)):
                with self.subTest(stride=stride, invalid_index=invalid_index):
                    with self.assertRaises(IndexError):
                        samples[invalid_index]

        with self.assertRaises(IndexError):
            Dataset([], context_length=3)[0]

    def test_create_dataloader_batches_all_samples(self) -> None:
        'Test case: ids=range(8), context=3, stride=2, batch_size=2, shuffle=False/True; batch có 2 và 1 mẫu; loader rỗng trả [].'
        samples = Dataset(list(range(8)), context_length=3, stride=2)
        expected = [
            ([0, 1, 2], [1, 2, 3]),
            ([2, 3, 4], [3, 4, 5]),
            ([4, 5, 6], [5, 6, 7]),
        ]
        for shuffle in (False, True):
            with self.subTest(shuffle=shuffle):
                loader = samples.create_dataloader(batch_size=2, shuffle=shuffle)
                self.assertIsInstance(loader, DataLoader)
                batches = list(loader)
                self.assertEqual(len(batches), 2)
                self.assertEqual([x.shape[0] for x, _ in batches], [2, 1])
                actual = []
                for x, y in batches:
                    self.assertEqual(x.shape, y.shape)
                    self.assertEqual(x.shape[1], 3)
                    self.assertEqual(x.dtype, torch.long)
                    self.assertEqual(y.dtype, torch.long)
                    actual.extend(zip(x.tolist(), y.tolist()))
                if shuffle:
                    self.assertEqual(sorted(actual), sorted(expected))
                else:
                    self.assertEqual(actual, expected)

        empty_loader = Dataset([], context_length=3).create_dataloader(
            batch_size=2, shuffle=False
        )
        self.assertEqual(list(empty_loader), [])

    def test_dataloader_debug_prints_summary_and_rejects_bad_batch_size(self) -> None:
        samples = Dataset(list(range(8)), context_length=3)
        output = StringIO()
        with redirect_stdout(output):
            loader = samples.create_dataloader(batch_size=2, debug=True)
        self.assertIsInstance(loader, DataLoader)
        self.assertIn("samples=5", output.getvalue())
        self.assertIn("batches=3", output.getvalue())

        for batch_size in (0, -1, True, 1.5):
            with self.subTest(batch_size=batch_size):
                with self.assertRaises(ValueError):
                    samples.create_dataloader(batch_size=batch_size)


if __name__ == "__main__":
    unittest.main()
