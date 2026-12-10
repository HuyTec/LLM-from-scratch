"""Chạy unittest với tên, test case và trạng thái trên các dòng riêng."""

import json
from pathlib import Path
import sys
import unittest
from typing import Any


class TestCaseResult(unittest.TextTestResult):
    """Giữ báo lỗi unittest, nhưng thống nhất phần hiển thị từng test."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.showAll = False
        self.dots = False

    def startTest(self, test: unittest.TestCase) -> None:
        super().startTest(test)
        self._failure_count = len(self.failures) + len(self.errors)
        self._skip_count = len(self.skipped)
        self._expected_count = len(self.expectedFailures)
        self._unexpected_count = len(self.unexpectedSuccesses)
        description = " ".join(
            line.strip() for line in (test._testMethodDoc or "Chưa mô tả").splitlines()
        )
        description = description.removeprefix("Test case:").strip()
        self.stream.writeln(str(test))
        self.stream.writeln(
            "Test case: " + json.dumps(description, ensure_ascii=False)
        )

    def stopTest(self, test: unittest.TestCase) -> None:
        if len(self.failures) + len(self.errors) > self._failure_count:
            status = "FAIL"
        elif len(self.unexpectedSuccesses) > self._unexpected_count:
            status = "FAIL (unexpected success)"
        elif len(self.expectedFailures) > self._expected_count:
            status = "EXPECTED FAIL"
        elif len(self.skipped) > self._skip_count:
            status = "SKIP"
        else:
            status = "OK"
        self.stream.writeln(f"Status: {status}\n")
        super().stopTest(test)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    suite = unittest.defaultTestLoader.discover(str(root / "tests"))
    runner = unittest.TextTestRunner(
        stream=sys.stdout, verbosity=2, resultclass=TestCaseResult
    )
    sys.exit(0 if runner.run(suite).wasSuccessful() else 1)
