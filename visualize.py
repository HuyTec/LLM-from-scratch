"""Đọc history.json và vẽ riêng train loss, validation loss cho mọi run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


History = dict[str, Any]
Histories = dict[str, History]


def load_histories(runs_dir: str | Path = "runs") -> Histories:
    """Quét tất cả ``history.json`` bên dưới ``runs_dir``.

    Key của kết quả là tên thư mục run, giúp legend không phụ thuộc vào
    đường dẫn tuyệt đối trên máy.
    """
    runs_dir = Path(runs_dir)
    histories: Histories = {}
    for history_path in sorted(runs_dir.glob("*/history.json")):
        with history_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, dict):
            raise ValueError(f"History phải là JSON object: {history_path}")
        histories[history_path.parent.name] = payload
    return histories


def _plot_metric(
    histories: Histories,
    history_key: str,
    metric_key: str,
    title: str,
    ylabel: str,
    output_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Hàm dùng chung để vẽ metric trung bình theo epoch."""
    figure, axis = plt.subplots(figsize=(11, 6))
    plotted = 0
    for experiment_name, history in sorted(histories.items()):
        points = history.get(history_key, [])
        by_epoch: dict[int, list[float]] = {}
        for point in points:
            if metric_key not in point:
                continue
            # History cũ không có epoch; dùng step làm fallback để vẫn vẽ được.
            x_value = int(point.get("epoch", point["step"]))
            by_epoch.setdefault(x_value, []).append(float(point[metric_key]))
        epochs = sorted(by_epoch)
        values = [sum(by_epoch[epoch]) / len(by_epoch[epoch]) for epoch in epochs]
        if not epochs:
            continue
        axis.plot(epochs, values, marker="o", linewidth=1.8, label=experiment_name)
        plotted += 1

    if plotted == 0:
        plt.close(figure)
        raise ValueError(f"Không có dữ liệu {history_key}/{metric_key} để vẽ")

    axis.set_title(title)
    axis.set_xlabel("Epoch (history cũ dùng step fallback)")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.25)
    axis.legend(loc="best")
    figure.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=160)
    if show:
        plt.show()
    return figure


def plot_train_loss(
    histories: Histories,
    output_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Vẽ train loss của tất cả thí nghiệm."""
    return _plot_metric(
        histories,
        history_key="train_history",
        metric_key="train_loss",
        title="Train loss comparison",
        ylabel="Train loss",
        output_path=output_path,
        show=show,
    )


def plot_validation_loss(
    histories: Histories,
    output_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Vẽ validation loss của tất cả thí nghiệm."""
    return _plot_metric(
        histories,
        history_key="validation_history",
        metric_key="validation_loss",
        title="Validation loss comparison",
        ylabel="Validation loss",
        output_path=output_path,
        show=show,
    )


def plot_best_validation_summary(
    histories: Histories,
    output_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Vẽ đáy validation và độ tăng validation cuối run.

    Nguồn dữ liệu là trực tiếp các ``runs/*/history.json``. Biểu đồ này
    không dùng để so sánh công bằng các run khác số step; mục đích chính là
    làm rõ hiện tượng overfit trong từng run.
    """
    rows: list[tuple[str, float, float]] = []
    for experiment_name, history in sorted(histories.items()):
        points = [
            float(point["validation_loss"])
            for point in history.get("validation_history", [])
            if "validation_loss" in point
        ]
        if points:
            best = min(points)
            increase = points[-1] - best
            rows.append((experiment_name, best, increase))

    if not rows:
        raise ValueError("Không có validation_history để vẽ")

    figure, axis = plt.subplots(figsize=(13, 7))
    labels = [row[0] for row in rows]
    best_values = [row[1] for row in rows]
    increases = [row[2] for row in rows]
    positions = list(range(len(rows)))
    width = 0.38
    axis.bar(
        [position - width / 2 for position in positions],
        best_values,
        width=width,
        label="Best validation loss",
    )
    axis.bar(
        [position + width / 2 for position in positions],
        increases,
        width=width,
        label="Final - best validation loss",
    )
    axis.set_title("Best validation loss và mức tăng cuối run")
    axis.set_ylabel("Loss / mức tăng loss")
    axis.set_xticks(positions, labels, rotation=55, ha="right")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=160)
    if show:
        plt.show()
    return figure


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot train and validation loss from all experiment histories."
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/plots"))
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    histories = load_histories(args.runs_dir)
    if not histories:
        raise FileNotFoundError(f"Không tìm thấy history.json trong {args.runs_dir}")

    plot_train_loss(
        histories,
        output_path=args.output_dir / "train_loss.png",
        show=args.show,
    )
    plt.close("all")
    plot_validation_loss(
        histories,
        output_path=args.output_dir / "validation_loss.png",
        show=args.show,
    )
    plt.close("all")
    plot_best_validation_summary(
        histories,
        output_path=args.output_dir / "validation_summary.png",
        show=args.show,
    )
    plt.close("all")
    print(f"Plotted {len(histories)} experiments from {args.runs_dir}")
    print(f"Train plot: {args.output_dir / 'train_loss.png'}")
    print(f"Validation plot: {args.output_dir / 'validation_loss.png'}")
    print(f"Summary plot: {args.output_dir / 'validation_summary.png'}")


if __name__ == "__main__":
    main()
