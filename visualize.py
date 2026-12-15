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
    """Hàm dùng chung để vẽ một metric theo step."""
    figure, axis = plt.subplots(figsize=(11, 6))
    plotted = 0
    for experiment_name, history in sorted(histories.items()):
        points = history.get(history_key, [])
        steps = [point["step"] for point in points if metric_key in point]
        values = [point[metric_key] for point in points if metric_key in point]
        if not steps:
            continue
        axis.plot(steps, values, linewidth=1.8, label=experiment_name)
        plotted += 1

    if plotted == 0:
        plt.close(figure)
        raise ValueError(f"Không có dữ liệu {history_key}/{metric_key} để vẽ")

    axis.set_title(title)
    axis.set_xlabel("Step")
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
    print(f"Plotted {len(histories)} experiments from {args.runs_dir}")
    print(f"Train plot: {args.output_dir / 'train_loss.png'}")
    print(f"Validation plot: {args.output_dir / 'validation_loss.png'}")


if __name__ == "__main__":
    main()
