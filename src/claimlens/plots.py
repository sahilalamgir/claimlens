# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportAttributeAccessIssue=false
# pyright: reportMissingTypeStubs=false, reportArgumentType=false
# (scikit-learn, datasets and matplotlib ship incomplete type hints)
from pathlib import Path

import matplotlib.pyplot as plt


def plot_losses(train: list[float], validation: list[float], path: Path) -> None:
    epochs = range(1, len(train) + 1)
    best = min(range(len(validation)), key=validation.__getitem__) + 1
    figure, axes = plt.subplots(figsize=(7, 4))
    axes.plot(epochs, train, label="train")
    axes.plot(epochs, validation, label="validation")
    axes.axvline(best, color="grey", linestyle="--", label=f"best epoch ({best})")
    axes.set_xlabel("epoch")
    axes.set_ylabel("loss")
    axes.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
