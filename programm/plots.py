import matplotlib
import numpy as np
from PIL import Image, ImageOps

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training(root):
    (root / "figures").mkdir(exist_ok=True)
    epochs, train_loss, train_accuracy, val_loss, val_accuracy = np.loadtxt(
        root / "tables" / "history.csv", delimiter=",", skiprows=1, unpack=True, ndmin=2
    )
    fig, (loss_ax, accuracy_ax) = plt.subplots(
        1, 2, figsize=(10, 4), layout="constrained"
    )

    loss_ax.plot(epochs, train_loss, label="Обучение")
    loss_ax.plot(epochs, val_loss, label="Валидация")
    loss_ax.set_title("Перекрёстная энтропия")

    accuracy_ax.plot(epochs, train_accuracy * 100, label="Обучение")
    accuracy_ax.plot(epochs, val_accuracy * 100, label="Валидация")
    accuracy_ax.set_title("Точность, %")

    best_epoch = epochs[val_loss.argmin()]
    for ax in (loss_ax, accuracy_ax):
        ax.axvline(best_epoch, color="gray", linestyle=":")
        ax.set_xlabel("Эпоха")
        ax.grid(alpha=0.2)
        ax.legend()

    fig.savefig(root / "figures" / "training.png", dpi=150)
    plt.close(fig)


def plot_results(root, names, samples, pred, matrix):
    (root / "figures").mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(9, 5), layout="constrained")
    for i, name in enumerate(names):
        ids = [k for k, (_, label) in enumerate(samples) if label == i]
        ids.sort(key=lambda k: pred[k] == i)
        for j, k in enumerate(ids[:4]):
            ax = axes[i, j]
            with Image.open(samples[k][0]) as image:
                ax.imshow(ImageOps.fit(image, (224, 224)))
            ax.set(xticks=[], yticks=[])
            if j == 0:
                ax.set_ylabel(name)
            ax.set_title(names[pred[k]], color="black" if pred[k] == i else "crimson")
    fig.savefig(root / "figures" / "test_examples.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=range(2), yticks=range(2), xticklabels=names, yticklabels=names,
           ylabel="Истинный класс", xlabel="Прогноз", title="Тестовая выборка")
    for (i, j), n in np.ndenumerate(matrix):
        ax.text(j, i, str(n), ha="center", va="center",
                color="white" if n > matrix.max()/2 else "black")
    fig.savefig(root / "figures" / "results.png", dpi=150)
    plt.close(fig)


def plot(root, names, samples, pred, matrix):
    plot_training(root)
    plot_results(root, names, samples, pred, matrix)
