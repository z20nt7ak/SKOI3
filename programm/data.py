import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
NAMES = ("Кошка", "Собака")
TRAIN_RATIO = 0.8
SEED = 42

#Распределми датасет на обучение, валидацию и тесты
def prepare():
    rng = random.Random(SEED)
    sets = {"train": [], "val": [], "test": []}
    for label, category in enumerate(("cats", "dogs")):
        images = sorted((ROOT / "dataset" / category).glob("*.jpg"))
        if len(images) < 2:
            raise ValueError(f"Недостаточно фотографий в dataset/{category}")
        rng.shuffle(images)
        train_size = int(len(images) * TRAIN_RATIO)
        for path in images[:train_size]:
            sets["train"].append((path, label))
        for path in images[train_size:]:
            sets["val"].append((path, label))
        pattern = "cat.*.jpg" if label == 0 else "dog.*.jpg"
        test_images = sorted((ROOT / "test").glob(pattern))
        if len(test_images) != 30:
            raise ValueError(f"В test ожидается 30 фотографий класса {category}")
        for path in test_images:
            sets["test"].append((path, label))
    (ROOT / "tables").mkdir(exist_ok=True)
    with (ROOT / "tables" / "split.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "file", "label"])
        for split, samples in sets.items():
            for path, label in samples:
                writer.writerow([split, path.relative_to(ROOT).as_posix(), label])

    return sets

if __name__ == "__main__":
    for split, samples in prepare().items():
        print(f"{split}: {len(samples)}")
