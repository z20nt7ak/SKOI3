import argparse
import csv
import torch
from PIL import Image
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from lab3.programm.data import CACHE, ROOT, NAMES, prepare

WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1
transform = WEIGHTS.transforms()
checkpoint = ROOT / "models" / "model.pt"

def read_image(path):
    with Image.open(path) as image:
        return transform(image.convert("RGB"))

# загружает сеть для извлечения признаков
def backbone():
    model = mobilenet_v3_small(weights=None)
    state = torch.hub.load_state_dict_from_url(WEIGHTS.url, model_dir=str(CACHE),
                                               check_hash=True, weights_only=True)
    model.load_state_dict(state)
    model.classifier = nn.Identity()
    return model.eval().requires_grad_(False)

# извлекает признаки для целой выборки
def extract(model, samples):
    with torch.no_grad():
        features = []
        for i in range(0, len(samples), 32):
            batch = torch.stack([read_image(p) for p, _ in samples[i:i+32]])
            features.append(model(batch))
        return torch.cat(features), torch.tensor([label for _, label in samples])

# оценивает ответы классификатора
def evaluate(head, x, y):
    with torch.no_grad():
        logits = head(x)
        loss = nn.functional.cross_entropy(logits, y).item()
        pred = logits.argmax(1)
        return loss, (pred == y).float().mean().item(), pred

# обучает классификатор и проверяет результат
def train():
    sets = prepare()
    checkpoint.parent.mkdir(exist_ok=True)
    model = backbone()
    x, y = extract(model, sets["train"])
    vx, vy = extract(model, sets["val"])
    head = nn.Linear(576, 2)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001)
    best = float("inf")
    with (ROOT / "tables" / "history.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"])
        for epoch in range(1, 21):
            for ids in torch.randperm(len(y)).split(32):
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(head(x[ids]), y[ids])
                loss.backward()
                optimizer.step()
            tl, ta, _ = evaluate(head, x, y)
            vl, va, _ = evaluate(head, vx, vy)
            writer.writerow([epoch, tl, ta, vl, va])
            print(f"{epoch:2} train {tl:.5f} {ta:.2%} val {vl:.5f} {va:.2%}")
            if vl < best:
                best = vl
                torch.save(head.state_dict(), checkpoint)

    head.load_state_dict(torch.load(checkpoint, weights_only=True))
    tx, ty = extract(model, sets["test"])
    loss, acc, pred = evaluate(head, tx, ty)
    matrix = torch.bincount(2*ty + pred, minlength=4).reshape(2, 2)
    print(f"Test {loss:.5f} {acc:.2%}", matrix)
    with (ROOT / "tables" / "test_predictions.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["file", "label", "prediction"])
        for (path, label), p in zip(sets["test"], pred.tolist()):
            writer.writerow([path.name, NAMES[label], NAMES[p]])
    from lab3.programm.plots import plot
    plot(ROOT, NAMES, sets["test"], pred.tolist(), matrix.numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="Путь к фотографии кошки или собаки")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    if args.image:
        head = nn.Linear(576, 2)
        head.load_state_dict(torch.load(checkpoint, weights_only=True))
        with torch.no_grad():
            prob = head(backbone()(read_image(args.image)[None])).softmax(1)[0]
        print(f"{NAMES[prob.argmax()]} ({prob.max():.1%})")
    else:
        train()
