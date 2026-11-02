"""Train 5 image classifiers on the fixed train/test split.

Every model starts from ImageNet weights with a new 4-class head.
Each model is trained once per seed and tested after the last epoch.
Results are saved as CSV files.

Run: python classifier_models_source_grouped.py
"""

import csv
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

# ---------- settings ----------
SEEDS = [42, 43, 44]
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.0001
NUM_WORKERS = 20

MODEL_NAMES = ["ResNet-50", "EfficientNet-B0", "EfficientNet-V2-S", "ViT-B/16", "Swin-T"]

# ---------- paths ----------
root = Path(__file__).resolve().parent.parent
split_dir = root / "annotations" / "verified_source_grouped"
images_dir = root / "images"
results_dir = root / "results" / "verified_grouped"

# ---------- labels ----------
LABELS = {
    "Beam flexure near joint (B failure)": 0,
    "Beam flexure & Joint shear (BJ failure)": 1,
    "Joint shear (J failure)": 2,
    None: 3,  # no visible failure
}
NUM_CLASSES = 4
CLASS_IDS = list(range(NUM_CLASSES))

device = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- data ----------
def load_samples(json_path):
    """Return a list of (sample_id, label) pairs from a split json file."""
    with open(json_path, encoding="utf-8-sig") as f:
        records = json.load(f)
    return [(r["sample_id"], LABELS[r["damage_location"]]) for r in records]


def find_image(sample_id):
    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".PNG"]:
        path = images_dir / f"{sample_id}{ext}"
        if path.is_file():
            return path
    raise FileNotFoundError(f"No image found for {sample_id}")


class DamageDataset(Dataset):
    def __init__(self, samples, transform):
        self.items = [(find_image(sample_id), label) for sample_id, label in samples]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ---------- models ----------
def make_model(name):
    """Load a pretrained model and swap the last layer for a 4-class one."""
    if name == "ResNet-50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    elif name == "EfficientNet-B0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)

    elif name == "EfficientNet-V2-S":
        model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)

    elif name == "ViT-B/16":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        model.heads.head = nn.Linear(model.heads.head.in_features, NUM_CLASSES)

    elif name == "Swin-T":
        model = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1)
        model.head = nn.Linear(model.head.in_features, NUM_CLASSES)

    else:
        raise ValueError(f"Unknown model: {name}")

    return model.to(device)


# ---------- training / testing ----------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train(model, loader, class_weights, desc):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    model.train()
    for epoch in tqdm(range(EPOCHS), desc=desc):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()


def test(model, loader):
    """Return accuracy (%), macro F1 (%) and macro AUC (0-1)."""
    model.eval()
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            all_probs.append(torch.softmax(outputs, dim=1).cpu().numpy())
            all_labels.append(labels.numpy())

    labels = np.concatenate(all_labels)
    probs = np.concatenate(all_probs)
    preds = probs.argmax(axis=1)

    accuracy = accuracy_score(labels, preds) * 100
    macro_f1 = f1_score(labels, preds, labels=CLASS_IDS, average="macro", zero_division=0) * 100

    try:
        macro_auc = roc_auc_score(labels, probs, multi_class="ovr", average="macro", labels=CLASS_IDS)
    except ValueError:  # happens if a class is missing from the test set
        macro_auc = float("nan")

    return accuracy, macro_f1, macro_auc


def run_one(model_name, seed, train_data, test_data, class_weights):
    set_seed(seed)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    model = make_model(model_name)
    train(model, train_loader, class_weights, desc=f"{model_name} seed={seed}")
    accuracy, macro_f1, macro_auc = test(model, test_loader)

    print(f"{model_name} seed={seed}: acc {accuracy:.2f}% | F1 {macro_f1:.2f}% | AUC {macro_auc:.4f}")
    torch.cuda.empty_cache()

    return {
        "model": model_name,
        "seed": seed,
        "accuracy_percent": accuracy,
        "macro_f1_percent": macro_f1,
        "macro_auc_ovr": macro_auc,
    }


# ---------- results ----------
METRICS = ["accuracy_percent", "macro_f1_percent", "macro_auc_ovr"]


def summarize(results):
    """Mean and sample std (ddof=1) over seeds for each model."""
    summary = []
    for name in MODEL_NAMES:
        runs = [r for r in results if r["model"] == name]
        row = {"model": name, "n_runs": len(runs)}
        for metric in METRICS:
            values = [r[metric] for r in runs if not np.isnan(r[metric])]
            row[f"{metric}_mean"] = np.mean(values)
            row[f"{metric}_std"] = np.std(values, ddof=1) if len(values) > 1 else float("nan")
        summary.append(row)
    return summary


def save_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ---------- main ----------
def main():
    train_samples = load_samples(split_dir / "train.json")
    test_samples = load_samples(split_dir / "test.json")
    train_data = DamageDataset(train_samples, transform)
    test_data = DamageDataset(test_samples, transform)
    print(f"Device: {device} | train: {len(train_data)} | test: {len(test_data)}")

    # balanced class weights, computed from the training labels only
    train_labels = [label for _, label in train_samples]
    weights = compute_class_weight("balanced", classes=np.array(CLASS_IDS), y=train_labels)
    class_weights = torch.tensor(weights, dtype=torch.float, device=device)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = results_dir / f"classifier_models_source_grouped_{timestamp}"
    out_dir.mkdir(parents=True)

    results = []
    for model_name in MODEL_NAMES:
        for seed in SEEDS:
            results.append(run_one(model_name, seed, train_data, test_data, class_weights))
            save_csv(out_dir / "test_results.csv", results)  # saved after every run

    summary = summarize(results)
    save_csv(out_dir / "test_summary.csv", summary)

    print("\nMean +/- std over seeds")
    for row in summary:
        print(
            f"{row['model']:<18}"
            f" acc {row['accuracy_percent_mean']:.2f} +/- {row['accuracy_percent_std']:.2f}"
            f" | F1 {row['macro_f1_percent_mean']:.2f} +/- {row['macro_f1_percent_std']:.2f}"
            f" | AUC {row['macro_auc_ovr_mean']:.4f} +/- {row['macro_auc_ovr_std']:.4f}"
        )
    print(f"\nSaved to: {out_dir}")


if __name__ == "__main__":
    main()
