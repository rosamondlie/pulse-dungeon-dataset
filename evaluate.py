"""
evaluate.py — Detailed evaluation of the gesture classifier for the paper revision.

Rebuilds the combined dataset exactly as train.py does (same sources, order,
split and Random Forest settings), keeps track of where each sample came from,
and reports:
  * the confusion matrix on the test split,
  * classification reports for all test samples, HaGRID only, and ball only,
  * a list and a montage of misclassified test images.

It does NOT overwrite model_rehab.pkl. The saved model is also scored on the
same test split, and its agreement with the retrained model is printed, so
you can see whether the rebuilt split matches the recorded run.

Usage:
    python evaluate.py               # full run (downloads HaGRID if not cached)
    python evaluate.py --custom-only # only check feature extraction of ball images
Outputs go to eval_output/.
"""

import argparse
import csv
import os

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

import train  # reuses extract_landmarks, TARGET_CLASSES, MAX_PER_CLASS

OUT_DIR = "eval_output"
LABELS = ["fist", "palm"]


def load_hagrid_with_ids():
    """Same selection logic as train.load_hagrid_dataset, plus dataset indices."""
    from datasets import load_dataset

    ds = load_dataset("cj-mills/hagrid-sample-30k-384p", split="train")
    label_names = ds.features["label"].names
    target_indices = {
        label_names.index(f"train_val_{cls}"): cls
        for cls in train.TARGET_CLASSES
        if f"train_val_{cls}" in label_names
    }
    all_labels = ds["label"]
    valid = [i for i, lbl in enumerate(all_labels) if lbl in target_indices]

    X, y, ids = [], [], []
    counts = {cls: 0 for cls in train.TARGET_CLASSES}
    for idx in valid:
        sample = ds[idx]
        cls = target_indices[sample["label"]]
        if counts[cls] >= train.MAX_PER_CLASS:
            continue
        img_rgb = np.array(sample["image"].resize((224, 224)))
        feats = train.extract_landmarks(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        if feats is None:
            continue
        X.append(feats)
        y.append(cls)
        ids.append(f"hagrid:{idx}")
        counts[cls] += 1
        if all(v >= train.MAX_PER_CLASS for v in counts.values()):
            break
    print(f"[HaGRID] {counts}")
    return np.array(X), np.array(y), ids, ds


def load_custom_with_ids(base_path="custom_dataset/"):
    """Same logic as train.load_custom_dataset (including os.listdir order)."""
    X, y, ids = [], [], []
    for cls, folder in [("fist", "bola_fist"), ("palm", "bola_palm")]:
        folder = os.path.join(base_path, folder)
        files = [f for f in os.listdir(folder)
                 if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))]
        count = 0
        for fname in files:
            path = os.path.join(folder, fname)
            img = cv2.imread(path)
            if img is None:
                continue
            feats = train.extract_landmarks(img)
            if feats is None:
                continue
            X.append(feats)
            y.append(cls)
            ids.append(f"custom:{path}")
            count += 1
        print(f"[Custom] {cls}: {count} of {len(files)} images yielded landmarks")
    return np.array(X), np.array(y), ids


def load_image(sample_id, ds):
    kind, ref = sample_id.split(":", 1)
    if kind == "hagrid":
        rgb = np.array(ds[int(ref)]["image"].resize((224, 224)))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return cv2.resize(cv2.imread(ref), (224, 224))


def save_montage(rows, ds, path, max_images=8):
    tiles = []
    for sample_id, true, pred in rows[:max_images]:
        img = load_image(sample_id, ds).copy()
        cv2.rectangle(img, (0, 0), (224, 40), (0, 0, 0), -1)
        cv2.putText(img, f"true {true} / pred {pred}", (6, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(img)
    if not tiles:
        return
    while len(tiles) % 4:
        tiles.append(np.full((224, 224, 3), 255, np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(path, grid)
    print(f"[Eval] Montage of misclassified images: {path}")


def report(name, y_true, y_pred, out):
    text = classification_report(y_true, y_pred, labels=LABELS, digits=3, zero_division=0)
    acc = float(np.mean(y_true == y_pred)) if len(y_true) else float("nan")
    block = f"== {name} (n={len(y_true)}, accuracy={acc:.4f}, errors={int(np.sum(y_true != y_pred))})\n{text}\n"
    print(block)
    out.write(block)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--custom-only", action="store_true")
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    X_c, y_c, ids_c = load_custom_with_ids()
    if args.custom_only:
        print("Recorded run (README): fist 181, palm 91.")
        return

    X_h, y_h, ids_h, ds = load_hagrid_with_ids()
    X = np.vstack([X_h, X_c])
    y = np.concatenate([y_h, y_c])
    ids = np.array(ids_h + ids_c)
    print(f"[Data] total {len(y)} (recorded run: 3377)")

    # Same call as train.py; ids are split alongside X and y.
    X_tr, X_te, y_tr, y_te, ids_tr, ids_te = train_test_split(
        X, y, ids, test_size=0.2, stratify=y, random_state=42
    )
    print(f"[Data] train {len(y_tr)}, test {len(y_te)} (recorded run: 2701 / 676)")

    clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)

    saved = joblib.load("model_rehab.pkl")
    y_saved = saved.predict(X_te)
    agreement = float(np.mean(y_saved == y_pred))

    src = np.array([i.split(":", 1)[0] for i in ids_te])
    with open(os.path.join(OUT_DIR, "report.txt"), "w") as out:
        out.write(f"Rebuilt dataset: {len(y)} samples; train {len(y_tr)}, test {len(y_te)}\n")
        out.write(f"Agreement between retrained and saved model on test split: {agreement:.4f}\n\n")
        cm = confusion_matrix(y_te, y_pred, labels=LABELS)
        cm_text = ("Confusion matrix (rows = actual, cols = predicted; order fist, palm)\n"
                   f"{cm}\n\n")
        print(cm_text)
        out.write(cm_text)
        report("All test samples (retrained model)", y_te, y_pred, out)
        report("HaGRID test samples", y_te[src == "hagrid"], y_pred[src == "hagrid"], out)
        report("Ball-interaction test samples", y_te[src == "custom"], y_pred[src == "custom"], out)
        report("All test samples (saved model_rehab.pkl)", y_te, y_saved, out)
    print(f"[Eval] Agreement retrained vs saved model: {agreement:.4f}")

    wrong = [(i, t, p) for i, t, p in zip(ids_te, y_te, y_pred) if t != p]
    with open(os.path.join(OUT_DIR, "misclassified.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "true", "predicted"])
        w.writerows(wrong)
    save_montage(wrong, ds, os.path.join(OUT_DIR, "misclassified.png"))
    print(f"[Eval] Results written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
