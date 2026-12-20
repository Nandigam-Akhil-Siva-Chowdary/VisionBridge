# train_model.py
# Honest evaluation: validation folds are split by recording SESSION, so near-identical
# consecutive frames never appear in both train and test. Augmentation is applied to training data only.

import os
import csv
import numpy as np
import joblib
from collections import Counter
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from features import features_from_pts, augment_pts

DATASET_FILE = "signs_dataset.csv"
MODEL_FILE = "visionbridge_model.pkl"
AUG_COPIES = 6
rng = np.random.default_rng(42)

if not os.path.exists(DATASET_FILE):
    raise FileNotFoundError(f"{DATASET_FILE} not found. Run collect_data.py first.")

labels, sessions, pts_list = [], [], []
with open(DATASET_FILE, newline="") as f:
    reader = csv.reader(f)
    next(reader, None)
    for row in reader:
        if len(row) != 65:
            continue
        try:
            p = np.array([float(v) for v in row[2:]], dtype=np.float32).reshape(21, 3)
        except ValueError:
            continue
        if np.all(np.isfinite(p)):
            labels.append(row[0].strip())
            sessions.append(row[1])
            pts_list.append(p)

y = np.array(labels)
groups = np.array(sessions)
print("Samples per class:", dict(Counter(y)))
print("Sessions per class:", {c: len(set(groups[y == c])) for c in sorted(set(y))})
if len(set(y)) < 2:
    raise ValueError("Collect at least 2 different signs.")


def build(idx, augment):
    X, Y = [], []
    for i in idx:
        X.append(features_from_pts(pts_list[i])); Y.append(y[i])
        if augment:
            for _ in range(AUG_COPIES):
                X.append(features_from_pts(augment_pts(pts_list[i], rng))); Y.append(y[i])
    return np.array(X, dtype=np.float32), np.array(Y)


def candidates():
    return {
        "SVM-RBF": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, random_state=42)),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    }


min_sessions = min(len(set(groups[y == c])) for c in set(y))
n_splits = min(5, min_sessions)
best_name, best_acc = "SVM-RBF", -1.0

if n_splits >= 2:
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    all_idx = np.arange(len(y))
    scores = {k: [] for k in candidates()}
    preds_all = {k: np.empty(len(y), dtype=object) for k in candidates()}
    for tr, te in cv.split(all_idx, y, groups):
        Xtr, ytr = build(tr, True)
        Xte, yte = build(te, False)
        for name, m in candidates().items():
            m.fit(Xtr, ytr)
            p = m.predict(Xte)
            preds_all[name][te] = p
            scores[name].append(accuracy_score(yte, p))
    for name, s in scores.items():
        print(f"{name:13s} session-held-out accuracy: {np.mean(s)*100:.2f}% (+/- {np.std(s)*100:.2f})")
    best_name = max(scores, key=lambda k: np.mean(scores[k]))
    best_acc = np.mean(scores[best_name])
    print(f"\nBest: {best_name} ({best_acc*100:.2f}%)")
    cls = sorted(set(y))
    print("\nPer-class report (best model, held-out sessions):")
    print(classification_report(y, preds_all[best_name].astype(str), zero_division=0))
    print("Confusion matrix (rows=true, cols=predicted), class order:", cls)
    print(confusion_matrix(y, preds_all[best_name].astype(str), labels=cls))
else:
    print("\nWARNING: need >= 2 recording sessions per sign for an honest validation. "
          "Press S more than once per sign (change position each time). Training anyway.")

Xall, yall = build(np.arange(len(y)), True)
final = candidates()[best_name]
final.fit(Xall, yall)
joblib.dump(final, MODEL_FILE)
print(f"\nModel ({best_name}) saved to {MODEL_FILE}")
