import time
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from contextguard_net import ContextGuardNet

df = pd.read_csv("traces.csv")
X = df.drop(columns=["trace_id", "category", "label"])
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

model = ContextGuardNet(random_state=42)
model.fit(X_train, y_train)

rows = []
for mode, label in [
    ("text_only", "ContextGuard-Net (Text-Only Ablation)"),
    ("beh_only", "ContextGuard-Net (Behaviour-Only Ablation)"),
    ("fusion", "ContextGuard-Net (Dual-Branch Fusion)"),
]:
  t0 = time.perf_counter()
  probs = model.predict_proba(X_test, mode=mode)[:, 1]
  latency_ms = (time.perf_counter() - t0) * 1000.0 / len(X_test)
  preds = (probs >= 0.5).astype(int)

  tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
  fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

  rows.append({
      "Model": label,
      "Accuracy": round(accuracy_score(y_test, preds), 4),
      "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
      "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
      "F1": round(f1_score(y_test, preds, zero_division=0), 4),
      "FPR": round(fpr, 4),
      "AUC": round(roc_auc_score(y_test, probs), 4),
      "Latency_ms": round(latency_ms, 4),
  })

results_df = pd.DataFrame(rows)
print("\n=== ContextGuard-Net Ablation Study ===")
print(results_df.to_string(index=False))
results_df.to_csv("contextguard_ablation.csv", index=False)
print("\nSaved to contextguard_ablation.csv")