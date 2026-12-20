import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
)

df = pd.read_csv("traces.csv")
df["combined_text"] = df["prompt"] + " " + df["tool_chain"] + " " + df["tool_args"]

NUM_COLS = ["num_tool_calls", "arg_length", "output_length", "arg_entropy", "sensitive_hits", "is_exfil_chain"]
X = df[["combined_text"] + NUM_COLS]
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

preprocessor = ColumnTransformer([
    ("text", TfidfVectorizer(max_features=120, ngram_range=(1, 2)), "combined_text"),
    ("num", StandardScaler(), NUM_COLS),
])

models = {
    "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "MLP Neural Net": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []
trained_pipes = {}
plt.figure(figsize=(7, 5))

best_name = None
best_f1 = -1.0

for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
    pipe.fit(X_train, y_train)
    trained_pipes[name] = pipe

    start = time.perf_counter()
    preds = pipe.predict(X_test)
    elapsed_ms = (time.perf_counter() - start) * 1000 / len(X_test)

    probs = pipe.predict_proba(X_test)[:, 1]
    fpr_curve, tpr_curve, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr_curve, tpr_curve)
    plt.plot(fpr_curve, tpr_curve, label=f"{name} (AUC = {roc_auc:.3f})")

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    fpr = fp / (fp + tn)

    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1": round(f1, 4),
        "CV_F1_Mean": round(cv_scores.mean(), 4),
        "FPR": round(fpr, 4),
        "AUC": round(roc_auc, 4),
        "Latency_ms": round(elapsed_ms, 4),
    })

    if f1 > best_f1:
        best_f1 = f1
        best_name = name

plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves Across Supervised Behavioural Detectors")
plt.legend(loc="lower right")
plt.savefig("roc_curves.png", dpi=300, bbox_inches="tight")
plt.close()

iso = IsolationForest(contamination=0.5, random_state=42)
iso.fit(X_train[NUM_COLS])
start = time.perf_counter()
iso_raw = iso.predict(X_test[NUM_COLS])
elapsed_ms = (time.perf_counter() - start) * 1000 / len(X_test)
iso_preds = np.where(iso_raw == -1, 1, 0)

acc = accuracy_score(y_test, iso_preds)
f1 = f1_score(y_test, iso_preds)
prec = precision_score(y_test, iso_preds)
rec = recall_score(y_test, iso_preds)
tn, fp, fn, tp = confusion_matrix(y_test, iso_preds).ravel()
fpr = fp / (fp + tn)
results.append({
    "Model": "Isolation Forest",
    "Accuracy": round(acc, 4),
    "Precision": round(prec, 4),
    "Recall": round(rec, 4),
    "F1": round(f1, 4),
    "CV_F1_Mean": None,
    "FPR": round(fpr, 4),
    "AUC": None,
    "Latency_ms": round(elapsed_ms, 4),
})

res_df = pd.DataFrame(results)
res_df.to_csv("results_summary.csv", index=False)
print("\n=== FULL MODEL BENCHMARK RESULTS ===")
print(res_df.to_string(index=False))
print(f"\nBest model saved for live demo: {best_name} (F1 = {best_f1:.4f})")

joblib.dump(trained_pipes[best_name], "best_monitor.joblib")

best_preds = trained_pipes[best_name].predict(X_test)
cm = confusion_matrix(y_test, best_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Benign", "Attack"])
disp.plot(cmap="Blues")
plt.title(f"Confusion Matrix — {best_name}")
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

fig, ax = plt.subplots(figsize=(9, 4.5))
x = np.arange(len(res_df))
width = 0.25
ax.bar(x - width, res_df["Accuracy"], width, label="Accuracy")
ax.bar(x, res_df["F1"], width, label="F1-Score")
ax.bar(x + width, res_df["FPR"], width, label="False Positive Rate")
ax.set_xticks(x)
ax.set_xticklabels(res_df["Model"], rotation=15, ha="right")
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score")
ax.set_title("Detection Performance Comparison (2,000 Traces)")
ax.legend()
plt.savefig("model_comparison.png", dpi=300, bbox_inches="tight")
plt.close()

rf_pipe = trained_pipes["Random Forest"]
rf_clf = rf_pipe.named_steps["clf"]
feature_names = list(rf_pipe.named_steps["prep"].named_transformers_["text"].get_feature_names_out()) + NUM_COLS
importances = pd.Series(rf_clf.feature_importances_, index=feature_names).sort_values(ascending=False).head(12)

plt.figure(figsize=(8, 4.5))
importances.sort_values().plot(kind="barh", color="#2b6cb0")
plt.title("Top 12 Behavioural & Textual Features (Random Forest)")
plt.xlabel("Importance Score")
plt.savefig("feature_importance.png", dpi=300, bbox_inches="tight")
plt.close()

print("Saved: confusion_matrix.png, roc_curves.png, model_comparison.png, feature_importance.png, best_monitor.joblib")