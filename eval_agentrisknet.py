import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from agent_risk_net import AgentRiskNet

FN_PENALTY = 3.0
FP_PENALTY = 1.0

df = pd.read_csv("traces.csv")
X = df.drop(columns=["trace_id", "category", "label"])
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

model = AgentRiskNet(fn_penalty=FN_PENALTY, fp_penalty=FP_PENALTY, random_state=42)
model.fit(X_train, y_train)

t0 = time.perf_counter()
probs = model.predict_proba(X_test)[:, 1]
latency_ms = (time.perf_counter() - t0) * 1000.0 / len(X_test)

rows = []
for name, tau in [
    ("AgentRiskNet (Default τ=0.50)", 0.50),
    (f"AgentRiskNet (Optimal τ={model.optimal_threshold_:.2f})", model.optimal_threshold_),
]:
    preds = (probs >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    cost = FN_PENALTY * fn + FP_PENALTY * fp

    rows.append({
        "Model": name,
        "Threshold": round(tau, 2),
        "Accuracy": round(accuracy_score(y_test, preds), 4),
        "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
        "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
        "F1": round(f1_score(y_test, preds, zero_division=0), 4),
        "FPR": round(fpr, 4),
        "FNR": round(fnr, 4),
        "FN_Count": int(fn),
        "FP_Count": int(fp),
        "Security_Cost": int(cost),
        "AUC": round(roc_auc_score(y_test, probs), 4),
        "Latency_ms": round(latency_ms, 4),
    })

results_df = pd.DataFrame(rows)
print("\n=== AgentRiskNet Asymmetric-Loss Evaluation (3x FN Penalty) ===")
print(results_df.to_string(index=False))
results_df.to_csv("agentrisknet_results.csv", index=False)
print("\nSaved to agentrisknet_results.csv")

# Generate Cost-Sensitive Threshold Trade-off Chart
taus = np.linspace(0.05, 0.95, 91)
costs, fprs, fnrs = [], [], []
for tau in taus:
    preds = (probs >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    costs.append(FN_PENALTY * fn + FP_PENALTY * fp)
    fprs.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
    fnrs.append(fn / (fn + tp) if (fn + tp) > 0 else 0.0)

fig, ax1 = plt.subplots(figsize=(8, 4.8), dpi=200)
ax1.plot(taus, costs, color="#d62728", linewidth=2.2, label="Total Security Cost (3·FN + 1·FP)")
ax1.axvline(model.optimal_threshold_, color="#2ca02c", linestyle="--", linewidth=1.6,
            label=f"Optimal τ* = {model.optimal_threshold_:.2f}")
ax1.axvline(0.50, color="gray", linestyle=":", linewidth=1.3, label="Default τ = 0.50")
ax1.set_xlabel("Decision Threshold (τ)")
ax1.set_ylabel("Total Asymmetric Security Cost", color="#d62728")
ax1.tick_params(axis="y", labelcolor="#d62728")
ax1.grid(alpha=0.25)

ax2 = ax1.twinx()
ax2.plot(taus, fprs, color="#1f77b4", linestyle="-.", linewidth=1.6, label="FPR (False Alarms)")
ax2.plot(taus, fnrs, color="#ff7f0e", linestyle="--", linewidth=1.6, label="FNR (Missed Attacks)")
ax2.set_ylabel("Error Rate (FPR / FNR)", color="#1f77b4")
ax2.tick_params(axis="y", labelcolor="#1f77b4")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center", fontsize=8, ncol=2)

plt.title("AgentRiskNet: Asymmetric Cost vs. Decision Threshold Trade-Off")
plt.tight_layout()
plt.savefig("agentrisknet_tradeoff.png", dpi=200)
plt.close()
print("Saved plot to agentrisknet_tradeoff.png")