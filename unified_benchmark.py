import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 1. Load all existing result CSVs
base_df = pd.read_csv("results_summary.csv")
cg_df = pd.read_csv("contextguard_ablation.csv")
ar_df = pd.read_csv("agentrisknet_results.csv")
pt_df = pd.read_csv("pytorch_dual_input_results.csv")

# 2. Pick the final proposed row from each custom model
cg_row = cg_df[cg_df["Model"].str.contains("Dual-Branch Fusion")].copy()
cg_row["Model"] = "ContextGuard-Net (Proposed)"
cg_row["Type"] = "Custom Hybrid"

ar_row = ar_df[ar_df["Model"].str.contains("Optimal")].copy()
ar_row["Model"] = "AgentRiskNet (Proposed, τ*=0.37)"
ar_row["Type"] = "Custom Asymmetric"

pt_row = pt_df.copy()
pt_row["Model"] = "PyTorch Dual-Input NN (Proposed)"
pt_row["Type"] = "Custom Deep Learning"

base_df["Type"] = np.where(
    base_df["Model"].str.contains("Isolation"),
    "Unsupervised Baseline",
    "Supervised Baseline",
)

# 3. Standardize columns and combine into 8-model benchmark
cols = ["Model", "Type", "Accuracy", "Precision", "Recall", "F1", "FPR", "AUC", "Latency_ms"]
frames = []
for df_part in [base_df, cg_row, ar_row, pt_row]:
    for c in cols:
        if c not in df_part.columns:
            df_part[c] = np.nan
    frames.append(df_part[cols])

unified_df = pd.concat(frames, ignore_index=True)

print("\n=== Unified 8-Model Benchmark (v5.0) ===")
print(unified_df.to_string(index=False))
unified_df.to_csv("results_summary_v5.csv", index=False)
print("\nSaved to results_summary_v5.csv")

# 4. Plot 1: Detection Performance Comparison (All 8 Models)
x = np.arange(len(unified_df))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 5.2), dpi=200)
ax.bar(x - width, unified_df["Accuracy"], width, label="Accuracy", color="#1f77b4")
ax.bar(x, unified_df["F1"], width, label="F1-Score", color="#ff7f0e")
ax.bar(x + width, unified_df["FPR"], width, label="False Positive Rate (FPR)", color="#2ca02c")

ax.set_ylabel("Score")
ax.set_title("Unified 8-Model Benchmark: Accuracy, F1-Score, and FPR (2,000 Traces)")
ax.set_xticks(x)
ax.set_xticklabels(unified_df["Model"], rotation=22, ha="right", fontsize=8.5)
ax.set_ylim(0, 1.12)
ax.grid(axis="y", alpha=0.25)
ax.legend(loc="upper right")
fig.tight_layout()
plt.savefig("model_comparison_8models.png", dpi=200)
plt.close()
print("Saved plot to model_comparison_8models.png")

# 5. Plot 2: Inference Latency Comparison (ms per trace)
fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=200)
colors = [
    "#7f7f7f" if "Baseline" in t else "#d62728"
    for t in unified_df["Type"]
]
bars = ax.barh(unified_df["Model"], unified_df["Latency_ms"], color=colors)
ax.set_xlabel("Average Inference Latency (ms per trace)")
ax.set_title("Inference Latency Comparison: 5 Baselines (Gray) vs. 3 Proposed Models (Red)")
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.25)

for bar, val in zip(bars, unified_df["Latency_ms"]):
    ax.text(val + 0.0015, bar.get_y() + bar.get_height() / 2, f"{val:.4f} ms",
            va="center", fontsize=8)

fig.tight_layout()
plt.savefig("latency_comparison_8models.png", dpi=200)
plt.close()
print("Saved plot to latency_comparison_8models.png")