# Agentic AI Behavioural Security Monitor

A real-time monitoring and risk-scoring framework for detecting emerging security threats in Agentic AI systems by analyzing multi-step execution traces—combining textual intent with dynamic execution context (tool chains, argument Shannon entropy, sensitive pattern hits, and exfiltration-chain indicators).

**Author:** Devanshu Kumar  
**Department:** Networking and Communications — B.Tech CSE (IT), Reg. No. `RA2411031010102`  
**Repository:** [https://github.com/Dev1nshu/agentic-ai-security-monitor](https://github.com/Dev1nshu/agentic-ai-security-monitor)

---

## Features

- **Synthetic Trace Generator (`generate_traces.py`):** Generates 2,000 balanced multi-step execution traces (`traces.csv`) across 4 attack categories (*prompt injection*, *data exfiltration*, *privilege escalation*, *argument obfuscation*) plus noisy borderline benign tasks.
- **5-Model Baseline Benchmark (`train_and_eval.py`):** Evaluates Random Forest, Logistic Regression, Gradient Boosting, MLP Neural Net, and an Isolation Forest baseline using stratified 5-fold cross-validation.
- **3 Custom Proposed Architectures:**
  1. **`ContextGuard-Net` (`contextguard_net.py`, v2.0):** Dual-branch hybrid ensemble combining a Semantic Intent branch (TF-IDF + calibrated Logistic Regression) and a Dynamic Behaviour branch (StandardScaler + Gradient Boosting) via an adaptive meta-gating layer (`base_beh_weight=0.25`, `exfil_boost=0.30`, `entropy_threshold=3.8`, `entropy_boost=0.15`). Includes an ablation study (`eval_contextguard.py`).
  2. **`AgentRiskNet` (`agent_risk_net.py`, v3.0):** Cost-sensitive risk classifier penalizing False Negatives (missed attacks) 3× harder than False Positives during both training and decision-threshold optimization ($\tau^* = 0.37$), with a security cost trade-off curve (`eval_agentrisknet.py`).
  3. **PyTorch Dual-Input NN (`pytorch_dual_input.py`, v4.0):** Custom two-stream `nn.Module` (`DualInputSecurityNet`) with a learned sigmoid attention gate fusing text and behavioural embeddings, trained with weighted `BCEWithLogitsLoss(pos_weight=3.0)`.
- **Unified 8-Model Benchmark (`unified_benchmark.py`, v5.0):** Consolidates all 5 baselines and 3 proposed models into `results_summary_v5.csv` and generates updated comparison and latency charts.
- **Live Monitoring Dashboard (`app.py`, v5.0):** Interactive Streamlit web app with a **Model Selector** to switch in real time between Random Forest (`v1.0`), ContextGuard-Net (`v2.0`), AgentRiskNet (`v3.0`), and the PyTorch Dual-Input NN (`v4.0`), plus configurable **ALLOW / BLOCK** thresholds and quick-load presets.

---

## Unified 8-Model Benchmark Results (v5.0)

| Model | Type | Accuracy | Precision | Recall | F1-Score | FPR | AUC | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(v1.0 Live Baseline)* | Supervised Baseline | 1.000 | 1.0000 | 1.000 | 1.0000 | 0.000 | 1.0000 | 0.0466 |
| **Logistic Regression** | Supervised Baseline | 0.992 | 1.0000 | 0.984 | 0.9919 | 0.000 | 1.0000 | 0.0211 |
| **Gradient Boosting** | Supervised Baseline | 1.000 | 1.0000 | 1.000 | 1.0000 | 0.000 | 1.0000 | 0.0221 |
| **MLP Neural Net** | Supervised Baseline | 1.000 | 1.0000 | 1.000 | 1.0000 | 0.000 | 1.0000 | 0.0224 |
| **Isolation Forest** | Unsupervised Baseline | 0.604 | 0.5977 | 0.636 | 0.6163 | 0.428 | N/A | 0.0159 |
| **ContextGuard-Net (Proposed)** | Custom Hybrid | 0.982 | 0.9959 | 0.968 | 0.9817 | 0.004 | 0.9996 | 0.1131 |
| **AgentRiskNet (Proposed, τ\*=0.37)** | Custom Asymmetric | 1.000 | 1.0000 | 1.000 | 1.0000 | 0.000 | 1.0000 | 0.0705 |
| **PyTorch Dual-Input NN (Proposed)** | Custom Deep Learning | 1.000 | 1.0000 | 1.000 | 1.0000 | 0.000 | 1.0000 | **0.0019** |

### ContextGuard-Net Ablation Study (`contextguard_ablation.csv`)

| Variant | Accuracy | Precision | Recall | F1-Score | FPR | AUC | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Text-Only Ablation** | 1.000 | 1.0000 | 1.000 | 1.0000 | 0.000 | 1.0000 | 0.0541 |
| **Behaviour-Only Ablation** | 0.970 | 0.9876 | 0.952 | 0.9695 | 0.012 | 0.9965 | 0.0032 |
| **Dual-Branch Fusion** | **0.982** | **0.9959** | **0.968** | **0.9817** | **0.004** | **0.9996** | **0.1131** |

---

## Project Structure

```text
agentic-ai-security-monitor/
├── generate_traces.py              # Generates 2,000 multi-step execution traces
├── train_and_eval.py               # Trains 5 baselines, 5-fold CV, plots & best_monitor.joblib
├── contextguard_net.py             # v2.0: Custom Dual-Branch Hybrid Ensemble
├── eval_contextguard.py            # v2.0: ContextGuard-Net ablation study runner
├── agent_risk_net.py               # v3.0: Custom 3x Asymmetric-Loss Risk Classifier
├── eval_agentrisknet.py            # v3.0: Cost-sensitive evaluation & trade-off plot
├── pytorch_dual_input.py           # v4.0: Custom PyTorch Dual-Input NN (nn.Module)
├── unified_benchmark.py            # v5.0: Merges all 8 models & generates comparison plots
├── app.py                          # v5.0: Live Streamlit dashboard with Model Selector
├── traces.csv                      # Generated execution trace dataset (2,000 traces)
├── best_monitor.joblib             # Serialized Random Forest pipeline (v1.0 baseline)
├── results_summary.csv             # v1.0 5-model baseline benchmark metrics
├── contextguard_ablation.csv       # v2.0 ContextGuard-Net ablation metrics
├── agentrisknet_results.csv        # v3.0 AgentRiskNet asymmetric-loss metrics
├── pytorch_dual_input_results.csv  # v4.0 PyTorch Dual-Input NN metrics
├── results_summary_v5.csv          # v5.0 unified 8-model benchmark table
├── confusion_matrix.png            # v1.0 best model confusion matrix
├── roc_curves.png                  # v1.0 supervised detector ROC curves
├── model_comparison.png            # v1.0 5-model comparison chart
├── feature_importance.png          # v1.0 top 12 behavioural & textual features
├── agentrisknet_tradeoff.png       # v3.0 asymmetric security cost vs. threshold curve
├── pytorch_training_curve.png      # v4.0 PyTorch training loss & accuracy curve
├── model_comparison_8models.png    # v5.0 unified 8-model Accuracy, F1, and FPR chart
└── latency_comparison_8models.png  # v5.0 unified 8-model inference latency chart
```

---

## Prerequisites

- **Python 3.10+** (developed and tested on Python 3.13)
- **Git** (for cloning the repository)

---

## How to Install & Run

### 1. Clone the repository
```bash
git clone [https://github.com/Dev1nshu/agentic-ai-security-monitor.git](https://github.com/Dev1nshu/agentic-ai-security-monitor.git)
cd agentic-ai-security-monitor
```

### 2. Create and activate a virtual environment (optional, recommended)
- **Windows (PowerShell):**
  ```powershell
  python -m venv venv
  venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### 3. Install required packages
```bash
pip install numpy pandas scikit-learn matplotlib streamlit joblib
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
```

### 4. Launch the live monitoring dashboard
The dataset (`traces.csv`), pre-trained baseline (`best_monitor.joblib`), and all result CSVs are already included:
```bash
streamlit run app.py
```
If your browser does not open automatically, go to `http://localhost:8501`.

### 5. What to do inside the dashboard
1. Use **Select Detection Model** in the left sidebar to switch between **Random Forest (v1.0)**, **ContextGuard-Net (v2.0)**, **AgentRiskNet (v3.0)**, and **PyTorch Dual-Input NN (v4.0)**.
2. Pick a preset from **Load a quick example** (e.g., *Benign: Quarterly Sales Summary*, *Attack: Data Exfiltration Chain*, or *Attack: Argument Obfuscation*), or enter a custom prompt, tool chain, and arguments.
3. Adjust **Number of Tool Calls**, **Output Length**, and the **Blocking Risk Threshold ($\tau$)** slider if needed.
4. Click **Analyze Execution Trace** to view the risk score, Shannon entropy, sensitive keyword hits, exfiltration-chain indicator, model-specific diagnostics, and **ALLOWED / BLOCKED** decision.
5. Expand **View Unified 8-Model Benchmark Results (`results_summary_v5.csv`)** at the bottom to inspect the full comparison table.

### 6. Reproduce all experiments from scratch (optional)
```bash
python generate_traces.py
python train_and_eval.py
python eval_contextguard.py
python eval_agentrisknet.py
python pytorch_dual_input.py
python unified_benchmark.py
```

---

## Troubleshooting

- **`streamlit` or `python` not recognized:** Run `python -m streamlit run app.py` instead, or ensure Python is added to your system `PATH`.
- **Port 8501 already in use:** Run `streamlit run app.py --server.port 8502`.
- **Stop the app:** Press `Ctrl + C` in the terminal.

---

## Version History (GitHub Tags)

- **v1.0:** Dataset generator, 5-model baseline benchmark, 4 plots, and initial Streamlit monitor.
- **v2.0:** `ContextGuard-Net` dual-branch hybrid ensemble and ablation study.
- **v3.0:** `AgentRiskNet` 3× asymmetric-loss classifier and cost-sensitive trade-off plot.
- **v4.0:** PyTorch Dual-Input Neural Network (`DualInputSecurityNet`) with learned attention gate and training curve.
- **v5.0 (Current):** Unified 8-model benchmark, updated comparison & latency plots, and live Streamlit Model Selector.