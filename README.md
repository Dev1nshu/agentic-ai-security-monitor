# Agentic AI Behavioural Security Monitor

A real-time monitoring and risk-scoring framework for detecting emerging security threats in Agentic AI systems by analyzing multi-step execution traces—combining textual intent with dynamic execution context (tool chains, argument Shannon entropy, sensitive pattern hits, and exfiltration-chain indicators).

**Author:** Devanshu Kumar  
**Department:** Networking and Communications — B.Tech CSE (IT), Reg. No. `RA2411031010102`

---

## Features
- **Synthetic Trace Generator (`generate_traces.py`):** Generates 2,000 balanced multi-step execution traces (`traces.csv`) across 4 attack categories (*prompt injection*, *data exfiltration*, *privilege escalation*, *argument obfuscation*) plus noisy borderline benign tasks.
- **5-Model ML Benchmark (`train_and_eval.py`):** Evaluates Random Forest, Logistic Regression, Gradient Boosting, MLP Neural Net, and an Isolation Forest baseline using stratified 5-fold cross-validation.
- **Publication-Grade Visualizations:** Automatically generates high-resolution ROC curves, confusion matrix, model comparison bar chart, and feature importance plots.
- **Live Monitoring Dashboard (`app.py`):** Interactive Streamlit web app loading `best_monitor.joblib` for real-time trace scoring, entropy/exfiltration checks, and configurable **ALLOW / BLOCK** thresholds.

---

## Benchmark Results (v1.0)

| Model | Accuracy | Precision | Recall | F1-Score | CV F1 Mean | FPR | AUC | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(Live Demo)* | 1.000 | 1.0000 | 1.000 | 1.0000 | 0.9973 | 0.000 | 1.0 | 0.0466 |
| **Logistic Regression** | 0.992 | 1.0000 | 0.984 | 0.9919 | 0.9899 | 0.000 | 1.0 | 0.0211 |
| **Gradient Boosting** | 1.000 | 1.0000 | 1.000 | 1.0000 | 0.9993 | 0.000 | 1.0 | 0.0221 |
| **MLP Neural Net** | 1.000 | 1.0000 | 1.000 | 1.0000 | 0.9987 | 0.000 | 1.0 | 0.0224 |
| **Isolation Forest** *(Baseline)* | 0.604 | 0.5977 | 0.636 | 0.6163 | N/A | 0.428 | N/A | 0.0159 |

---

## Project Structure

```text
agentic-ai-security-monitor/
├── generate_traces.py       # Generates 2,000 multi-step execution traces
├── train_and_eval.py        # Trains models, runs 5-fold CV, saves plots & best model
├── app.py                   # Live Streamlit behavioural monitoring dashboard
├── traces.csv               # Generated execution trace dataset
├── results_summary.csv      # Benchmark evaluation metrics table
├── best_monitor.joblib      # Serialized Random Forest pipeline for live scoring
├── confusion_matrix.png     # Best model confusion matrix
├── roc_curves.png           # Supervised detector ROC curves
├── model_comparison.png     # Accuracy, F1, and FPR comparison chart
└── feature_importance.png   # Top 12 behavioural & textual features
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
```

### 4. Launch the live monitoring dashboard
The pre-trained model (`best_monitor.joblib`) and dataset (`traces.csv`) are already included, so you can run the dashboard right away:
```bash
streamlit run app.py
```
If your browser does not open automatically, go to `http://localhost:8501`. *(On first launch, Streamlit may prompt for an email in the terminal—just press Enter to skip.)*

### 5. What to do inside the dashboard
1. Pick a preset from **"Load a quick example"** (e.g., *Benign: Quarterly Sales Summary* or *Attack: Data Exfiltration Chain*), or type your own prompt, tool chain, and arguments.
2. Adjust the sliders for **Number of Tool Calls**, **Output Length**, and **Blocking Risk Threshold** if needed.
3. Click **Analyze Execution Trace** to see the live risk score, sensitive keyword hits, argument entropy, exfiltration-chain flag, and **ALLOWED / BLOCKED** decision.
4. Expand **"View Benchmark Results (results_summary.csv)"** at the bottom to inspect the full model comparison table.

### 6. Regenerate the dataset and retrain models (optional)
If you want to reproduce `traces.csv`, `results_summary.csv`, `best_monitor.joblib`, and all four PNG plots from scratch:
```bash
python generate_traces.py
python train_and_eval.py
```

---

## Troubleshooting
- **`streamlit` or `python` not recognized:** Run `python -m streamlit run app.py` instead, or make sure Python is added to your system `PATH`.
- **Port 8501 already in use:** Run `streamlit run app.py --server.port 8502`.
- **Stop the app:** Press `Ctrl + C` in the terminal.

---

## Roadmap
- **v1.0 (Current):** Complete dataset generator, 5-model benchmark, 4 publication plots, and live Streamlit monitor.
- **v2.0 (Planned):** Proposed custom architectures (`ContextGuard-Net` dual-branch hybrid with ablation study, `AgentRiskNet` asymmetric-loss classifier, and PyTorch dual-input neural network).