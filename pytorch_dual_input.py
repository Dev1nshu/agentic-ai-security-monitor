import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

TEXT_COLS = ["prompt", "tool_chain", "tool_args"]
NUM_COLS = [
    "num_tool_calls",
    "arg_length",
    "output_length",
    "arg_entropy",
    "sensitive_hits",
    "is_exfil_chain",
]


class DualInputSecurityNet(nn.Module):
    """
    Custom PyTorch Dual-Input Neural Network with Learned Attention Gating.
    - Text Stream: TF-IDF features -> Linear -> ReLU -> Dropout -> Linear(32)
    - Behaviour Stream: 6 execution-context metrics -> Linear -> ReLU -> Linear(32)
    - Fusion: Learned sigmoid gate g in [0, 1] combining both 32-d embeddings
    """

    def __init__(self, text_dim, num_dim=6, hidden_dim=32):
        super().__init__()
        self.text_net = nn.Sequential(
            nn.Linear(text_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, hidden_dim),
            nn.ReLU(),
        )
        self.beh_net = nn.Sequential(
            nn.Linear(num_dim, 32),
            nn.ReLU(),
            nn.Linear(32, hidden_dim),
            nn.ReLU(),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x_text, x_num):
        h_text = self.text_net(x_text)
        h_beh = self.beh_net(x_num)
        g = self.gate(torch.cat([h_text, h_beh], dim=1))
        h_fused = g * h_text + (1.0 - g) * h_beh
        return self.head(h_fused).squeeze(1)


def main():
    df = pd.read_csv("traces.csv")
    text_series = df[TEXT_COLS].fillna("").astype(str).agg(" ".join, axis=1)
    X_num_raw = df[NUM_COLS].fillna(0).astype(float).values
    y = df["label"].values.astype(np.float32)

    idx_train, idx_test = train_test_split(
        np.arange(len(df)), test_size=0.25, stratify=y, random_state=SEED
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)
    X_text_train = vectorizer.fit_transform(text_series.iloc[idx_train]).toarray().astype(np.float32)
    X_text_test = vectorizer.transform(text_series.iloc[idx_test]).toarray().astype(np.float32)

    scaler = StandardScaler()
    X_num_train = scaler.fit_transform(X_num_raw[idx_train]).astype(np.float32)
    X_num_test = scaler.transform(X_num_raw[idx_test]).astype(np.float32)

    y_train, y_test = y[idx_train], y[idx_test]

    train_ds = TensorDataset(
        torch.tensor(X_text_train),
        torch.tensor(X_num_train),
        torch.tensor(y_train),
    )
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    device = torch.device("cpu")
    model = DualInputSecurityNet(text_dim=X_text_train.shape[1], num_dim=len(NUM_COLS)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.0], device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 15
    epoch_losses, epoch_accs = [], []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bt, bn, by in train_loader:
            optimizer.zero_grad()
            logits = model(bt, bn)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(by)

        avg_loss = running_loss / len(train_ds)
        model.eval()
        with torch.no_grad():
            tr_logits = model(torch.tensor(X_text_train), torch.tensor(X_num_train))
            tr_preds = (torch.sigmoid(tr_logits).numpy() >= 0.5).astype(int)
            tr_acc = accuracy_score(y_train, tr_preds)

        epoch_losses.append(avg_loss)
        epoch_accs.append(tr_acc)
        print(f"Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f} | Train Acc: {tr_acc:.4f}")

    # Evaluate on test set
    model.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        test_logits = model(torch.tensor(X_text_test), torch.tensor(X_num_test))
        probs = torch.sigmoid(test_logits).numpy()
        latency_ms = (time.perf_counter() - t0) * 1000.0 / len(y_test)

    preds = (probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    results = pd.DataFrame([{
        "Model": "PyTorch Dual-Input NN (Learned Gate)",
        "Accuracy": round(accuracy_score(y_test, preds), 4),
        "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
        "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
        "F1": round(f1_score(y_test, preds, zero_division=0), 4),
        "FPR": round(fpr, 4),
        "AUC": round(roc_auc_score(y_test, probs), 4),
        "Latency_ms": round(latency_ms, 4),
    }])
    print("\n=== PyTorch Dual-Input Neural Network Evaluation ===")
    print(results.to_string(index=False))
    results.to_csv("pytorch_dual_input_results.csv", index=False)
    print("\nSaved to pytorch_dual_input_results.csv")

    # Save training curve plot
    fig, ax1 = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    ep_range = range(1, epochs + 1)
    ax1.plot(ep_range, epoch_losses, color="#d62728", marker="o", label="Weighted BCE Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Loss", color="#d62728")
    ax1.tick_params(axis="y", labelcolor="#d62728")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(ep_range, epoch_accs, color="#1f77b4", marker="s", linestyle="--", label="Train Accuracy")
    ax2.set_ylabel("Training Accuracy", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")

    plt.title("PyTorch Dual-Input NN: Training Loss & Accuracy Curve")
    fig.tight_layout()
    plt.savefig("pytorch_training_curve.png", dpi=200)
    plt.close()
    print("Saved plot to pytorch_training_curve.png")


if __name__ == "__main__":
    main()