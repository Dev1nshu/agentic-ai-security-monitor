import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class ContextGuardNet(BaseEstimator, ClassifierMixin):
    """
    ContextGuard-Net: Dual-Branch Hybrid Ensemble for Agentic AI Security Monitoring.
    - Branch 1 (Semantic Intent): TF-IDF + Calibrated Logistic Regression
    - Branch 2 (Dynamic Behaviour): StandardScaler + Gradient Boosting
    - Fusion Layer: Adaptive Meta-Gating based on exfiltration chain & argument entropy
    """

    def __init__(
        self,
        text_cols=("prompt", "tool_chain", "tool_args"),
        num_cols=(
            "num_tool_calls",
            "arg_length",
            "output_length",
            "arg_entropy",
            "sensitive_hits",
            "is_exfil_chain",
        ),
        base_beh_weight=0.25,
        exfil_boost=0.30,
        entropy_threshold=3.8,
        entropy_boost=0.15,
        max_features=3000,
        random_state=42,
    ):
        self.text_cols = text_cols
        self.num_cols = num_cols
        self.base_beh_weight = base_beh_weight
        self.exfil_boost = exfil_boost
        self.entropy_threshold = entropy_threshold
        self.entropy_boost = entropy_boost
        self.max_features = max_features
        self.random_state = random_state

    def _combine_text(self, df):
        return (
            df[list(self.text_cols)]
            .fillna("")
            .astype(str)
            .agg(" ".join, axis=1)
        )

    def _get_num(self, df):
        return df[list(self.num_cols)].fillna(0).astype(float).values

    def fit(self, X, y):
        X_text = self._combine_text(X)
        X_num = self._get_num(X)

        # Branch 1: Semantic Intent
        self.text_branch_ = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=self.max_features,
                sublinear_tf=True,
            )),
            ("clf", CalibratedClassifierCV(
                LogisticRegression(max_iter=1000, random_state=self.random_state),
                cv=3,
            )),
        ])
        self.text_branch_.fit(X_text, y)

        # Branch 2: Dynamic Behaviour
        self.beh_branch_ = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(random_state=self.random_state)),
        ])
        self.beh_branch_.fit(X_num, y)

        self.classes_ = np.array([0, 1])
        return self

    def _compute_gate_weights(self, X):
        alpha = np.full(len(X), self.base_beh_weight, dtype=float)

        if "is_exfil_chain" in X.columns:
            exfil_flag = X["is_exfil_chain"].fillna(0).astype(float).values > 0
            alpha = np.where(exfil_flag, alpha + self.exfil_boost, alpha)

        if "arg_entropy" in X.columns:
            high_entropy = X["arg_entropy"].fillna(0).astype(float).values > self.entropy_threshold
            alpha = np.where(high_entropy, alpha + self.entropy_boost, alpha)

        return np.clip(alpha, 0.1, 0.9)

    def predict_proba(self, X, mode="fusion"):
        """
        mode:
          - 'fusion': Dual-Branch Adaptive Meta-Gating (full ContextGuard-Net)
          - 'text_only': Ablation — Semantic Intent Branch only
          - 'beh_only': Ablation — Dynamic Behaviour Branch only
        """
        if mode == "text_only":
            return self.text_branch_.predict_proba(self._combine_text(X))
        if mode == "beh_only":
            return self.beh_branch_.predict_proba(self._get_num(X))

        p_text = self.text_branch_.predict_proba(self._combine_text(X))[:, 1]
        p_beh = self.beh_branch_.predict_proba(self._get_num(X))[:, 1]
        alpha = self._compute_gate_weights(X)

        p_final = (1.0 - alpha) * p_text + alpha * p_beh
        p_final = np.clip(p_final, 0.0, 1.0)
        return np.column_stack([1.0 - p_final, p_final])

    def predict(self, X, threshold=0.5, mode="fusion"):
        probs = self.predict_proba(X, mode=mode)[:, 1]
        return (probs >= threshold).astype(int)