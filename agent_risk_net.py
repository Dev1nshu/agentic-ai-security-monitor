import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class AgentRiskNet(BaseEstimator, ClassifierMixin):
    """
    AgentRiskNet: Custom Cost-Sensitive Risk Classifier for Agentic AI Security.
    Penalizes False Negatives (missed attacks) fn_penalty times harder than
    False Positives (false alarms) during both training and threshold selection.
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
        fn_penalty=3.0,
        fp_penalty=1.0,
        max_features=3000,
        random_state=42,
    ):
        self.text_cols = text_cols
        self.num_cols = num_cols
        self.fn_penalty = fn_penalty
        self.fp_penalty = fp_penalty
        self.max_features = max_features
        self.random_state = random_state

    def _prepare_df(self, df):
        out = df.copy()
        out["_combined_text"] = (
            out[list(self.text_cols)].fillna("").astype(str).agg(" ".join, axis=1)
        )
        for col in self.num_cols:
            out[col] = out[col].fillna(0).astype(float)
        return out

    def fit(self, X, y):
        X_prep = self._prepare_df(X)
        y = np.asarray(y)

        # Asymmetric sample weights: penalize missed attacks (y=1) fn_penalty times harder
        sample_weights = np.where(y == 1, self.fn_penalty, self.fp_penalty)

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "text",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=self.max_features,
                        sublinear_tf=True,
                    ),
                    "_combined_text",
                ),
                ("num", StandardScaler(), list(self.num_cols)),
            ]
        )

        self.pipeline_ = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

        self.pipeline_.fit(X_prep, y, clf__sample_weight=sample_weights)
        self.classes_ = np.array([0, 1])

        # Optimize decision threshold on training scores to minimize asymmetric cost
        probs = self.pipeline_.predict_proba(X_prep)[:, 1]
        best_cost = float("inf")
        best_tau = 0.5
        for tau in np.linspace(0.10, 0.90, 81):
            preds = (probs >= tau).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
            cost = self.fn_penalty * fn + self.fp_penalty * fp
            if cost < best_cost:
                best_cost = cost
                best_tau = float(tau)

        self.optimal_threshold_ = best_tau
        return self

    def predict_proba(self, X):
        X_prep = self._prepare_df(X)
        return self.pipeline_.predict_proba(X_prep)

    def predict(self, X, threshold=None):
        tau = self.optimal_threshold_ if threshold is None else threshold
        probs = self.predict_proba(X)[:, 1]
        return (probs >= tau).astype(int)