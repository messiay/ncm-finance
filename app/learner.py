"""Online Self-Learning Feedback Engine.

Learns continuously from EVERY closed paper trade using its entry RSI, MACD, EMA trend,
ATR, Bollinger %B, Volume Z-score, NCM novelty/anomaly, and realized NET-OF-TAX return.
Updates weights online using regularized linear/logistic models (persisted to JSON/DuckDB)
and reports RSI-bucket win rates and live feature weights to the dashboard.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge, SGDClassifier

from app.technicals import rsi_bucket
from data_pipeline.schema import DEFAULT_DB_PATH, get_connection, init_db

LEARNER_STATE_PATH = Path(__file__).resolve().parent.parent / "checkpoints" / "online_learner.json"

FEATURE_NAMES: list[str] = [
    "rsi_14_norm",      # (RSI - 50) / 25
    "rsi_slope",        # 3-day RSI slope / 5
    "macd_hist_norm",   # normalized MACD histogram
    "ema_trend",        # [-1, +1]
    "bb_pct_b_centered",# BB %B - 0.5
    "vol_zscore",       # volume z-score / 3
    "atr_pct_scaled",   # ATR % * 25
    "novelty_norm",     # novelty / 100
    "anomaly_prob",     # [0, 1]
    "tech_score_norm",  # (tech_score - 50) / 50
    "direction_sign",   # +1 LONG, -1 SHORT
]


def extract_feature_vector(
    tech: dict[str, Any],
    novelty_score: float = 50.0,
    anomaly_prob: float = 0.5,
    tech_score: float = 50.0,
    direction: str = "LONG",
) -> list[float]:
    return [
        float(np.clip((float(tech.get("rsi_14", 50.0)) - 50.0) / 25.0, -2.5, 2.5)),
        float(np.clip(float(tech.get("rsi_slope", 0.0)) / 5.0, -2.5, 2.5)),
        float(np.clip(float(tech.get("macd_hist_norm", 0.0)), -3.0, 3.0)),
        float(np.clip(float(tech.get("ema_trend", 0.0)), -1.0, 1.0)),
        float(np.clip(float(tech.get("bb_pct_b", 0.5)) - 0.5, -1.0, 1.0)),
        float(np.clip(float(tech.get("vol_zscore", 0.0)) / 3.0, -2.0, 2.0)),
        float(np.clip(float(tech.get("atr_pct", 0.02)) * 25.0, 0.0, 3.0)),
        float(np.clip(float(novelty_score) / 100.0, 0.0, 1.0)),
        float(np.clip(float(anomaly_prob), 0.0, 1.0)),
        float(np.clip((float(tech_score) - 50.0) / 50.0, -1.0, 1.0)),
        1.0 if direction.upper() == "LONG" else -1.0,
    ]


# Prior weights before enough live trades exist (mild RSI mean-reversion + trend alignment)
DEFAULT_PRIOR_WEIGHTS = np.array(
    [-0.22, 0.18, 0.16, 0.24, -0.15, 0.08, -0.06, 0.15, 0.18, 0.30, 0.05],
    dtype=np.float64,
)


class OnlineTradeLearner:
    """Self-learning feedback model persisted in DuckDB + JSON checkpoint."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.weights = DEFAULT_PRIOR_WEIGHTS.copy()
        self.intercept = 0.0
        self.num_samples = 0
        self.accuracy_pct = 0.0
        self.last_updated: str | None = None
        self.load()

    def load(self) -> None:
        if LEARNER_STATE_PATH.exists():
            try:
                data = json.loads(LEARNER_STATE_PATH.read_text(encoding="utf-8"))
                w = np.asarray(data.get("weights", []), dtype=np.float64)
                if len(w) == len(FEATURE_NAMES):
                    self.weights = w
                    self.intercept = float(data.get("intercept", 0.0))
                    self.num_samples = int(data.get("num_samples", 0))
                    self.accuracy_pct = float(data.get("accuracy_pct", 0.0))
                    self.last_updated = data.get("last_updated")
            except Exception:
                pass

    def save(self) -> None:
        LEARNER_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        LEARNER_STATE_PATH.write_text(
            json.dumps(
                {
                    "weights": [round(float(x), 5) for x in self.weights],
                    "intercept": round(float(self.intercept), 5),
                    "num_samples": int(self.num_samples),
                    "accuracy_pct": round(float(self.accuracy_pct), 2),
                    "last_updated": self.last_updated,
                    "feature_names": FEATURE_NAMES,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def record_trade_outcome(
        self,
        trade_id: str,
        ticker: str,
        entry_rsi: float,
        features: list[float],
        net_return_pct: float,
        won: bool,
    ) -> dict[str, Any]:
        """Persist a closed trade outcome and immediately refit/update the online learner."""
        init_db(self.db_path)
        con = get_connection(self.db_path)
        try:
            con.execute(
                """
                INSERT OR REPLACE INTO trade_learning_memory (
                    trade_id, ticker, entry_rsi, rsi_bucket, features_json, net_return_pct, won, learned_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    trade_id,
                    ticker,
                    float(entry_rsi),
                    rsi_bucket(float(entry_rsi)),
                    json.dumps([round(float(x), 5) for x in features]),
                    float(net_return_pct),
                    bool(won),
                    datetime.now(timezone.utc),
                ],
            )
        finally:
            con.close()
        return self.refit_from_memory()

    def refit_from_memory(self) -> dict[str, Any]:
        """Fit regularized online model blended smoothly with prior weights as trades accumulate."""
        init_db(self.db_path)
        con = get_connection(self.db_path, read_only=True)
        try:
            rows = con.execute(
                "SELECT features_json, net_return_pct, won FROM trade_learning_memory ORDER BY learned_at ASC"
            ).fetchall()
        finally:
            con.close()

        n = len(rows)
        self.num_samples = n
        self.last_updated = datetime.now(timezone.utc).isoformat()

        if n < 3:
            self.weights = DEFAULT_PRIOR_WEIGHTS.copy()
            self.intercept = 0.0
            self.accuracy_pct = (
                float(np.mean([1.0 if r[2] else 0.0 for r in rows]) * 100.0) if n > 0 else 0.0
            )
            self.save()
            return self.get_summary()

        X = np.asarray([json.loads(r[0]) for r in rows], dtype=np.float64)
        y_ret = np.asarray([float(r[1]) for r in rows], dtype=np.float64)
        y_bin = np.asarray([1 if r[2] else 0 for r in rows], dtype=np.int64)

        # Ridge regression on realized net-of-tax return % (strong L2 prevents overfitting small N)
        reg = Ridge(alpha=max(2.0, 15.0 / np.sqrt(n)))
        reg.fit(X, y_ret)
        learned_w = np.clip(reg.coef_, -1.5, 1.5)

        # Also blend SGDClassifier when both win & loss classes are present
        if len(set(y_bin.tolist())) == 2 and n >= 6:
            clf = SGDClassifier(loss="log_loss", penalty="l2", alpha=0.05, max_iter=500, random_state=42)
            clf.fit(X, y_bin)
            preds = clf.predict(X)
            self.accuracy_pct = float(np.mean(preds == y_bin) * 100.0)
            clf_w = np.clip(clf.coef_[0] * 0.25, -1.5, 1.5)
            emp_w = 0.5 * learned_w + 0.5 * clf_w
        else:
            self.accuracy_pct = float(np.mean(y_bin) * 100.0)
            emp_w = learned_w

        # Smooth Bayesian-like blend: weight empirical data more as N grows (full weight by N=30)
        blend = min(0.85, n / 30.0)
        self.weights = (1.0 - blend) * DEFAULT_PRIOR_WEIGHTS + blend * emp_w
        self.intercept = float(reg.intercept_) * blend
        self.save()
        return self.get_summary()

    def score_setup(self, features: list[float]) -> dict[str, Any]:
        """Predict win probability, expected net return %, and conviction multiplier."""
        x = np.asarray(features, dtype=np.float64)
        raw = float(np.dot(self.weights, x) + self.intercept)
        win_prob = float(1.0 / (1.0 + np.exp(-np.clip(raw * 1.4, -5.0, 5.0))))
        conviction_mult = float(np.clip(0.5 + win_prob, 0.5, 1.25))
        return {
            "win_prob": round(win_prob, 3),
            "pred_edge_score": round(raw, 3),
            "conviction_mult": round(conviction_mult, 2),
            "samples_learned": self.num_samples,
        }

    def get_summary(self) -> dict[str, Any]:
        init_db(self.db_path)
        con = get_connection(self.db_path, read_only=True)
        try:
            rows = con.execute(
                "SELECT rsi_bucket, net_return_pct, won FROM trade_learning_memory"
            ).fetchall()
        finally:
            con.close()

        bucket_order = [
            "<30 (Oversold)",
            "30-45 (Weak)",
            "45-55 (Neutral)",
            "55-70 (Strong)",
            ">70 (Overbought)",
        ]
        bucket_stats = {b: {"trades": 0, "wins": 0, "avg_net_ret_pct": 0.0, "rets": []} for b in bucket_order}
        for b, ret, won in rows:
            if b not in bucket_stats:
                bucket_stats[b] = {"trades": 0, "wins": 0, "avg_net_ret_pct": 0.0, "rets": []}
            bucket_stats[b]["trades"] += 1
            if won:
                bucket_stats[b]["wins"] += 1
            bucket_stats[b]["rets"].append(float(ret))

        rsi_buckets = []
        for b in bucket_order:
            st = bucket_stats[b]
            rsi_buckets.append(
                {
                    "bucket": b,
                    "trades": st["trades"],
                    "win_rate_pct": round((st["wins"] / st["trades"] * 100.0) if st["trades"] else 0.0, 1),
                    "avg_net_ret_pct": round(float(np.mean(st["rets"])) if st["rets"] else 0.0, 2),
                }
            )

        pretty_labels = {
            "rsi_14_norm": "RSI(14) Level",
            "rsi_slope": "RSI Momentum Slope",
            "macd_hist_norm": "MACD Histogram",
            "ema_trend": "EMA 9/21/50 Trend",
            "bb_pct_b_centered": "Bollinger %B",
            "vol_zscore": "Volume Z-Score",
            "atr_pct_scaled": "ATR Volatility",
            "novelty_norm": "NCM Novelty",
            "anomaly_prob": "NCM Anomaly Prob",
            "tech_score_norm": "Tech Alignment",
            "direction_sign": "Direction Bias",
        }
        feature_weights = [
            {
                "feature": name,
                "label": pretty_labels.get(name, name),
                "weight": round(float(w), 4),
            }
            for name, w in zip(FEATURE_NAMES, self.weights)
        ]
        feature_weights.sort(key=lambda x: abs(x["weight"]), reverse=True)

        return {
            "num_samples_learned": self.num_samples,
            "accuracy_pct": round(self.accuracy_pct, 1),
            "mode": "Prior + Online Learned" if self.num_samples >= 3 else "RSI/Trend Prior (Collecting Trades)",
            "blend_empirical_pct": round(min(85.0, self.num_samples / 30.0 * 100.0), 1) if self.num_samples >= 3 else 0.0,
            "last_updated": self.last_updated,
            "feature_weights": feature_weights,
            "rsi_buckets": rsi_buckets,
        }
