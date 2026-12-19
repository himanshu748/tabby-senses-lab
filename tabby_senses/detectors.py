"""Fault detectors that score one (arm, joint) row per call.

All detectors share one interface: ``fit(X, y)`` on logged rows, then
``predict_proba(X)`` returns the probability that each row's primary encoder is
faulty.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .features import FEATURES, JOINT_COL


class ResidualThreshold:
    """The classic check: alarm when primary and backup disagree too much.

    Two thresholds, tuned on the training rows for the best F1:
    the mean residual over 0.5 s, and the largest single-sample jump in the
    primary reading (catches noise bursts). Stuck sensors show up as residual
    once the arm moves.
    """

    name = "threshold"

    def __init__(self) -> None:
        self.t_res = np.inf
        self.t_jump = np.inf

    def _score(self, X: np.ndarray, t_res: float, t_jump: float) -> np.ndarray:
        res = np.abs(X[:, FEATURES.index("res_long")])
        jump = X[:, FEATURES.index("p_jump")]
        return (res > t_res) | (jump > t_jump)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ResidualThreshold":
        res = np.abs(X[:, FEATURES.index("res_long")])
        jump = X[:, FEATURES.index("p_jump")]
        cand_res = np.quantile(res, np.linspace(0.5, 0.999, 60))
        cand_jump = np.quantile(jump, np.linspace(0.5, 0.999, 40))
        best = (-1.0, np.inf, np.inf)
        for tr in cand_res:
            for tj in cand_jump:
                pred = self._score(X, tr, tj)
                tp = np.sum(pred & (y == 1))
                fp = np.sum(pred & (y == 0))
                fn = np.sum(~pred & (y == 1))
                f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                if f1 > best[0]:
                    best = (f1, tr, tj)
        _, self.t_res, self.t_jump = best
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._score(X, self.t_res, self.t_jump).astype(float)


class LightGBMDetector:
    name = "lightgbm"

    def __init__(self, seed: int = 0) -> None:
        import lightgbm as lgb

        self.model = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LightGBMDetector":
        self.model.fit(X, y, categorical_feature=[JOINT_COL])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


@dataclass
class UsageLog:
    path: Path | None = None
    calls: int = 0
    rows: int = 0
    seconds: float = 0.0
    events: list = field(default_factory=list)

    def add(self, **kw) -> None:
        self.events.append(kw)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(kw) + "\n")


class TabPFNAPIDetector:
    """TabPFN through the Prior Labs API (tabpfn-client).

    The context (training rows) is uploaded once with ``fit_mode="fit_with_cache"``,
    so each control tick only sends that tick's rows.
    """

    name = "tabpfn"

    def __init__(self, usage_path: Path | None = None, n_estimators: int | None = None) -> None:
        import tabpfn_client

        token = os.environ.get("TABPFN_TOKEN")
        if not token:
            raise RuntimeError("TABPFN_TOKEN is not set")
        tabpfn_client.set_access_token(token)
        kw = {"fit_mode": "fit_with_cache"}
        if n_estimators is not None:
            kw["n_estimators"] = n_estimators
        self.model = tabpfn_client.TabPFNClassifier(
            categorical_features_indices=[JOINT_COL], **kw
        )
        self.usage = UsageLog(usage_path)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabPFNAPIDetector":
        t0 = time.time()
        self.model.fit(X, y)
        self.usage.add(op="fit", rows=int(len(X)), cols=int(X.shape[1]), seconds=round(time.time() - t0, 3))
        return self

    MIN_INTERVAL_S = 1.1  # the API allows 60 predict requests per minute
    MAX_TRIES = 6

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        wait = self.MIN_INTERVAL_S - (time.time() - getattr(self, "_last_call", 0.0))
        if wait > 0:
            time.sleep(wait)
        t0 = time.time()
        for attempt in range(self.MAX_TRIES):
            try:
                p = self.model.predict_proba(X)[:, 1]
                break
            except RuntimeError as e:  # rate limit or a transient server error
                msg = str(e)
                if attempt == self.MAX_TRIES - 1 or not re.search(r"HTTP (429|5\d\d)", msg):
                    raise
                m = re.search(r"Retry in (\d+)s", msg)
                pause = int(m.group(1)) + 1 if m else 5 * (attempt + 1)
                self.usage.add(op="retry", attempt=attempt + 1, pause_s=pause, error=msg[:120])
                time.sleep(pause)
        self._last_call = time.time()
        dt = self._last_call - t0
        self.usage.calls += 1
        self.usage.rows += len(X)
        self.usage.seconds += dt
        self.usage.add(op="predict", rows=int(len(X)), seconds=round(dt, 3))
        return p


class TabPFNLocalDetector:
    """TabPFN with local weights (needs the gated HF weights and HF_TOKEN)."""

    name = "tabpfn-local"

    def __init__(self, device: str = "auto") -> None:
        from tabpfn import TabPFNClassifier

        self.model = TabPFNClassifier(device=device, categorical_features_indices=[JOINT_COL])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabPFNLocalDetector":
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


class Replay:
    """Replay binary fault flags from a simulation (no API calls).

    Used to re-render videos and re-check numbers from the recorded switch decisions.
    """

    def __init__(self, probs: list[np.ndarray], name: str = "tabpfn") -> None:
        self.probs = list(probs)
        self.i = 0
        self.name = name

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = self.probs[self.i]
        self.i += 1
        if len(p) != len(X):
            raise ValueError("replay log does not match this run")
        return p


def context_sample(X: np.ndarray, y: np.ndarray, n: int, seed: int = 0, pos_frac: float = 0.4):
    """Pick n context rows, with about pos_frac faulty rows, stratified by joint."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n_pos = min(len(pos), int(round(n * pos_frac)))
    n_neg = min(len(neg), n - n_pos)
    idx = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)])
    rng.shuffle(idx)
    return X[idx], y[idx]
