"""Baselines : TF-IDF + ridge, longueur seule, classe majoritaire, plafond humain-humain."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline


def _clip_round(pred: np.ndarray, mx: int) -> np.ndarray:
    return np.clip(np.rint(pred), 0, mx).astype(int)


def predict_baselines(train: pd.DataFrame, test: pd.DataFrame, max_scores: dict) -> pd.DataFrame:
    """Retourne un DataFrame uid, set, baseline, score (une ligne par réponse de test et par baseline)."""
    rows = []
    for s, te in test.groupby("set"):
        tr = train[train["set"] == s]
        mx = max_scores[s]
        tfidf = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            RidgeCV(alphas=np.logspace(-2, 2, 9), cv=5),
        ).fit(tr["text"], tr["score1"])
        len_tr = tr["text"].str.split().str.len().to_numpy().reshape(-1, 1)
        len_te = te["text"].str.split().str.len().to_numpy().reshape(-1, 1)
        length = LinearRegression().fit(len_tr, tr["score1"])
        majority = int(tr["score1"].mode().iloc[0])
        preds = {
            "tfidf_ridge": _clip_round(tfidf.predict(te["text"]), mx),
            "length_only": _clip_round(length.predict(len_te), mx),
            "majority": np.full(len(te), majority),
            "human_score2": te["score2"].to_numpy(),
        }
        for name, p in preds.items():
            rows += [{"uid": u, "set": s, "baseline": name, "score": int(v)} for u, v in zip(te["uid"], p)]
    return pd.DataFrame(rows)
