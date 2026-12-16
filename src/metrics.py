"""QWK, MAE, Spearman et bootstrap apparié (stratifié par jeu de questions)."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def qwk(a: np.ndarray, b: np.ndarray, mx: int) -> float:
    """Quadratic Weighted Kappa entre deux vecteurs d'entiers sur 0..mx."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    n = mx + 1
    if len(a) == 0:
        return float("nan")
    o = np.zeros((n, n))
    np.add.at(o, (a, b), 1)
    w = (np.subtract.outer(np.arange(n), np.arange(n)) ** 2) / (n - 1) ** 2
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    denom = (w * e).sum()
    return 1.0 if denom == 0 else 1 - (w * o).sum() / denom


def mean_qwk(gold, pred, sets, max_scores: dict) -> float:
    """QWK par jeu puis moyenne sur les jeux (pratique standard ASAP)."""
    gold, pred, sets = map(np.asarray, (gold, pred, sets))
    vals = [qwk(gold[sets == s], pred[sets == s], max_scores[int(s)]) for s in np.unique(sets)]
    return float(np.nanmean(vals))


def mae(gold, pred) -> float:
    return float(np.mean(np.abs(np.asarray(gold) - np.asarray(pred))))


def spearman(gold, pred) -> float:
    return float(spearmanr(gold, pred).statistic)


def bootstrap_diff(stat_fn, n_items: int, strata: np.ndarray, iters: int, seed: int) -> tuple[float, float, float]:
    """IC 95 % de stat_fn(idx) par bootstrap apparié, rééchantillonnage dans chaque strate (jeu)."""
    rng = np.random.default_rng(seed)
    point = stat_fn(np.arange(n_items))
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    vals = []
    for _ in range(iters):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        vals.append(stat_fn(idx))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(point), float(lo), float(hi)
