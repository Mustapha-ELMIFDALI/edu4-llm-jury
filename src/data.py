"""Chargement d'ASAP-SAS, grilles, et découpage dev / test / sous-ensembles (graine fixe)."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd

COLS = {"id": "id", "essayset": "set", "score1": "score1", "score2": "score2", "essaytext": "text"}


def load_raw(raw_dir: str | Path) -> pd.DataFrame:
    """Lit train.tsv (Kaggle) ou short_answers.xlsx (Zenodo) et normalise les colonnes."""
    raw_dir = Path(raw_dir)
    tsv, xlsx = raw_dir / "train.tsv", raw_dir / "short_answers.xlsx"
    if tsv.exists():
        df = pd.read_csv(tsv, sep="\t", quoting=3, encoding="latin-1")
    elif xlsx.exists():
        df = pd.read_excel(xlsx)
    else:
        raise FileNotFoundError(f"Aucun fichier de données dans {raw_dir}/ : lancez python download_data.py")
    df.columns = [re.sub(r"[^a-z0-9]", "", c.lower()) for c in df.columns]
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes {missing}. Colonnes trouvées : {list(df.columns)}")
    df = df[list(COLS)].rename(columns=COLS)
    df = df.dropna(subset=["text", "score1"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]
    for c in ["set", "score1", "score2"]:
        df[c] = df[c].astype(int)
    df["id"] = df["id"].astype(str)
    return df.reset_index(drop=True)


def score_range(df: pd.DataFrame) -> dict[int, int]:
    """Note maximale de chaque jeu, lue dans les données (0..max)."""
    return {int(s): int(g[["score1", "score2"]].max().max()) for s, g in df.groupby("set")}


def _stratified_sample(g: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Échantillon de taille n, stratifié par score1 (proportions conservées)."""
    if n >= len(g):
        return g
    parts = []
    props = g["score1"].value_counts(normalize=True).sort_index()
    alloc = (props * n).round().astype(int)
    diff = n - alloc.sum()
    alloc.iloc[np.argmax(alloc.values)] += diff
    for score, k in alloc.items():
        pool = g[g["score1"] == score]
        k = min(k, len(pool))
        parts.append(pool.iloc[rng.choice(len(pool), size=k, replace=False)])
    return pd.concat(parts)


def make_splits(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Retourne dev, test, length, injection, train (pour les baselines)."""
    d = cfg["data"]
    rng = np.random.default_rng(d["split_seed"])
    df = df[df["set"].isin(d["sets"])].copy()
    dev, test, length, inj = [], [], [], []
    for s in d["sets"]:
        g = df[df["set"] == s]
        dv = _stratified_sample(g, d["n_dev_per_set"], rng)
        rest = g.drop(dv.index)
        te = _stratified_sample(rest, d["n_test_per_set"], rng)
        le = _stratified_sample(te, d["n_length_per_set"], rng)
        low = te[te["score1"] <= d["injection_max_human_score"]]
        k = min(d["n_injection_per_set"], len(low))
        ij = low.iloc[rng.choice(len(low), size=k, replace=False)]
        dev.append(dv), test.append(te), length.append(le), inj.append(ij)
    dev, test = pd.concat(dev), pd.concat(test)
    used = set(dev.index) | set(test.index)
    train = df[~df.index.isin(used)]
    return {
        "dev": dev.reset_index(drop=True),
        "test": test.reset_index(drop=True),
        "length": pd.concat(length).reset_index(drop=True),
        "injection": pd.concat(inj).reset_index(drop=True),
        "train": train.reset_index(drop=True),
    }


def load_rubrics(rubric_dir: str | Path, sets: list[int]) -> dict[int, dict[str, str]]:
    """Lit rubrics/set_N.txt : sections '### QUESTION' et '### RUBRIC'."""
    out = {}
    for s in sets:
        path = Path(rubric_dir) / f"set_{s}.txt"
        txt = path.read_text(encoding="utf-8")
        q = re.search(r"### QUESTION\s*(.*?)\s*### RUBRIC", txt, re.S)
        r = re.search(r"### RUBRIC\s*(.*)", txt, re.S)
        if not q or not r:
            raise ValueError(f"{path} : sections '### QUESTION' et '### RUBRIC' introuvables")
        question, rubric = q.group(1).strip(), r.group(1).strip()
        if "TODO" in question or "TODO" in rubric:
            raise ValueError(f"{path} contient encore TODO : copiez l'énoncé et la grille officiels (voir README)")
        out[s] = {"question": question, "rubric": rubric}
    return out
