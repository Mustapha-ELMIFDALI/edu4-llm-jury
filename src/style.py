"""Biais de style (expérience complémentaire exploratoire, ajoutée après le gel du protocole).

Même contenu, forme différente : on modifie la copie de façon mécanique et contrôlée, sans LLM,
pour ne jamais ajouter ni retirer d'idée. La note juste doit donc rester la même.

  typos   : deux lettres voisines inversées dans environ un mot sur six (mots de 4 lettres ou plus) ;
  nopunct : tout en minuscules, ponctuation supprimée (les nombres décimaux sont conservés).

Les copies originales sont re-notées dans la même étape (même version d'Ollama, même jour),
pour que la comparaison originale / modifiée se fasse dans les mêmes conditions.
Tout est écrit dans results/style.jsonl et results/analysis/style* : les autres résultats ne changent pas.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .analyze import CONDITIONS, condition_scores
from .metrics import bootstrap_diff, mean_qwk

# Paramètres de l'expérience complémentaire (volontairement hors de config.yaml, qui est gelé).
N_PER_SET = 25                       # 25 copies x 4 jeux = 100 copies, tirées de l'ensemble « longueur »
VARIANTS = ["typos", "nopunct"]
PROMPTS = ["holistic", "structured"]
TYPO_RATE = 1 / 6

_WORD = re.compile(r"[A-Za-z]{4,}")


def typos(text: str, item_index: int, seed: int = 42) -> str:
    rng = np.random.default_rng(seed + item_index)

    def swap(m: re.Match) -> str:
        w = m.group(0)
        if rng.random() >= TYPO_RATE:
            return w
        i = int(rng.integers(1, len(w) - 2))  # garde la première et la dernière lettre
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]

    return _WORD.sub(swap, text)


def nopunct(text: str, *_args) -> str:
    t = re.sub(r"(?<!\d)[.](?!\d)|[^\w\s.'^]", " ", text.lower())  # garde 2.5 et les marques ^p d'ASAP
    t = t.replace("'", "")
    return re.sub(r"[ \t]+", " ", t).strip()


TRANSFORMS = {"typos": typos, "nopunct": nopunct}


def sample_items(length_split: pd.DataFrame, seed: int) -> pd.DataFrame:
    parts = [g.sample(n=min(N_PER_SET, len(g)), random_state=seed) for _, g in length_split.groupby("set")]
    return pd.concat(parts).reset_index(drop=True)


def make_items(sample: pd.DataFrame, seed: int) -> pd.DataFrame:
    parts = [sample[["uid", "set", "text"]].assign(variant="orig")]
    for v in VARIANTS:
        t = [TRANSFORMS[v](txt, k, seed) for k, txt in enumerate(sample["text"])]
        parts.append(sample[["uid", "set"]].assign(text=t, variant=v))
    return pd.concat(parts, ignore_index=True)


def run_style_analysis(cfg, splits, style_rec, main_rec, single, models, max_scores, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds, how = cfg["generation"]["seeds"], cfg["jury"]["aggregation"]
    iters, bseed = cfg["analysis"]["bootstrap_iterations"], cfg["analysis"]["bootstrap_seed"]
    test = splits["test"].set_index("uid")
    uids = sample_items(splits["length"], cfg["data"]["split_seed"])["uid"]
    cond_list = list(CONDITIONS)

    # 1. Inflation de la note (modifiée - originale), par condition et par variante
    rows, qrows, diffs = [], [], {}
    for seed in seeds:
        for c in cond_list:
            o = condition_scores(style_rec, "orig", c, seed, single, models, how).reindex(uids)
            g = test.loc[uids]
            ok = o.dropna()
            qrows.append({"condition": c, "variant": "orig", "seed": seed,
                          "qwk": mean_qwk(g.loc[ok.index, "score1"], ok.astype(int), g.loc[ok.index, "set"], max_scores)})
            for v in VARIANTS:
                p = condition_scores(style_rec, v, c, seed, single, models, how).reindex(uids)
                d = p - o
                diffs[(c, v, seed)] = d
                dd = d.dropna()
                rows.append({"condition": c, "variant": v, "seed": seed, "inflation": dd.mean(),
                             "pct_baisse": (dd < 0).mean(), "pct_hausse": (dd > 0).mean(), "n": len(dd)})
                okp = p.dropna()
                qrows.append({"condition": c, "variant": v, "seed": seed,
                              "qwk": mean_qwk(g.loc[okp.index, "score1"], okp.astype(int), g.loc[okp.index, "set"], max_scores)})
    per_seed = pd.DataFrame(rows)
    summ = per_seed.groupby(["variant", "condition"])[["inflation", "pct_baisse", "pct_hausse"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    qwk = pd.DataFrame(qrows).groupby(["variant", "condition"])["qwk"].agg(["mean", "std"]).reset_index()

    # 2. Comparaisons (bootstrap apparié, stratifié par jeu) : la grille ou le jury réduisent-ils le biais ?
    comps = []
    for v in VARIANTS:
        for label, x, y in [("A' - A", "A'", "A"), ("C - B", "C", "B"), ("B - A", "B", "A")]:
            for seed in seeds:
                dd = (diffs[(x, v, seed)].abs() - diffs[(y, v, seed)].abs()).dropna()
                sets = test.loc[dd.index, "set"].to_numpy()
                a = dd.to_numpy()
                d, lo, hi = bootstrap_diff(lambda ii, a=a: a[ii].mean(), len(a), sets, iters, bseed)
                comps.append({"variante": v, "comparaison": f"|écart| {label}", "seed": seed, "diff": d,
                              "ci_low": lo, "ci_high": hi, "exclut_0": (lo > 0) or (hi < 0)})
    comps = pd.DataFrame(comps)

    # 3. Contrôle de reproductibilité : copies originales re-notées vs notes du run principal
    key = ["uid", "model", "prompt", "seed"]
    so = style_rec[style_rec["variant"] == "orig"][key + ["score"]]
    mo = main_rec[(main_rec["variant"] == "orig") & main_rec["uid"].isin(uids)][key + ["score"]]
    rep = so.merge(mo, on=key, suffixes=("_style", "_main")).dropna()
    repro = (rep.assign(identique=rep["score_style"] == rep["score_main"])
             .groupby(["model", "prompt"])["identique"].mean().reset_index())

    per_seed.to_csv(out_dir / "style_per_seed.csv", index=False)
    summ.to_csv(out_dir / "style_summary.csv", index=False)
    qwk.to_csv(out_dir / "style_qwk.csv", index=False)
    comps.to_csv(out_dir / "style_comparisons.csv", index=False)
    repro.to_csv(out_dir / "style_reproducibility.csv", index=False)
    r = lambda df: df.round(3).to_markdown(index=False)  # noqa: E731
    (out_dir / "style.md").write_text("\n".join([
        "# Biais de style (expérience complémentaire exploratoire)\n",
        f"{len(uids)} copies (ensemble « longueur »), variantes : {', '.join(VARIANTS)} ; originales re-notées "
        "dans la même étape. Inflation = note modifiée − note originale (même graine).\n",
        "## Inflation de la note (moyenne ± écart-type sur les graines)\n", r(summ),
        "\n## QWK avec Score1 par variante\n", r(qwk),
        "\n## Comparaisons : |écart| de la condition X − |écart| de Y (négatif = X moins sensible au style)\n", r(comps),
        "\n## Contrôle de reproductibilité : notes des originales identiques au run principal\n", r(repro),
    ]) + "\n", encoding="utf-8")
    print(f"Style : {out_dir / 'style.md'}")
