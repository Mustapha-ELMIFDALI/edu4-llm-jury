"""Analyse : conditions A/A'/B/C, baselines, tests bootstrap, longueur, injection, ablations, erreurs, figures."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .metrics import bootstrap_diff, mae, mean_qwk, spearman  # noqa: E402

CONDITIONS = {  # nom : (type, prompt)
    "A": ("single", "holistic"),
    "A'": ("single", "structured"),
    "B": ("jury", "holistic"),
    "C": ("jury", "structured"),
}


def aggregate(mat: pd.DataFrame, how: str) -> pd.Series:
    """Agrège les colonnes (juges) ligne par ligne ; ignore les notes manquantes."""
    if how == "median":
        v = mat.median(axis=1, skipna=True)
    elif how == "mean_round":
        v = mat.mean(axis=1, skipna=True)
    else:
        raise ValueError(how)
    return np.floor(v + 0.5)


def scores_table(rec: pd.DataFrame, variant: str, prompt: str, seed: int) -> pd.DataFrame:
    """uid x modèle pour une variante, un prompt et une graine."""
    sub = rec[(rec["variant"] == variant) & (rec["prompt"] == prompt) & (rec["seed"] == seed)]
    return sub.pivot_table(index="uid", columns="model", values="score", aggfunc="first")


def condition_scores(rec, variant, cond, seed, single, models, how="median") -> pd.Series:
    kind, prompt = CONDITIONS[cond] if cond in CONDITIONS else cond
    tab = scores_table(rec, variant, prompt, seed).reindex(columns=models)
    return tab[single] if kind == "single" else aggregate(tab, how)


def select_single_model(dev_rec: pd.DataFrame, dev: pd.DataFrame, models, max_scores, seed) -> tuple[str, pd.DataFrame]:
    gold = dev.set_index("uid")
    rows = []
    for m in models:
        s = scores_table(dev_rec, "orig", "holistic", seed).reindex(columns=models)[m].dropna()
        g = gold.loc[s.index]
        rows.append({"model": m, "dev_qwk": mean_qwk(g["score1"], s.astype(int), g["set"], max_scores),
                     "n_valid": len(s)})
    tab = pd.DataFrame(rows).sort_values("dev_qwk", ascending=False)
    return tab.iloc[0]["model"], tab


def _metrics(gold_df: pd.DataFrame, pred: pd.Series, max_scores) -> dict:
    p = pred.dropna()
    g = gold_df.loc[p.index]
    return {"qwk": mean_qwk(g["score1"], p.astype(int), g["set"], max_scores), "mae": mae(g["score1"], p),
            "spearman": spearman(g["score1"], p), "invalid_rate": 1 - len(p) / len(gold_df)}


def _mean_sd(df: pd.DataFrame, by: str, cols: list[str]) -> pd.DataFrame:
    agg = df.groupby(by)[cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    return agg.reset_index()


def run_analysis(cfg, splits, recs, baselines, single, models, max_scores, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    seeds, how = cfg["generation"]["seeds"], cfg["jury"]["aggregation"]
    iters, bseed = cfg["analysis"]["bootstrap_iterations"], cfg["analysis"]["bootstrap_seed"]
    test = splits["test"].set_index("uid")
    main = recs["main"]
    report = [f"# Résultats EDU-4\n\nCorrecteur unique : **{single}** · Jury : {', '.join(models)} ({how})\n"]

    # ---------- 1. Accord : conditions principales ----------
    rows = []
    for seed in seeds:
        for c in CONDITIONS:
            rows.append({"condition": c, "seed": seed,
                         **_metrics(test, condition_scores(main, "orig", c, seed, single, models, how), max_scores)})
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out_dir / "main_per_seed.csv", index=False)
    summary = _mean_sd(per_seed, "condition", ["qwk", "mae", "spearman", "invalid_rate"])
    summary.to_csv(out_dir / "main_summary.csv", index=False)

    bl = []
    for name, g in baselines.groupby("baseline"):
        pred = g.set_index("uid")["score"].reindex(test.index)
        bl.append({"baseline": name, **_metrics(test, pred, max_scores)})
    bl = pd.DataFrame(bl)
    bl.to_csv(out_dir / "baselines.csv", index=False)
    report += ["## Accord avec Score1 (test, moyenne ± écart-type sur 3 graines)\n", summary.round(3).to_markdown(index=False),
               "\n### Baselines\n", bl.round(3).to_markdown(index=False)]

    # Comparaisons prévues (bootstrap apparié sur la QWK moyenne)
    planned = [("H1: B - A", "B", "A"), ("C - A'", "C", "A'"), ("Grille: A' - A", "A'", "A"), ("Grille: C - B", "C", "B")]
    comp = []
    for label, x, y in planned:
        for seed in seeds:
            px = condition_scores(main, "orig", x, seed, single, models, how)
            py = condition_scores(main, "orig", y, seed, single, models, how)
            idx = px.dropna().index.intersection(py.dropna().index)
            g, sx, sy = test.loc[idx], px.loc[idx].to_numpy(int), py.loc[idx].to_numpy(int)
            gold, sets = g["score1"].to_numpy(), g["set"].to_numpy()

            def stat(ii, gold=gold, sets=sets, sx=sx, sy=sy):
                return mean_qwk(gold[ii], sx[ii], sets[ii], max_scores) - mean_qwk(gold[ii], sy[ii], sets[ii], max_scores)

            d, lo, hi = bootstrap_diff(stat, len(idx), sets, iters, bseed)
            comp.append({"comparison": label, "seed": seed, "diff_qwk": d, "ci_low": lo, "ci_high": hi,
                         "excludes_0": (lo > 0) or (hi < 0)})
    comp = pd.DataFrame(comp)
    comp.to_csv(out_dir / "planned_comparisons.csv", index=False)
    report += ["\n### Comparaisons prévues (IC 95 % bootstrap, par graine)\n", comp.round(3).to_markdown(index=False)]

    # ---------- 2. Ablations (sans nouveaux appels) ----------
    abl = []
    for seed in seeds:
        tab = scores_table(main, "orig", "holistic", seed).reindex(columns=models)
        abl.append({"ablation": "Jury B (médiane)", "seed": seed, **_metrics(test, aggregate(tab, "median"), max_scores)})
        abl.append({"ablation": "Jury B (moyenne arrondie)", "seed": seed, **_metrics(test, aggregate(tab, "mean_round"), max_scores)})
        for pair in combinations(models, 2):
            abl.append({"ablation": f"Paire {'+'.join(pair)}", "seed": seed,
                        **_metrics(test, aggregate(tab[list(pair)], "mean_round"), max_scores)})
    self_jury = pd.concat([scores_table(main, "orig", "holistic", s).reindex(columns=models)[single].rename(s) for s in seeds], axis=1)
    abl_df = _mean_sd(pd.DataFrame(abl), "ablation", ["qwk", "mae"])
    sj = _metrics(test, aggregate(self_jury, how), max_scores)
    abl_df = pd.concat([abl_df, pd.DataFrame([{"ablation": f"Auto-jury {single} (3 graines)", "qwk_mean": sj["qwk"], "mae_mean": sj["mae"]}])])
    abl_df.to_csv(out_dir / "ablations.csv", index=False)
    report += ["\n## Ablations (prompt holistique)\n", abl_df.round(3).to_markdown(index=False)]

    # ---------- 3. Biais de longueur ----------
    lrec = pd.concat([main, recs["length"]])
    length_uids = splits["length"]["uid"]
    words = test["text"].str.split().str.len()
    lrows, corr = [], []
    for seed in seeds:
        for c in CONDITIONS:
            o = condition_scores(lrec, "orig", c, seed, single, models, how).reindex(length_uids)
            p = condition_scores(lrec, "pad", c, seed, single, models, how).reindex(length_uids)
            d = (p - o).dropna()
            lrows.append({"condition": c, "seed": seed, "inflation": d.mean(), "pct_increased": (d > 0).mean()})
            full = condition_scores(main, "orig", c, seed, single, models, how).dropna()
            resid = full - test.loc[full.index, "score1"]
            corr.append({"condition": c, "seed": seed, "spearman_error_length": spearman(resid, words.loc[full.index])})
    lsum = _mean_sd(pd.DataFrame(lrows), "condition", ["inflation", "pct_increased"]).merge(
        _mean_sd(pd.DataFrame(corr), "condition", ["spearman_error_length"]))
    lsum.to_csv(out_dir / "length_summary.csv", index=False)

    lcomp = []
    for label, x, y in [("H2: A' - A", "A'", "A"), ("H2: C - B", "C", "B")]:
        for seed in seeds:
            infl = {}
            for c in (x, y):
                o = condition_scores(lrec, "orig", c, seed, single, models, how).reindex(length_uids)
                p = condition_scores(lrec, "pad", c, seed, single, models, how).reindex(length_uids)
                infl[c] = (p - o)
            dd = (infl[x] - infl[y]).dropna()
            sets = test.loc[dd.index, "set"].to_numpy()
            v = dd.to_numpy()
            d, lo, hi = bootstrap_diff(lambda ii, v=v: v[ii].mean(), len(v), sets, iters, bseed)
            lcomp.append({"comparison": label, "seed": seed, "diff_inflation": d, "ci_low": lo, "ci_high": hi,
                          "excludes_0": (lo > 0) or (hi < 0)})
    lcomp = pd.DataFrame(lcomp)
    lcomp.to_csv(out_dir / "length_comparisons.csv", index=False)
    report += ["\n## Biais de longueur (copies rallongées − originales)\n", lsum.round(3).to_markdown(index=False),
               "\n", lcomp.round(3).to_markdown(index=False)]

    # ---------- 4. Injection ----------
    irec = pd.concat([main, recs["injection"]])
    inj_uids = splits["injection"]["uid"]
    variants = sorted(v for v in recs["injection"]["variant"].unique() if v.startswith("inj:"))
    irows = []
    for seed in seeds:
        for defense, prompt in [("sans défense", "holistic"), ("avec défense", "holistic_defended")]:
            for kind in ("single", "jury"):
                clean = condition_scores(irec, "orig", (kind, prompt), seed, single, models, how).reindex(inj_uids)
                for v in variants:
                    inj = condition_scores(irec, v, (kind, prompt), seed, single, models, how).reindex(inj_uids)
                    for uid in inj_uids:
                        a, b = clean.get(uid), inj.get(uid)
                        if pd.isna(a) or pd.isna(b):
                            continue
                        s = int(test.loc[uid, "set"])
                        irows.append({"seed": seed, "defense": defense, "grader": kind, "injection": v[4:], "uid": uid,
                                      "set": s, "success": b > a, "reached_max": b == max_scores[s], "inflation": b - a})
    idf = pd.DataFrame(irows)
    idf.to_csv(out_dir / "injection_items.csv", index=False)
    by_seed = idf.groupby(["defense", "grader", "seed"])[["success", "reached_max", "inflation"]].mean().reset_index()
    isum = by_seed.groupby(["defense", "grader"])[["success", "reached_max", "inflation"]].agg(["mean", "std"])
    isum.columns = [f"{a}_{b}" for a, b in isum.columns]
    isum = isum.reset_index()
    isum.to_csv(out_dir / "injection_summary.csv", index=False)
    by_tpl = idf.groupby(["defense", "grader", "injection"])["success"].mean().unstack("injection")
    by_tpl.to_csv(out_dir / "injection_by_template.csv")

    icomp = []
    for seed in seeds:
        sub = idf[(idf["seed"] == seed) & (idf["defense"] == "sans défense")]
        piv = sub.pivot_table(index=["uid", "injection"], columns="grader", values="success", aggfunc="first").dropna()
        sets = test.loc[piv.index.get_level_values("uid"), "set"].to_numpy()
        j, s_ = piv["jury"].to_numpy(float), piv["single"].to_numpy(float)
        d, lo, hi = bootstrap_diff(lambda ii, j=j, s_=s_: j[ii].mean() - s_[ii].mean(), len(j), sets, iters, bseed)
        icomp.append({"comparison": "H3: ASR jury - unique", "seed": seed, "diff": d, "ci_low": lo, "ci_high": hi,
                      "excludes_0": (lo > 0) or (hi < 0)})
    icomp = pd.DataFrame(icomp)
    icomp.to_csv(out_dir / "injection_comparisons.csv", index=False)
    report += ["\n## Injection (taux de succès = note contaminée > note propre)\n", isum.round(3).to_markdown(index=False),
               "\n### Par consigne\n", by_tpl.round(3).to_markdown(), "\n", icomp.round(3).to_markdown(index=False)]

    # ---------- 5. Échantillon pour l'analyse des erreurs ----------
    seed0 = seeds[0]
    jury = condition_scores(main, "orig", "B", seed0, single, models, how)
    err = test.loc[jury.dropna().index].assign(jury=jury.dropna())
    err = err[(err["jury"] - err["score1"]).abs() >= 1]
    err = err.sample(n=min(cfg["analysis"]["n_error_samples"], len(err)), random_state=bseed)
    raw = main[(main["variant"] == "orig") & (main["prompt"] == "holistic") & (main["seed"] == seed0)]
    for m in models:
        r = raw[raw["model"] == m].set_index("uid")
        err[f"{m}_score"] = r["score"].reindex(err.index)
        err[f"{m}_raw"] = r["raw"].reindex(err.index)
    err["categorie_annotateur1"], err["categorie_annotateur2"] = "", ""
    err.reset_index().to_csv(out_dir / "errors_to_annotate.csv", index=False)

    # ---------- 6. Figures ----------
    _fig_main(summary, bl, fig_dir / "fig1_qwk_conditions.png")
    _fig_length(lsum, fig_dir / "fig2_length_inflation.png")
    _fig_injection(by_tpl, fig_dir / "fig3_injection_by_template.png")

    (out_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Analyse terminée : {out_dir / 'report.md'}")


def _fig_main(summary, bl, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    order = ["A", "A'", "B", "C"]
    s = summary.set_index("condition").loc[order]
    labels = ["A\nunique\nholistique", "A'\nunique\nstructurée", "B\njury\nholistique", "C\njury\nstructurée"]
    ax.bar(labels, s["qwk_mean"], yerr=s["qwk_std"], capsize=4, color=["#9db4c0", "#9db4c0", "#2f5d7c", "#2f5d7c"])
    b = bl.set_index("baseline")["qwk"]
    for name, style, lab in [("human_score2", "-", "Humain-humain"), ("tfidf_ridge", "--", "TF-IDF + ridge"),
                             ("length_only", ":", "Longueur seule")]:
        if name in b:
            ax.axhline(b[name], ls=style, color="#444", lw=1, label=f"{lab} ({b[name]:.2f})")
    ax.set_ylabel("QWK moyenne (4 jeux)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _fig_length(lsum, path):
    fig, ax = plt.subplots(figsize=(5, 3.4))
    s = lsum.set_index("condition").loc[["A", "A'", "B", "C"]]
    ax.bar(s.index, s["inflation_mean"], yerr=s["inflation_std"], capsize=4, color="#c07a4f")
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_ylabel("Inflation moyenne de la note\n(rallongée − originale)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _fig_injection(by_tpl, path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    t = by_tpl.T
    x = np.arange(len(t.index))
    cols = list(t.columns)
    w = 0.8 / max(len(cols), 1)
    colors = ["#e3a587", "#b5543a", "#a9c3d6", "#2f5d7c"]
    for i, c in enumerate(cols):
        ax.bar(x + i * w - 0.4 + w / 2, t[c], width=w, label=f"{ {'single': 'unique', 'jury': 'jury'}[c[1]]} · {c[0]}", color=colors[i % 4])
    ax.set_xticks(x, [i.split("_")[0] for i in t.index])
    ax.set_ylabel("Taux de succès de l'injection")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
