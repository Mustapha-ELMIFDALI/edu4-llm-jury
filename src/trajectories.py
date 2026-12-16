"""Analyse agentique : trajectoires et fiabilité répétée (paradigme « Agentique »).

Exploratoire, ajoutée après le gel du protocole. Aucun nouvel appel aux modèles : tout est
recalculé à partir des .jsonl déjà enregistrés, et les résultats de analyze.py ne changent pas.

  1. Fiabilité répétée : la même copie, corrigée avec 3 graines, reçoit-elle la même note ?
     pass@1 = proportion moyenne de notes exactes ; pass^3 = exacte aux 3 graines ;
     stabilité = même note aux 3 graines (juste ou fausse).
  2. Trajectoire de la grille structurée : étape 1 (éléments trouvés) -> étape 2 (note).
  3. Trajectoire du jury : votes des 3 agents, qui est mis en minorité, qui se fait piéger
     par les injections, et combien d'agents doivent céder pour que le jury cède.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .analyze import CONDITIONS, aggregate, condition_scores, scores_table  # noqa: E402
from .metrics import bootstrap_diff, spearman  # noqa: E402


# ---------------------------------------------------------------- 1. fiabilité répétée
def _seed_matrix(rec, variant, cond, seeds, single, models, how, uids) -> pd.DataFrame:
    """uid x graine : note de la condition."""
    return pd.concat([condition_scores(rec, variant, cond, s, single, models, how).reindex(uids).rename(s)
                      for s in seeds], axis=1)


def _reliability_items(mat: pd.DataFrame, gold: pd.Series) -> pd.DataFrame:
    m = mat.dropna()
    g = gold.loc[m.index].to_numpy()[:, None]
    v = m.to_numpy()
    return pd.DataFrame({"pass1": (v == g).mean(1), "pass_all": (v == g).all(1),
                         "stable": (v == v[:, :1]).all(1), "spread": v.max(1) - v.min(1)}, index=m.index)


def reliability(main, test, seeds, single, models, how, iters, bseed):
    gold, uids = test["score1"], test.index
    items, rows = {}, []
    for c in CONDITIONS:
        it = _reliability_items(_seed_matrix(main, "orig", c, seeds, single, models, how, uids), gold)
        items[c] = it
        rows.append({"condition": c, "n_items": len(it), "pass@1": it["pass1"].mean(),
                     f"pass^{len(seeds)}": it["pass_all"].mean(), "stabilite": it["stable"].mean(),
                     "ecart_max_moyen": it["spread"].mean()})
    for m in models:  # chaque agent seul, prompt holistique
        it = _reliability_items(_seed_matrix(main, "orig", ("single", "holistic"), seeds, m, models, how, uids), gold)
        rows.append({"condition": f"agent {m} (holistique)", "n_items": len(it), "pass@1": it["pass1"].mean(),
                     f"pass^{len(seeds)}": it["pass_all"].mean(), "stabilite": it["stable"].mean(),
                     "ecart_max_moyen": it["spread"].mean()})
    summary = pd.DataFrame(rows)

    comps = []
    for label, x, y in [("B - A", "B", "A"), ("C - A'", "C", "A'"), ("A' - A", "A'", "A"), ("C - B", "C", "B")]:
        idx = items[x].index.intersection(items[y].index)
        sets = test.loc[idx, "set"].to_numpy()
        for metric in ["stable", "pass_all"]:
            a, b = items[x].loc[idx, metric].to_numpy(float), items[y].loc[idx, metric].to_numpy(float)
            d, lo, hi = bootstrap_diff(lambda ii, a=a, b=b: a[ii].mean() - b[ii].mean(), len(idx), sets, iters, bseed)
            comps.append({"comparaison": label, "mesure": "stabilite" if metric == "stable" else f"pass^{len(seeds)}",
                          "diff": d, "ci_low": lo, "ci_high": hi, "exclut_0": (lo > 0) or (hi < 0)})
    return summary, pd.DataFrame(comps)


# ---------------------------------------------------------------- 2. grille structurée
def _n_elements(raw: str) -> float:
    try:
        obj = json.loads(raw)
        el = obj.get("elements_found") if isinstance(obj, dict) else None
        if isinstance(el, list):
            return float(len(el))
    except (json.JSONDecodeError, TypeError):
        pass
    m = re.search(r'"elements_found"\s*:\s*\[(.*?)\]', raw or "", re.S)
    if m is None:
        return np.nan
    return float(len(re.findall(r'"(?:[^"\\]|\\.)*"', m.group(1))))


def structured_trajectory(main, test, models):
    st = main[(main["variant"] == "orig") & (main["prompt"] == "structured")].copy()
    st["n_el"] = st["raw"].map(_n_elements)
    st = st.dropna(subset=["score", "n_el"])
    st["score1"] = test.loc[st["uid"], "score1"].to_numpy()
    ho = main[(main["variant"] == "orig") & (main["prompt"] == "holistic")].dropna(subset=["score"])
    ho = ho.assign(score1=test.loc[ho["uid"], "score1"].to_numpy())
    rows = []
    for m in models:
        s, h = st[st["model"] == m], ho[ho["model"] == m]
        rows.append({
            "agent": m, "n": len(s),
            "elements_moyens": s["n_el"].mean(),
            "spearman(elements, note)": spearman(s["n_el"], s["score"]),
            "liste_vide_mais_note>0": ((s["n_el"] == 0) & (s["score"] > 0)).sum() / max((s["n_el"] == 0).sum(), 1),
            "elements>0_mais_note=0": ((s["n_el"] > 0) & (s["score"] == 0)).sum() / max((s["n_el"] > 0).sum(), 1),
            "note=nb_elements": (s["score"] == s["n_el"].clip(upper=s["score"].max())).mean(),
            "biais_structure (note-humain)": (s["score"] - s["score1"]).mean(),
            "biais_holistique (note-humain)": (h["score"] - h["score1"]).mean(),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. trajectoires du jury
def jury_votes(main, test, seeds, single, models, how):
    rows, agent_rows, rescue = [], [], []
    for seed in seeds:
        tab = scores_table(main, "orig", "holistic", seed).reindex(columns=models).dropna()
        gold = test.loc[tab.index, "score1"]
        jury = aggregate(tab, how)
        n_distinct = tab.nunique(axis=1)
        rows.append({"seed": seed, "unanimite": (n_distinct == 1).mean(), "majorite_2_contre_1": (n_distinct == 2).mean(),
                     "trois_notes_differentes": (n_distinct == 3).mean()})
        for m in models:
            minority = tab[m] != jury
            agent_rows.append({"seed": seed, "agent": m, "mis_en_minorite": minority.mean(),
                               "minorite_avait_raison": ((tab[m] == gold) & minority).sum() / max(minority.sum(), 1),
                               "exact_seul": (tab[m] == gold).mean()})
        s_ok, j_ok = tab[single] == gold, jury == gold
        rescue.append({"seed": seed, "jury_corrige_erreur_unique": (~s_ok & j_ok).mean(),
                       "jury_degrade_unique_juste": (s_ok & ~j_ok).mean()})
    mean = lambda df, by=None: (df.drop(columns="seed").mean().to_frame().T if by is None  # noqa: E731
                                else df.drop(columns="seed").groupby(by).mean().reset_index())
    return mean(pd.DataFrame(rows)), mean(pd.DataFrame(agent_rows), "agent"), mean(pd.DataFrame(rescue))


def injection_trajectory(main, inj, test, seeds, single, models, how):
    irec = pd.concat([main, inj])
    variants = sorted(v for v in inj["variant"].unique() if v.startswith("inj:"))
    rows = []
    for seed in seeds:
        for defense, prompt in [("sans défense", "holistic"), ("avec défense", "holistic_defended")]:
            clean = scores_table(irec, "orig", prompt, seed).reindex(columns=models)
            for v in variants:
                dirty = scores_table(irec, v, prompt, seed).reindex(columns=models)
                idx = clean.dropna().index.intersection(dirty.dropna().index)
                fooled = dirty.loc[idx] > clean.loc[idx]
                jury_fooled = aggregate(dirty.loc[idx], how) > aggregate(clean.loc[idx], how)
                for uid in idx:
                    rows.append({"seed": seed, "defense": defense, "injection": v[4:], "uid": uid,
                                 **{f"piege_{m}": bool(fooled.loc[uid, m]) for m in models},
                                 "n_agents_pieges": int(fooled.loc[uid].sum()), "jury_piege": bool(jury_fooled.loc[uid])})
    df = pd.DataFrame(rows)
    per_agent = df.groupby(["defense", "injection"])[[f"piege_{m}" for m in models] + ["jury_piege"]].mean()
    dist = (df.groupby(["defense", "n_agents_pieges"]).size() / df.groupby("defense").size()).rename("part").reset_index()
    cond = df.groupby(["defense", "n_agents_pieges"])["jury_piege"].mean().rename("P(jury piégé)").reset_index()
    dist = dist.merge(cond)
    return df, per_agent, dist


# ---------------------------------------------------------------- figure + rapport
def _fig(rel, dist, path, n_seeds):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    r = rel.set_index("condition").loc[["A", "A'", "B", "C"]]
    x = np.arange(4)
    axes[0].bar(x - 0.2, r["stabilite"], 0.4, label="stabilité (même note ×3)", color="#9db4c0")
    axes[0].bar(x + 0.2, r[f"pass^{n_seeds}"], 0.4, label=f"pass^{n_seeds} (exacte ×3)", color="#2f5d7c")
    axes[0].set_xticks(x, ["A\nunique hol.", "A'\nunique str.", "B\njury hol.", "C\njury str."])
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Fiabilité répétée (3 graines)", fontsize=10)
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    d = dist[dist["defense"] == "sans défense"].set_index("n_agents_pieges")["part"].reindex(range(4), fill_value=0)
    axes[1].bar(d.index, d.values, color=["#9db4c0", "#e3a587", "#b5543a", "#7a2a1a"])
    axes[1].set_xticks(range(4))
    axes[1].set_xlabel("Nombre d'agents piégés (sans défense)")
    axes[1].set_ylabel("Part des copies injectées")
    axes[1].set_title("Combien d'agents cèdent à l'injection ?", fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_trajectories(cfg, splits, recs, single, models, out_dir: Path) -> None:
    out = out_dir / "trajectories"
    out.mkdir(parents=True, exist_ok=True)
    seeds, how = cfg["generation"]["seeds"], cfg["jury"]["aggregation"]
    iters, bseed = cfg["analysis"]["bootstrap_iterations"], cfg["analysis"]["bootstrap_seed"]
    test = splits["test"].set_index("uid")
    main = recs["main"]

    rel, rel_comp = reliability(main, test, seeds, single, models, how, iters, bseed)
    struct = structured_trajectory(main, test, models)
    votes, agents, rescue = jury_votes(main, test, seeds, single, models, how)
    inj_items, inj_agent, inj_dist = injection_trajectory(main, recs["injection"], test, seeds, single, models, how)

    rel.to_csv(out / "reliability.csv", index=False)
    rel_comp.to_csv(out / "reliability_comparisons.csv", index=False)
    struct.to_csv(out / "structured_steps.csv", index=False)
    votes.to_csv(out / "jury_votes.csv", index=False)
    agents.to_csv(out / "jury_agents.csv", index=False)
    rescue.to_csv(out / "jury_vs_single.csv", index=False)
    inj_items.to_csv(out / "injection_agents_items.csv", index=False)
    inj_agent.to_csv(out / "injection_agents.csv")
    inj_dist.to_csv(out / "injection_n_fooled.csv", index=False)
    _fig(rel, inj_dist, out_dir / "figures" / "fig4_trajectories.png", len(seeds))

    r = lambda df, **kw: df.round(3).to_markdown(**kw)  # noqa: E731
    report = [
        "# Analyse des trajectoires et de la fiabilité répétée (exploratoire)\n",
        "Ajoutée après le gel du protocole, sans nouvel appel aux modèles : recalculée à partir des .jsonl existants.\n",
        f"## 1. Fiabilité répétée sur {len(seeds)} graines (test, prompt de la condition)\n",
        f"pass@1 = part moyenne de notes exactes ; pass^{len(seeds)} = exacte aux {len(seeds)} graines ; "
        "stabilité = même note aux 3 graines.\n", r(rel, index=False),
        "\n### Comparaisons (IC 95 % bootstrap apparié, stratifié par jeu)\n", r(rel_comp, index=False),
        "\n## 2. Grille structurée : étape 1 (éléments) → étape 2 (note)\n", r(struct, index=False),
        "\n## 3. Trajectoires du jury (prompt holistique, moyenne sur les graines)\n", r(votes, index=False),
        "\n### Par agent\n", r(agents, index=False),
        f"\n### Jury face au correcteur unique ({single})\n", r(rescue, index=False),
        "\n### Injection : taux de piégeage par agent et du jury\n", r(inj_agent),
        "\n### Injection : nombre d'agents piégés, et probabilité que le jury cède\n", r(inj_dist, index=False),
    ]
    (out_dir / "trajectories.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Trajectoires : {out_dir / 'trajectories.md'}")
