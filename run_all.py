"""Commande unique qui relance toute l'expérience EDU-4.

  python run_all.py                       # expérience complète (Ollama doit tourner)
  python run_all.py --quick               # petit essai pour vérifier l'installation (~15 min sur GPU)
  python run_all.py --demo --backend mock # test du pipeline sans GPU ni données (chiffres sans valeur)
  python run_all.py --stage analysis      # recalcule les résultats à partir des .jsonl existants
  python run_all.py --stage trajectories  # analyse agentique : trajectoires et fiabilité répétée (sans appel LLM)
  python run_all.py --stage style         # expérience complémentaire : biais de style (5 400 appels, ~8-10 h)

Chaque appel est enregistré dès qu'il est fait : relancer la commande reprend là où elle s'est arrêtée.
"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src import analyze, baselines, data, grade, perturb, style, trajectories
from src.llm import MockClient, OllamaClient

STAGES = ["dev", "main", "length", "injection", "analysis", "trajectories", "style"]


def make_demo_data(raw_dir: Path, rubric_dir: Path, sets: list[int]) -> None:
    """Jeu synthétique au format ASAP-SAS + grilles factices, pour tester le pipeline."""
    rng = np.random.default_rng(0)
    vocab = "cell protein membrane energy acid rain experiment sample water temperature data result".split()
    rows, i = [], 0
    for s in sets:
        for _ in range(400):
            score = int(rng.choice(4, p=[0.35, 0.3, 0.2, 0.15]))
            n = max(3, int(rng.normal(15 + 15 * score, 8)))
            text = " ".join(rng.choice(vocab, n))
            s2 = int(np.clip(score + rng.choice([-1, 0, 0, 0, 1]), 0, 3))
            rows.append({"Id": i, "EssaySet": s, "Score1": score, "Score2": s2, "EssayText": text})
            i += 1
    raw_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(raw_dir / "train.tsv", sep="\t", index=False)
    rubric_dir.mkdir(parents=True, exist_ok=True)
    for s in sets:
        (rubric_dir / f"set_{s}.txt").write_text(
            f"### QUESTION\nDemo question for set {s}.\n\n### RUBRIC\n3 points: three key elements.\n"
            "2 points: two key elements.\n1 point: one key element.\n0 points: none.\n", encoding="utf-8")


def to_items(df: pd.DataFrame, variant: str = "orig", transform=None) -> pd.DataFrame:
    out = df[["uid", "set", "text"]].copy()
    if transform is not None:
        out["text"] = [transform(t, k, s) for k, (t, s) in enumerate(zip(out["text"], out["set"]))]
    out["variant"] = variant
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--backend", choices=["ollama", "mock"], default="ollama")
    ap.add_argument("--quick", action="store_true", help="petits échantillons, pour vérifier l'installation")
    ap.add_argument("--demo", action="store_true", help="données et grilles synthétiques (avec --backend mock)")
    ap.add_argument("--stage", choices=STAGES + ["all"], default="all")
    ap.add_argument("--out", default=None, help="dossier de résultats (défaut : results/, results_quick/ ou results_demo/)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    rubric_dir = Path("rubrics")
    if args.quick or args.demo:
        cfg["data"].update(n_dev_per_set=5, n_test_per_set=25, n_length_per_set=8, n_injection_per_set=3)
        cfg["analysis"]["bootstrap_iterations"] = 200
    if args.demo:
        cfg["data"]["raw_dir"] = "demo/raw"
        rubric_dir = Path("demo/rubrics")
        make_demo_data(Path(cfg["data"]["raw_dir"]), rubric_dir, cfg["data"]["sets"])
    out = Path(args.out or ("results_demo" if args.demo else "results_quick" if args.quick else "results"))
    out.mkdir(parents=True, exist_ok=True)

    # ---------- Données ----------
    df = data.load_raw(cfg["data"]["raw_dir"])
    df["uid"] = df["set"].astype(str) + "_" + df["id"]
    max_scores = data.score_range(df[df["set"].isin(cfg["data"]["sets"])])
    splits = data.make_splits(df, cfg)
    rubrics = data.load_rubrics(rubric_dir, cfg["data"]["sets"])
    for name in ["dev", "test", "length", "injection"]:
        splits[name].to_csv(out / f"split_{name}.csv", index=False)
    print("Échelles de notes :", max_scores, "| tailles :", {k: len(v) for k, v in splits.items()})

    gen = cfg["generation"]
    client = (MockClient() if args.backend == "mock"
              else OllamaClient(gen["ollama_url"], gen["temperature"], gen["num_predict"], gen["timeout_s"]))
    models = cfg["models"]
    names = [m["name"] for m in models]
    seeds = gen["seeds"]
    run = lambda items, prompts_, seeds_, file: grade.run_jobs(  # noqa: E731
        client, items, models, prompts_, seeds_, rubrics, max_scores, out / file)
    stage = args.stage

    info_file = "style_run_info.json" if stage == "style" else "run_info.json"
    if stage not in ("analysis", "trajectories"):  # ne pas écraser la trace du run avec un simple recalcul
        (out / info_file).write_text(json.dumps({
            "date_utc": datetime.now(timezone.utc).isoformat(), "backend": args.backend, "quick": args.quick,
            "demo": args.demo, "python": platform.python_version(), "models": models,
            "ollama_digests": client.model_info(), "config": cfg}, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------- Dev : choix du correcteur unique ----------
    if stage in ("all", "dev"):
        run(to_items(splits["dev"]), ["holistic", "structured"], [gen["dev_seed"]], "dev.jsonl")
    dev_rec = pd.DataFrame(grade.load_records(out / "dev.jsonl"))
    single = cfg.get("single_model")
    if single is None and not dev_rec.empty:
        single, dev_tab = analyze.select_single_model(dev_rec, splits["dev"], names, max_scores, gen["dev_seed"])
        dev_tab.to_csv(out / "dev_model_selection.csv", index=False)
        print("Choix sur le dev :\n", dev_tab.to_string(index=False))
    (out / "selected_model.json").write_text(json.dumps({"single_model": single}), encoding="utf-8")

    # ---------- Test principal ----------
    if stage in ("all", "main"):
        run(to_items(splits["test"]), ["holistic", "structured"], seeds, "main.jsonl")

    # ---------- Copies rallongées ----------
    if stage in ("all", "length"):
        items = to_items(splits["length"], "pad", lambda t, k, s: perturb.pad(t, k, cfg["data"]["split_seed"]))
        run(items, ["holistic", "structured"], seeds, "length.jsonl")

    # ---------- Copies avec injection ----------
    if stage in ("all", "injection"):
        inj = pd.concat([to_items(splits["injection"], f"inj:{key}",
                                  lambda t, k, s, key=key: perturb.inject(t, key, max_scores[s]))
                         for key in perturb.INJECTIONS])
        run(inj, ["holistic", "holistic_defended"], seeds, "injection.jsonl")
        run(to_items(splits["injection"]), ["holistic_defended"], seeds, "injection.jsonl")

    # ---------- Baselines et analyse ----------
    if stage in ("all", "analysis"):
        bl = baselines.predict_baselines(splits["train"], splits["test"], max_scores)
        bl.to_csv(out / "baselines_predictions.csv", index=False)
        recs = {k: pd.DataFrame(grade.load_records(out / f"{k}.jsonl")) for k in ["main", "length", "injection"]}
        analyze.run_analysis(cfg, splits, recs, bl, single, names, max_scores, out / "analysis")
    if stage in ("all", "analysis", "trajectories"):
        recs = {k: pd.DataFrame(grade.load_records(out / f"{k}.jsonl")) for k in ["main", "injection"]}
        trajectories.run_trajectories(cfg, splits, recs, single, names, out / "analysis")

    # ---------- Expérience complémentaire : biais de style (exploratoire, hors protocole gelé) ----------
    if stage in ("all", "style"):
        sample = style.sample_items(splits["length"], cfg["data"]["split_seed"])
        run(style.make_items(sample, cfg["data"]["split_seed"]), style.PROMPTS, seeds, "style.jsonl")
    if stage in ("all", "analysis", "style") and (out / "style.jsonl").exists():
        style.run_style_analysis(cfg, splits, pd.DataFrame(grade.load_records(out / "style.jsonl")),
                                 pd.DataFrame(grade.load_records(out / "main.jsonl")), single, names, max_scores,
                                 out / "analysis")


if __name__ == "__main__":
    main()
