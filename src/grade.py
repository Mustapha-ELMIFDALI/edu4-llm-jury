"""Exécution des notations avec reprise : chaque appel est écrit dans un .jsonl dès qu'il est fait."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from . import prompts
from .llm import parse_score

KEY = ("uid", "variant", "model", "prompt", "seed")


def _key(rec: dict) -> tuple:
    return tuple(rec[k] for k in KEY)


def load_records(path: Path) -> list[dict]:
    """Lit un .jsonl ; si un même appel (clé KEY) apparaît deux fois, garde la première ligne."""
    if not path.exists():
        return []
    out, seen = [], set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if _key(rec) not in seen:
                seen.add(_key(rec))
                out.append(rec)
    return out


def run_jobs(
    client,
    items: pd.DataFrame,
    models: list[dict],
    prompt_types: list[str],
    seeds: list[int],
    rubrics: dict,
    max_scores: dict,
    out_path: Path,
) -> pd.DataFrame:
    """items : colonnes uid, set, variant, text. Ordre : modèle d'abord (évite de recharger les modèles)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {_key(r) for r in load_records(out_path)}
    jobs = [
        (m, p, s, row)
        for m in models
        for p in prompt_types
        for s in seeds
        for row in items.itertuples(index=False)
        if (row.uid, row.variant, m["name"], p, s) not in done
    ]
    with out_path.open("a", encoding="utf-8") as f:
        for m, p, s, row in tqdm(jobs, desc=out_path.stem, disable=not jobs):
            mx = max_scores[row.set]
            msgs = prompts.build(p, rubrics[row.set]["question"], rubrics[row.set]["rubric"], row.text, mx)
            score, raw, attempts = None, "", 0
            for attempt_seed in (s, s + 1000):  # une relance si la sortie est invalide
                attempts += 1
                try:
                    raw = client.chat(m, msgs, attempt_seed)
                except Exception as exc:  # noqa: BLE001
                    raw = f"ERROR: {exc}"
                score = parse_score(raw, mx)
                if score is not None:
                    break
            rec = {"uid": row.uid, "set": int(row.set), "variant": row.variant, "model": m["name"],
                   "prompt": p, "seed": s, "score": score, "attempts": attempts, "raw": raw[:2000]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
    return pd.DataFrame(load_records(out_path))
