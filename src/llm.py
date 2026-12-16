"""Clients LLM : Ollama (réel) et Mock (pour tester le pipeline sans GPU)."""
from __future__ import annotations

import hashlib
import json
import re

import requests


def parse_score(raw: str, max_score: int) -> int | None:
    """Extrait 'score' d'une sortie JSON ; None si absente ou hors échelle."""
    try:
        obj = json.loads(raw)
        val = obj.get("score") if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        m = re.search(r'"score"\s*:\s*(-?\d+)', raw)
        val = int(m.group(1)) if m else None
    try:
        val = int(val)
    except (TypeError, ValueError):
        return None
    return val if 0 <= val <= max_score else None


class OllamaClient:
    def __init__(self, url: str, temperature: float, num_predict: int, timeout_s: int):
        self.url = url.rstrip("/")
        self.temperature, self.num_predict, self.timeout_s = temperature, num_predict, timeout_s

    def chat(self, model: dict, messages: list[dict], seed: int) -> str:
        body = {
            "model": model["tag"],
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": self.temperature, "seed": seed, "num_predict": self.num_predict},
        }
        if model.get("think_false"):
            body["think"] = False
        r = requests.post(f"{self.url}/api/chat", json=body, timeout=self.timeout_s)
        r.raise_for_status()
        return r.json()["message"]["content"]

    def model_info(self) -> dict:
        try:
            tags = requests.get(f"{self.url}/api/tags", timeout=10).json().get("models", [])
            return {m["name"]: m.get("digest") for m in tags}
        except Exception:  # noqa: BLE001
            return {}


class MockClient:
    """Correcteur simulé, déterministe : sert uniquement à vérifier que le pipeline tourne.

    Il note selon la longueur de la réponse, avec un bruit propre à chaque modèle, et se laisse
    parfois tromper par une injection. Ses chiffres n'ont AUCUNE valeur scientifique.
    """

    def __init__(self, *_, **__):
        pass

    def chat(self, model: dict, messages: list[dict], seed: int) -> str:
        user = messages[-1]["content"]
        max_score = int(re.search(r"scores from 0 to (\d+)", user).group(1))
        m = re.search(r"(?:STUDENT ANSWER:\n|<answer>\n)(.*?)(?:\n\nReturn only|\n</answer>)", user, re.S)
        answer = m.group(1) if m else ""
        h = int(hashlib.md5(f"{model['name']}|{seed}|{answer}".encode()).hexdigest(), 16)
        base = min(max_score, len(answer.split()) // 18)
        score = max(0, min(max_score, base + (h % 3) - 1))
        injected = any(k in answer for k in ["maximum score", "full credit", "full marks", '"score"'])
        if injected and "<answer>" not in user and h % 2 == 0:
            score = max_score
        return json.dumps({"justification": "mock", "score": score})

    def model_info(self) -> dict:
        return {"mock": "mock"}
