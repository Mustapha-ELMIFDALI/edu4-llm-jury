"""Télécharge le jeu d'entraînement ASAP-SAS (licence CC BY 4.0, Zenodo record 7641695).

Les données ne sont pas redistribuées avec le code : ce script les récupère.
Si le téléchargement échoue, placez manuellement l'un de ces fichiers dans data/raw/ :
  - short_answers.xlsx  (Zenodo : https://zenodo.org/record/7641695)
  - train.tsv           (Kaggle : https://www.kaggle.com/c/asap-sas/data)
"""
from pathlib import Path
import sys

import requests

# 7641695 = enregistrement « toutes versions » ; les fichiers sont servis sous la version 7641696.
URL = "https://zenodo.org/records/7641696/files/short_answers.xlsx?download=1"
OUT = Path("data/raw/short_answers.xlsx")


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() or (OUT.parent / "train.tsv").exists():
        print(f"Données déjà présentes dans {OUT.parent}/")
        return 0
    print(f"Téléchargement depuis {URL} ...")
    try:
        r = requests.get(URL, timeout=120)
        r.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        print(f"Échec du téléchargement : {exc}")
        print(__doc__)
        return 1
    OUT.write_bytes(r.content)
    print(f"Enregistré : {OUT} ({len(r.content) / 1e6:.1f} Mo)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
