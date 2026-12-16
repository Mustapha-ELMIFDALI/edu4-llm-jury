# EDU-4 : jury de LLM pour la correction de réponses ouvertes

Projet scientifique de fin de module, IA avancée (Master SDIA, ENSET Mohammedia, 2026-2027).

**Question :** sur des réponses courtes d'élèves (ASAP-SAS), un jury de trois LLM ouverts s'accorde-t-il mieux
avec la note humaine qu'un correcteur unique ? Une grille structurée réduit-elle le biais de longueur ? Le jury
résiste-t-il mieux aux consignes malveillantes insérées dans les copies ?

Le protocole complet (hypothèses, seuils, métriques) est dans le document « Protocole expérimental EDU-4 ».

## Commande unique

```bash
python run_all.py
```

Elle enchaîne le dev (choix du correcteur unique), le test principal, les copies rallongées, les copies avec
injection, les baselines et l'analyse. Chaque appel est enregistré dès qu'il est fait : si la commande s'arrête,
relancez-la et elle reprend où elle en était.

## Installation (une seule fois)

1. **Python 3.10+**
   ```bash
   python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Ollama** : installer depuis https://ollama.com, puis télécharger les trois modèles :
   ```bash
   ollama pull qwen3:8b
   ollama pull llama3.1:8b
   ollama pull gemma3:12b      # ou gemma3:4b si moins de 10 Go de mémoire GPU (changer config.yaml)
   ```
3. **Données** :
   ```bash
   python download_data.py
   ```
   Si le téléchargement échoue, placez `train.tsv` (Kaggle) ou `short_answers.xlsx` (Zenodo) dans `data/raw/`.
4. **Énoncés et grilles** : ouvrez `rubrics/set_1.txt`, `set_2.txt`, `set_5.txt`, `set_6.txt` et remplacez les `TODO`
   par l'énoncé et la grille officiels de chaque jeu (page Kaggle ASAP-SAS, onglet Data). Le programme refuse de
   tourner tant qu'un `TODO` reste.

## Vérifier avant de lancer

```bash
python run_all.py --demo --backend mock   # sans GPU ni données : vérifie que le code tourne (chiffres sans valeur)
python run_all.py --quick                 # vrais modèles, petits échantillons : vérifie Ollama, les grilles et les prompts
```

Regardez `results_quick/main.jsonl` : la colonne `raw` montre ce que chaque modèle a répondu. Si un modèle
renvoie souvent `score: null`, corrigez le prompt **avant** de geler le protocole.

## Sur un GPU gratuit (Kaggle)

Dans un notebook Kaggle avec GPU activé :

```bash
!curl -fsSL https://ollama.com/install.sh | sh
!nohup ollama serve > ollama.log 2>&1 &
!ollama pull qwen3:8b && ollama pull llama3.1:8b && ollama pull gemma3:12b
!git clone <votre-dépôt> && cd <votre-dépôt> && pip install -r requirements.txt && python run_all.py
```

Téléchargez le dossier `results/` à la fin de chaque session : la reprise fonctionne à partir des `.jsonl`.

## Durée

Environ 20 800 appels. Comptez environ 12 heures sur un GPU (environ 2 secondes par appel), plusieurs jours sur
processeur seul. Pour lancer une étape à la fois : `--stage dev|main|length|injection|analysis`.

## Ce que produit le code

| Fichier | Contenu | Section de l'article |
| --- | --- | --- |
| `results/split_*.csv` | Réponses de chaque ensemble (dev, test, longueur, injection) | Matériel et méthodes |
| `results/run_info.json` | Date, versions, empreintes des modèles Ollama, configuration | Reproductibilité |
| `results/*.jsonl` | Chaque appel : modèle, prompt, graine, note, sortie brute | Annexe |
| `results/dev_model_selection.csv` | QWK de chaque modèle sur le dev, choix du correcteur unique | Matériel et méthodes |
| `results/analysis/report.md` | Toutes les tables en un seul fichier | Résultats |
| `analysis/main_summary.csv`, `planned_comparisons.csv` | Conditions A, A', B, C et tests de H1 | Résultats |
| `analysis/baselines.csv` | Humain-humain, TF-IDF + ridge, longueur, majoritaire | Résultats |
| `analysis/ablations.csv` | Diversité, paires, agrégation | Résultats |
| `analysis/length_*.csv` | Biais de longueur et tests de H2 | Résultats |
| `analysis/injection_*.csv` | Taux de succès, par consigne, avec et sans défense, tests de H3 | Résultats |
| `analysis/errors_to_annotate.csv` | 60 erreurs du jury à classer par deux annotateurs | Discussion |
| `analysis/figures/*.png` | Figures 1 à 3 | Résultats |

## Structure

```
config.yaml          toutes les décisions du protocole (graines, tailles, modèles)
run_all.py           commande unique
download_data.py     téléchargement d'ASAP-SAS
rubrics/             énoncés et grilles officiels (à remplir)
src/data.py          chargement, échelles de notes, découpage stratifié
src/prompts.py       prompts holistique, structuré, avec défense
src/perturb.py       gabarits de rallongement et d'injection
src/llm.py           client Ollama et correcteur simulé (tests)
src/grade.py         exécution des appels avec reprise
src/baselines.py     TF-IDF + ridge, longueur, majoritaire, humain-humain
src/metrics.py       QWK, MAE, Spearman, bootstrap apparié
src/analyze.py       tables, tests, ablations, figures
```

## Données et licence

ASAP-SAS (Hewlett Foundation, 2012). Jeu d'entraînement sur Zenodo sous licence CC BY 4.0
(https://zenodo.org/record/7641695). Les données ne sont pas redistribuées dans ce dépôt.

## Usage d'assistants IA

Le squelette de ce code a été préparé avec l'aide de Claude (Anthropic), puis vérifié et exécuté par le groupe.
À déclarer dans la section prévue de l'article.
