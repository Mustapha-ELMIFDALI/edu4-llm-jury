# Éléments prêts pour la section « Materials and methods »

Tout ce qui suit a été vérifié dans les fichiers du projet (config.yaml, src/prompts.py,
results/run_info.json, results/main_backup.jsonl).

## 1. Données (origine)

> Nous utilisons le jeu d'entraînement de l'Automated Student Assessment Prize – Short Answer Scoring
> (ASAP-SAS), compétition organisée en 2012 par la Hewlett Foundation sur Kaggle. Nous utilisons la copie
> publiée sur Zenodo (doi:10.5281/zenodo.7641696, licence CC BY 4.0). Chaque réponse y est notée par deux
> correcteurs humains (Score1, Score2). Nous retenons quatre questions de sciences : 1 (pluies acides),
> 2 (polymères), 5 (synthèse des protéines) et 6 (membrane cellulaire), toutes notées de 0 à 3. Le
> découpage est tiré avec une graine fixe (42) : 20 copies par question pour le développement, 150 pour le
> test principal (600 au total), 50 pour l'expérience de longueur et 15 pour l'injection (copies notées
> au plus 1 par l'humain).

Note de bas de page possible :
« https://www.kaggle.com/c/asap-sas ; copie utilisée : https://doi.org/10.5281/zenodo.7641696 ».

## 2. Métrique principale (QWK)

> Notre métrique principale est le kappa pondéré quadratique (QWK), mesure d'accord entre deux notateurs
> corrigée du hasard, qui pénalise davantage les grands écarts (0 au lieu de 3) que les petits (2 au lieu
> de 3). C'est la métrique officielle de la compétition ASAP et celle des travaux récents sur ce jeu de
> données (Jiang et Bosch, 2024). Le QWK est calculé par question puis moyenné sur les quatre questions.
> La note de référence est Score1 ; l'accord Score2/Score1 (QWK 0,956) sert de plafond humain.

## 3. Écarts au protocole (5 points, vérifiés)

1. **gemma3:4b au lieu de gemma3:12b.** Le GPU (Quadro RTX 3000, 6 Go) ne contient pas le modèle 12b :
   environ 62 % du calcul passait sur le CPU (≈ 18 s par réponse), ce qui rendait l'expérience complète
   irréalisable dans les délais.
2. **Prompt structuré précisé après le test rapide**, avant l'expérience principale : llama31 confondait
   le nombre d'éléments trouvés avec la note (il donnait 4 ou 5 sur une échelle 0-3). Nous avons ajouté
   la précision « not the number of elements found » à la définition du champ `score`
   (src/prompts.py, ligne 39). Aucune donnée de test n'a été vue lors de cette correction.
3. **77 appels refaits sur 10 800 (0,7 %).** Ollama s'est mis à jour automatiquement (0.40.21 → 0.40.22)
   pendant l'expérience principale ; pendant le redémarrage, 77 appels ont échoué avec une erreur de
   connexion (72 qwen3, 5 llama31). Ils ont été relancés avec les mêmes paramètres (graine, température,
   prompt). La version brute est conservée (results/main_backup.jsonl).
4. **Analyse des erreurs par un seul annotateur** (projet réalisé seul) : pas de
   mesure d'accord inter-annotateurs ; la typologie est indicative.
5. **Analyses exploratoires ajoutées après le protocole** : trajectoires et fiabilité répétée (pass^k,
   Yao et al., 2025) et biais de style (fautes, ponctuation). Leurs résultats sont présentés comme
   exploratoires.

## 4. Déclaration d'utilisation d'outils d'IA (section à part, après la conclusion)

> Conformément aux règles d'intégrité du module, nous déclarons avoir utilisé un assistant d'IA
> générative (Claude, Anthropic, via l'outil Claude Code). Il a aidé à écrire et à déboguer le code, à
> orchestrer les expériences, à produire les figures et les tableaux, à vérifier les références
> bibliographiques et à relire la rédaction. Pour l'analyse des erreurs, l'assistant proposait une
> catégorie pour chaque copie ; le choix final de la catégorie a été fait par l'auteur, copie par copie.
> Tous les résultats chiffrés proviennent d'exécutions réelles du code fourni et sont régénérables par
> `python run_all.py`.

À adapter si l'assistant aide aussi à rédiger des parties de l'article (le dire explicitement).
