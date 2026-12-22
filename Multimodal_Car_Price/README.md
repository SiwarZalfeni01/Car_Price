# Estimation intelligente du prix des voitures d'occasion — Deep Learning multimodal & Big Data

Application qui estime le prix (en **£**, marché britannique) d'une voiture d'occasion selon trois modes :

| Mode | Entrée | Modèle |
|---|---|---|
| Image | une photo (vue de face) | MobileNetV2 pré-entraîné (gelé) + tête de régression |
| Caractéristiques | formulaire | MLP avec embeddings |
| Multimodal | photo + formulaire | CNN + MLP → concaténation → régression |

Données : **DVM-CAR 2.0** (https://deepvisualmarketing.github.io/), usage recherche/enseignement non commercial.

```
Multimodal_Car_Price/
├── data/raw/csv/            ← les 6 CSV de tables_V2.0.zip
├── data/raw/images/         ← les images « Front View » (Confirmed_fronts)
├── data/processed/          ← manifest.csv, manifest.parquet, trim_lookup.csv, data_quality.json
├── notebooks/               ← 01 → 05
├── src/preprocessing/       ← spark_pipeline.py (PySpark), features.py (encodage / normalisation)
├── src/models/networks.py   ← MLP, CNN, fusion
├── src/training/            ← train.py, data.py (datasets, cache des features CNN)
├── src/evaluation/          ← metrics.py, evaluate.py (tableau comparatif + figures)
├── src/inference.py         ← chargement des modèles + prédiction (partagé avec l'API)
├── backend/                 ← FastAPI : main.py, routes/, services/
├── frontend/                ← React (Vite)
├── models/                  ← preprocessor.json, tabular_model.pth, image_model.pth, multimodal_model.pth
├── results/                 ← métriques, historique, comparaison, figures
├── reports/rapport.md       ← rapport
├── tests/                   ← pytest
└── scripts/                 ← run_all.sh, build_notebooks.py, make_synthetic_images.py
```

## 1. Installation

Prérequis : Python 3.12, Java 17 (pour Spark), Node 18+.

```bash
python -m venv .venv && source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # GPU RTX 2050
pip install -r requirements.txt
cd frontend && npm install && cd ..
```

Sous Windows, PySpark a aussi besoin de `JAVA_HOME` (et éventuellement `winutils.exe` / `HADOOP_HOME` pour écrire le parquet).

## 2. Données

1. Décompresser `tables_V2.0.zip` dans `data/raw/csv/`.
2. Télécharger la sélection **Front View** (≈ 730 Mo, ~61 800 images) depuis le site DVM-CAR et la décompresser dans `data/raw/images/`
   (n'importe quelle arborescence : les images sont retrouvées par leur nom de fichier, qui est unique dans DVM).

## 3. Pipeline Big Data (PySpark)

```bash
python -m src.preprocessing.spark_pipeline              # -> data/processed/manifest.csv
python -m src.preprocessing.spark_pipeline --benchmark  # -> results/spark_scaling.csv
```

Étapes : chargement des CSV → nettoyage (prix « Uknown », kilométrage texte, cylindrée « 2.0L », normalisation du carburant, bornes de validité) →
suppression des doublons (Adv_ID et annonces republiées identiques) → jointure Basic (marque/modèle officiels) →
sélection des images de face validées (`Predicted_viewpoint = 0`, `Quality_check = P`), **une image par annonce** →
jointure Trim (prix catalogue neuf et CO₂ par modèle/année) → association aux fichiers image présents sur le disque →
séparation train/val/test (70/15/15) par hachage de `Adv_ID` (une annonce ne peut pas être dans deux ensembles).

Sans images sur le disque, le manifest est quand même créé (`has_image = 0`) pour entraîner le modèle tabulaire.

## 4. Entraînement et évaluation

```bash
python -m src.training.train --model tabular --epochs 80 --patience 10 --refit-preprocessor
python -m src.training.train --model image       --batch-size 8
python -m src.training.train --model multimodal  --batch-size 8
python -m src.evaluation.evaluate                # tableau MAE / RMSE / R² + figures sur le même test
```

Ou tout d'un coup : `bash scripts/run_all.sh`.

* Backbone gelé par défaut : les features MobileNetV2 sont calculées **une seule fois** (mise en cache dans `data/processed/`),
  ce qui rend l'entraînement rapide même avec 4 Go de VRAM.
* Fine-tuning limité : `--unfreeze-last 2 --no-cache --lr 3e-4` (images chargées progressivement, augmentation de données, batch 8, AMP sur GPU).
* Essai rapide : `--max-samples 3000`.
* **Important** : après avoir ajouté les images et relancé le pipeline, réentraînez le modèle tabulaire avec `--refit-preprocessor` pour que les
  trois modèles partagent le même préprocesseur et soient comparés sur le même ensemble de test.

## 5. Application

```bash
uvicorn backend.main:app --port 8000      # API : http://localhost:8000/docs
cd frontend && npm run dev                # interface : http://localhost:5173
```

Pour la démo, `cd frontend && npm run build` puis seulement `uvicorn backend.main:app` : l'API sert aussi l'interface sur http://localhost:8000.

Endpoints : `GET /api/health`, `GET /api/metadata`, `POST /api/predict/tabular` (JSON), `POST /api/predict/image` (multipart `file`),
`POST /api/predict/multimodal` (multipart `file` + champs du formulaire). Un mode dont le modèle n'est pas entraîné renvoie 503.

## 6. Tests

```bash
pytest -q tests
```

Les tests couvrent le préprocesseur, les formes des modèles, la cohérence du manifest (une image par annonce, Adv_ID ↔ nom d'image,
pas de fuite entre ensembles, fichiers existants) et l'API (trois modes, champs manquants, valeurs invalides, fichiers non image).
Les tests d'un mode sont ignorés tant que son modèle n'est pas entraîné.

Pour tester toute la chaîne image avant d'avoir téléchargé les vraies images :

```bash
python scripts/make_synthetic_images.py --n 1500 --out /tmp/smoke/images
python -m src.preprocessing.spark_pipeline --images-dir /tmp/smoke/images --out-dir /tmp/smoke/processed
python -m src.training.train --model image --no-pretrained --epochs 3 --manifest /tmp/smoke/processed/manifest.csv --models-dir /tmp/smoke/models --results-dir /tmp/smoke/results
```

(les métriques obtenues sur ces images factices n'ont aucune valeur).

## 7. Résultats actuels

| Modèle | MAE (£) | RMSE (£) | R² | MAPE (%) |
|---|---|---|---|---|
| MLP — Tabulaire | 1 731 | 8 232 | 0,848 | 9,7 |
| CNN — Image | à calculer (images requises) | | | |
| Fusion multimodale | à calculer (images requises) | | | |

Test : 8 395 annonces. Le RMSE est dominé par une dizaine de supercars rares (> £200k) ; sans les 10 plus grosses erreurs, le MAE tombe à ≈ £1 520.
Détails dans `reports/rapport.md`.
