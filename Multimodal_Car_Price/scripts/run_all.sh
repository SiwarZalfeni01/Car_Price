#!/usr/bin/env bash
# Pipeline complet : PySpark -> 3 modèles -> comparaison. À lancer depuis la racine du projet.
set -euo pipefail
python -m src.preprocessing.spark_pipeline            # manifest.csv (+ images si data/raw/images est rempli)
python -m src.preprocessing.spark_pipeline --benchmark
python -m src.training.train --model tabular --epochs 80 --patience 10 --refit-preprocessor
python -m src.training.train --model image --batch-size 8 --epochs 40
python -m src.training.train --model multimodal --batch-size 8 --epochs 60
python -m src.evaluation.evaluate
