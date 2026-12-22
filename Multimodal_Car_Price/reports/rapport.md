# Rapport — Estimation du prix des voitures d'occasion par Deep Learning multimodal et Big Data

## 1. Contexte et problématique

L'objectif est d'estimer le prix d'une voiture d'occasion à partir de ses caractéristiques techniques, de sa photo, ou des deux,
puis de comparer ces trois approches. Les données proviennent du dataset académique DVM-CAR 2.0 (marché britannique) : les prix
sont donc exprimés en livres sterling et le système ne prétend pas estimer le marché tunisien.

## 2. Données

| Fichier | Lignes | Utilisation |
|---|---|---|
| Ad_table.csv | 268 255 | annonces : prix (cible), année, kilométrage, carburant, cylindrée, carrosserie, boîte, portes, sièges |
| Image_table.csv | 1 451 784 | identifiant, nom de fichier, point de vue prédit, contrôle qualité des images |
| Basic_table.csv | 1 011 | noms officiels des marques et modèles |
| Trim_table.csv | 335 562 | versions : prix catalogue neuf, CO₂, cylindrée |
| Price_table / Sales_table | 6 333 / 773 | non utilisés dans la première version |

Constats de l'exploration (notebook 01) :

* 1 145 prix non renseignés (« Uknown »), kilométrages textuels (« 1 mile »), cylindrées au format « 2.0L ».
* 13 libellés de carburant, regroupés en 6 classes (Petrol, Diesel, Hybrid, Plug-in Hybrid, Electric, Other).
* Les prix suivent une distribution très asymétrique (médiane ≈ £12 500, max ≈ £460k) : le modèle prédit le **log du prix**.
* `Predicted_viewpoint = 0` et `Quality_check = P` donnent 61 838 images de face validées, mais elles ne couvrent que
  ~56 000 annonces distinctes, car plusieurs images peuvent appartenir à la même annonce.
* `Image_ID = <Genmodel_ID>$$<n° annonce>$$<n° image>`, d'où `Adv_ID = <Genmodel_ID>$$<n° annonce>` : c'est la clé de jointure image ↔ annonce.

## 3. Pipeline Big Data (PySpark 3.5.7, mode local)

1. Chargement des CSV (en-têtes nettoyés).
2. Conversion des types, normalisation du carburant et de la cylindrée.
3. Filtres de validité : prix entre £500 et £500 000, année entre 1950 et 2021 (et pas après l'année de l'annonce + 1), kilométrage ≤ 500 000, marque et modèle connus.
4. Suppression des doublons : `Adv_ID`, puis annonces republiées identiques sur toutes les colonnes descriptives.
5. Jointure avec Basic_table (noms officiels).
6. Images de face validées, **une image par annonce** (la première), ce qui évite qu'une même voiture apparaisse plusieurs fois.
7. Jointure avec Trim_table, agrégée par (modèle, année) avec repli sur le modèle : prix catalogue neuf médian et CO₂ moyen.
8. Association aux fichiers présents sur le disque (index par nom de fichier).
9. Séparation 70/15/15 par hachage déterministe de `Adv_ID` (pas de fuite entre ensembles).
10. Export : `manifest.csv`, `manifest.parquet`, `trim_lookup.csv`, `data_quality.json`.

| Étape | Annonces |
|---|---|
| Annonces brutes | 268 255 |
| Annonces valides après nettoyage | 264 655 |
| Annonces avec une image de face validée | **55 614** |
| Train / Validation / Test | 38 846 / 8 373 / 8 395 |

**Passage à l'échelle** (`results/spark_scaling.csv`, 4 cœurs, après préchauffage de la JVM ; la table Image de 1,45 M lignes est lue entièrement à chaque fois) :

| Fraction de Ad_table | Annonces brutes | Lignes du manifest | Temps (s) |
|---|---|---|---|
| 10 % | 26 606 | 5 556 | 3,8 |
| 25 % | 67 096 | 14 026 | 4,0 |
| 50 % | 134 136 | 27 837 | 4,9 |
| 100 % | 268 255 | 55 614 | 6,1 |

Le temps augmente bien moins vite que le volume : le coût fixe (lecture de la table Image, planification Spark) domine à ce volume.

## 4. Prétraitement des variables

* Catégorielles : Brand, Model, Fuel_Type, Body_Type, Gearbox → indices (avec une classe `<UNK>`) → couches d'embedding.
* Numériques : Registration_Year, Mileage, Engine_Size, Door_num, Seat_num, Trim_New_Price, Trim_CO2 ; log1p pour Mileage et Trim_New_Price, puis standardisation.
* Valeurs manquantes : d'abord les valeurs du catalogue Trim (modèle, année), puis la médiane du modèle, puis la médiane globale.
  L'utilisateur peut ainsi laisser vides la cylindrée, les portes ou les sièges.
* Cible : log(prix) standardisé, reconverti en £ à la prédiction.
* Tout est ajusté sur le train uniquement et sauvegardé dans `models/preprocessor.json`, que l'API réutilise à l'identique.
* Images : redimensionnement à 224 × 224 et normalisation ImageNet. Pour le fine-tuning, augmentation légère (recadrage, miroir, couleurs).

## 5. Modèles

* **MLP tabulaire** : embeddings + variables numériques → Linear(256) → BatchNorm → ReLU → Dropout(0,2) → Linear(128) → … → Linear(1).
* **CNN image** : MobileNetV2 pré-entraîné ImageNet, backbone gelé → vecteur de 1280 → Dropout → Linear(256) → ReLU → Linear(1).
  Option de fine-tuning limité des derniers blocs (`--unfreeze-last`).
* **Fusion multimodale** : features CNN (1280 → 256) ‖ features MLP (128) → concaténation (384) → Linear(128) → ReLU → Dropout → Linear(1).

Entraînement : AdamW, perte Smooth L1 sur le log-prix standardisé, ReduceLROnPlateau, early stopping sur le MAE de validation,
précision mixte (AMP) sur GPU. Avec le backbone gelé, les features sont calculées une seule fois puis mises en cache,
ce qui convient à une RTX 2050 (4 Go). Pour le fine-tuning : batch de 8 et chargement progressif des images.

## 6. Résultats

Métriques sur l'ensemble de test (prix en £) :

| Modèle | MAE | RMSE | R² | MAPE |
|---|---|---|---|---|
| MLP — Tabulaire | 1 731 | 8 232 | 0,848 | 9,7 % |
| CNN — Image | à calculer | à calculer | à calculer | |
| Fusion multimodale | à calculer | à calculer | à calculer | |

* Sur la validation, le MLP obtient MAE = £1 645, RMSE = £4 658 et R² = 0,946 (meilleure époque : 50).
* Le RMSE de test est tiré vers le haut par quelques supercars très rares (Mercedes SLR McLaren, Ferrari Scuderia Spider… vendues entre £275k et £450k,
  prédites entre £30k et £105k). Sans les 10 plus grosses erreurs, le MAE de test passe à ≈ £1 520.
* Les modèles image et multimodal sont implémentés et testés de bout en bout (pipeline → entraînement → évaluation → API),
  mais leurs métriques doivent être calculées sur la machine disposant des images Front View (`python -m src.evaluation.evaluate`).
  Conformément au cahier des charges, aucune performance n'est annoncée avant cet entraînement.

Figures : `results/figures/` (distribution des prix, prix médian par année, comparaison des métriques, prédit/réel, MAE par tranche de prix).

## 7. Application

* **Backend FastAPI** : `/api/metadata` (listes du formulaire), `/api/predict/{tabular|image|multimodal}`. Validation des champs
  (obligatoires, bornes), validation des images (format JPEG/PNG/WEBP, intégrité, taille max 10 Mo, taille min 32 px), erreurs 422 explicites,
  503 si un modèle n'est pas encore entraîné.
* **Frontend React** : page d'accueil, page d'estimation (choix du mode, formulaire avec modèles filtrés selon la marque, glisser-déposer d'image
  avec aperçu), page de résultat (prix en £, fourchette indicative basée sur l'erreur de validation, mode utilisé, résumé des entrées). Interface responsive.

## 8. Tests

17 tests pytest (13 passent avec le modèle tabulaire seul ; les 4 tests des modes image et multimodal passent avec les modèles de test et s'activent une fois les vrais modèles entraînés) : préprocesseur (aller-retour, catégories inconnues, valeurs manquantes), formes des trois modèles, gel du backbone,
métriques, cohérence du manifest (unicité, correspondance Adv_ID ↔ nom d'image, pas de fuite entre ensembles, fichiers présents) et
API (trois modes, champs manquants, valeurs invalides, fichier non image, image trop petite).

## 9. Limites

* Marché britannique, annonces de 2018 à 2021 : le modèle ne s'applique pas directement au marché tunisien.
* Une seule vue (de face) : l'état réel du véhicule (rayures, intérieur) est peu visible.
* Les voitures rares ou de collection sont mal estimées (peu d'exemples).
* Le prix catalogue neuf provient d'une agrégation par modèle et année, pas de la version exacte.

## 10. Perspectives

Autres angles de vue, autres backbones (EfficientNet, ConvNeXt-Tiny), optimisation des hyperparamètres, fusion par attention,
historique des estimations, adaptation au marché tunisien avec un dataset local.
