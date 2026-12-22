"""Generate the five project notebooks (python scripts/build_notebooks.py)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
SETUP = """import sys, os
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)"""


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c) for c in cells]
    return n


notebooks = {
    "01_exploration.ipynb": [
        "md:# 01 — Exploration du dataset DVM-CAR 2.0\nObjectif : comprendre la structure des fichiers CSV, vérifier les identifiants et faire un premier bilan de qualité.",
        SETUP,
        """import pandas as pd, numpy as np, matplotlib.pyplot as plt
CSV = ROOT / "data/raw/csv"
tables = {n: pd.read_csv(CSV / f"{n}.csv", dtype=str) for n in ["Ad_table", "Image_table", "Basic_table", "Trim_table", "Price_table", "Sales_table"]}
for n, t in tables.items():
    t.columns = t.columns.str.strip()
    print(f"{n:12s} {t.shape[0]:>9,} lignes  {t.shape[1]:>3} colonnes  -> {list(t.columns)[:8]}")""",
        "md:## Table des annonces (Ad_table)",
        """ad = tables["Ad_table"].copy()
ad["Price_num"] = pd.to_numeric(ad.Price, errors="coerce")
print("Prix non numériques :", ad.Price[ad.Price_num.isna()].value_counts().to_dict())
ad.isna().mean().sort_values(ascending=False).round(3).to_frame("taux de valeurs manquantes")""",
        """ad.Price_num.describe().round(0)""",
        """fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
ad.Price_num.clip(upper=100_000).plot.hist(bins=80, ax=axes[0], color="#257de0")
axes[0].set_title("Distribution des prix (£, tronquée à 100k)", loc="left")
np.log10(ad.Price_num.dropna()).plot.hist(bins=80, ax=axes[1], color="#257de0")
axes[1].set_title("log10(prix) : distribution proche d'une normale", loc="left")
for a in axes: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); (ROOT / "results/figures").mkdir(parents=True, exist_ok=True)
plt.savefig(ROOT / "results/figures/eda_price_distribution.png", dpi=150); plt.show()""",
        """ad["Reg_year_num"] = pd.to_numeric(ad.Reg_year, errors="coerce")
med = ad[ad.Reg_year_num >= 2000].groupby("Reg_year_num").Price_num.median()
ax = med.plot(marker="o", color="#257de0", figsize=(8, 3.5)); ax.set_title("Prix médian par année d'immatriculation", loc="left")
ax.set_ylabel("£"); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(ROOT / "results/figures/eda_price_by_year.png", dpi=150); plt.show()""",
        """ad.Maker.value_counts().head(15).sort_values().plot.barh(color="#257de0", figsize=(7, 4.5), title="15 marques les plus représentées"); plt.show()""",
        "md:## Images : points de vue et contrôle qualité\n`Predicted_viewpoint = 0` correspond à la vue de face ; `Quality_check = P` aux images validées. Leur intersection forme la sélection *Front View* (~61 800 images).",
        """im = tables["Image_table"]
print(im.Predicted_viewpoint.value_counts().to_dict())
front = im[(im.Predicted_viewpoint == "0") & (im.Quality_check == "P")].copy()
print("images de face validées :", len(front))""",
        "md:## Vérification des identifiants\n`Image_ID = <Genmodel_ID>$$<n° annonce>$$<n° image>` → `Adv_ID = <Genmodel_ID>$$<n° annonce>`.",
        """front["Adv_ID"] = front.Image_ID.str.rsplit("$$", n=1).str[0]
print("annonces distinctes avec une image de face :", front.Adv_ID.nunique())
print("dont présentes dans Ad_table :", front.Adv_ID.drop_duplicates().isin(ad.Adv_ID).sum())
valid = ad[ad.Price_num.notna()]
print("dont avec un prix valide :", front.Adv_ID.drop_duplicates().isin(valid.Adv_ID).sum())
print("Genmodel_ID d'Ad_table présents dans Basic_table :", ad.Genmodel_ID.isin(tables["Basic_table"].Genmodel_ID).mean().round(4))""",
        "md:**Bilan** : ~61 800 images de face mais seulement ~56 000 annonces distinctes (plusieurs images par annonce) : on garde une image par annonce. Quelques prix « Uknown », kilométrages textuels (« 1 mile »), cylindrées au format « 2.0L » : le nettoyage est fait dans le pipeline PySpark (notebook 02).",
    ],
    "02_pyspark_preprocessing.ipynb": [
        "md:# 02 — Pipeline Big Data avec PySpark\nLe code complet est dans `src/preprocessing/spark_pipeline.py`. Ce notebook l'exécute étape par étape et mesure ses performances.",
        SETUP,
        """from src.preprocessing import spark_pipeline as sp
from pyspark.sql import functions as F
spark = sp.get_spark(); spark.sparkContext.setLogLevel("ERROR")
t = sp.load_tables(spark, ROOT / "data/raw/csv")
for n, df in t.items(): print(n, df.count(), df.columns[:6])""",
        "md:## Nettoyage des annonces",
        """ads = sp.clean_ads(t["ad"], t["basic"]).cache()
print("annonces valides :", ads.count())
ads.select("Brand", "Model", "Registration_Year", "Mileage", "Engine_Size", "Fuel_Type", "Price").show(5)""",
        """ads.groupBy("Fuel_Type").agg(F.count("*").alias("n"), F.round(F.expr("percentile_approx(Price, 0.5)")).alias("prix_median")).orderBy(F.desc("n")).show()""",
        "md:## Sélection des images de face et jointure",
        """front = sp.select_front_images(t["image"])
by_year, by_model = sp.build_trim_lookup(t["trim"])
joined = sp.attach_trim(ads.join(front, "Adv_ID"), by_year, by_model)
print("annonces avec image de face :", joined.count())""",
        "md:## Pipeline complet → `data/processed/manifest.csv`",
        """stats = sp.run_pipeline(spark, ROOT / "data/raw/csv", ROOT / "data/raw/images", ROOT / "data/processed", ROOT, require_images=False)""",
        """import pandas as pd
m = pd.read_csv(ROOT / "data/processed/manifest.csv")
print(m.split.value_counts()); m.head()""",
        "md:## Mesure sur plusieurs volumes de données",
        """rows = sp.benchmark(spark, ROOT / "data/raw/csv", ROOT / "results/spark_scaling.csv", project_root=ROOT)
pd.DataFrame(rows)""",
        """spark.stop()""",
    ],
    "03_tabular_model.ipynb": [
        "md:# 03 — Modèle tabulaire (MLP)\nEmbeddings des variables catégorielles + variables numériques standardisées → couches cachées (ReLU, Dropout) → log-prix.",
        SETUP,
        """from src.training.train import train, parse_args
metrics = train(parse_args(["--model", "tabular", "--epochs", "80", "--patience", "10"]))""",
        """import pandas as pd, matplotlib.pyplot as plt
h = pd.read_csv(ROOT / "results/history_tabular.csv")
ax = h.plot(x="epoch", y="val_MAE", figsize=(7, 3.5), color="#257de0", legend=False, title="MAE de validation (£)")
ax.spines[["top", "right"]].set_visible(False); plt.show()""",
    ],
    "04_image_model.ipynb": [
        "md:# 04 — Modèle image (MobileNetV2)\nPrérequis : images *Front View* dans `data/raw/images/` puis relancer le pipeline PySpark (notebook 02).\n\nBackbone pré-entraîné ImageNet **gelé** : les features (1280-d) sont calculées une fois et mises en cache, puis seule la tête de régression est entraînée. Option `--unfreeze-last 2 --no-cache` pour un fine-tuning limité.",
        SETUP,
        """import torch; print("CUDA :", torch.cuda.is_available())
from src.training.train import train, parse_args
metrics = train(parse_args(["--model", "image", "--batch-size", "8", "--epochs", "40"]))""",
        """# Fine-tuning limité des 2 derniers blocs (optionnel, plus long)
# metrics_ft = train(parse_args(["--model", "image", "--batch-size", "8", "--epochs", "8", "--unfreeze-last", "2", "--no-cache", "--lr", "3e-4"]))""",
    ],
    "05_multimodal_model.ipynb": [
        "md:# 05 — Modèle multimodal et comparaison\nCNN (MobileNetV2) → features visuelles ; MLP → features tabulaires ; concaténation → régression.",
        SETUP,
        """from src.training.train import train, parse_args
metrics = train(parse_args(["--model", "multimodal", "--batch-size", "8", "--epochs", "60"]))""",
        "md:## Comparaison des trois modèles sur le même ensemble de test",
        """from src.evaluation.evaluate import run
table = run(ROOT / "models", ROOT / "data/processed/manifest.csv", ROOT / "results")
table""",
        """from IPython.display import Image, display
for f in ["metrics_comparison", "pred_vs_actual", "mae_by_price_band"]:
    display(Image(filename=str(ROOT / f"results/figures/{f}.png")))""",
    ],
}

NB.mkdir(exist_ok=True)
for name, cells in notebooks.items():
    nbf.write(nb(cells), NB / name)
    print("wrote", NB / name)
