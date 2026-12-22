"""PySpark data-preparation pipeline for DVM-CAR 2.0.

Steps (cahier des charges, section 8):
  1. load the CSV files            5. join the tables
  2. explore structure / columns   6. link each ad to ONE front-view image
  3. clean missing values          7. select the relevant variables
  4. drop invalid ads + duplicates 8. write data/processed/manifest.csv
                                   9. export the cleaned data (parquet + csv)

Usage
-----
    python -m src.preprocessing.spark_pipeline \
        --csv-dir data/raw/csv --images-dir data/raw/images --out-dir data/processed

    # measure the pipeline on several data volumes
    python -m src.preprocessing.spark_pipeline --benchmark

If --images-dir does not exist / is empty, the manifest is still produced
(image_path empty, `has_image` = 0) so that the tabular model can be trained
before the images are downloaded.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
FRONT_VIEWPOINT = 0  # Predicted_viewpoint == 0 -> front view
SPLIT_SEED_SALT = "dvm-car-split-v1"

# Sanity bounds used to drop invalid ads
PRICE_MIN, PRICE_MAX = 500, 500_000
MILEAGE_MAX = 500_000
YEAR_MIN, YEAR_MAX = 1950, 2021


# --------------------------------------------------------------------------- #
# Spark session
# --------------------------------------------------------------------------- #
def get_spark(app_name: str = "DVM-CAR-preprocessing", driver_memory: str = "6g") -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def _strip_columns(df: DataFrame) -> DataFrame:
    """Some DVM files have leading spaces in their header ("  Genmodel")."""
    for c in df.columns:
        if c != c.strip():
            df = df.withColumnRenamed(c, c.strip())
    return df


def load_tables(spark: SparkSession, csv_dir: str | Path) -> dict[str, DataFrame]:
    csv_dir = Path(csv_dir)
    read = lambda name: _strip_columns(  # noqa: E731
        spark.read.option("header", True).option("inferSchema", False).option("escape", '"').csv(str(csv_dir / name))
    )
    return {
        "ad": read("Ad_table.csv"),
        "image": read("Image_table.csv"),
        "basic": read("Basic_table.csv"),
        "trim": read("Trim_table.csv"),
    }


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def _normalise_fuel(col):
    c = F.lower(F.trim(col))
    return (
        F.when(c.isNull(), None)
        .when(c.contains("plug-in"), "Plug-in Hybrid")
        .when(c.contains("hybrid"), "Hybrid")
        .when(c.contains("electric"), "Electric")
        .when(c == "diesel", "Diesel")
        .when(c == "petrol", "Petrol")
        .otherwise("Other")
    )


def clean_ads(ad: DataFrame, basic: DataFrame) -> DataFrame:
    """Type-cast, normalise and filter Ad_table."""
    df = (
        ad.select(
            F.trim("Adv_ID").alias("Adv_ID"),
            F.trim("Genmodel_ID").alias("Genmodel_ID"),
            F.trim("Maker").alias("Brand_ad"),
            F.trim("Genmodel").alias("Model_ad"),
            F.col("Adv_year").cast("int").alias("Adv_year"),
            F.col("Color"),
            F.col("Reg_year").cast("double").cast("int").alias("Registration_Year"),
            F.trim("Bodytype").alias("Body_Type"),
            # "1 mile" / "12,000" -> digits only
            F.regexp_replace("Runned_Miles", r"[^0-9.]", "").cast("double").alias("Mileage"),
            F.regexp_extract("Engin_size", r"([0-9]+(\.[0-9]+)?)", 1).cast("double").alias("Engine_Size"),
            F.trim("Gearbox").alias("Gearbox"),
            _normalise_fuel(F.col("Fuel_type")).alias("Fuel_Type"),
            # "Uknown" -> null
            F.col("Price").cast("double").alias("Price"),
            F.col("Seat_num").cast("double").alias("Seat_num"),
            F.col("Door_num").cast("double").alias("Door_num"),
        )
        .withColumn("Engine_Size", F.when(F.col("Engine_Size") > 0, F.col("Engine_Size")))
        # "Manual" etc. appear a handful of times as body types -> treat as missing
        .withColumn("Body_Type", F.when(F.col("Body_Type").isin("Manual", "Automatic"), None).otherwise(F.col("Body_Type")))
    )

    # Official brand / model names from Basic_table
    b = basic.select(
        F.trim("Genmodel_ID").alias("Genmodel_ID"),
        F.trim("Automaker").alias("Brand"),
        F.trim("Genmodel").alias("Model"),
    )
    df = (
        df.join(b, "Genmodel_ID", "left")
        .withColumn("Brand", F.coalesce("Brand", "Brand_ad"))
        .withColumn("Model", F.coalesce("Model", "Model_ad"))
        .drop("Brand_ad", "Model_ad")
    )

    valid = (
        F.col("Price").isNotNull()
        & F.col("Price").between(PRICE_MIN, PRICE_MAX)
        & F.col("Registration_Year").between(YEAR_MIN, YEAR_MAX)
        & (F.col("Registration_Year") <= F.col("Adv_year") + 1)
        & (F.col("Mileage").isNull() | F.col("Mileage").between(0, MILEAGE_MAX))
        & F.col("Brand").isNotNull()
        & F.col("Model").isNotNull()
    )
    df = df.filter(valid).dropDuplicates(["Adv_ID"])

    # The same car is sometimes re-listed: remove listings that are identical
    # on every descriptive column (keeps the first Adv_ID).
    dup_cols = ["Genmodel_ID", "Registration_Year", "Mileage", "Price", "Color", "Engine_Size", "Body_Type", "Gearbox", "Fuel_Type"]
    w = Window.partitionBy(*dup_cols).orderBy("Adv_ID")
    df = df.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1").drop("_rn")
    return df


def select_front_images(image: DataFrame) -> DataFrame:
    """Keep quality-checked front views and ONE image per ad (lowest image index)."""
    img = (
        image.filter((F.col("Predicted_viewpoint").cast("int") == FRONT_VIEWPOINT) & (F.trim("Quality_check") == "P"))
        .withColumn("Image_ID", F.trim("Image_ID"))
        # Image_ID = <Genmodel_ID>$$<ad index>$$<image index>  ->  Adv_ID = first two parts
        .withColumn("Adv_ID", F.regexp_extract("Image_ID", r"^(.+\$\$[0-9]+)\$\$[0-9]+$", 1))
        .withColumn("_img_idx", F.regexp_extract("Image_ID", r"\$\$([0-9]+)$", 1).cast("int"))
        .filter(F.col("Adv_ID") != "")
    )
    w = Window.partitionBy("Adv_ID").orderBy("_img_idx")
    return (
        img.withColumn("_rn", F.row_number().over(w))
        .filter("_rn = 1")
        .select("Adv_ID", "Image_ID", F.trim("Image_name").alias("Image_name"))
    )


def build_trim_lookup(trim: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Catalogue information from Trim_table, aggregated per (model, year) and per model.

    * Trim_New_Price : median list price of the trims of that model/year (new car)
    * Trim_CO2       : mean CO2 emission (g/km)
    """
    t = trim.select(
        F.trim("Genmodel_ID").alias("Genmodel_ID"),
        F.col("Year").cast("int").alias("Year"),
        F.col("Price").cast("double").alias("price"),
        F.col("Gas_emission").cast("double").alias("co2"),
    ).filter(F.col("price") > 0)
    by_year = t.groupBy("Genmodel_ID", "Year").agg(
        F.percentile_approx("price", 0.5).alias("Trim_New_Price"),
        F.avg(F.when(F.col("co2") > 0, F.col("co2"))).alias("Trim_CO2"),
    )
    by_model = t.groupBy("Genmodel_ID").agg(
        F.percentile_approx("price", 0.5).alias("Trim_New_Price_model"),
        F.avg(F.when(F.col("co2") > 0, F.col("co2"))).alias("Trim_CO2_model"),
    )
    return by_year, by_model


def attach_trim(df: DataFrame, by_year: DataFrame, by_model: DataFrame) -> DataFrame:
    df = (
        df.join(by_year, (df.Genmodel_ID == by_year.Genmodel_ID) & (df.Registration_Year == by_year.Year), "left")
        .drop(by_year.Genmodel_ID)
        .drop("Year")
        .join(by_model, "Genmodel_ID", "left")
        .withColumn("Trim_New_Price", F.coalesce("Trim_New_Price", "Trim_New_Price_model"))
        .withColumn("Trim_CO2", F.coalesce("Trim_CO2", "Trim_CO2_model"))
        .drop("Trim_New_Price_model", "Trim_CO2_model")
    )
    return df


def list_images(spark: SparkSession, images_dir: str | Path | None, project_root: Path,
                index_csv: Path) -> DataFrame | None:
    """Index the downloaded image files by file name (the DVM file name is unique).

    The listing is done on the driver and written to a small CSV that Spark reads
    natively: no Python worker is started (spark.createDataFrame on Python rows
    spawns Python workers, which are fragile on Windows). Spark ignores files starting with "_".
    """
    if not images_dir or not Path(images_dir).is_dir():
        return None
    rows = []
    for root, _dirs, files in os.walk(images_dir):
        for f in files:
            if Path(f).suffix.lower() in IMAGE_EXTS:
                full = (Path(root) / f).resolve()
                try:
                    rel = full.relative_to(project_root.resolve())
                except ValueError:
                    rel = full
                rows.append((f, rel.as_posix()))
    if not rows:
        return None
    index_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(index_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Image_name", "image_path"])
        w.writerows(rows)
    return (
        spark.read.option("header", True).option("escape", '"').csv(str(index_csv.resolve()))
        .dropDuplicates(["Image_name"])
    )


def assign_split(df: DataFrame, train: float = 0.70, val: float = 0.15) -> DataFrame:
    """Deterministic split on Adv_ID: an ad can never be in two sets."""
    bucket = F.pmod(F.xxhash64(F.concat(F.lit(SPLIT_SEED_SALT), F.col("Adv_ID"))), F.lit(10_000)) / 10_000.0
    return df.withColumn(
        "split", F.when(bucket < train, "train").when(bucket < train + val, "val").otherwise("test")
    )


MANIFEST_COLUMNS = [
    "image_path", "Image_name", "Adv_ID", "Genmodel_ID", "Brand", "Model", "Registration_Year", "Mileage",
    "Fuel_Type", "Engine_Size", "Body_Type", "Gearbox", "Door_num", "Seat_num", "Color", "Adv_year",
    "Trim_New_Price", "Trim_CO2", "has_image", "split", "Price",
]


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run_pipeline(
    spark: SparkSession,
    csv_dir: str | Path,
    images_dir: str | Path | None,
    out_dir: str | Path | None,
    project_root: Path,
    sample_fraction: float | None = None,
    require_images: bool = True,
    verbose: bool = True,
) -> dict:
    t0 = time.perf_counter()
    tables = load_tables(spark, csv_dir)
    ad_raw = tables["ad"]
    if sample_fraction:
        ad_raw = ad_raw.sample(fraction=sample_fraction, seed=42)

    stats: dict = {"raw_ads": ad_raw.count()}
    ads = clean_ads(ad_raw, tables["basic"]).cache()
    stats["valid_ads"] = ads.count()

    front = select_front_images(tables["image"])
    df = ads.join(front, "Adv_ID", "inner")
    by_year, by_model = build_trim_lookup(tables["trim"])
    df = attach_trim(df, by_year, by_model)

    index_csv = Path(out_dir or project_root / "data/processed") / "image_index.csv"
    files = list_images(spark, images_dir, project_root, index_csv)
    pandas_image_join = False
    if files is not None:
        try:
            stats["image_files_found"] = files.count()
        except Exception as e:  # fallback: do the image join with pandas on the driver
            print(f"WARNING: Spark could not read the image index ({type(e).__name__}); "
                  "joining images with pandas instead.")
            files, pandas_image_join = None, True
    if files is not None:
        df = df.join(files, "Image_name", "inner" if require_images else "left")
    else:
        df = df.withColumn("image_path", F.lit(None).cast("string"))
    df = df.withColumn("has_image", F.col("image_path").isNotNull().cast("int"))
    df = assign_split(df).select(*MANIFEST_COLUMNS).cache()

    stats["ads_with_front_image"] = df.count()
    stats["ads_with_image_file"] = df.filter("has_image = 1").count()
    stats["split_counts"] = {r["split"]: r["count"] for r in df.groupBy("split").count().collect()}

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        # CSV first (written by pandas, no Hadoop needed), so it is always up to date
        pdf = df.orderBy("Adv_ID").toPandas()
        if pandas_image_join:
            import pandas as pd

            idx = pd.read_csv(index_csv).drop_duplicates("Image_name")
            stats["image_files_found"] = len(idx)
            pdf = pdf.drop(columns="image_path").merge(idx, on="Image_name", how="inner" if require_images else "left")
            pdf["has_image"] = pdf.image_path.notna().astype(int)
            pdf = pdf[MANIFEST_COLUMNS]
            stats["ads_with_front_image"] = len(pdf)
            stats["ads_with_image_file"] = int(pdf.has_image.sum())
            stats["split_counts"] = pdf.split.value_counts().to_dict()
        pdf.to_csv(out_dir / "manifest.csv", index=False)
        print(f"manifest.csv written: {len(pdf)} rows, {int(pdf.has_image.sum())} with an image file")
        try:
            if pandas_image_join:
                raise RuntimeError("parquet skipped in pandas fallback mode")
            df.write.mode("overwrite").parquet(str(out_dir / "manifest.parquet"))
        except Exception as e:  # e.g. Windows without winutils.exe / HADOOP_HOME
            print(f"WARNING: parquet export skipped ({type(e).__name__}). manifest.csv is complete.")
        # Trim lookup used by the API to fill catalogue features from (model, year)
        by_year.toPandas().merge(
            pdf[["Genmodel_ID", "Brand", "Model"]].drop_duplicates(), on="Genmodel_ID"
        ).to_csv(out_dir / "trim_lookup.csv", index=False)
        with open(out_dir / "data_quality.json", "w") as f:
            json.dump(stats, f, indent=2)

    stats["seconds"] = round(time.perf_counter() - t0, 2)
    ads.unpersist()
    df.unpersist()
    if verbose:
        print(json.dumps(stats, indent=2))
    return stats


def benchmark(spark, csv_dir, out_csv: Path, fractions=(0.1, 0.25, 0.5, 1.0), project_root=Path(".")):
    """Measure the pipeline on several data volumes (section 8)."""
    import pandas as pd

    run_pipeline(spark, csv_dir, None, None, project_root, sample_fraction=0.05, verbose=False)  # JVM warm-up
    rows = []
    for frac in fractions:
        s = run_pipeline(spark, csv_dir, None, None, project_root, sample_fraction=None if frac == 1.0 else frac, verbose=False)
        rows.append({"fraction": frac, "raw_ads": s["raw_ads"], "valid_ads": s["valid_ads"],
                     "manifest_rows": s["ads_with_front_image"], "seconds": s["seconds"]})
        print(rows[-1])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return rows


def main():
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv-dir", default=root / "data/raw/csv")
    p.add_argument("--images-dir", default=root / "data/raw/images")
    p.add_argument("--out-dir", default=root / "data/processed")
    p.add_argument("--keep-ads-without-file", action="store_true",
                   help="keep ads whose image file is not on disk (has_image=0)")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--driver-memory", default="6g")
    a = p.parse_args()
    print("spark_pipeline v3 (JVM-only image index + pandas fallback)", flush=True)

    spark = get_spark(driver_memory=a.driver_memory)
    spark.sparkContext.setLogLevel("ERROR")
    if a.benchmark:
        benchmark(spark, a.csv_dir, root / "results/spark_scaling.csv", project_root=root)
    else:
        run_pipeline(spark, a.csv_dir, a.images_dir, a.out_dir, root, require_images=not a.keep_ads_without_file)
    spark.stop()


if __name__ == "__main__":
    main()
