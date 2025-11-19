# src/pyspark/pipeline_pyspark.py

import os
from pathlib import Path

import yaml
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


# ---------- Configuration ----------

def load_settings(path: str = "settings.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------- Chargement ----------

def load_customers_spark(spark: SparkSession, in_dir: str) -> DataFrame:
    path = os.path.join(in_dir, "customers.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(path)
    )


def load_refunds_spark(spark: SparkSession, in_dir: str) -> DataFrame:
    path = os.path.join(in_dir, "refunds.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(path)
    )


def load_orders_spark(spark: SparkSession, in_dir: str) -> DataFrame:
    # On lit directement tous les fichiers JSON avec un wildcard
    path = os.path.join(in_dir, "orders_2025-03-*.json")
    return spark.read.json(path)


# ---------- Transformations ----------

def transform_customers_spark(customers: DataFrame) -> DataFrame:
    # Normalisation du booléen is_active (équivalent de controle_bool)
    # On convertit en string, on nettoie, puis on teste l'appartenance à la liste
    customers = customers.withColumn(
        "is_active_str",
        F.lower(F.trim(F.col("is_active").cast("string")))
    ).withColumn(
        "is_active",
        F.col("is_active_str").isin("1", "true", "yes", "y", "t")
    ).drop("is_active_str")

    customers = (
        customers
        .withColumn("customer_id", F.col("customer_id").cast("string"))
        .withColumn("city", F.col("city").cast("string"))
    )
    return customers


def transform_refunds_spark(refunds: DataFrame) -> DataFrame:
    refunds = (
        refunds
        .withColumn("amount", F.col("amount").cast("double"))
        .fillna({"amount": 0.0})
        .withColumn("created_at", F.col("created_at").cast("string"))
    )
    return refunds


def transform_orders_spark(customers: DataFrame,
                           refunds: DataFrame,
                           orders: DataFrame,
                           out_dir: str) -> tuple[DataFrame, DataFrame]:
    """
    Retourne:
      - per_order (DF Spark)
      - agg (DF Spark)
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # 1) Filtrer les commandes payées
    orders = orders.filter(F.col("payment_status") == "paid")

    # 2) Explosion des items
    # On suppose que "items" est un array<struct<qty:..., unit_price:..., ...>>
    orders2 = orders.withColumn("item", F.explode("items"))
    orders2 = (
        orders2
        .withColumn("item_qty", F.col("item.qty"))
        .withColumn("item_unit_price", F.col("item.unit_price"))
        .drop("item")
        .drop("items")
    )

    # 3) Gestion des prix négatifs
    neg_mask = F.col("item_unit_price") < 0
    rejects = orders2.filter(neg_mask)
    if rejects.count() > 0:
        # On écrit les rejets pour rester proche de la version pandas (optionnel pour les tests)
        rejects_path = os.path.join(out_dir, "rejects_items_spark.csv")
        (
            rejects
            .coalesce(1)  # pour un seul fichier, pratique en exercice
            .write
            .option("header", True)
            .mode("overwrite")
            .csv(rejects_path)
        )
    orders2 = orders2.filter(~neg_mask)

    # 4) Déduplication sur order_id (garder la première created_at)
    w = Window.partitionBy("order_id").orderBy("created_at")
    orders3 = (
        orders2
        .withColumn("rn", F.row_number().over(w))
        .filter(F.col("rn") == 1)
        .drop("rn")
    )

    # 5) Agrégat per_order
    orders3 = orders3.withColumn(
        "line_gross", F.col("item_qty") * F.col("item_unit_price")
    )
    per_order = (
        orders3
        .groupBy("order_id", "customer_id", "channel", "created_at")
        .agg(
            F.sum("item_qty").alias("items_sold"),
            F.sum("line_gross").alias("gross_revenue_eur"),
        )
    )

    # 6) Jointure clients + filtre is_active
    per_order = (
        per_order
        .join(
            customers.select("customer_id", "city", "is_active"),
            on="customer_id",
            how="left",
        )
        .filter(F.col("is_active") == True)
    )

    # 7) Colonne order_date
    # On suppose created_at en string 'YYYY-MM-DD HH:MM:SS'
    per_order = per_order.withColumn(
        "order_date",
        F.to_date("created_at")
    )

    # 8) Jointure refunds
    refunds_sum = (
        refunds
        .groupBy("order_id")
        .agg(F.sum("amount").alias("refunds_eur"))
    )
    per_order = (
        per_order
        .join(refunds_sum, on="order_id", how="left")
        .fillna({"refunds_eur": 0.0})
    )

    # 9) Agrégat final
    agg = (
        per_order
        .groupBy("order_date", "city", "channel")
        .agg(
            F.countDistinct("order_id").alias("orders_count"),
            F.countDistinct("customer_id").alias("unique_customers"),
            F.sum("items_sold").alias("items_sold"),
            F.sum("gross_revenue_eur").alias("gross_revenue_eur"),
            F.sum("refunds_eur").alias("refunds_eur"),
        )
    )
    agg = agg.withColumn(
        "net_revenue_eur",
        F.col("gross_revenue_eur") + F.col("refunds_eur")
    )
    agg = (
        agg.withColumnRenamed("order_date", "date")
        .orderBy("date", "city", "channel")
    )

    return per_order, agg


# ---------- Pipeline complet ----------

def run_pipeline_pyspark(settings_path: str = "settings.yaml") -> DataFrame:
    cfg = load_settings(settings_path)
    in_dir = cfg.get("input_dir", "./data/march-input")
    out_dir = cfg.get("output_dir", "./data/out")

    spark = (
        SparkSession.builder
        .appName("TutoPipelinePySpark")
        .master("local[*]")
        .getOrCreate()
    )

    try:
        customers = transform_customers_spark(load_customers_spark(spark, in_dir))
        refunds = transform_refunds_spark(load_refunds_spark(spark, in_dir))
        orders = load_orders_spark(spark, in_dir)

        _, agg_df = transform_orders_spark(customers, refunds, orders, out_dir)

        # Ici, pour rester simple dans les tests, on ne fait pas la partie SQLite en Spark.
        # On pourrait éventuellement convertir agg_df en pandas et réutiliser
        # la fonction save_to_sqlite du module pandas.

        return agg_df
    finally:
        spark.stop()
