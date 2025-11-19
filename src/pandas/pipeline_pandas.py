# src/pandas/pipeline_pandas.py

import os
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml


# ---------- Configuration ----------

def load_settings(path: str = "settings.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------- Chargement des données ----------

def load_customers(in_dir: str) -> pd.DataFrame:
    customers_path = os.path.join(in_dir, "customers.csv")
    if not os.path.exists(customers_path):
        raise FileNotFoundError(f"Fichier manquant : {customers_path}")
    return pd.read_csv(customers_path)


def load_refunds(in_dir: str) -> pd.DataFrame:
    refunds_path = os.path.join(in_dir, "refunds.csv")
    if not os.path.exists(refunds_path):
        raise FileNotFoundError(f"Fichier manquant : {refunds_path}")
    return pd.read_csv(refunds_path)


def load_orders(in_dir: str) -> pd.DataFrame:
    """Concatène tous les fichiers orders_2025-03-*.json."""
    liste = []
    for day in range(1, 32):
        path = os.path.join(in_dir, f"orders_2025-03-{day:02d}.json")
        if not os.path.exists(path):
            continue
        order = pd.read_json(path)
        liste.append(order)
    if not liste:
        raise FileNotFoundError("Aucun fichier orders_2025-03-*.json trouvé.")
    return pd.concat(liste, ignore_index=True)


# ---------- Transformations de base ----------

def controle_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if v is None:
        return False
    s = str(v).strip().lower()
    return s in ("1", "true", "yes", "y", "t")


def transform_customers(customers: pd.DataFrame) -> pd.DataFrame:
    customers = customers.copy()
    customers["is_active"] = customers["is_active"].apply(controle_bool)
    customers = customers.astype({"customer_id": "string", "city": "string"})
    return customers


def transform_refunds(refunds: pd.DataFrame) -> pd.DataFrame:
    refunds = refunds.copy()
    refunds["amount"] = pd.to_numeric(refunds["amount"], errors="coerce").fillna(0.0)
    refunds["created_at"] = refunds["created_at"].astype("string")
    return refunds


def transform_orders(customers: pd.DataFrame,
                     refunds: pd.DataFrame,
                     orders: pd.DataFrame,
                     out_dir: str,
                     enc: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Retourne:
      - per_order (table par commande)
      - agg (agrégat final par date / ville / canal)
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # 1) Filtrer les commandes payées
    orders = orders.copy()
    orders = orders[orders["payment_status"] == "paid"].copy()

    # 2) Explosion des items
    orders2 = orders.explode("items", ignore_index=True)
    items = pd.json_normalize(orders2["items"]).add_prefix("item_")
    orders2 = pd.concat([orders2.drop(columns=["items"]), items], axis=1)

    # 3) Rejets prix unitaires négatifs
    neg_mask = orders2["item_unit_price"] < 0
    if neg_mask.any():
        rejects_items = orders2.loc[neg_mask].copy()
        rejects_path = os.path.join(out_dir, "rejects_items.csv")
        rejects_items.to_csv(rejects_path, index=False, encoding=enc)
        orders2 = orders2.loc[~neg_mask].copy()

    # 4) Déduplication sur order_id (garder la première occurrence par created_at)
    before = len(orders2)
    orders3 = (
        orders2
        .sort_values(["order_id", "created_at"])
        .drop_duplicates(subset=["order_id"], keep="first")
    )
    after = len(orders3)
    # (on pourrait logguer before/after si besoin)

    # 5) Agrégat per_order
    orders3["line_gross"] = orders3["item_qty"] * orders3["item_unit_price"]
    per_order = (
        orders3
        .groupby(["order_id", "customer_id", "channel", "created_at"], as_index=False)
        .agg(
            items_sold=("item_qty", "sum"),
            gross_revenue_eur=("line_gross", "sum"),
        )
    )

    # 6) Jointure clients + filtre is_active
    per_order = per_order.merge(
        customers[["customer_id", "city", "is_active"]],
        on="customer_id",
        how="left",
    )
    per_order = per_order[per_order["is_active"] == True].copy()

    # 7) Colonne order_date
    def to_date(s):
        s = str(s)
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                return datetime.strptime(s, fmt).date().isoformat()
            except ValueError:
                continue
        raise ValueError(f"Format de date non reconnu: {s}")

    per_order["order_date"] = per_order["created_at"].apply(to_date)

    # 8) Jointure refunds (par commande)
    refunds_sum = (
        refunds
        .groupby("order_id", as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "refunds_eur"})
    )
    per_order = per_order.merge(refunds_sum, on="order_id", how="left")
    per_order["refunds_eur"] = per_order["refunds_eur"].fillna(0.0)

    # 9) Agrégat final par date / ville / canal
    agg = (
        per_order
        .groupby(["order_date", "city", "channel"], as_index=False)
        .agg(
            orders_count=("order_id", "nunique"),
            unique_customers=("customer_id", "nunique"),
            items_sold=("items_sold", "sum"),
            gross_revenue_eur=("gross_revenue_eur", "sum"),
            refunds_eur=("refunds_eur", "sum"),
        )
    )
    agg["net_revenue_eur"] = agg["gross_revenue_eur"] + agg["refunds_eur"]
    agg = (
        agg.rename(columns={"order_date": "date"})
        .sort_values(["date", "city", "channel"])
        .reset_index(drop=True)
    )

    return per_order, agg


# ---------- Sauvegardes ----------

def save_to_sqlite(per_order: pd.DataFrame,
                   agg: pd.DataFrame,
                   db_path: str) -> None:
    conn = sqlite3.connect(db_path)
    try:
        per_order_save = per_order[
            ["order_id", "customer_id", "city", "channel",
             "order_date", "items_sold", "gross_revenue_eur"]
        ].copy()
        per_order_save.to_sql("orders_clean", conn, if_exists="replace", index=False)

        agg.to_sql("daily_city_sales", conn, if_exists="replace", index=False)
    finally:
        conn.close()


def export_csv(agg: pd.DataFrame,
               out_dir: str,
               sep: str,
               enc: str,
               float_format: str) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    for d, sub in agg.groupby("date"):
        out_path = os.path.join(out_dir, f"daily_summary_{d.replace('-', '')}.csv")
        sub[
            [
                "date", "city", "channel",
                "orders_count", "unique_customers", "items_sold",
                "gross_revenue_eur", "refunds_eur", "net_revenue_eur",
            ]
        ].to_csv(out_path, index=False, sep=sep, encoding=enc, float_format=float_format)

    all_path = os.path.join(out_dir, "daily_summary_all.csv")
    agg.to_csv(all_path, index=False, sep=sep, encoding=enc, float_format=float_format)


# ---------- Pipeline complet ----------

def run_pipeline_pandas(settings_path: str = "settings.yaml") -> pd.DataFrame:
    cfg = load_settings(settings_path)
    in_dir = cfg.get("input_dir", "./data/march-input")
    out_dir = cfg.get("output_dir", "./data/out")
    db_path = cfg.get("db_path", "./data/sales_db.db")
    sep = cfg.get("csv_sep", ";")
    enc = cfg.get("csv_encoding", "utf-8")
    ffmt = cfg.get("csv_float_format", "%.2f")

    customers = transform_customers(load_customers(in_dir))
    refunds = transform_refunds(load_refunds(in_dir))
    orders = load_orders(in_dir)

    per_order, agg = transform_orders(customers, refunds, orders, out_dir, enc)

    # Sauvegardes (optionnelles pour les tests, mais utiles en prod)
    save_to_sqlite(per_order, agg, db_path)
    export_csv(agg, out_dir, sep, enc, ffmt)

    return agg
