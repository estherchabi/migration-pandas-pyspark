# tests/test_pipeline_equivalence.py

import pandas as pd
import pytest
from pyspark.sql import SparkSession

from src.pandas.pipeline_pandas import (
    load_settings,
    run_pipeline_pandas,
)
from src.pyspark.pipeline_pyspark import (
    run_pipeline_pyspark,
)


@pytest.fixture(scope="session")
def settings_path():
    # éventuel settings spécifique aux tests
    return "settings.yaml"


def _sort_df(df: pd.DataFrame) -> pd.DataFrame:
    """Tri + reset_index pour comparer proprement."""
    return df.sort_values(["date", "city", "channel"]).reset_index(drop=True)


def test_pandas_vs_pyspark_equivalence(settings_path):
    """
    Test principal : la table finale `agg` doit être identique
    en Pandas et en PySpark.
    """
    # 1. Exécution pipeline Pandas
    agg_pandas = run_pipeline_pandas(settings_path)
    agg_pandas = _sort_df(agg_pandas)

    # 2. Exécution pipeline PySpark
    #    Ici on n'appelle pas run_pipeline_pyspark (qui crée/stoppe Spark),
    #    on peut l'utiliser tel quel, ou instancier Spark nous-même
    agg_spark = run_pipeline_pyspark(settings_path)
    agg_spark_pd = agg_spark.toPandas()
    agg_spark_pd = _sort_df(agg_spark_pd)

    # 3. Comparaison
    pd.testing.assert_frame_equal(
        agg_pandas,
        agg_spark_pd,
        check_like=True,  # tolère l'ordre des colonnes
        atol=1e-6,
        rtol=1e-6,
    )
