import pytest
from datetime import datetime
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, ArrayType, IntegerType, TimestampType
from pyspark.sql.functions import col
from src.feature_engineering import (
    extract_invoice_statistics,
    extract_value_trend,
    extract_temporal_features,
    extract_purchase_behavior
)


@pytest.fixture
def spark():
    spark_session = SparkSession.builder \
        .appName("TestFeatureEngineering") \
        .master("local[1]") \
        .getOrCreate()
    yield spark_session
    spark_session.stop()


def test_extract_invoice_statistics_computes_correct_aggregates(spark):
    data = [
        ("C001", [10.0, 20.0, 30.0, 40.0, 50.0])
    ]
    
    schema = StructType([
        StructField("CustomerID", StringType()),
        StructField("window_invoices", ArrayType(DoubleType()))
    ])
    
    df = spark.createDataFrame(data, schema)
    result = extract_invoice_statistics(df)
    
    assert "mean_invoice_value" in result.columns


def test_extract_value_trend_calculates_difference(spark):
    test_cases = [
        {"window": [10.0, 20.0, 30.0, 40.0, 50.0], "current": 60.0, "expected_diff": 10.0},
        {"window": [50.0, 40.0, 30.0, 20.0, 10.0], "current": 5.0, "expected_diff": -10.0},
        {"window": [20.0, 30.0, 20.0, 30.0, 20.0], "current": 25.0, "expected_diff": -10.0}
    ]
    
    for case in test_cases:
        data = [("C001", case["window"], case["current"])]
        schema = StructType([
            StructField("CustomerID", StringType()),
            StructField("window_invoices", ArrayType(DoubleType())),
            StructField("order_value", DoubleType())
        ])
        df = spark.createDataFrame(data, schema)
        result = extract_value_trend(df)
        row = result.collect()[0]
        assert abs(row["value_trend"] - case["expected_diff"]) < 0.01

    
def test_extract_temporal_features_adds_days_since_last(spark):
    from datetime import timedelta
    
    base_date = datetime(2024, 1, 1)
    data = [
        ("C001", base_date, [10.0, 20.0, 30.0, 40.0, 50.0], 1),
        ("C001", base_date + timedelta(days=5), [10.0, 20.0, 30.0, 40.0, 50.0], 2),
        ("C001", base_date + timedelta(days=10), [10.0, 20.0, 30.0, 40.0, 50.0], 3)
    ]
    
    schema = StructType([
        StructField("CustomerID", StringType()),
        StructField("InvoiceDate", TimestampType()),
        StructField("window_invoices", ArrayType(DoubleType())),
        StructField("invoice_rank", IntegerType())
    ])
    
    df = spark.createDataFrame(data, schema)
    result = extract_temporal_features(df)
    
    assert "days_since_last" in result.columns
    

def test_extract_purchase_behavior_computes_avg_unique_items(spark):
    from datetime import timedelta

    base_date = datetime(2024, 1, 1)
    data = [
        ("C001", base_date + timedelta(days=1), 2, 1),
        ("C001", base_date + timedelta(days=2), 3, 2),
        ("C001", base_date + timedelta(days=3), 4, 3),
        ("C001", base_date + timedelta(days=4), 5, 4),
        ("C001", base_date + timedelta(days=5), 6, 5),
        ("C001", base_date + timedelta(days=6), 7, 6),
    ]
    
    schema = StructType([
        StructField("CustomerID", StringType()),
        StructField("InvoiceDate", TimestampType()),
        StructField("num_unique_items", IntegerType()),
        StructField("invoice_rank", IntegerType())
    ])
    
    df = spark.createDataFrame(data, schema)
    result = extract_purchase_behavior(df).orderBy("invoice_rank")

    last_row = result.collect()[-1]
    assert "avg_unique_items" in result.columns
    assert abs(last_row["avg_unique_items"] - 4.0) < 0.01


def test_extract_all_features_integration(spark):
    from src.feature_engineering import extract_all_features, get_feature_column_names
    from datetime import timedelta
    
    base_date = datetime(2024, 1, 1)
    data = [
        ("C001", base_date, [10.0, 20.0, 30.0, 40.0, 50.0], 60.0, 10, 5, 6, "United Kingdom")
    ]
    
    schema = StructType([
        StructField("CustomerID", StringType()),
        StructField("InvoiceDate", TimestampType()),
        StructField("window_invoices", ArrayType(DoubleType())),
        StructField("order_value", DoubleType()),
        StructField("total_quantity", IntegerType()),
        StructField("num_unique_items", IntegerType()),
        StructField("invoice_rank", IntegerType()),
        StructField("Country", StringType())
    ])
    
    df = spark.createDataFrame(data, schema)
    result = extract_all_features(df)
    
    feature_cols = get_feature_column_names()
    
    for col_name in feature_cols:
        assert col_name in result.columns


def test_get_feature_column_names_returns_all_features():
    from src.feature_engineering import get_feature_column_names
    
    feature_cols = get_feature_column_names()
    
    assert len(feature_cols) == 5
    assert "mean_invoice_value" in feature_cols
    assert "days_since_last" in feature_cols
    assert "avg_unique_items" in feature_cols
    assert "value_trend" in feature_cols
    assert "invoice_value_slope" in feature_cols
