import pytest
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType, TimestampType
from datetime import datetime
from src.data_processing import clean_data, aggregate_invoices, create_value_labels


@pytest.fixture
def spark():
    spark_session = SparkSession.builder \
        .appName("TestDataIngestion") \
        .master("local[1]") \
        .getOrCreate()
    yield spark_session
    spark_session.catalog.clearCache()


def test_clean_data_removes_null_customer_ids(spark):
    test_cases = [
        {"input": [("INV001", None, 10, 5.0)], "expected_count": 0},
        {"input": [("INV001", "C001", 10, 5.0)], "expected_count": 1},
        {"input": [("INV001", "C001", 10, 5.0), ("INV002", None, 5, 3.0)], "expected_count": 1}
    ]
    
    schema = StructType([
        StructField("InvoiceNo", StringType()),
        StructField("CustomerID", StringType()),
        StructField("Quantity", IntegerType()),
        StructField("UnitPrice", DoubleType())
    ])
    
    for case in test_cases:
        df = spark.createDataFrame(case["input"], schema)
        result = clean_data(df)
        assert result.count() == case["expected_count"]


def test_clean_data_removes_negative_quantities(spark):
    test_cases = [
        {"input": [("INV001", "C001", -10, 5.0)], "expected_count": 0},
        {"input": [("INV001", "C001", 0, 5.0)], "expected_count": 0},
        {"input": [("INV001", "C001", 10, 5.0)], "expected_count": 1}
    ]
    
    schema = StructType([
        StructField("InvoiceNo", StringType()),
        StructField("CustomerID", StringType()),
        StructField("Quantity", IntegerType()),
        StructField("UnitPrice", DoubleType())
    ])
    
    for case in test_cases:
        df = spark.createDataFrame(case["input"], schema)
        result = clean_data(df)
        assert result.count() == case["expected_count"]


def test_clean_data_removes_cancellations(spark):
    test_cases = [
        {"input": [("C123456", "C001", 10, 5.0)], "expected_count": 0},
        {"input": [("INV001", "C001", 10, 5.0)], "expected_count": 1},
        {"input": [("C123456", "C001", 10, 5.0), ("INV001", "C001", 5, 3.0)], "expected_count": 1}
    ]
    
    schema = StructType([
        StructField("InvoiceNo", StringType()),
        StructField("CustomerID", StringType()),
        StructField("Quantity", IntegerType()),
        StructField("UnitPrice", DoubleType())
    ])
    
    for case in test_cases:
        df = spark.createDataFrame(case["input"], schema)
        result = clean_data(df)
        assert result.count() == case["expected_count"]


def test_aggregate_invoices_calculates_order_value(spark):
    data = [
        ("INV001", "STOCK1", "C001", datetime(2024, 1, 1), "UK", 10, 5.0),
        ("INV001", "STOCK2", "C001", datetime(2024, 1, 1), "UK", 5, 2.0),
        ("INV002", "STOCK1", "C001", datetime(2024, 1, 2), "UK", 3, 10.0)
    ]
    
    schema = StructType([
        StructField("InvoiceNo", StringType()),
        StructField("StockCode", StringType()),
        StructField("CustomerID", StringType()),
        StructField("InvoiceDate", TimestampType()),
        StructField("Country", StringType()),
        StructField("Quantity", IntegerType()),
        StructField("UnitPrice", DoubleType())
    ])
    
    df = spark.createDataFrame(data, schema)
    result = aggregate_invoices(df)
    
    assert result.count() == 2
    
    inv001 = result.filter(result.InvoiceNo == "INV001").collect()[0]
    assert inv001["order_value"] == 60.0
    
    inv002 = result.filter(result.InvoiceNo == "INV002").collect()[0]
    assert inv002["order_value"] == 30.0


def test_create_value_labels_uses_quantiles(spark):
    data = [
        ("INV001", "C001", datetime(2024, 1, 1), "UK", 10.0),
        ("INV002", "C002", datetime(2024, 1, 2), "UK", 50.0),
        ("INV003", "C003", datetime(2024, 1, 3), "UK", 100.0),
        ("INV004", "C004", datetime(2024, 1, 4), "UK", 200.0),
        ("INV005", "C005", datetime(2024, 1, 5), "UK", 300.0),
        ("INV006", "C006", datetime(2024, 1, 6), "UK", 400.0)
    ]
    
    schema = StructType([
        StructField("InvoiceNo", StringType()),
        StructField("CustomerID", StringType()),
        StructField("InvoiceDate", TimestampType()),
        StructField("Country", StringType()),
        StructField("order_value", DoubleType())
    ])
    df = spark.createDataFrame(data, schema)
    result = create_value_labels(df)
    labels = [row["value_class"] for row in result.collect()]
    
    assert all(label in [0, 1, 2] for label in labels)
    assert len(set(labels)) >= 2


def test_clean_data_removes_null_invoice_numbers(spark):
    test_cases = [
        {"input": [(None, "C001", 10, 5.0)], "expected_count": 0},
        {"input": [("INV001", "C001", 10, 5.0)], "expected_count": 1},
        {"input": [("INV001", "C001", 10, 5.0), (None, "C002", 5, 3.0)], "expected_count": 1}
    ]
    
    schema = StructType([
        StructField("InvoiceNo", StringType()),
        StructField("CustomerID", StringType()),
        StructField("Quantity", IntegerType()),
        StructField("UnitPrice", DoubleType())
    ])
    
    for case in test_cases:
        df = spark.createDataFrame(case["input"], schema)
        result = clean_data(df)
        assert result.count() == case["expected_count"]


def test_clean_data_removes_negative_prices(spark):
    test_cases = [
        {"input": [("INV001", "C001", 10, -5.0)], "expected_count": 0},
        {"input": [("INV001", "C001", 10, 0.0)], "expected_count": 0},
        {"input": [("INV001", "C001", 10, 5.0)], "expected_count": 1}
    ]
    
    schema = StructType([
        StructField("InvoiceNo", StringType()),
        StructField("CustomerID", StringType()),
        StructField("Quantity", IntegerType()),
        StructField("UnitPrice", DoubleType())
    ])
    
    for case in test_cases:
        df = spark.createDataFrame(case["input"], schema)
        result = clean_data(df)
        assert result.count() == case["expected_count"]


def test_aggregate_invoices_handles_empty_dataframe(spark):
    schema = StructType([
        StructField("InvoiceNo", StringType()),
        StructField("StockCode", StringType()),
        StructField("CustomerID", StringType()),
        StructField("InvoiceDate", TimestampType()),
        StructField("Country", StringType()),
        StructField("Quantity", IntegerType()),
        StructField("UnitPrice", DoubleType())
    ])
    
    df = spark.createDataFrame([], schema)
    result = aggregate_invoices(df)
    
    assert result.count() == 0
