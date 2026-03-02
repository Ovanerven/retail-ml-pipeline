import pytest
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType, TimestampType
from datetime import datetime
from src.customer_segmentation import sort_customer_invoices, create_sliding_windows
from configs.config import SLIDING_WINDOW_SIZE


@pytest.fixture
def spark():
    spark_session = SparkSession.builder \
        .appName("TestCustomerSegmentation") \
        .master("local[1]") \
        .getOrCreate()
    yield spark_session
    spark_session.catalog.clearCache()


def test_sort_customer_invoices_creates_rank(spark):
    data = [
        ("C001", datetime(2024, 1, 3), 100.0),
        ("C001", datetime(2024, 1, 1), 50.0),
        ("C001", datetime(2024, 1, 2), 75.0),
        ("C002", datetime(2024, 1, 1), 30.0)
    ]
    
    schema = StructType([
        StructField("CustomerID", StringType()),
        StructField("InvoiceDate", TimestampType()),
        StructField("order_value", DoubleType())
    ])
    
    df = spark.createDataFrame(data, schema)
    result = sort_customer_invoices(df)
    
    c001_rows = result.filter(result["CustomerID"] == "C001").orderBy("invoice_rank").collect()
    
    assert c001_rows[0]["invoice_rank"] == 1
    assert c001_rows[0]["order_value"] == 50.0
    
    assert c001_rows[1]["invoice_rank"] == 2
    assert c001_rows[1]["order_value"] == 75.0
    
    assert c001_rows[2]["invoice_rank"] == 3
    assert c001_rows[2]["order_value"] == 100.0


def test_create_sliding_windows_creates_correct_windows(spark):
    data = [(f"C001", datetime(2024, 1, i), float(i * 10)) for i in range(1, 8)]
    
    schema = StructType([
        StructField("CustomerID", StringType()),
        StructField("InvoiceDate", TimestampType()),
        StructField("order_value", DoubleType())
    ])
    
    df = spark.createDataFrame(data, schema)
    df = sort_customer_invoices(df)
    result = create_sliding_windows(df)
    
    assert result.count() == 2
    
    windows = result.orderBy("invoice_rank").collect()
    
    assert len(windows[0]["window_invoices"]) == SLIDING_WINDOW_SIZE
    assert windows[0]["window_invoices"] == [10.0, 20.0, 30.0, 40.0, 50.0]
    
    assert len(windows[1]["window_invoices"]) == SLIDING_WINDOW_SIZE
    assert windows[1]["window_invoices"] == [20.0, 30.0, 40.0, 50.0, 60.0]


def test_create_sliding_windows_filters_insufficient_history(spark):
    data = [(f"C001", datetime(2024, 1, i), float(i * 10)) for i in range(1, 4)]
    
    schema = StructType([
        StructField("CustomerID", StringType()),
        StructField("InvoiceDate", TimestampType()),
        StructField("order_value", DoubleType())
    ])
    
    df = spark.createDataFrame(data, schema)
    df = sort_customer_invoices(df)
    result = create_sliding_windows(df)
    
    assert result.count() == 0


def test_sort_customer_invoices_handles_multiple_customers(spark):
    data = [
        ("C001", datetime(2024, 1, 3), 100.0),
        ("C002", datetime(2024, 1, 1), 30.0),
        ("C001", datetime(2024, 1, 1), 50.0),
        ("C002", datetime(2024, 1, 2), 40.0),
        ("C001", datetime(2024, 1, 2), 75.0)
    ]
    
    schema = StructType([
        StructField("CustomerID", StringType()),
        StructField("InvoiceDate", TimestampType()),
        StructField("order_value", DoubleType())
    ])
    
    df = spark.createDataFrame(data, schema)
    result = sort_customer_invoices(df)
    
    c001_rows = result.filter(result["CustomerID"] == "C001").orderBy("invoice_rank").collect()
    c002_rows = result.filter(result["CustomerID"] == "C002").orderBy("invoice_rank").collect()
    
    assert len(c001_rows) == 3
    assert c001_rows[0]["invoice_rank"] == 1
    assert c001_rows[2]["invoice_rank"] == 3
    
    assert len(c002_rows) == 2
    assert c002_rows[0]["invoice_rank"] == 1
    assert c002_rows[1]["invoice_rank"] == 2


def test_prepare_customer_windows_integration(spark):
    from src.customer_segmentation import prepare_customer_windows
    
    data = [(f"C001", datetime(2024, 1, i), float(i * 10)) for i in range(1, 8)]
    
    schema = StructType([
        StructField("CustomerID", StringType()),
        StructField("InvoiceDate", TimestampType()),
        StructField("order_value", DoubleType())
    ])
    
    df = spark.createDataFrame(data, schema)
    result = prepare_customer_windows(df)
    
    assert result.count() == 2
    assert "window_invoices" in result.columns
    assert "window_size" in result.columns
