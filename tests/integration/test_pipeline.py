import pytest
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType, TimestampType
from datetime import datetime
from src.data_processing import load_excel_data, clean_data, aggregate_invoices
from src.customer_segmentation import sort_customer_invoices, create_sliding_windows
from src.feature_engineering import extract_invoice_statistics


@pytest.fixture
def spark():
    spark_session = SparkSession.builder \
        .appName("TestIntegrationPipeline") \
        .master("local[1]") \
        .getOrCreate()
    yield spark_session
    spark_session.stop()


def test_end_to_end_pipeline(spark):
    raw_data = [
        ("INV001", "17850", "ITEM A", 6, datetime(2024, 1, 1), 2.55, "C001", "United Kingdom"),
        ("INV001", "84029G", "ITEM B", 6, datetime(2024, 1, 1), 2.75, "C001", "United Kingdom"),
        ("INV002", "17850", "ITEM A", 3, datetime(2024, 1, 2), 2.55, "C001", "United Kingdom"),
        ("INV003", "84029G", "ITEM B", 10, datetime(2024, 1, 3), 2.75, "C001", "United Kingdom"),
        ("INV004", "17850", "ITEM A", 5, datetime(2024, 1, 4), 2.55, "C001", "United Kingdom"),
        ("INV005", "84029G", "ITEM B", 8, datetime(2024, 1, 5), 2.75, "C001", "United Kingdom"),
        ("INV006", "17850", "ITEM A", 4, datetime(2024, 1, 6), 2.55, "C001", "United Kingdom"),
    ]
    
    schema = StructType([
        StructField("InvoiceNo", StringType()),
        StructField("StockCode", StringType()),
        StructField("Description", StringType()),
        StructField("Quantity", IntegerType()),
        StructField("InvoiceDate", TimestampType()),
        StructField("UnitPrice", DoubleType()),
        StructField("CustomerID", StringType()),
        StructField("Country", StringType())
    ])
    
    df = spark.createDataFrame(raw_data, schema)
    
    df_clean = clean_data(df)
    assert df_clean.count() > 0
    
    df_agg = aggregate_invoices(df_clean)
    assert df_agg.count() == 6
    
    df_sorted = sort_customer_invoices(df_agg)
    assert "invoice_rank" in df_sorted.columns
    
    df_windows = create_sliding_windows(df_sorted)
    assert df_windows.count() == 1
    assert len(df_windows.collect()[0]["window_invoices"]) == 5
    
    df_features = extract_invoice_statistics(df_windows)
    assert "mean_invoice_value" in df_features.columns


def test_pipeline_handles_multiple_customers(spark):
    raw_data = []
    
    for cust_idx in range(3):
        customer_id = f"C{cust_idx:03d}"
        for inv_idx in range(7):
            invoice_no = f"INV{cust_idx}_{inv_idx}"
            raw_data.append((
                invoice_no, "17850", "ITEM A", 
                5, datetime(2024, 1, inv_idx + 1), 
                10.0, customer_id, "United Kingdom"
            ))
    
    schema = StructType([
        StructField("InvoiceNo", StringType()),
        StructField("StockCode", StringType()),
        StructField("Description", StringType()),
        StructField("Quantity", IntegerType()),
        StructField("InvoiceDate", TimestampType()),
        StructField("UnitPrice", DoubleType()),
        StructField("CustomerID", StringType()),
        StructField("Country", StringType())
    ])
    
    df = spark.createDataFrame(raw_data, schema)
    
    df_clean = clean_data(df)
    df_agg = aggregate_invoices(df_clean)
    df_sorted = sort_customer_invoices(df_agg)
    df_windows = create_sliding_windows(df_sorted)
    
    assert df_windows.count() == 6
    
    unique_customers = df_windows.select("CustomerID").distinct().count()
    assert unique_customers == 3
