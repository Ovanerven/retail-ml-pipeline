from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from configs.config import (
    RAW_DATA_FILE,
    RAW_DATA_FILE_EXCEL,
    LABEL_QUANTILES,
)


def load_csv_data(spark, file_path=RAW_DATA_FILE):
    df = spark.read.format("csv") \
        .option("header", "true") \
        .option("inferSchema", "true") \
        .load(str(file_path))
    
    df = df.withColumnRenamed("Invoice", "InvoiceNo") \
           .withColumnRenamed("Customer ID", "CustomerID") \
           .withColumnRenamed("Price", "UnitPrice")
    
    df = df.withColumn("CustomerID", F.col("CustomerID").cast("string"))
    
    return df


def load_excel_data(spark, file_path=RAW_DATA_FILE_EXCEL):
    df = spark.read.format("com.crealytics.spark.excel") \
        .option("header", "true") \
        .option("inferSchema", "true") \
        .option("dataAddress", "'Year 2009-2010'!A1") \
        .option("useNullForErrorCells", "true") \
        .option("usePlainNumberFormat", "true") \
        .option("workbookPassword", "") \
        .option("maxRowsInMemory", "20") \
        .option("excerptSize", "10") \
        .load(str(file_path))
    
    df = df.withColumnRenamed("Invoice", "InvoiceNo") \
           .withColumnRenamed("Customer ID", "CustomerID") \
           .withColumnRenamed("Price", "UnitPrice")
    
    return df


def clean_data(df):
    df = df.filter(
        (F.col("CustomerID").isNotNull()) &
        (F.col("InvoiceNo").isNotNull()) &
        (F.col("Quantity") > 0) &
        (F.col("UnitPrice") > 0) &
        (~F.col("InvoiceNo").startswith("C"))
    )
    
    return df


def aggregate_invoices(df):
    df_agg = df.groupBy("InvoiceNo", "CustomerID", "InvoiceDate", "Country").agg(
        F.sum(F.col("Quantity") * F.col("UnitPrice")).alias("order_value"),
        F.sum("Quantity").alias("total_quantity"),
        F.countDistinct("StockCode").alias("num_unique_items")
    )
    
    return df_agg


def compute_label_thresholds(df):
    quantiles = df.approxQuantile("order_value", LABEL_QUANTILES, 0.01)
    return float(quantiles[0]), float(quantiles[1])


def create_value_labels(df, train_df=None, thresholds=None):
    if thresholds is None:
        reference_df = train_df if train_df is not None else df
        q1, q2 = compute_label_thresholds(reference_df)
        print(f"Quantile-based thresholds (from {'train' if train_df is not None else 'full'} data): Q1={q1:.2f}, Q2={q2:.2f}")
    else:
        q1, q2 = float(thresholds[0]), float(thresholds[1])
    
    label_expr = F.when(
        F.col("order_value") < q1, 0
    ).when(
        (F.col("order_value") >= q1) & 
        (F.col("order_value") <= q2), 1
    ).when(
        F.col("order_value") > q2, 2
    ).otherwise(-1)
    
    df_labeled = df.withColumn("value_class", label_expr)
    
    df_labeled = df_labeled.filter(F.col("value_class") >= 0)
    
    return df_labeled
