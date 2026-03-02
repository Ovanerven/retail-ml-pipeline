from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from configs.config import SLIDING_WINDOW_SIZE


def extract_invoice_statistics(df):
    df = df.withColumn(
        "mean_invoice_value",
        F.expr("aggregate(window_invoices, 0D, (acc, x) -> acc + x) / size(window_invoices)")
    )
    return df


def extract_value_trend(df):
    df = df.withColumn(
        "value_trend",
        F.when(
            F.size("window_invoices") >= 2,
            F.element_at("window_invoices", -1) - F.element_at("window_invoices", -2)
        ).otherwise(F.lit(0.0))
    )

    sum_y = F.expr("aggregate(window_invoices, 0D, (acc, x) -> acc + x)")
    y1 = F.element_at("window_invoices", 1)
    y2 = F.element_at("window_invoices", 2)
    y3 = F.element_at("window_invoices", 3)
    y4 = F.element_at("window_invoices", 4)
    y5 = F.element_at("window_invoices", 5)
    sum_xy = y1 + (F.lit(2.0) * y2) + (F.lit(3.0) * y3) + (F.lit(4.0) * y4) + (F.lit(5.0) * y5)
    slope = ((F.lit(5.0) * sum_xy) - (F.lit(15.0) * sum_y)) / F.lit(50.0)

    df = df.withColumn(
        "invoice_value_slope",
        F.when(F.size("window_invoices") == F.lit(SLIDING_WINDOW_SIZE), slope).otherwise(F.lit(0.0))
    )
    
    return df


def extract_temporal_features(df):
    window_spec = Window.partitionBy("CustomerID").orderBy("invoice_rank")
    
    df = df.withColumn("prev_invoice_date", F.lag("InvoiceDate", 1).over(window_spec))
    
    df = df.withColumn("days_since_last",
                      F.datediff(F.col("InvoiceDate"), F.col("prev_invoice_date")))
    
    df = df.withColumn("days_since_last",
                      F.coalesce(F.col("days_since_last"), F.lit(0)))
    return df


def extract_purchase_behavior(df):
    window_spec = Window.partitionBy("CustomerID").orderBy("invoice_rank").rowsBetween(-SLIDING_WINDOW_SIZE, -1)
    df = df.withColumn("window_unique_items", F.collect_list("num_unique_items").over(window_spec))
    df = df.withColumn(
        "avg_unique_items",
        F.expr("aggregate(window_unique_items, 0L, (acc, x) -> acc + x) / size(window_unique_items)")
    )
    return df


def extract_all_features(df):
    df = extract_invoice_statistics(df)
    df = extract_value_trend(df)
    df = extract_temporal_features(df)
    df = extract_purchase_behavior(df)
    
    df = df.na.fill(0.0)
    
    return df


def get_feature_column_names():
    return [
        "mean_invoice_value",
        "value_trend",
        "invoice_value_slope",
        "days_since_last",
        "avg_unique_items",
    ]
