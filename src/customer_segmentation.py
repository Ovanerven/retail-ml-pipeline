from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from configs.config import SLIDING_WINDOW_SIZE


def sort_customer_invoices(df):
    window_spec = Window.partitionBy("CustomerID").orderBy("InvoiceDate")
    
    df = df.withColumn("invoice_rank", F.row_number().over(window_spec))
    
    return df


def create_sliding_windows(df):
    window_spec = Window.partitionBy("CustomerID").orderBy("invoice_rank") \
        .rowsBetween(-SLIDING_WINDOW_SIZE, -1)
    
    df_windowed = df.withColumn("window_invoices", F.collect_list("order_value").over(window_spec))
    
    df_windowed = df_windowed.withColumn("window_size", F.size("window_invoices"))
    
    df_windowed = df_windowed.filter(F.col("window_size") == SLIDING_WINDOW_SIZE)
    
    df_windowed = df_windowed.filter(F.col("invoice_rank") > SLIDING_WINDOW_SIZE)
    
    return df_windowed


def prepare_customer_windows(df):
    df = sort_customer_invoices(df)
    df = create_sliding_windows(df)
    
    return df
