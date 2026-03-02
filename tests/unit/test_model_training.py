import pytest
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType
from pyspark.ml import PipelineModel
from pyspark.ml.classification import RandomForestClassificationModel
from src.model_training import create_pipeline, evaluate_model


@pytest.fixture
def spark():
    spark_session = SparkSession.builder \
        .appName("TestModelTraining") \
        .master("local[1]") \
        .getOrCreate()
    yield spark_session
    spark_session.stop()


def test_create_pipeline_returns_pipeline(spark):
    feature_cols = [
        "mean_invoice_value",
        "value_trend",
        "invoice_value_slope",
        "days_since_last",
        "avg_unique_items",
    ]
    
    pipeline = create_pipeline(feature_cols)
    
    assert pipeline is not None
    assert len(pipeline.getStages()) == 2


def test_evaluate_model_computes_metrics(spark):
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.classification import RandomForestClassifier
    from pyspark.ml import Pipeline
    
    feature_cols = [
        "mean_invoice_value",
        "value_trend",
        "invoice_value_slope",
        "days_since_last",
        "avg_unique_items",
    ]
    
    data = []
    for i in range(30):
        label = i % 3
        data.append((
            float(i % 10),
            float(i % 4),
            float(i % 6),
            float(i % 7),
            float(i % 5),
            label
        ))
    
    schema = StructType([
        StructField("mean_invoice_value", DoubleType()),
        StructField("value_trend", DoubleType()),
        StructField("invoice_value_slope", DoubleType()),
        StructField("days_since_last", DoubleType()),
        StructField("avg_unique_items", DoubleType()),
        StructField("value_class", IntegerType())
    ])
    
    df = spark.createDataFrame(data, schema)
    
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    rf = RandomForestClassifier(
        labelCol="value_class",
        featuresCol="features",
        numTrees=10,
        maxDepth=3,
        seed=42
    )
    pipeline = Pipeline(stages=[assembler, rf])
    model = pipeline.fit(df)
    predictions = model.transform(df)
    
    metrics = evaluate_model(predictions)
    
    assert "accuracy" in metrics
    assert "f1" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
