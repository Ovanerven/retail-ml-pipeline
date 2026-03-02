from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import Window
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
import json
import shutil
import uuid
from pathlib import Path
from configs.config import (
    TRAIN_TEST_SPLIT_RATIO,
    RANDOM_SEED,
    MODEL_PATH,
    MODEL_METADATA_PATH,
    CANDIDATE_MODEL_PATH,
    CANDIDATE_MODEL_METADATA_PATH,
    RF_NUM_TREES,
    RF_MAX_DEPTH,
    RF_MIN_INSTANCES_PER_NODE,
    RF_SUBSAMPLING_RATE
)


def create_pipeline(feature_cols):
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    
    rf = RandomForestClassifier(
        labelCol="value_class",
        featuresCol="features",
        numTrees=RF_NUM_TREES,
        maxDepth=RF_MAX_DEPTH,
        minInstancesPerNode=RF_MIN_INSTANCES_PER_NODE,
        subsamplingRate=RF_SUBSAMPLING_RATE,
        seed=RANDOM_SEED
    )
    
    pipeline = Pipeline(stages=[assembler, rf])
    
    return pipeline


def time_based_split(df, split_ratio=TRAIN_TEST_SPLIT_RATIO):
    window_spec = Window.partitionBy("CustomerID")
    
    df = df.withColumn("max_rank", F.max("invoice_rank").over(window_spec))
    df = df.withColumn("cutoff_rank", F.floor(F.col("max_rank") * split_ratio))
    
    train_df = df.filter(F.col("invoice_rank") <= F.col("cutoff_rank"))
    test_df = df.filter(F.col("invoice_rank") > F.col("cutoff_rank"))
    
    train_df = train_df.drop("max_rank", "cutoff_rank")
    test_df = test_df.drop("max_rank", "cutoff_rank")
    
    return train_df, test_df


def train_model(train_df, test_df, feature_cols):
    print(f"Training set: {train_df.count()} rows")
    print(f"Test set: {test_df.count()} rows")
    
    pipeline = create_pipeline(feature_cols)
    model = pipeline.fit(train_df)
    
    predictions = model.transform(test_df)
    
    metrics = evaluate_model(predictions)
    
    return model, metrics


def evaluate_model(predictions):
    evaluator_accuracy = MulticlassClassificationEvaluator(
        labelCol="value_class",
        predictionCol="prediction",
        metricName="accuracy"
    )
    
    evaluator_f1 = MulticlassClassificationEvaluator(
        labelCol="value_class",
        predictionCol="prediction",
        metricName="f1"
    )
    
    evaluator_precision = MulticlassClassificationEvaluator(
        labelCol="value_class",
        predictionCol="prediction",
        metricName="weightedPrecision"
    )
    
    evaluator_recall = MulticlassClassificationEvaluator(
        labelCol="value_class",
        predictionCol="prediction",
        metricName="weightedRecall"
    )
    
    accuracy = evaluator_accuracy.evaluate(predictions)
    f1 = evaluator_f1.evaluate(predictions)
    precision = evaluator_precision.evaluate(predictions)
    recall = evaluator_recall.evaluate(predictions)
    
    metrics = {
        "accuracy": accuracy,
        "f1": f1,
        "precision": precision,
        "recall": recall
    }
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    
    return metrics


def save_model(model, feature_cols, model_path=None, metadata_path=None):
    resolved_model_path = model_path if model_path is not None else MODEL_PATH
    resolved_metadata_path = metadata_path if metadata_path is not None else MODEL_METADATA_PATH
    resolved_model_path = Path(str(resolved_model_path))
    tmp_path = Path("/tmp") / f"model_{uuid.uuid4().hex}"
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    model.write().overwrite().save(str(tmp_path))
    resolved_model_path.parent.mkdir(parents=True, exist_ok=True)
    if resolved_model_path.exists():
        shutil.rmtree(resolved_model_path)
    shutil.move(str(tmp_path), str(resolved_model_path))
    
    metadata = {
        "feature_columns": feature_cols,
        "model_type": "RandomForestClassifier",
        "num_classes": 3
    }
    
    resolved_metadata_path = Path(str(resolved_metadata_path))
    resolved_metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(resolved_metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Model saved to {resolved_model_path}")
    print(f"Metadata saved to {resolved_metadata_path}")
