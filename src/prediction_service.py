from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark import SparkContext
from pyspark.ml import PipelineModel
import json
from configs.config import MODEL_PATH, MODEL_METADATA_PATH, SPARK_APP_NAME


class PredictionService:
    def __init__(self):
        self.spark = None
        self.model = PipelineModel.load(str(MODEL_PATH))
        
        with open(MODEL_METADATA_PATH, "r") as f:
            self.metadata = json.load(f)
        
        self.feature_columns = self.metadata["feature_columns"]

    def _get_spark(self):
        if self.spark is None:
            self.spark = SparkSession.builder \
                .appName(f"{SPARK_APP_NAME}_API") \
                .master("local[1]") \
                .getOrCreate()
        return self.spark
    
    def _fill_missing_columns(self, df, input_keys):
        filler = F.lit(0.0) if SparkContext._active_spark_context is not None else 0.0
        for col in self.feature_columns:
            if col not in input_keys:
                df = df.withColumn(col, filler)
        return df

    def stop(self):
        if self.spark is not None:
            try:
                self.spark.stop()
            except Exception:
                pass
            self.spark = None
    
    def predict(self, features_dict):
        features_dict = features_dict if isinstance(features_dict, dict) else {}
        input_keys = set(features_dict.keys())
        missing_features = [col for col in self.feature_columns if col not in input_keys]
        spark = self._get_spark()
        df = spark.createDataFrame([features_dict])
        df = self._fill_missing_columns(df, input_keys)
        
        predictions = self.model.transform(df)
        
        result = predictions.select("prediction", "probability").collect()[0]
        
        return {
            "predicted_class": int(result["prediction"]),
            "probabilities": result["probability"].toArray().tolist(),
            "missing_features": missing_features
        }
    
    def predict_batch(self, features_list):
        features_list = features_list if isinstance(features_list, list) else []
        missing_per_row = []
        rows = []
        for features_dict in features_list:
            features_dict = features_dict if isinstance(features_dict, dict) else {}
            input_keys = set(features_dict.keys())
            missing_per_row.append([col for col in self.feature_columns if col not in input_keys])
            rows.append(features_dict)
        spark = self._get_spark()
        df = spark.createDataFrame(rows)
        all_input_keys = set().union(*(set(r.keys()) for r in rows)) if rows else set()
        df = self._fill_missing_columns(df, all_input_keys)
        
        predictions = self.model.transform(df)
        
        results = predictions.select("prediction", "probability").collect()
        
        output = []
        for idx, row in enumerate(results):
            output.append(
                {
                    "predicted_class": int(row["prediction"]),
                    "probabilities": row["probability"].toArray().tolist(),
                    "missing_features": missing_per_row[idx] if idx < len(missing_per_row) else []
                }
            )
        return output
