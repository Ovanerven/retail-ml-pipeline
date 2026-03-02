import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pytest
from pyspark.sql import SparkSession


@pytest.fixture(scope="function")
def spark():
    spark_session = SparkSession.builder \
        .appName("TestSession") \
        .master("local[2]") \
        .config("spark.sql.shuffle.partitions", "2") \
        .getOrCreate()
    
    yield spark_session
    
    spark_session.catalog.clearCache()


