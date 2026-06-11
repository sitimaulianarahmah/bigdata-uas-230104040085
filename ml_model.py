from pyspark.sql import SparkSession
from sklearn.linear_model import LinearRegression
import pandas as pd
import joblib

spark = SparkSession.builder \
    .appName("EnergyML") \
    .getOrCreate()

df = spark.read.parquet(
    "output/ml_energy"
)

pdf = df.toPandas()

X = pdf[["hour"]]
y = pdf["power_usage"]

model = LinearRegression()

model.fit(X, y)

joblib.dump(
    model,
    "energy_model.pkl"
)

print("=" * 50)
print("MODEL BERHASIL DIBUAT")
print("=" * 50)

spark.stop()