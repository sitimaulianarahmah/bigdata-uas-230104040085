from pyspark.sql import SparkSession
from datetime import datetime, timedelta
import random
import os

# Absolute Path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "energy_sensor.parquet"
)

# Spark Session
spark = SparkSession.builder \
    .appName("GenerateEnergyData") \
    .config("spark.hadoop.fs.file.impl", "org.apache.hadoop.fs.LocalFileSystem") \
    .config("spark.hadoop.fs.AbstractFileSystem.file.impl", "org.apache.hadoop.fs.local.LocalFs") \
    .getOrCreate()

# Generate Data
data = []

start_time = datetime.now()

sectors = [
    "Industrial_A",
    "Industrial_B",
    "Residential_C"
]

for i in range(150):
    data.append((
        start_time + timedelta(minutes=i),
        random.choice(sectors),
        random.randint(100, 1000)
    ))

df = spark.createDataFrame(
    data,
    ["timestamp", "sector", "power_usage"]
)

# Tampilkan sample data
df.show(5)

# Simpan Parquet
df.write \
    .mode("overwrite") \
    .parquet(DATA_PATH)

print("=" * 50)
print("DATA ENERGY BERHASIL DIBUAT")
print("Jumlah Data :", df.count())
print("Lokasi File :", DATA_PATH)
print("=" * 50)

spark.stop()