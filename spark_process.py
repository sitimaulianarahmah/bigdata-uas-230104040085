from pyspark.sql import SparkSession
from pyspark.sql.functions import *
import os

spark = SparkSession.builder \
    .appName("EnergyProcessing") \
    .getOrCreate()

df = spark.read.parquet("data/energy_sensor.parquet")

print("DATA BERHASIL DIBACA")
print("Jumlah Record :", df.count())

# ==================================================
# TOTAL KONSUMSI PER SEKTOR
# ==================================================

energy_total = df.groupBy("sector") \
    .agg(
        sum("power_usage").alias("total_energy")
    )

energy_total.show()

energy_total.write \
    .mode("overwrite") \
    .parquet("output/energy_total")

# ==================================================
# AGREGASI 10 MENIT
# ==================================================

energy_time = df.groupBy(
    window("timestamp", "10 minutes")
).agg(
    sum("power_usage").alias("total_energy")
)

energy_time.show()

energy_time.write \
    .mode("overwrite") \
    .parquet("output/energy_time")

# ==================================================
# DATASET MACHINE LEARNING
# ==================================================

ml_data = df.withColumn(
    "hour",
    hour("timestamp")
).select(
    "hour",
    "power_usage"
)

ml_data.show()

ml_data.write \
    .mode("overwrite") \
    .parquet("output/ml_energy")

print("=" * 50)
print("SEMUA FILE PARQUET BERHASIL DIBUAT")
print("=" * 50)

spark.stop()