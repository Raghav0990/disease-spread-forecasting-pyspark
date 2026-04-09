"""
Project 28: Disease Spread Forecasting
Author: B.Sai Raghav
Registration Number: 12218582

Context:
Forecast the spread of an infectious disease based on historical infection
records and demographic data using Apache Spark and Decision Tree regression.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, lag, when, isnan, mean, to_date, datediff, lit
)
from pyspark.sql.window import Window
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import DecisionTreeRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql.types import StructType, StructField, StringType, IntegerType
import random
from datetime import datetime, timedelta

# ─────────────────────────────────────────────
# 1. Initialize Spark Session
# ─────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("DiseaseSpreadsForecasting") \
    .config("spark.sql.legacy.timeParserPolicy", "LEGACY") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print("=" * 60)
print("  Project 28: Disease Spread Forecasting")
print("  Author : B.Sai Raghav | Reg No: 12218582")
print("=" * 60)

# ─────────────────────────────────────────────
# 2. Load Time-Series Infection Data into Spark
# ─────────────────────────────────────────────
print("\n[Step 1] Loading time-series infection data into Spark...")

random.seed(42)
start_date = datetime(2022, 1, 1)
records = []
base_cases = 100

for i in range(200):
    date_str = (start_date + timedelta(days=i)).strftime("%Y-%m-%d")
    trend = int(base_cases + 20 * (i % 30) - 10 * ((i % 30) ** 2 / 45))
    noise = random.randint(-10, 10)
    new_cases = max(0, trend + noise)
    population = 500000
    age_group = random.choice(["0-18", "19-40", "41-60", "60+"])
    region = random.choice(["North", "South", "East", "West"])
    if i % 25 == 0:
        new_cases = None   # inject missing values
    records.append((date_str, new_cases, population, age_group, region))

schema = StructType([
    StructField("date",       StringType(),  True),
    StructField("new_cases",  IntegerType(), True),
    StructField("population", IntegerType(), True),
    StructField("age_group",  StringType(),  True),
    StructField("region",     StringType(),  True),
])

df = spark.createDataFrame(records, schema=schema)
df = df.withColumn("date", to_date(col("date"), "yyyy-MM-dd"))

print(f"   Records loaded : {df.count()}")
df.show(5)

# ─────────────────────────────────────────────
# 3. Handle Missing Temporal Entries & Filter Anomalies
# ─────────────────────────────────────────────
print("\n[Step 2] Handling missing values and filtering anomalies...")

missing_count = df.filter(col("new_cases").isNull()).count()
print(f"   Missing entries found : {missing_count}")

avg_cases = df.select(mean(col("new_cases"))).first()[0]
df = df.fillna({"new_cases": int(avg_cases)})

threshold = avg_cases * 3
df = df.filter(col("new_cases") <= threshold)

print(f"   Imputed with mean    : {int(avg_cases)}")
print(f"   Anomaly threshold    : {int(threshold)}")
print(f"   Records after clean  : {df.count()}")

# ─────────────────────────────────────────────
# 4. Create Lag-Based Features for Previous Infection Counts
# ─────────────────────────────────────────────
print("\n[Step 3] Creating lag-based features...")

window_spec = Window.orderBy("date")

df = df.withColumn("lag_1", lag("new_cases", 1).over(window_spec))
df = df.withColumn("lag_2", lag("new_cases", 2).over(window_spec))
df = df.withColumn("lag_3", lag("new_cases", 3).over(window_spec))
df = df.withColumn("lag_7", lag("new_cases", 7).over(window_spec))
df = df.withColumn("rolling_avg_3",
                   (col("lag_1") + col("lag_2") + col("lag_3")) / 3.0)

min_date = df.select("date").orderBy("date").first()[0]
df = df.withColumn("day_index",
                   datediff(col("date"), lit(min_date)).cast("double"))

df = df.dropna(subset=["lag_1", "lag_2", "lag_3", "lag_7", "rolling_avg_3"])

print(f"   Features : lag_1, lag_2, lag_3, lag_7, rolling_avg_3, day_index")
print(f"   Rows after lag creation : {df.count()}")
df.select("date", "new_cases", "lag_1", "lag_7", "rolling_avg_3").show(5)

# ─────────────────────────────────────────────
# 5. Train Decision Tree Regression Model
# ─────────────────────────────────────────────
print("\n[Step 4] Training Decision Tree Regression model...")

feature_cols = ["lag_1", "lag_2", "lag_3", "lag_7", "rolling_avg_3", "day_index"]
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
df_ml = assembler.transform(df).select("features", col("new_cases").alias("label"))

train_df, test_df = df_ml.randomSplit([0.8, 0.2], seed=42)
print(f"   Training samples : {train_df.count()}")
print(f"   Testing  samples : {test_df.count()}")

dt = DecisionTreeRegressor(featuresCol="features", labelCol="label",
                           maxDepth=5, minInstancesPerNode=2)
model = dt.fit(train_df)
print("   Model trained successfully!")

# ─────────────────────────────────────────────
# 6. Evaluate Using RMSE and R²
# ─────────────────────────────────────────────
print("\n[Step 5] Evaluating model...")

predictions = model.transform(test_df)

rmse = RegressionEvaluator(labelCol="label", predictionCol="prediction",
                            metricName="rmse").evaluate(predictions)
r2   = RegressionEvaluator(labelCol="label", predictionCol="prediction",
                            metricName="r2").evaluate(predictions)

print(f"   RMSE : {rmse:.4f}")
print(f"   R²   : {r2:.4f}")

# ─────────────────────────────────────────────
# 7. Visualize Predicted vs Actual Infection Spread
# ─────────────────────────────────────────────
print("\n[Step 6] Predicted vs Actual Infection Spread Trends (sample):")
print("-" * 48)
print(f"  {'Actual':>10}  {'Predicted':>12}  {'Difference':>12}")
print("-" * 48)

for row in predictions.select("label", "prediction").limit(15).collect():
    diff = row["label"] - row["prediction"]
    print(f"  {row['label']:>10.0f}  {row['prediction']:>12.2f}  {diff:>12.2f}")

print("-" * 48)
print(f"\n  >> RMSE = {rmse:.4f} | R² = {r2:.4f}")
print("\n[Project 28 Completed Successfully]")
spark.stop()
