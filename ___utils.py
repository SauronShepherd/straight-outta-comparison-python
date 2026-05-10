from pyspark.sql import SparkSession

# ---------------------------------------------------------------------
# Table names
# ---------------------------------------------------------------------

DATAPATH = "data"

TABLE_A = f"{DATAPATH}/synthetic_table_a"
TABLE_B = f"{DATAPATH}/synthetic_table_b"

# ---------------------------------------------------------------------
# Create Spark Session
# ---------------------------------------------------------------------
spark = (
    SparkSession.builder
                .config("spark.driver.memory", "8g")
                .getOrCreate()
)
