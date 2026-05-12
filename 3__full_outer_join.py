from functools import reduce
import operator
from ___utils import *
from pyspark.sql import functions as F


# ---------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------

TABLE_FULL_OUTER_CHECK = f"{DATAPATH}/synthetic_table_full_outer_check"
TABLE_FULL_OUTER_STATS = f"{DATAPATH}/synthetic_table_full_outer_stats"
TABLE_FULL_OUTER_KOS = f"{DATAPATH}/synthetic_table_full_outer_kos"
TABLE_CHANGED_CELLS = f"{DATAPATH}/synthetic_table_changed_cells"


# ---------------------------------------------------------------------
# Load DataFrames
# ---------------------------------------------------------------------

df_a = spark.read.parquet(TABLE_A)
df_b = spark.read.parquet(TABLE_B)


# ---------------------------------------------------------------------
# Comparison contract
# ---------------------------------------------------------------------

KEY_COLUMNS = ["uuid"]
EXCLUDED_COLUMNS = []
COMPARE_COLUMNS = [
    c for c in df_a.columns
    if c not in KEY_COLUMNS and c not in EXCLUDED_COLUMNS
]


# ---------------------------------------------------------------------
# Prefix non-key columns and add side markers
# ---------------------------------------------------------------------

df_a_prefixed = df_a.select(
    *[F.col(c) for c in KEY_COLUMNS],
    *[F.col(c).alias(f"{c}_a") for c in COMPARE_COLUMNS]
).withColumn("_present_a", F.lit(True))

df_b_prefixed = df_b.select(
    *[F.col(c) for c in KEY_COLUMNS],
    *[F.col(c).alias(f"{c}_b") for c in COMPARE_COLUMNS]
).withColumn("_present_b", F.lit(True))


# ---------------------------------------------------------------------
# Full outer join
# ---------------------------------------------------------------------

joined = df_a_prefixed.join(df_b_prefixed, on=KEY_COLUMNS, how="full_outer")


# ---------------------------------------------------------------------
# Per-column equality flags (eqNullSafe)
# ---------------------------------------------------------------------

for c in COMPARE_COLUMNS:
    joined = joined.withColumn(f"{c}_eq", F.col(f"{c}_a").eqNullSafe(F.col(f"{c}_b")))


# ---------------------------------------------------------------------
# Diff classification
# ---------------------------------------------------------------------

all_payload_equal = reduce(operator.and_, [F.col(f"{c}_eq") for c in COMPARE_COLUMNS])

df_check = (
    joined
    .withColumn("_present_a", F.coalesce(F.col("_present_a"), F.lit(False)))
    .withColumn("_present_b", F.coalesce(F.col("_present_b"), F.lit(False)))
    .withColumn("_diff_status",
                F.concat(
                    F.when(F.col("_present_a"), F.lit("<<")).otherwise(F.lit("")),
                    F.when(F.col("_present_b"), F.lit(">>")).otherwise(F.lit(""))
                )
                )
    .withColumn("_diff_status",
                F.when(F.col("_diff_status") == "<<>>",
                       F.when(all_payload_equal, F.lit("==")).otherwise(F.lit("<>"))
                       ).otherwise(F.col("_diff_status"))
                )
    .withColumn("_equals", F.col("_diff_status") == "==")
)

df_check.write.mode("overwrite").parquet(TABLE_FULL_OUTER_CHECK)
df_check = spark.read.parquet(TABLE_FULL_OUTER_CHECK)


# ---------------------------------------------------------------------
# Stats output (Safe from ZeroDivision)
# ---------------------------------------------------------------------

total_count = df_check.count()
broken_cols = []

if total_count > 0:
    stats_exprs = [
                      (F.sum(F.col(f"{c}_eq").cast("int")) * 100.0 / total_count).alias(f"{c}_eq")
                      for c in COMPARE_COLUMNS
                  ] + [(F.sum(F.col("_equals").cast("int")) * 100.0 / total_count).alias("_equals")]

    df_stats = df_check.select(*stats_exprs)
    df_stats.write.mode("overwrite").parquet(TABLE_FULL_OUTER_STATS)
    df_stats = spark.read.parquet(TABLE_FULL_OUTER_STATS)

    stats_map = df_stats.collect()[0].asDict()
    broken_cols = [c.replace("_eq", "") for c, val in stats_map.items() if c.endswith("_eq") and val < 100.0]


# ---------------------------------------------------------------------
# KO rows (Wide format - only broken columns)
# ---------------------------------------------------------------------

df_kos = df_check.filter(~F.col("_equals"))

ko_selection = KEY_COLUMNS + ["_diff_status"] + [
    name for c in broken_cols for name in [f"{c}_a", f"{c}_b", f"{c}_eq"]
]

df_kos.select(*ko_selection).write.mode("overwrite").parquet(TABLE_FULL_OUTER_KOS)
df_kos = spark.read.parquet(TABLE_FULL_OUTER_KOS)


# ---------------------------------------------------------------------
# Final Print
# ---------------------------------------------------------------------

print(f"Total keys checked: {total_count:,}")
print(f"Equal keys:         {df_check.filter('_equals').count():,}")
print(f"Broken columns:     {', '.join(broken_cols) if broken_cols else 'None'}")

print("\nKO rows (Only broken columns):")
df_kos.show(10, truncate=False)
