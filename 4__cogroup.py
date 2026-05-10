from functools import reduce
import operator

from ___utils import *
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType, TimestampType, TimestampNTZType


# ---------------------------------------------------------------------
# Configuration & paths
# ---------------------------------------------------------------------

TABLE_NATIVE_CELL_DIFFS = f"{DATAPATH}/synthetic_table_native_cell_diffs"
TABLE_NATIVE_CELL_DIFF_STATS = f"{DATAPATH}/synthetic_table_native_cell_diff_stats"
TABLE_NATIVE_KEY_COUNTS = f"{DATAPATH}/synthetic_table_native_key_counts"


# ---------------------------------------------------------------------
# Spark config
# ---------------------------------------------------------------------
# Keep NULL fields visible in JSON payload evidence.

spark.conf.set("spark.sql.jsonGenerator.ignoreNullFields", "false")


# ---------------------------------------------------------------------
# Comparison contract
# ---------------------------------------------------------------------
# Candidate key:
#   pk_part_1, pk_part_2, pk_part_3
#
# Output:
#   one row per detected difference
#
# Compact diff statuses:
#   <<  exists only in df_a
#   >>  exists only in df_b
#   <>  exists in both, but differs
#
# Equal rows/keys are not emitted.

KEY_COLUMNS = ["pk_part_1", "pk_part_2", "pk_part_3"]

EXCLUDED_COLUMNS = []

NUMERIC_TOLERANCES = {
    "amount_double": 0.01,
    "score_float": 0.0001,
}

# Timestamp tolerance in seconds.
# This version uses unix_timestamp(), so precision is seconds.
TIMESTAMP_TOLERANCES_SECONDS = {
    "created_ts": 1,
    "updated_ts": 1,
}


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def is_numeric(df, col_name):
    return isinstance(df.schema[col_name].dataType, NumericType)


def is_timestamp(df, col_name):
    return isinstance(df.schema[col_name].dataType, (TimestampType, TimestampNTZType))


def null_safe_tolerance_eq(col_a, col_b, tolerance):
    """
    Null-safe absolute tolerance comparison:

      null vs null   -> true
      null vs value  -> false
      value vs value -> abs(a - b) <= tolerance
    """
    return (
        (col_a.isNull() & col_b.isNull())
        |
        (
            col_a.isNotNull()
            & col_b.isNotNull()
            & (F.abs(col_a - col_b) <= F.lit(tolerance))
        )
    )


def get_comparison_expr(df, col_name):
    """
    Select the equality strategy for each column.

    Numeric columns:
      absolute tolerance if configured.

    Timestamp columns:
      seconds-based tolerance if configured.

    Everything else:
      null-safe equality.
    """
    col_a = F.col(f"{col_name}__a")
    col_b = F.col(f"{col_name}__b")

    if col_name in NUMERIC_TOLERANCES and is_numeric(df, col_name):
        return null_safe_tolerance_eq(
            col_a.cast("double"),
            col_b.cast("double"),
            NUMERIC_TOLERANCES[col_name],
        )

    if col_name in TIMESTAMP_TOLERANCES_SECONDS and is_timestamp(df, col_name):
        return null_safe_tolerance_eq(
            F.unix_timestamp(col_a),
            F.unix_timestamp(col_b),
            TIMESTAMP_TOLERANCES_SECONDS[col_name],
        )

    return col_a.eqNullSafe(col_b)


# ---------------------------------------------------------------------
# Load DataFrames
# ---------------------------------------------------------------------

df_a = spark.read.parquet(TABLE_A)
df_b = spark.read.parquet(TABLE_B)


# ---------------------------------------------------------------------
# Prepare columns
# ---------------------------------------------------------------------

COMPARE_COLUMNS = [
    c
    for c in df_a.columns
    if c not in KEY_COLUMNS
    and c not in EXCLUDED_COLUMNS
]

SELECT_COLUMNS = KEY_COLUMNS + COMPARE_COLUMNS

SHUFFLE_PARTITIONS = int(
    spark.conf.get("spark.sql.shuffle.partitions", "200")
)


# ---------------------------------------------------------------------
# Select and repartition by candidate key
# ---------------------------------------------------------------------
# Spark-native path:
#   no Python UDFs
#   no RDD cogroup
#   no pandas/Arrow grouped execution

df_a_cmp = (
    df_a
    .select(SELECT_COLUMNS)
    .repartition(SHUFFLE_PARTITIONS, *[F.col(c) for c in KEY_COLUMNS])
)

df_b_cmp = (
    df_b
    .select(SELECT_COLUMNS)
    .repartition(SHUFFLE_PARTITIONS, *[F.col(c) for c in KEY_COLUMNS])
)


# ---------------------------------------------------------------------
# Key health check
# ---------------------------------------------------------------------
# Exact cell-level diffs require one row per candidate key on each side.
#
# If a candidate key appears multiple times, there is no safe one-to-one
# row pairing without extra business rules. Those keys are handled later
# with payload-count diffs.

df_key_counts = (
    df_a_cmp
    .groupBy(*KEY_COLUMNS)
    .agg(F.count("*").alias("_count_a"))
    .join(
        df_b_cmp
        .groupBy(*KEY_COLUMNS)
        .agg(F.count("*").alias("_count_b")),
        on=KEY_COLUMNS,
        how="full_outer",
    )
    .fillna(0, ["_count_a", "_count_b"])
)

df_key_counts.write.mode("overwrite").parquet(TABLE_NATIVE_KEY_COUNTS)
df_key_counts = spark.read.parquet(TABLE_NATIVE_KEY_COUNTS)


df_safe_keys = (
    df_key_counts
    .filter((F.col("_count_a") <= 1) & (F.col("_count_b") <= 1))
    .select(*KEY_COLUMNS)
)

df_non_unique_keys = (
    df_key_counts
    .filter((F.col("_count_a") > 1) | (F.col("_count_b") > 1))
    .select(*KEY_COLUMNS)
)


# ---------------------------------------------------------------------
# Part 1: safe keys, exact cell-level diffs
# ---------------------------------------------------------------------

df_a_prefixed = (
    df_a_cmp
    .join(df_safe_keys, on=KEY_COLUMNS, how="inner")
    .select(
        *[F.col(c) for c in KEY_COLUMNS],
        *[F.col(c).alias(f"{c}__a") for c in COMPARE_COLUMNS],
        F.lit(True).alias("_present_a"),
    )
)

df_b_prefixed = (
    df_b_cmp
    .join(df_safe_keys, on=KEY_COLUMNS, how="inner")
    .select(
        *[F.col(c) for c in KEY_COLUMNS],
        *[F.col(c).alias(f"{c}__b") for c in COMPARE_COLUMNS],
        F.lit(True).alias("_present_b"),
    )
)


# Full outer join only over safe keys.
# This avoids many-to-many explosions from duplicated candidate keys.

df_joined = (
    df_a_prefixed
    .join(df_b_prefixed, on=KEY_COLUMNS, how="full_outer")
    .fillna(False, ["_present_a", "_present_b"])
    .select(
        "*",
        *[
            get_comparison_expr(df_a, c).alias(f"{c}__eq")
            for c in COMPARE_COLUMNS
        ],
    )
)


if COMPARE_COLUMNS:
    all_payload_equal = reduce(
        operator.and_,
        [F.col(f"{c}__eq") for c in COMPARE_COLUMNS],
    )
else:
    all_payload_equal = F.lit(True)


df_joined = df_joined.withColumn(
    "_diff_status",
    F.when(F.col("_present_a") & ~F.col("_present_b"), F.lit("<<"))
     .when(~F.col("_present_a") & F.col("_present_b"), F.lit(">>"))
     .when(~all_payload_equal, F.lit("<>"))
     .otherwise(F.lit("==")),
)


# ---------------------------------------------------------------------
# Cell diffs for changed safe keys
# ---------------------------------------------------------------------
# One output row per changed column.
# Equal columns are not emitted.

diff_structs = F.array(
    *[
        F.struct(
            F.lit(c).alias("column_name"),
            F.lit("<>").alias("_diff_status"),
            F.col(f"{c}__a").cast("string").alias("value_a"),
            F.col(f"{c}__b").cast("string").alias("value_b"),
            (~F.col(f"{c}__eq")).alias("_is_diff"),
        )
        for c in COMPARE_COLUMNS
    ]
)

df_changed_cells = (
    df_joined
    .filter(F.col("_diff_status") == F.lit("<>"))
    .select(
        *[F.col(c) for c in KEY_COLUMNS],
        F.explode(diff_structs).alias("_diff"),
    )
    .filter(F.col("_diff._is_diff"))
    .select(
        *[F.col(c) for c in KEY_COLUMNS],
        F.col("_diff.column_name").alias("column_name"),
        F.col("_diff._diff_status").alias("_diff_status"),
        F.col("_diff.value_a").alias("value_a"),
        F.col("_diff.value_b").alias("value_b"),
    )
)


# ---------------------------------------------------------------------
# Missing rows for safe keys
# ---------------------------------------------------------------------
# Missing rows have no single changed column.
# We emit one row with column_name = "__ROW__" and the full payload as JSON.

payload_a_json = F.to_json(
    F.struct(
        *[
            F.col(f"{c}__a").alias(c)
            for c in COMPARE_COLUMNS
        ]
    )
)

payload_b_json = F.to_json(
    F.struct(
        *[
            F.col(f"{c}__b").alias(c)
            for c in COMPARE_COLUMNS
        ]
    )
)

df_missing = (
    df_joined
    .filter(F.col("_diff_status").isin("<<", ">>"))
    .select(
        *[F.col(c) for c in KEY_COLUMNS],
        F.lit("__ROW__").alias("column_name"),
        F.col("_diff_status"),
        F.when(
            F.col("_diff_status") == F.lit("<<"),
            payload_a_json,
        )
        .otherwise(F.lit(None).cast("string"))
        .alias("value_a"),
        F.when(
            F.col("_diff_status") == F.lit(">>"),
            payload_b_json,
        )
        .otherwise(F.lit(None).cast("string"))
        .alias("value_b"),
    )
)


# ---------------------------------------------------------------------
# Part 2: non-unique keys, payload-count diffs
# ---------------------------------------------------------------------
# For duplicated candidate keys, we do not invent fake cell-level diffs.
#
# Instead, we compare payload multisets per key:
#   same candidate key
#   same full payload
#   count in df_a
#   count in df_b
#
# Any imbalance becomes one diff row with column_name = "__PAYLOAD__".
#
# Tolerance-based cell comparison is intentionally not applied here because
# there is no safe one-to-one row pairing without extra matching rules.

payload_json = F.to_json(
    F.struct(
        *[
            F.col(c).alias(c)
            for c in COMPARE_COLUMNS
        ]
    )
)

df_payload_deltas = (
    df_a_cmp
    .join(df_non_unique_keys, on=KEY_COLUMNS, how="inner")
    .select(
        *[F.col(c) for c in KEY_COLUMNS],
        payload_json.alias("_payload"),
        F.lit(1).alias("_count_a_marker"),
        F.lit(0).alias("_count_b_marker"),
    )
    .unionByName(
        df_b_cmp
        .join(df_non_unique_keys, on=KEY_COLUMNS, how="inner")
        .select(
            *[F.col(c) for c in KEY_COLUMNS],
            payload_json.alias("_payload"),
            F.lit(0).alias("_count_a_marker"),
            F.lit(1).alias("_count_b_marker"),
        )
    )
    .groupBy(*KEY_COLUMNS, "_payload")
    .agg(
        F.sum("_count_a_marker").alias("_count_a"),
        F.sum("_count_b_marker").alias("_count_b"),
    )
    .filter(F.col("_count_a") != F.col("_count_b"))
    .select(
        *[F.col(c) for c in KEY_COLUMNS],
        F.lit("__PAYLOAD__").alias("column_name"),
        F.when(F.col("_count_a") > F.col("_count_b"), F.lit("<<"))
         .otherwise(F.lit(">>"))
         .alias("_diff_status"),
        F.concat(
            F.lit("count="),
            F.col("_count_a").cast("string"),
            F.lit("; payload="),
            F.col("_payload"),
        ).alias("value_a"),
        F.concat(
            F.lit("count="),
            F.col("_count_b").cast("string"),
            F.lit("; payload="),
            F.col("_payload"),
        ).alias("value_b"),
    )
)


# ---------------------------------------------------------------------
# Final assembly
# ---------------------------------------------------------------------
# Only differences are emitted.

df_diffs = (
    df_changed_cells
    .unionByName(df_missing)
    .unionByName(df_payload_deltas)
)


# ---------------------------------------------------------------------
# Save and load final diff output
# ---------------------------------------------------------------------

df_diffs.write.mode("overwrite").parquet(TABLE_NATIVE_CELL_DIFFS)
df_diffs = spark.read.parquet(TABLE_NATIVE_CELL_DIFFS)


# ---------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------

df_stats = (
    df_diffs
    .groupBy("column_name", "_diff_status")
    .count()
    .orderBy("column_name", "_diff_status")
)

df_stats.write.mode("overwrite").parquet(TABLE_NATIVE_CELL_DIFF_STATS)
df_stats = spark.read.parquet(TABLE_NATIVE_CELL_DIFF_STATS)


# ---------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------

stats_summary = {
    row["_diff_status"]: row["count"]
    for row in df_diffs.groupBy("_diff_status").count().collect()
}

key_health = (
    df_key_counts
    .select(
        F.sum(
            F.when(
                (F.col("_count_a") <= 1) & (F.col("_count_b") <= 1),
                F.lit(1),
            ).otherwise(F.lit(0))
        ).alias("safe_keys"),
        F.sum(
            F.when(
                (F.col("_count_a") > 1) | (F.col("_count_b") > 1),
                F.lit(1),
            ).otherwise(F.lit(0))
        ).alias("non_unique_keys"),
    )
    .first()
)

total_diff_rows = sum(stats_summary.values())

print(
    f"Safe keys:        {key_health['safe_keys']:,} | "
    f"Non-unique keys:  {key_health['non_unique_keys']:,}"
)

print(
    f"Diff rows:        {total_diff_rows:,} | "
    f"Left-only: {stats_summary.get('<<', 0):,} | "
    f"Right-only: {stats_summary.get('>>', 0):,} | "
    f"Changed cells/payloads: {stats_summary.get('<>', 0):,}"
)

print(
    "Tolerance logic applied to: "
    f"{list(NUMERIC_TOLERANCES.keys()) + list(TIMESTAMP_TOLERANCES_SECONDS.keys())}"
)

print("\nDiff stats by column and status:")
df_stats.show(100, truncate=False)

print("\nSample changed cells:")
(
    df_diffs
    .filter(F.col("_diff_status") == "<>")
    .orderBy(*KEY_COLUMNS, "column_name")
    .drop("_diff_status")
    .show(20, truncate=False)
)
