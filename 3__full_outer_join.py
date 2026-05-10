from functools import reduce
import operator

from ___utils import *

from pyspark.sql import functions as F


# ---------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------

TABLE_FULL_OUTER_CHECK = f"{DATAPATH}/synthetic_table_full_outer_check"
TABLE_FULL_OUTER_KOS = f"{DATAPATH}/synthetic_table_full_outer_kos"
TABLE_FULL_OUTER_STATS = f"{DATAPATH}/synthetic_table_full_outer_stats"


# ---------------------------------------------------------------------
# Load DataFrames
# ---------------------------------------------------------------------

df_a = spark.read.parquet(TABLE_A)
df_b = spark.read.parquet(TABLE_B)


# ---------------------------------------------------------------------
# Comparison contract
# ---------------------------------------------------------------------
# This test uses a key-based full outer join.
#
# Compact diff statuses:
#
#   ==  equal key and equal payload
#   <<  key only in df_a
#   >>  key only in df_b
#   <>  key exists in both, but payload changed

KEY_COLUMNS = ["uuid"]

EXCLUDED_COLUMNS = []

COMPARE_COLUMNS = [
    c
    for c in df_a.columns
    if c not in KEY_COLUMNS
    and c not in EXCLUDED_COLUMNS
]


# ---------------------------------------------------------------------
# Prefix non-key columns and add side markers
# ---------------------------------------------------------------------
# Key columns remain unprefixed for the join.
# Payload columns get _a and _b suffixes so both versions can live
# side by side after the full outer join.
#
# Side markers tell us whether each key existed on each side.

df_a_prefixed = (
    df_a
    .select(
        *[F.col(c) for c in KEY_COLUMNS],
        *[
            F.col(c).alias(f"{c}_a")
            for c in COMPARE_COLUMNS
        ]
    )
    .withColumn("_present_a", F.lit(True))
)

df_b_prefixed = (
    df_b
    .select(
        *[F.col(c) for c in KEY_COLUMNS],
        *[
            F.col(c).alias(f"{c}_b")
            for c in COMPARE_COLUMNS
        ]
    )
    .withColumn("_present_b", F.lit(True))
)


# ---------------------------------------------------------------------
# Full outer join
# ---------------------------------------------------------------------
# This keeps:
#
#   keys only in df_a
#   keys only in df_b
#   keys present in both

joined = df_a_prefixed.join(
    df_b_prefixed,
    on=KEY_COLUMNS,
    how="full_outer"
)


# ---------------------------------------------------------------------
# Per-column equality flags
# ---------------------------------------------------------------------
# eqNullSafe gives comparison semantics where:
#
#   null vs null      = equal
#   null vs value     = different
#   value vs value    = normal comparison

eq_columns = []

for c in COMPARE_COLUMNS:
    eq_col = f"{c}_eq"
    eq_columns.append(eq_col)

    joined = joined.withColumn(
        eq_col,
        F.col(f"{c}_a").eqNullSafe(F.col(f"{c}_b"))
    )


# ---------------------------------------------------------------------
# Row-level equality expression
# ---------------------------------------------------------------------

if eq_columns:
    all_payload_equal = reduce(
        operator.and_,
        [F.col(c) for c in eq_columns]
    )
else:
    all_payload_equal = F.lit(True)


# ---------------------------------------------------------------------
# Diff classification
# ---------------------------------------------------------------------
# Instead of a long when/otherwise chain, we build the compact status
# from side presence and payload equality.
#
# Rules:
#
#   present_a = true,  present_b = true,  payload equal     -> ==
#   present_a = true,  present_b = true,  payload different -> <>
#   present_a = true,  present_b = false                    -> <<
#   present_a = false, present_b = true                     -> >>

df_check = (
    joined
    .withColumn("_present_a", F.coalesce(F.col("_present_a"), F.lit(False)))
    .withColumn("_present_b", F.coalesce(F.col("_present_b"), F.lit(False)))
    .withColumn(
        "_diff_status",
        F.concat(
            F.when(F.col("_present_a"), F.lit("<")).otherwise(F.lit("")),
            F.when(F.col("_present_b"), F.lit(">")).otherwise(F.lit(""))
        )
    )
    .withColumn(
        "_diff_status",
        F.when(
            (F.col("_diff_status") == F.lit("<>")) & all_payload_equal,
            F.lit("==")
        ).otherwise(F.col("_diff_status"))
    )
    .withColumn(
        "_equals",
        F.col("_diff_status") == F.lit("==")
    )
)


# ---------------------------------------------------------------------
# Save full check output
# ---------------------------------------------------------------------
# This table contains all keys, both versions of compared columns,
# equality flags, side markers, and the final diff status.

df_check.write.mode("overwrite").parquet(TABLE_FULL_OUTER_CHECK)
df_check = spark.read.parquet(TABLE_FULL_OUTER_CHECK)


# ---------------------------------------------------------------------
# Stats output
# ---------------------------------------------------------------------
# Column-level match percentage report.
#
# It computes, for every *_eq column and for _equals:
#
#   matched rows / total rows * 100

total_count = df_check.count()

stats_exprs = []

for c in df_check.columns:
    if c.endswith("_eq") or c == "_equals":
        stats_exprs.append(
            (
                F.sum(F.when(F.col(c), F.lit(1)).otherwise(F.lit(0)))
                * F.lit(100.0)
                / F.lit(total_count)
            ).alias(c)
        )

df_stats = df_check.select(*stats_exprs)

df_stats.write.mode("overwrite").parquet(TABLE_FULL_OUTER_STATS)
df_stats = spark.read.parquet(TABLE_FULL_OUTER_STATS)


# ---------------------------------------------------------------------
# KO rows output
# ---------------------------------------------------------------------
# Rows that are not equal:
#
#   <<  key only in df_a
#   >>  key only in df_b
#   <>  key exists in both, but payload changed
#
# This keeps the key, the diff status, and all compared value pairs:
#
#   column_a
#   column_b
#   column_eq

df_kos = df_check.filter(F.col("_diff_status") != F.lit("=="))

ko_columns = (
    KEY_COLUMNS
    + ["_diff_status"]
    + [
        col_name
        for c in COMPARE_COLUMNS
        for col_name in [f"{c}_a", f"{c}_b", f"{c}_eq"]
    ]
)

df_kos = df_kos.select(*ko_columns)

df_kos.write.mode("overwrite").parquet(TABLE_FULL_OUTER_KOS)
df_kos = spark.read.parquet(TABLE_FULL_OUTER_KOS)


# ---------------------------------------------------------------------
# Validation counts
# ---------------------------------------------------------------------
# Instead of four separate filter().count() actions, we collect status
# counts in one grouped action.

df_a_count = df_a.count()
df_b_count = df_b.count()

status_counts_rows = (
    df_check
    .groupBy("_diff_status")
    .count()
    .collect()
)

status_counts = {
    row["_diff_status"]: row["count"]
    for row in status_counts_rows
}

equal_count = status_counts.get("==", 0)
left_only_count = status_counts.get("<<", 0)
right_only_count = status_counts.get(">>", 0)
changed_count = status_counts.get("<>", 0)

check_count = sum(status_counts.values())
kos_count = left_only_count + right_only_count + changed_count

print(f"df_a count:             {df_a_count:,}")
print(f"df_b count:             {df_b_count:,}")
print(f"full outer check count: {check_count:,}")
print(f"KO count:               {kos_count:,}")
print(f"equal keys:             {equal_count:,}")
print(f"left-only keys:         {left_only_count:,}")
print(f"right-only keys:        {right_only_count:,}")
print(f"changed keys:           {changed_count:,}")


# ---------------------------------------------------------------------
# Show stats
# ---------------------------------------------------------------------

print("\nColumn match percentage stats:")
df_stats.show(truncate=False)


# ---------------------------------------------------------------------
# Show KO rows
# ---------------------------------------------------------------------
# Warning: this can be wide because it includes every compared column pair.
# For article screenshots, reduce the selected columns if needed.

print("\nKO rows:")
df_kos.show(100, truncate=False)