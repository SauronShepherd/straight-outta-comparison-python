from pyspark.sql import functions as F

from ___utils import *


# ---------------------------------------------------------------------
# Config: size, partitions
# ---------------------------------------------------------------------

ROWS = 100_000_000
PARTITIONS = 100

NEW_ROWS = 100_000


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def pick_from(values, idx_col):
    """
    Deterministically picks one value from a Python list using a Spark column.
    Spark arrays are 1-based for element_at().
    """
    return F.element_at(
        F.array(*[F.lit(v) for v in values]),
        F.pmod(idx_col, F.lit(len(values))).cast("int") + F.lit(1)
    )


def random_timestamp(start_ts: str, end_ts: str, seed: int):
    """
    Generates a random timestamp between start_ts and end_ts using Spark SQL only.
    """
    start_epoch = F.unix_timestamp(F.lit(start_ts))
    end_epoch = F.unix_timestamp(F.lit(end_ts))
    seconds_range = end_epoch - start_epoch

    return F.to_timestamp(
        F.from_unixtime(
            start_epoch + (F.rand(seed) * seconds_range).cast("long")
        )
    )


# ---------------------------------------------------------------------
# Generate base synthetic DataFrame with pure Spark SQL
# ---------------------------------------------------------------------

base = spark.range(
    start=0,
    end=ROWS,
    step=1,
    numPartitions=PARTITIONS
).withColumnRenamed("id", "_row_id")


df_a = (
    base
    .withColumn("uuid", F.expr("uuid()"))

    .withColumn(
        "pk_part_1",
        pick_from(
            ["US", "UK", "ES", "FR", "DE", "IT"],
            F.xxhash64("_row_id", F.lit("pk_part_1"))
        )
    )
    .withColumn(
        "pk_part_2",
        pick_from(
            ["WEB", "APP", "STORE", "API"],
            F.xxhash64("_row_id", F.lit("pk_part_2"))
        )
    )
    .withColumn(
        "pk_part_3",
        F.format_string(
            "CUST-%08d",
            F.pmod(
                F.xxhash64("_row_id", F.lit("pk_part_3")),
                F.lit(100_000_000)
            )
        )
    )

    .withColumn(
        "amount_double",
        F.lit(0.01) + (F.rand(101) * F.lit(100000.00 - 0.01))
    )
    .withColumn(
        "score_float",
        F.rand(102).cast("float")
    )
    .withColumn(
        "quantity_int",
        (F.floor(F.rand(103) * F.lit(10000)) + F.lit(1)).cast("int")
    )
    .withColumn(
        "status_int",
        pick_from(
            [0, 1, 2, 3, 4],
            F.xxhash64("_row_id", F.lit("status_int"))
        ).cast("int")
    )
    .withColumn(
        "created_ts",
        random_timestamp(
            "2024-01-01 00:00:00",
            "2026-12-31 23:59:59",
            seed=104
        )
    )
    .withColumn(
        "updated_ts",
        F.expr("created_ts + INTERVAL 1 DAY")
    )
    .select(
        "uuid",
        "pk_part_1",
        "pk_part_2",
        "pk_part_3",
        "amount_double",
        "score_float",
        "quantity_int",
        "status_int",
        "created_ts",
        "updated_ts"
    )
)


# ---------------------------------------------------------------------
# Save first table and load it again
# ---------------------------------------------------------------------

df_a.write.mode("overwrite").parquet(TABLE_A)
df_a = spark.read.parquet(TABLE_A)


# ---------------------------------------------------------------------
# Create second DataFrame with intentional differences
# ---------------------------------------------------------------------
# df_b is based on df_a, but we deliberately damage the evidence:
#   1. Some rows are removed.
#   2. Some rows are modified.
#   3. Some brand-new rows are added.
#
# This guarantees:
#   df_a_minus_df_b has rows
#   df_b_minus_df_a has rows

base_with_hash = df_a.withColumn(
    "_diff_bucket",
    F.pmod(
        F.xxhash64("pk_part_1", "pk_part_2", "pk_part_3"),
        F.lit(1000)
    )
)


# ---------------------------------------------------------------------
# Keep most rows unchanged
# ---------------------------------------------------------------------
# Buckets >= 20 survive untouched.

unchanged_rows = (
    base_with_hash
    .filter(F.col("_diff_bucket") >= 20)
    .drop("_diff_bucket")
)


# ---------------------------------------------------------------------
# Modify some rows
# ---------------------------------------------------------------------
# Buckets 10..19 are changed.
#
# In a full-row comparison, modified rows appear as:
#   - original row exists in df_a but not df_b
#   - modified row exists in df_b but not df_a

modified_rows = (
    base_with_hash
    .filter((F.col("_diff_bucket") >= 10) & (F.col("_diff_bucket") < 20))
    .withColumn("amount_double", F.col("amount_double") + F.lit(999.99))
    .withColumn("status_int", F.lit(9))
    .drop("_diff_bucket")
)


# ---------------------------------------------------------------------
# Remove some rows
# ---------------------------------------------------------------------
# Buckets < 10 are intentionally removed from df_b.
#
# No code needed here because they are simply not included in:
#   unchanged_rows
#   modified_rows


# ---------------------------------------------------------------------
# Generate brand-new rows for df_b with pure Spark SQL
# ---------------------------------------------------------------------

new_partitions = max(16, PARTITIONS // 4)

new_base = spark.range(
    start=0,
    end=NEW_ROWS,
    step=1,
    numPartitions=new_partitions
).withColumnRenamed("id", "_row_id")


new_rows = (
    new_base
    .withColumn("uuid", F.expr("uuid()"))

    .withColumn(
        "pk_part_1",
        pick_from(
            ["NL", "BE", "PT", "IE"],
            F.xxhash64("_row_id", F.lit("new_pk_part_1"))
        )
    )
    .withColumn(
        "pk_part_2",
        pick_from(
            ["NEW_WEB", "NEW_APP"],
            F.xxhash64("_row_id", F.lit("new_pk_part_2"))
        )
    )
    .withColumn(
        "pk_part_3",
        F.format_string(
            "NEWCUST-%08d",
            F.pmod(
                F.xxhash64("_row_id", F.lit("new_pk_part_3")),
                F.lit(100_000_000)
            )
        )
    )

    .withColumn(
        "amount_double",
        F.lit(100000.01) + (F.rand(201) * F.lit(200000.00 - 100000.01))
    )
    .withColumn(
        "score_float",
        F.rand(202).cast("float")
    )
    .withColumn(
        "quantity_int",
        (F.floor(F.rand(203) * F.lit(10000)) + F.lit(1)).cast("int")
    )
    .withColumn(
        "status_int",
        pick_from(
            [5, 6, 7],
            F.xxhash64("_row_id", F.lit("new_status_int"))
        ).cast("int")
    )
    .withColumn(
        "created_ts",
        random_timestamp(
            "2027-01-01 00:00:00",
            "2027-12-31 23:59:59",
            seed=204
        )
    )
    .withColumn(
        "updated_ts",
        F.expr("created_ts + INTERVAL 1 DAY")
    )
    .select(df_a.columns)
)


# ---------------------------------------------------------------------
# Assemble df_b
# ---------------------------------------------------------------------
# df_b = mostly unchanged rows + modified rows + brand-new rows
#
# Removed rows are not included.

df_b = (
    unchanged_rows
    .unionByName(modified_rows)
    .unionByName(new_rows)
)


# ---------------------------------------------------------------------
# Save second table
# ---------------------------------------------------------------------

df_b.write.mode("overwrite").parquet(TABLE_B)