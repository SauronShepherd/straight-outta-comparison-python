from ___utils import *


# ---------------------------------------------------------------------
# Table names
# ---------------------------------------------------------------------

TABLE_A_MINUS_B = f"{DATAPATH}/synthetic_table_a_minus_b"
TABLE_B_MINUS_A = f"{DATAPATH}/synthetic_table_b_minus_a"


# ---------------------------------------------------------------------
# Load DataFrames
# ---------------------------------------------------------------------

df_a = spark.read.parquet(TABLE_A)
df_b = spark.read.parquet(TABLE_B)


# ---------------------------------------------------------------------
# Normalize comparison columns
# ---------------------------------------------------------------------
# exceptAll compares columns by position, not by name.
# So we explicitly select the same columns in the same order before
# letting the duplicate-aware bouncer do its job.

comparison_columns = [
    "uuid",
    "pk_part_1",
    "pk_part_2",
    "pk_part_3",
    "amount_double",
    "score_float",
    "quantity_int",
    "status_int",
    "created_ts",
    "updated_ts",
]

df_a_norm = df_a.select(comparison_columns)
df_b_norm = df_b.select(comparison_columns)


# ---------------------------------------------------------------------
# Compute full-row differences
# ---------------------------------------------------------------------
# This is the classic two-way full-row comparison:
#
#   df_a_minus_df_b:
#     rows present in df_a more times than in df_b
#
#   df_b_minus_df_a:
#     rows present in df_b more times than in df_a
#
# We use exceptAll because duplicates matter.
# If a row appears twice on one side and once on the other,
# exceptAll catches the duplicate drift.
#
# Important:
# exceptAll is full-row truth, not business-key truth.
# If amount_double or status_int changes, Spark sees:
#   - old full row exists only in df_a
#   - new full row exists only in df_b

df_a_minus_df_b = df_a_norm.exceptAll(df_b_norm)
df_b_minus_df_a = df_b_norm.exceptAll(df_a_norm)


# ---------------------------------------------------------------------
# Save and load difference tables
# ---------------------------------------------------------------------
# Durable evidence beats notebook theatrics.
# The driver is not a nightclub for millions of diff rows.

df_a_minus_df_b.write.mode("overwrite").parquet(TABLE_A_MINUS_B)
df_a_minus_df_b = spark.read.parquet(TABLE_A_MINUS_B)

df_b_minus_df_a.write.mode("overwrite").parquet(TABLE_B_MINUS_A)
df_b_minus_df_a = spark.read.parquet(TABLE_B_MINUS_A)


# ---------------------------------------------------------------------
# Validation counts
# ---------------------------------------------------------------------
# Counts are useful.
# Counts are not the whole investigation.

print(f"df_a count:             {df_a_norm.count():,}")
print(f"df_b count:             {df_b_norm.count():,}")
print(f"df_a minus df_b count:  {df_a_minus_df_b.count():,}")
print(f"df_b minus df_a count:  {df_b_minus_df_a.count():,}")