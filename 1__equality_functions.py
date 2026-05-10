from ___utils import *

from pyspark.sql import functions as F
from pyspark.testing import assertDataFrameEqual, assertSchemaEqual


# ---------------------------------------------------------------------
# Load DataFrames
# ---------------------------------------------------------------------

df_a = spark.read.parquet(TABLE_A)
df_b = spark.read.parquet(TABLE_B)


# ---------------------------------------------------------------------
# 1. Schema equality
# ---------------------------------------------------------------------
# assertSchemaEqual checks shape, not values.
# This should pass because df_b was generated from df_a with the same schema.

print("\n[1] Testing schema equality with assertSchemaEqual...")

try:
    assertSchemaEqual(df_a.schema, df_b.schema)
    print("PASS: Schemas are equal.")
except AssertionError as e:
    print("FAIL: Schemas are different.")
    print(e)


# ---------------------------------------------------------------------
# 2. Logical plan equality: sameSemantics
# ---------------------------------------------------------------------
# sameSemantics compares logical plans, not data.
#
# df_a and df_a.select(df_a.columns) should usually have equivalent semantics.
#
# df_a and df_b may have the same schema, but they come from different
# parquet paths, so their logical plans are not the same recipe.

print("\n[2] Testing logical-plan equality with sameSemantics...")

df_a_same_recipe = df_a.select(df_a.columns)

print(
    "df_a.sameSemantics(df_a_same_recipe):",
    df_a.sameSemantics(df_a_same_recipe)
)

print(
    "df_a.sameSemantics(df_b):",
    df_a.sameSemantics(df_b)
)


# ---------------------------------------------------------------------
# 3. Logical plan fingerprint: semanticHash
# ---------------------------------------------------------------------
# semanticHash is a fingerprint of the logical plan.
# It is not a data hash.
# Same data with a different plan can have a different semantic hash.

print("\n[3] Testing logical-plan fingerprints with semanticHash...")

print("df_a semanticHash:            ", df_a.semanticHash())
print("df_a_same_recipe semanticHash:", df_a_same_recipe.semanticHash())
print("df_b semanticHash:            ", df_b.semanticHash())


# ---------------------------------------------------------------------
# 4. DataFrame equality on a known-equal sample
# ---------------------------------------------------------------------
# assertDataFrameEqual is a testing helper.
# Do not point it at 100M rows unless you intentionally want a very heavy test.
#
# Here we create a small controlled sample from df_a and compare it with itself.
# This should pass.

print("\n[4] Testing DataFrame equality on a known-equal sample...")

df_a_sample = (
    df_a
    .orderBy("uuid")
    .limit(1000)
)

df_a_sample_copy = df_a_sample.select(df_a_sample.columns)

try:
    assertDataFrameEqual(
        df_a_sample,
        df_a_sample_copy,
        checkRowOrder=False
    )
    print("PASS: Known-equal sample passed assertDataFrameEqual.")
except AssertionError as e:
    print("FAIL: Known-equal sample failed assertDataFrameEqual.")
    print(e)


# ---------------------------------------------------------------------
# 5. DataFrame equality on a known-different sample
# ---------------------------------------------------------------------
# Now we intentionally modify the sample.
# This should fail because status_int and amount_double are changed.

print("\n[5] Testing DataFrame equality on a known-different sample...")

df_a_sample_modified = (
    df_a_sample
    .withColumn("amount_double", F.col("amount_double") + F.lit(999.99))
    .withColumn("status_int", F.lit(9))
)

try:
    assertDataFrameEqual(
        df_a_sample,
        df_a_sample_modified,
        checkRowOrder=False,
        showOnlyDiff=True
    )
    print("UNEXPECTED PASS: Known-different sample passed.")
except AssertionError as e:
    print("EXPECTED FAIL: Known-different sample failed as expected.")
    print(e)


# ---------------------------------------------------------------------
# 6. Row-order behavior
# ---------------------------------------------------------------------
# By default, assertDataFrameEqual ignores row order.
# With checkRowOrder=True, order matters.

print("\n[6] Testing row-order behavior...")

df_ordered = df_a_sample.orderBy("uuid")
df_reordered = df_a_sample.orderBy(F.desc("uuid"))

try:
    assertDataFrameEqual(
        df_ordered,
        df_reordered,
        checkRowOrder=False
    )
    print("PASS: Same rows with different order passed when checkRowOrder=False.")
except AssertionError as e:
    print("FAIL: Unexpected failure with checkRowOrder=False.")
    print(e)

try:
    assertDataFrameEqual(
        df_ordered,
        df_reordered,
        checkRowOrder=True
    )
    print("UNEXPECTED PASS: Different row order passed with checkRowOrder=True.")
except AssertionError as e:
    print("EXPECTED FAIL: Different row order failed with checkRowOrder=True.")
    print(e)


# ---------------------------------------------------------------------
# 7. Numeric tolerance behavior
# ---------------------------------------------------------------------
# Small numeric drift can be accepted with rtol / atol.
# This is useful for tests, not a replacement for a documented production
# comparison contract.

print("\n[7] Testing numeric tolerance behavior...")

df_tolerance_left = df_a_sample.select(
    "uuid",
    "amount_double"
)

df_tolerance_right = df_tolerance_left.withColumn(
    "amount_double",
    F.col("amount_double") + F.lit(0.000001)
)

try:
    assertDataFrameEqual(
        df_tolerance_left,
        df_tolerance_right,
        checkRowOrder=False,
        rtol=1e-04,
        atol=1e-04
    )
    print("PASS: Tiny numeric drift passed within tolerance.")
except AssertionError as e:
    print("FAIL: Tiny numeric drift failed despite tolerance.")
    print(e)

try:
    assertDataFrameEqual(
        df_tolerance_left,
        df_tolerance_right,
        checkRowOrder=False,
        rtol=0.0,
        atol=0.0
    )
    print("UNEXPECTED PASS: Numeric drift passed with zero tolerance.")
except AssertionError as e:
    print("EXPECTED FAIL: Tiny numeric drift failed with zero tolerance.")
    print(e)


# ---------------------------------------------------------------------
# 8. Column-order behavior
# ---------------------------------------------------------------------
# assertDataFrameEqual can ignore column order when requested.
# This is different from exceptAll, which compares by position.

print("\n[8] Testing column-order behavior...")

reversed_columns = list(reversed(df_a_sample.columns))

df_column_order_a = df_a_sample
df_column_order_b = df_a_sample.select(reversed_columns)

try:
    assertDataFrameEqual(
        df_column_order_a,
        df_column_order_b,
        ignoreColumnOrder=True
    )
    print("PASS: Different column order passed with ignoreColumnOrder=True.")
except AssertionError as e:
    print("FAIL: Different column order failed despite ignoreColumnOrder=True.")
    print(e)

try:
    assertDataFrameEqual(
        df_column_order_a,
        df_column_order_b,
        ignoreColumnOrder=False
    )
    print("UNEXPECTED PASS: Different column order passed with ignoreColumnOrder=False.")
except AssertionError as e:
    print("EXPECTED FAIL: Different column order failed with ignoreColumnOrder=False.")
    print(e)


# ---------------------------------------------------------------------
# Final note
# ---------------------------------------------------------------------

print("\nDone.")
print(
    "Equality functions tested. sameSemantics and semanticHash are "
    "plan-level tools; assertDataFrameEqual and assertSchemaEqual are "
    "testing helpers, not production reconciliation reports."
)