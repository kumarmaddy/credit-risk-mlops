"""csv.gz -> bronze (raw text) -> silver (typed) + quarantine (rejected rows)."""
import argparse
from pathlib import Path

from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from credit_risk.schema import ALL_COLUMNS
from credit_risk.spark import get_spark


def read_raw(spark: SparkSession, path: str) -> DataFrame:
    """Read every column as a string. Typing happens later, where failures are visible."""
    return (
        spark.read.option("header", True)
        .option("multiLine", True)  # quoted text fields may contain line breaks
        .option("escape", '"')      # quotes are escaped by doubling them
        .csv(path)
    )


def write_delta(df: DataFrame, path: str) -> None:
    # Overwrite makes reruns safe. Delta keeps earlier versions for audit.
    df.write.format("delta").mode("overwrite").save(path)


def typed(name: str, kind: str) -> Column:
    """Convert one raw string column. Bad values become NULL instead of failing the job.

    Spark 4 runs in ANSI mode, where a plain cast of bad text raises an error,
    so the try_ variants are used on purpose.
    """
    col = F.trim(F.col(name))
    if kind == "string":
        out = col
    elif kind == "month":  # e.g. Dec-2015
        out = F.try_to_timestamp(col, F.lit("MMM-yyyy")).cast("date")
    elif kind == "months":  # e.g. " 36 months"
        out = F.regexp_extract(col, r"(\d+)", 1).try_cast("int")
    else:
        out = col.try_cast(kind)
    return out.alias(name)


def to_silver(bronze: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Split bronze into (valid typed rows, rejected raw rows)."""
    missing = sorted(set(ALL_COLUMNS) - set(bronze.columns))
    if missing:
        raise ValueError(f"Source is missing expected columns: {missing}")

    # A row is a loan only if its keys parse. coalesce() stops NULL slipping
    # through both filters and silently losing rows.
    is_valid = F.coalesce(
        typed("id", "bigint").isNotNull()
        & typed("loan_amnt", "double").isNotNull()
        & typed("issue_d", "month").isNotNull(),
        F.lit(False),
    )
    silver = bronze.where(is_valid).select(
        *[typed(name, kind) for name, kind in ALL_COLUMNS.items()]
    )
    rejected = bronze.where(~is_valid)
    return silver, rejected


def run(spark: SparkSession, source: str, out_dir: str) -> dict[str, int]:
    out = Path(out_dir)
    paths = {name: str(out / name) for name in ("bronze", "silver", "quarantine")}

    # A gzip file is read in one task. repartition() then spreads the rows so
    # that writing, and every later read, runs in parallel.
    raw = (
        read_raw(spark, source)
        .repartition(16)
        .withColumn("_source_file", F.lit(Path(source).name))
        .withColumn("_ingested_at", F.current_timestamp())
    )
    write_delta(raw, paths["bronze"])

    bronze = spark.read.format("delta").load(paths["bronze"])
    silver, rejected = to_silver(bronze)
    write_delta(silver, paths["silver"])
    write_delta(rejected, paths["quarantine"])

    counts = {n: spark.read.format("delta").load(p).count() for n, p in paths.items()}

    # Control total: every row Spark read must be accounted for.
    if counts["bronze"] != counts["silver"] + counts["quarantine"]:
        raise RuntimeError(f"Reconciliation failed: {counts}")
    if counts["silver"] == 0:
        raise RuntimeError("No valid rows; check the source file")
    silver_out = spark.read.format("delta").load(paths["silver"])
    if silver_out.select("id").distinct().count() != counts["silver"]:
        raise RuntimeError("Duplicate loan ids in silver")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="path to the csv or csv.gz file")
    parser.add_argument("--out", default="data/lake", help="output folder")
    parser.add_argument("--keep-ui", action="store_true",
                        help="wait before exiting so you can open the Spark UI")
    args = parser.parse_args()

    spark = get_spark("ingest")
    try:
        counts = run(spark, args.source, args.out)
        print(f"Reconciled row counts: {counts}")
        if args.keep_ui:
            input(f"Spark UI: {spark.sparkContext.uiWebUrl}  (press Enter to stop) ")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
