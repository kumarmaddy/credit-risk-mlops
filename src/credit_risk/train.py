"""Train a baseline and a challenger, choose on validation, report once on test."""
import argparse
import os
import subprocess

# No usage telemetry leaves the machine. Must be set before MLflow is imported.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # noqa: E402
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from credit_risk import features
from credit_risk.spark import get_spark

# The challenger must beat the simpler model by this much to justify itself.
MIN_AUC_GAIN = 0.005
SEED = 42


def build_pipeline(classifier) -> Pipeline:
    """Preparation is part of the model, so scoring cannot drift from training."""
    imputed = [f"{c}_imp" for c in features.NUMERIC]
    indexed = [f"{c}_idx" for c in features.CATEGORICAL]
    encoded = [f"{c}_vec" for c in features.CATEGORICAL]
    return Pipeline(stages=[
        Imputer(inputCols=features.NUMERIC, outputCols=imputed, strategy="median"),
        StringIndexer(inputCols=features.CATEGORICAL, outputCols=indexed,
                      handleInvalid="keep"),  # unseen category must not crash scoring
        OneHotEncoder(inputCols=indexed, outputCols=encoded),
        VectorAssembler(inputCols=imputed + encoded, outputCol="features"),
        classifier,
    ])


def candidates() -> dict:
    # No class weighting: the probability should stay close to the real default rate.
    return {
        "logistic_regression": LogisticRegression(regParam=0.001, maxIter=50),
        "gradient_boosted_trees": GBTClassifier(maxIter=40, maxDepth=4,
                                                stepSize=0.1, seed=SEED),
    }


def evaluate(model: PipelineModel, data: DataFrame) -> dict[str, float]:
    scored = (
        model.transform(data)
        .select("label", "rawPrediction",
                vector_to_array("probability")[1].alias("p"))
        .cache()
    )
    area = BinaryClassificationEvaluator(rawPredictionCol="rawPrediction")
    basic = scored.agg(
        F.count("*").alias("rows"),
        F.avg("label").alias("bad_rate"),
        F.avg("p").alias("mean_predicted"),
        F.avg((F.col("p") - F.col("label")) ** 2).alias("brier"),
    ).first()

    # KS: widest gap between cumulative bads and goods. Scores are grouped first,
    # so the unpartitioned window sorts at most 10,001 rows, not every loan.
    by_score = scored.groupBy(F.round("p", 4).alias("p")).agg(
        F.sum("label").alias("bad"), F.sum(1 - F.col("label")).alias("good"))
    running = Window.orderBy("p").rowsBetween(Window.unboundedPreceding, 0)
    total = Window.partitionBy()
    ks = by_score.select(
        F.abs(F.sum("bad").over(running) / F.sum("bad").over(total)
              - F.sum("good").over(running) / F.sum("good").over(total)).alias("gap")
    ).agg(F.max("gap")).first()[0]

    metrics = {
        "rows": float(basic["rows"]),
        "bad_rate": basic["bad_rate"],
        "mean_predicted": basic["mean_predicted"],
        "brier": basic["brier"],
        "ks": ks,
        "auc_roc": area.setMetricName("areaUnderROC").evaluate(scored),
        "auc_pr": area.setMetricName("areaUnderPR").evaluate(scored),
    }
    scored.unpersist()
    return metrics


def choose(validation: dict[str, dict[str, float]]) -> str:
    base = validation["logistic_regression"]["auc_roc"]
    challenger = validation["gradient_boosted_trees"]["auc_roc"]
    return ("gradient_boosted_trees" if challenger - base >= MIN_AUC_GAIN
            else "logistic_regression")


def git_commit() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"],
                            capture_output=True, text=True)
    return result.stdout.strip() or "unknown"


def train_and_compare(silver: DataFrame, lineage: dict) -> tuple[str, dict]:
    data = features.add_features(features.labelled_population(silver))
    train, validation, test = (part.cache() for part in features.time_split(data))
    sizes = {"train": train.count(), "validation": validation.count(),
             "test": test.count()}
    if 0 in sizes.values():
        raise RuntimeError(f"A split is empty: {sizes}")
    print(f"Split sizes: {sizes}")

    models, results, run_ids = {}, {}, {}
    for name, classifier in candidates().items():
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({
                **lineage, "model": name,
                "train_end_year": features.TRAIN_END_YEAR,
                "validation_year": features.VALIDATION_YEAR,
                "test_year": features.TEST_YEAR,
                "numeric": ",".join(features.NUMERIC),
                "categorical": ",".join(features.CATEGORICAL),
            })
            models[name] = build_pipeline(classifier).fit(train)
            results[name] = evaluate(models[name], validation)
            mlflow.log_metrics({f"val_{k}": v for k, v in results[name].items()})
            run_ids[name] = run.info.run_id
        print(name, {k: round(v, 4) for k, v in results[name].items()})

    # Test is used once, for the chosen model only, so it stays an honest estimate.
    winner = choose(results)
    test_metrics = evaluate(models[winner], test)
    with mlflow.start_run(run_id=run_ids[winner]):
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.set_tag("selected", "true")

    for part in (train, validation, test):
        part.unpersist()
    return winner, test_metrics


def read_silver(spark: SparkSession, path: str) -> tuple[DataFrame, int]:
    """Read one fixed table version, so a run can be reproduced."""
    version = spark.sql(f"DESCRIBE HISTORY delta.`{path}`").agg(
        F.max("version")).first()[0]
    df = spark.read.format("delta").option("versionAsOf", version).load(path)
    return df, version


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", default="data/lake", help="ingestion output folder")
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    args = parser.parse_args()
    path = os.path.abspath(os.path.expanduser(os.path.join(args.lake, "silver")))

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("credit-risk")
    spark = get_spark("train")
    try:
        silver, version = read_silver(spark, path)
        winner, test_metrics = train_and_compare(
            silver, {"silver_version": version, "git_commit": git_commit()})
        print(f"Selected: {winner}")
        print("Test:", {k: round(v, 4) for k, v in test_metrics.items()})
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
