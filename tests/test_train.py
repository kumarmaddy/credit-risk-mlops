import datetime as dt
import random

# Importing train first switches MLflow telemetry off.
from credit_risk.train import choose, train_and_compare  # isort: skip
import mlflow

from credit_risk import features
from credit_risk.schema import ALL_COLUMNS

TYPES = {"bigint": "bigint", "month": "date", "months": "int",
         "string": "string", "double": "double"}
DDL = ", ".join(f"{name} {TYPES[kind]}" for name, kind in ALL_COLUMNS.items())


def loan(i, year=2012, **over):
    rng = random.Random(i)
    bad = rng.random() < 0.3
    row = dict.fromkeys(ALL_COLUMNS)
    row.update(
        id=i, issue_d=dt.date(year, 6, 1), term=36, loan_amnt=10000.0,
        loan_status="Charged Off" if bad else "Fully Paid",
        annual_inc=rng.uniform(20000, 90000), emp_length="10+ years",
        fico_range_low=rng.uniform(660, 700) if bad else rng.uniform(690, 760),
        fico_range_high=720.0, earliest_cr_line=dt.date(2000, 1, 1),
        home_ownership="RENT", purpose="car", application_type="Individual",
        verification_status="Verified",
    )
    for name, kind in ALL_COLUMNS.items():
        if kind == "double" and row[name] is None:
            row[name] = rng.uniform(0, 10)
    row.update(over)
    return row


def frame(spark, rows):
    return spark.createDataFrame(rows, DDL)


def test_population_excludes_unfinished_long_and_recent_loans(spark):
    rows = [
        loan(1, loan_status="Fully Paid"), loan(2, loan_status="Default"),
        loan(3, loan_status="Current"), loan(4, term=60), loan(5, year=2016),
    ]

    out = features.labelled_population(frame(spark, rows))

    assert {(r.id, r.label) for r in out.collect()} == {(1, 0.0), (2, 1.0)}


def test_features_handle_missing_and_zero_values(spark):
    df = frame(spark, [loan(1, annual_inc=0.0, emp_length="< 1 year", purpose=None)])

    row = features.add_features(df).first()

    assert (row.loan_to_income, row.emp_length_years, row.purpose) == (None, 0.0, "MISSING")


def test_challenger_needs_a_real_gain():
    def scores(lr, gbt):
        return {"logistic_regression": {"auc_roc": lr},
                "gradient_boosted_trees": {"auc_roc": gbt}}

    assert choose(scores(0.70, 0.702)) == "logistic_regression"
    assert choose(scores(0.70, 0.72)) == "gradient_boosted_trees"


def test_training_runs_end_to_end(spark, tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.create_experiment("t", artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.set_experiment("t")
    rows = [loan(i, year=2013 + i % 3) for i in range(600)]

    winner, metrics = train_and_compare(frame(spark, rows), {"silver_version": 0})

    assert winner in ("logistic_regression", "gradient_boosted_trees")
    assert metrics["auc_roc"] > 0.7 and 0 < metrics["ks"] <= 1
