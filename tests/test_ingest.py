import csv
import gzip

import pytest

from credit_risk.ingest import read_raw, run, to_silver
from credit_risk.schema import ALL_COLUMNS

GOOD = {
    "id": "1", "issue_d": "Dec-2015", "loan_status": "Fully Paid", "loan_amnt": "10000",
    "term": " 36 months", "annual_inc": "55000", "earliest_cr_line": "Aug-2003",
}
# Columns present in the source that must never reach silver.
BLOCKED = ["emp_title", "total_pymnt"]


def write_csv(path, rows):
    fields = list(ALL_COLUMNS) + BLOCKED
    with gzip.open(path, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def test_reconciles_and_quarantines_footer_lines(spark, tmp_path):
    rows = [
        GOOD,
        {**GOOD, "id": "2", "emp_title": 'Lead, "Ops"\nteam', "annual_inc": "n/a"},
        {"id": "Total amount funded in policy code 1: 123"},
    ]
    source = write_csv(tmp_path / "loans.csv.gz", rows)

    counts = run(spark, source, str(tmp_path / "lake"))

    assert counts == {"bronze": 3, "silver": 2, "quarantine": 1}


def test_types_values_and_drops_unlisted_columns(spark, tmp_path):
    source = write_csv(tmp_path / "loans.csv.gz", [{**GOOD, "annual_inc": "n/a"}])

    silver, _ = to_silver(read_raw(spark, source))
    row = silver.first()

    assert not set(BLOCKED) & set(silver.columns)
    assert (row.term, row.issue_d.isoformat(), row.annual_inc) == (36, "2015-12-01", None)


def test_missing_column_fails_fast(spark):
    with pytest.raises(ValueError, match="missing expected columns"):
        to_silver(spark.createDataFrame([("1",)], ["id"]))
