"""Labels, time split and model inputs. All rules that define the model live here."""
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

BAD = ["Charged Off", "Default"]
GOOD = ["Fully Paid"]

TRAIN_END_YEAR = 2013
VALIDATION_YEAR = 2014
TEST_YEAR = 2015

NUMERIC = [
    "loan_amnt", "annual_inc", "dti", "fico", "delinq_2yrs", "inq_last_6mths",
    "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc", "mort_acc",
    "emp_length_years", "credit_history_months", "loan_to_income",
]
CATEGORICAL = ["home_ownership", "verification_status", "purpose", "application_type"]


def labelled_population(silver: DataFrame) -> DataFrame:
    """36-month loans issued up to 2015 with a final outcome. label 1 = bad.

    Loans under "Does not meet the credit policy" are left out: they were
    approved under different rules.
    """
    return (
        silver.where(F.col("term") == 36)
        .where(F.year("issue_d") <= TEST_YEAR)
        .where(F.col("loan_status").isin(BAD + GOOD))
        .withColumn("label", F.col("loan_status").isin(BAD).cast("double"))
    )


def add_features(df: DataFrame) -> DataFrame:
    """Row-level features only, so training and scoring can share this function."""
    emp = (
        F.when(F.col("emp_length").startswith("<"), F.lit(0))
        .otherwise(F.regexp_extract("emp_length", r"(\d+)", 1).try_cast("int"))
    )
    return (
        df.withColumn("fico", (F.col("fico_range_low") + F.col("fico_range_high")) / 2)
        .withColumn("emp_length_years", emp.cast("double"))
        .withColumn("credit_history_months",
                    F.months_between("issue_d", "earliest_cr_line"))
        # NULL, not an error, when income is missing or zero.
        .withColumn("loan_to_income",
                    F.when(F.col("annual_inc") > 0,
                           F.col("loan_amnt") / F.col("annual_inc")))
        .fillna("MISSING", subset=CATEGORICAL)
    )


def time_split(df: DataFrame) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Train on the past, choose on the next year, report on the year after."""
    year = F.year("issue_d")
    return (
        df.where(year <= TRAIN_END_YEAR),
        df.where(year == VALIDATION_YEAR),
        df.where(year == TEST_YEAR),
    )
