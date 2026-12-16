"""The data contract: which source columns we keep, and their types.

This is an allow-list. A column not named here never reaches modelling, which
keeps out free text and identifying fields (emp_title, desc, url, zip_code) and
post-lending fields that would leak the outcome (total_pymnt, recoveries,
last_fico_*).
"""

# Lineage and outcome. Never used as model inputs.
KEY_COLUMNS = {"id": "bigint", "issue_d": "month", "loan_status": "string"}

# Known when the customer applies.
APPLICATION_COLUMNS = {
    "loan_amnt": "double",
    "term": "months",
    "annual_inc": "double",
    "dti": "double",
    "emp_length": "string",
    "home_ownership": "string",
    "verification_status": "string",
    "purpose": "string",
    "application_type": "string",
    "fico_range_low": "double",
    "fico_range_high": "double",
    "delinq_2yrs": "double",
    "earliest_cr_line": "month",
    "inq_last_6mths": "double",
    "open_acc": "double",
    "pub_rec": "double",
    "revol_bal": "double",
    "revol_util": "double",
    "total_acc": "double",
    "mort_acc": "double",
}

# Kept for analysis only: state for segment/fairness checks; grade and rate are
# the lender's own risk assessment, useful as a benchmark, not as inputs.
ANALYSIS_COLUMNS = {"addr_state": "string", "grade": "string", "int_rate": "double"}

ALL_COLUMNS = {**KEY_COLUMNS, **APPLICATION_COLUMNS, **ANALYSIS_COLUMNS}
