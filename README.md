# credit-risk-mlops

Predict at application time whether a loan will default, and keep that model
trustworthy in production. A learning project on public Lending Club data.

## Status
- [x] Ingestion: csv.gz to Delta (bronze, silver, quarantine)
- [ ] Features and experiments
- [ ] Pipeline, registry, promotion and rollback
- [ ] Drift monitoring and retraining trigger
- [ ] CI, Docker, runbook

## Setup (Ubuntu / WSL2, Java 17, Python 3.12)
    source ~/projects/.venv/bin/activate
    pip install -r requirements.txt
    pip install -e .
    pytest
The first run downloads the Delta jar, so it needs internet access.

## Run ingestion
    python -m credit_risk.ingest --source ~/projects/data/raw/accepted_2007_to_2018Q4.csv.gz \
        --out ~/projects/data/lake --keep-ui
