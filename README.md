# credit-risk-mlops

Predict at application time whether a loan will default, and keep that model
trustworthy in production. A learning project on public Lending Club data.

## Status
- [x] Ingestion: csv.gz to Delta (bronze, silver, quarantine)
- [x] Features, baseline and challenger, experiment tracking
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

## Train
    python -m credit_risk.train --lake ~/projects/data/lake
    mlflow ui --backend-store-uri sqlite:///mlflow.db    # http://127.0.0.1:5000

## Modelling rules
- Population: 36-month loans issued up to 2015 with a final outcome.
- Split by issue year: train up to 2013, validate 2014, test 2015.
- Limitation: the model says nothing about 60-month loans.
