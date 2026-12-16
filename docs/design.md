# Design

Flow: raw -> validated -> features -> train -> gate -> registry -> batch scoring -> monitoring -> retrain

## Decisions
- Leakage: only application-time columns are model inputs (see schema.py).
- Labels: train only on loans old enough to have a known outcome.
- Evaluation: split by time, not at random.
- Retraining: drift opens an investigation and a challenger; a person approves promotion.
- Privacy: allow-list of columns. Bronze and quarantine still hold raw fields, so
  in a bank they need restricted access and a retention period.

## Path to production (not built here)
Independent validation, role-based access and encryption, audit logs, orchestration
and alerting, separate environments, shadow runs, cluster sizing and cost control.
