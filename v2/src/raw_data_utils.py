"""Raw synthetic source tables for the CCB risk feature store demo, plus helpers to change them.

Three raw tables, all synthetic, all created with CREATE TABLE IF NOT EXISTS (never dropped):

    raw_customer_profile    one row per customer per day (30 days ending on the snapshot date)
    raw_transactions        one row per card transaction (60 days ending on the snapshot date)
    raw_collections_events  one row per collections status change

Usage from a notebook (the notebook's folder is on sys.path):

    import raw_data_utils as rdu
    rdu.create_raw_tables(spark, "serverless_stable_sandesh_catalog", "ccb_risk")
    rdu.load_initial_data(spark, "serverless_stable_sandesh_catalog", "ccb_risk")
    rdu.apply_upstream_change(spark, "serverless_stable_sandesh_catalog", "ccb_risk",
                              "late_transactions", ["C0003", "C0011"], "2026-11-30")
    display(rdu.show_raw_changes(spark, "serverless_stable_sandesh_catalog", "ccb_risk", "raw_transactions"))
"""
import datetime as dt
import re

import numpy as np
import pandas as pd

SNAPSHOT_DATE = "2026-11-30"
N_CUSTOMERS = 50
PROFILE_DAYS = 30          # daily profile rows -> daily feature rows
TXN_DAYS = 60              # enough history for a 30-day window on every profile day
SEED = 7

RAW_TABLES = {
    "raw_customer_profile": """
        customer_id         STRING    NOT NULL,
        as_of_date          DATE      NOT NULL COMMENT 'Day the profile snapshot describes',
        segment             STRING    NOT NULL COMMENT 'mass / affluent / private',
        tenure_months       INT       NOT NULL,
        num_open_accounts   INT       NOT NULL,
        total_credit_limit  DOUBLE    NOT NULL,
        credit_utilization  DOUBLE    NOT NULL COMMENT '0..1',
        bureau_score        INT       NOT NULL COMMENT '300..850',
        updated_at          TIMESTAMP NOT NULL COMMENT 'When this row was last written or corrected',
        CONSTRAINT raw_customer_profile_pk PRIMARY KEY (customer_id, as_of_date)""",
        
    "raw_transactions": """
        txn_id       STRING    NOT NULL,
        customer_id  STRING    NOT NULL,
        txn_date     DATE      NOT NULL,
        amount       DOUBLE    NOT NULL,
        updated_at   TIMESTAMP NOT NULL COMMENT 'When this row arrived (late transactions arrive later)',
        CONSTRAINT raw_transactions_pk PRIMARY KEY (txn_id)""",

    "raw_collections_events": """
        customer_id          STRING    NOT NULL,
        event_date           DATE      NOT NULL COMMENT 'Date the collections status took effect',
        days_past_due        INT       NOT NULL,
        in_hardship_program  INT       NOT NULL COMMENT '1 if enrolled in a hardship program',
        updated_at           TIMESTAMP NOT NULL,
        CONSTRAINT raw_collections_events_pk PRIMARY KEY (customer_id, event_date)""",
}

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_CUSTOMER = re.compile(r"^C\d{4}$")


def _fq(catalog, schema, table=None):
    for value in (catalog, schema) + ((table,) if table else ()):
        if not _IDENT.match(value):
            raise ValueError(f"invalid identifier {value!r}")
    return f"{catalog}.{schema}" + (f".{table}" if table else "")


def _date(value):
    return value if isinstance(value, dt.date) else dt.date.fromisoformat(str(value))


def _customers(customer_ids):
    ids = list(customer_ids)
    bad = [c for c in ids if not _CUSTOMER.match(c)]
    if bad or not ids:
        raise ValueError(f"customer_ids must be a non-empty list like ['C0003'], invalid: {bad}")
    return ", ".join(f"'{c}'" for c in ids)


def latest_version(spark, table):
    return int(spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"])


# ------------------------------------------------------------------------------------------------
# 1. DDL
# ------------------------------------------------------------------------------------------------
def create_raw_tables(spark, catalog, schema):
    """CREATE TABLE IF NOT EXISTS for the three raw tables, with change data feed on."""
    for table, columns in RAW_TABLES.items():
        fq = _fq(catalog, schema, table)
        spark.sql(f"""CREATE TABLE IF NOT EXISTS {fq} ({columns})
                      COMMENT 'Synthetic raw source data for the CCB risk demo'
                      TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')""")
        print(f"ready: {fq}")


# ------------------------------------------------------------------------------------------------
# 2. Synthetic data (deterministic)
# ------------------------------------------------------------------------------------------------
def generate_initial_data(snapshot_date=SNAPSHOT_DATE, n=N_CUSTOMERS, seed=SEED):
    """Pandas DataFrames for the three raw tables. Same seed -> same data.
    Value ranges follow the legacy model's training data (00_setup)."""
    snap = _date(snapshot_date)
    rng = np.random.default_rng(seed)
    ids = [f"C{i:04d}" for i in range(1, n + 1)]
    profile_dates = [snap - dt.timedelta(days=d) for d in range(PROFILE_DAYS - 1, -1, -1)]
    txn_start = snap - dt.timedelta(days=TXN_DAYS - 1)

    segment = rng.choice(["mass", "affluent", "private"], n, p=[0.7, 0.25, 0.05])
    base_tenure = rng.integers(1, 230, n)
    num_accounts = rng.integers(1, 8, n)
    credit_limit = rng.uniform(1_000, 50_000, n).round(2)
    base_util = rng.beta(2, 5, n)
    base_score = rng.integers(320, 830, n)
    profile = pd.DataFrame([{
        "customer_id": c, "as_of_date": d, "segment": segment[i],
        "tenure_months": int(base_tenure[i] + k // 30),
        "num_open_accounts": int(num_accounts[i]),
        "total_credit_limit": float(credit_limit[i]),
        "credit_utilization": float(np.clip(base_util[i] + rng.normal(0, 0.03), 0, 1).round(4)),
        "bureau_score": int(np.clip(round(base_score[i] + rng.normal(0, 5)), 300, 850)),
    } for i, c in enumerate(ids) for k, d in enumerate(profile_dates)])

    daily_rate = rng.uniform(5, 45, n) / 30.0
    txns = pd.DataFrame([{
        "txn_id": f"T-{c}-{d:%Y%m%d}-{j:02d}", "customer_id": c, "txn_date": d,
        "amount": float(round(rng.uniform(40, 110), 2)),
    } for i, c in enumerate(ids)
        for d in (txn_start + dt.timedelta(days=x) for x in range(TXN_DAYS))
        for j in range(int(rng.poisson(daily_rate[i])))])

    # Everyone starts current; 5 customers fall behind: 30 days past due, then 60 a month later
    events = [{"customer_id": c, "event_date": txn_start, "days_past_due": 0, "in_hardship_program": 0} for c in ids]
    for c in sorted(rng.choice(ids, 5, replace=False)):
        first = txn_start + dt.timedelta(days=int(rng.integers(5, 30)))
        events.append({"customer_id": c, "event_date": first, "days_past_due": 30,
                       "in_hardship_program": int(rng.random() < 0.3)})
        if first + dt.timedelta(days=30) <= snap:
            events.append({"customer_id": c, "event_date": first + dt.timedelta(days=30), "days_past_due": 60,
                           "in_hardship_program": int(rng.random() < 0.3)})
    return {"raw_customer_profile": profile, "raw_transactions": txns,
            "raw_collections_events": pd.DataFrame(events)}


def load_initial_data(spark, catalog, schema, snapshot_date=SNAPSHOT_DATE):
    """Insert the synthetic data. A table that already has rows is skipped, so a rerun adds nothing."""
    from pyspark.sql import functions as F

    for table, pdf in generate_initial_data(snapshot_date).items():
        fq = _fq(catalog, schema, table)
        if spark.table(fq).limit(1).count():
            print(f"skipped {fq}: already has data")
            continue
        target = spark.table(fq).schema
        for f in target:
            if f.dataType.simpleString() == "int" and f.name in pdf:
                pdf[f.name] = pdf[f.name].astype("int32")
        data_schema = ", ".join(f"{f.name} {f.dataType.simpleString()}" for f in target if f.name != "updated_at")
        (spark.createDataFrame(pdf[[f.name for f in target if f.name != "updated_at"]], schema=data_schema)
         .withColumn("updated_at", F.current_timestamp())
         .write.mode("append").saveAsTable(fq))
        print(f"inserted {len(pdf):,} rows into {fq} (now version {latest_version(spark, fq)})")


# ------------------------------------------------------------------------------------------------
# 3. Upstream changes
# ------------------------------------------------------------------------------------------------
CHANGE_TYPES = ("late_transactions", "bureau_correction", "collections_update")


def apply_upstream_change(spark, catalog, schema, change_type, customer_ids, as_of_date,
                          amount=250.0, n_txns=3, bureau_delta=-60, utilization_delta=0.15,
                          days_past_due=30, in_hardship_program=0):
    """Change raw data for some customers, the way an upstream system would.

    late_transactions   inserts n_txns transactions of `amount` dated 1..n_txns days before as_of_date
                        (MERGE on txn_id, so calling it twice for the same date adds nothing more)
    bureau_correction   UPDATE raw_customer_profile rows on and after as_of_date:
                        bureau_score += bureau_delta, credit_utilization += utilization_delta (clipped);
                        each call applies the correction again
    collections_update  MERGE a collections event on as_of_date (days_past_due, in_hardship_program)

    Returns {table: new Delta version}.
    """
    if change_type not in CHANGE_TYPES:
        raise ValueError(f"change_type must be one of {CHANGE_TYPES}, got {change_type!r}")
    ids_sql = _customers(customer_ids)
    d = _date(as_of_date)
    n_txns, amount = int(n_txns), float(amount)

    if change_type == "late_transactions":
        table = _fq(catalog, schema, "raw_transactions")
        spark.sql(f"""
        MERGE INTO {table} t
        USING (
          SELECT concat('LATE-', c.customer_id, '-', date_format(DATE'{d}', 'yyyyMMdd'), '-', k) AS txn_id,
                 c.customer_id, date_sub(DATE'{d}', k) AS txn_date, CAST({amount} AS DOUBLE) AS amount
          FROM (SELECT explode(array({ids_sql})) AS customer_id) c
          CROSS JOIN (SELECT explode(sequence(1, {n_txns})) AS k)
        ) s
        ON t.txn_id = s.txn_id
        WHEN NOT MATCHED THEN INSERT (txn_id, customer_id, txn_date, amount, updated_at)
          VALUES (s.txn_id, s.customer_id, s.txn_date, s.amount, current_timestamp())""")
    elif change_type == "bureau_correction":
        table = _fq(catalog, schema, "raw_customer_profile")
        spark.sql(f"""
        UPDATE {table}
        SET bureau_score       = CAST(least(850, greatest(300, bureau_score + {int(bureau_delta)})) AS INT),
            credit_utilization = round(least(1D, greatest(0D, credit_utilization + {float(utilization_delta)})), 4),
            updated_at         = current_timestamp()
        WHERE customer_id IN ({ids_sql}) AND as_of_date >= DATE'{d}'""")
    else:
        table = _fq(catalog, schema, "raw_collections_events")
        spark.sql(f"""
        MERGE INTO {table} t
        USING (SELECT explode(array({ids_sql})) AS customer_id) s
        ON t.customer_id = s.customer_id AND t.event_date = DATE'{d}'
        WHEN MATCHED THEN UPDATE SET days_past_due = {int(days_past_due)},
                                     in_hardship_program = {int(in_hardship_program)}, updated_at = current_timestamp()
        WHEN NOT MATCHED THEN INSERT (customer_id, event_date, days_past_due, in_hardship_program, updated_at)
          VALUES (s.customer_id, DATE'{d}', {int(days_past_due)}, {int(in_hardship_program)}, current_timestamp())""")

    version = latest_version(spark, table)
    print(f"{change_type} for {list(customer_ids)} on {d}: {table} is now version {version}")
    return {table: version}


# ------------------------------------------------------------------------------------------------
# 4. What changed
# ------------------------------------------------------------------------------------------------
def show_raw_changes(spark, catalog, schema, table, start_version=None):
    """Change data feed rows of one table from start_version (default: the latest version) onwards.
    Updates show as an update_preimage / update_postimage pair."""
    fq = _fq(catalog, schema, table)
    v = latest_version(spark, fq) if start_version is None else int(start_version)
    return (spark.sql(f"SELECT * FROM table_changes('{fq}', {v})")
            .orderBy("_commit_version", *[c for c in ("customer_id", "as_of_date", "txn_date", "event_date", "_change_type")
                                          if c in spark.table(fq).columns + ["_change_type"]]))


def table_history(spark, catalog, schema, table, limit=10):
    fq = _fq(catalog, schema, table)
    return spark.sql(f"DESCRIBE HISTORY {fq} LIMIT {int(limit)}").select(
        "version", "timestamp", "operation", "operationMetrics")
