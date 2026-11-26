"""
Export five re-identification risk columns for a selected dataset.

Risk types and calculations
---------------------------
8  Sample uniqueness:
   Read "sample_uniqueness_risk" from riskyrecs JSON.

1  Population uniqueness:
   Read "prAfter" from riskyrecs JSON.

10 Synthetic uniqueness:
   For each JSON record, risk = counts / len(type-10 DataFrame).

2  Sample acquaintance:
   For each JSON record, risk = counts / len(type-2 DataFrame).

3  Population acquaintance:
   Each database row has numriskyrec and a riskyrecs JSON array.
   For each JSON record in that array, use its parent database row's
   numriskyrec as counts.
   Denominator n = SUM(numriskyrec) across all type-3 rows for this dataset.
   Risk for each JSON record = counts / n.

Install:
    pip install pandas psycopg2-binary

Set PostgreSQL connection variables in Windows CMD, for example:
    set PGHOST=localhost
    set PGPORT=5432
    set PGDATABASE=myTool
    set PGUSER=postgres
    set PGPASSWORD=your_actual_password
"""

import json
import os
from pathlib import Path

import pandas as pd
import psycopg2


# Risk type IDs
SAMPLE_RISK_TYPE_ID = 9
POPULATION_RISK_TYPE_ID = 1
SYNTHETIC_RISK_TYPE_ID = 10
SAMPLE_ACQUAINTANCE_RISK_TYPE_ID = 2
POPULATION_ACQUAINTANCE_RISK_TYPE_ID = 3
AI_BASED_RISK_TYPE_ID = 12
LINKABLE_RISK_TYPE_ID = 6

DB_CONFIG = {
    "database": "myTool",
    "user": "postgres",
    "password": "123",
    "host": "localhost",
    "port": "5432"
}

OUTPUT_DIR = Path.cwd()


def decode_json(value):
    """Decode JSON values returned by psycopg2."""
    for _ in range(2):
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                break
    return value


def getRiskyRecordDF(cursor, datasetid, risktype):
    """
    Read the riskyrecs JSON for a dataset and risk type and normalize it.

    This retains the original LIMIT 1 behavior for risk types 8, 1, 10 and 2.
    """
    sql = """
        SELECT riskyrecs
        FROM public.riskyrecords
        WHERE datasetid = %s AND risktype = %s
        LIMIT 1
    """
    cursor.execute(sql, (datasetid, risktype))
    row = cursor.fetchone()

    if row is None or row[0] is None:
        return pd.DataFrame()

    json_value = decode_json(row[0])
    if json_value is None:
        return pd.DataFrame()

    if isinstance(json_value, dict):
        json_value = [json_value]

    if not isinstance(json_value, list):
        print(
            f"Warning: riskyrecs for risk type {risktype} "
            "is not a JSON list or object."
        )
        return pd.DataFrame()

    return pd.json_normalize(json_value)


def getRiskColumn(cursor, datasetid, risktype, json_column, output_column):
    """Extract a risk column directly from a riskyrecs JSON DataFrame."""
    df = getRiskyRecordDF(cursor, datasetid, risktype)

    if df.empty:
        print(f"Warning: no data found for risk type {risktype}.")
        return pd.Series(dtype="float64", name=output_column)

    if json_column not in df.columns:
        print(
            f"Warning: column '{json_column}' not found for risk type "
            f"{risktype}. Available columns: {list(df.columns)}"
        )
        return pd.Series(dtype="float64", name=output_column)

    result = pd.to_numeric(df[json_column], errors="coerce")
    result.name = output_column
    return result.reset_index(drop=True)


def getCountBasedRiskColumn(
    cursor,
    datasetid,
    risktype,
    output_column,
):
    """
    Calculate count-based risk for risk type 10 or 2:
        n = number of rows in the normalized riskyrecs DataFrame
        risk = row["counts"] / n
    """
    df = getRiskyRecordDF(cursor, datasetid, risktype)

    if df.empty:
        print(f"No data returned for dataset {datasetid}, risk type {risktype}.")
        return pd.Series(dtype="float64", name=output_column)

    if "counts" not in df.columns:
        print(
            f"The 'counts' column was not found for risk type {risktype}. "
            f"Available columns: {list(df.columns)}"
        )
        return pd.Series(dtype="float64", name=output_column)

    n = len(df)
    if n == 0:
        return pd.Series(dtype="float64", name=output_column)

    counts = pd.to_numeric(df["counts"], errors="coerce")
    result = (counts / n).rename(output_column).reset_index(drop=True)

    print(f"Risk type {risktype} records: {n}")
    print(f"First counts values (type {risktype}): {df['counts'].head(10).tolist()}")
    print(f"First {output_column} values: {result.head(10).tolist()}")
    print(f"Valid {output_column} values: {result.notna().sum()}")

    return result


def getSyntheticRiskColumn(cursor, datasetid):
    """Calculate type 10 synthetic uniqueness risk using counts / len(df)."""
    return getCountBasedRiskColumn(
        cursor,
        datasetid,
        SYNTHETIC_RISK_TYPE_ID,
        "synthetic_uniqueness_risk",
    )


def getSampleAcquaintanceRiskColumn(cursor, datasetid):
    """Calculate type 2 sample acquaintance risk using counts / len(df)."""
    return getCountBasedRiskColumn(
        cursor,
        datasetid,
        SAMPLE_ACQUAINTANCE_RISK_TYPE_ID,
        "sample_acquaintance_risk",
    )


def getAIBasedRiskColumn(cursor, datasetid):
    """
    Type 12: AI-based risk.
    risk = Risk_AI / number of rows in the type-12 DataFrame.
    """
    df = getRiskyRecordDF(cursor, datasetid, AI_BASED_RISK_TYPE_ID)
    output_column = "AI_based_risk"

    if df.empty:
        print("No data returned for AI-based risk (type 12).")
        return pd.Series(dtype="float64", name=output_column)

    if "Risk_AI" not in df.columns:
        print("The 'Risk_AI' column was not found for risk type 12.")
        print("Available columns:", list(df.columns))
        return pd.Series(dtype="float64", name=output_column)

    n = len(df)
    risk_ai = pd.to_numeric(df["Risk_AI"], errors="coerce")
    result = (risk_ai / n).rename(output_column).reset_index(drop=True)

    print("\nAI-based risk (type 12)")
    print("Number of records:", n)
    print("First Risk_AI values:", df["Risk_AI"].head(10).tolist())
    print("First AI-based risk values:", result.head(10).tolist())
    print("Valid AI-based risk values:", result.notna().sum())
    return result


def getLinkableRiskColumn(cursor, datasetid):
    """
    Type 5: Linkable risk.
    risk = calCountAfter / number of rows in the type-5 DataFrame.
    """
    df = getRiskyRecordDF(cursor, datasetid, LINKABLE_RISK_TYPE_ID)
    output_column = "linkable_risk"

    if df.empty:
        print("No data returned for linkable risk (type 5).")
        return pd.Series(dtype="float64", name=output_column)

    if "calCountAfter" not in df.columns:
        print("The 'calCountAfter' column was not found for risk type 5.")
        print("Available columns:", list(df.columns))
        return pd.Series(dtype="float64", name=output_column)

    n = len(df)
    cal_count_after = pd.to_numeric(df["calCountAfter"], errors="coerce")
    result = (cal_count_after / n).rename(output_column).reset_index(drop=True)

    print("\nLinkable risk (type 5)")
    print("Number of records:", n)
    print("First calCountAfter values:", df["calCountAfter"].head(10).tolist())
    print("First linkable risk values:", result.head(10).tolist())
    print("Valid linkable risk values:", result.notna().sum())
    return result


def getPopulationAcquaintanceRiskColumn(cursor, datasetid):
    """
    Calculate population acquaintance risk (risk type 3).

    For every type-3 database row:
      - numriskyrec is read from the database row.
      - riskyrecs is decoded as a JSON list.
      - every JSON record belonging to that database row receives
        counts = that database row's numriskyrec.

    Denominator:
        n = SUM(numriskyrec) across all type-3 rows for this dataset.

    Each expanded JSON record's risk:
        risk = counts / n
    """
    sql = """
        SELECT numriskyrec, riskyrecs
        FROM public.riskyrecords
        WHERE datasetid = %s AND risktype = %s
        ORDER BY combinationno
    """
    cursor.execute(
        sql,
        (datasetid, POPULATION_ACQUAINTANCE_RISK_TYPE_ID),
    )
    database_rows = cursor.fetchall()

    if not database_rows:
        print(f"No database rows found for risk type 3, dataset {datasetid}.")
        return pd.Series(
            dtype="float64",
            name="population_acquaintance_risk",
        )

    # As requested, n is the sum of numriskyrec for all selected type-3 rows.
    n = sum(
        int(numriskyrec or 0)
        for numriskyrec, _ in database_rows
    )

    if n <= 0:
        print(
            "Population acquaintance denominator is zero or negative. "
            "Check numriskyrec values for risk type 3."
        )
        return pd.Series(
            dtype="float64",
            name="population_acquaintance_risk",
        )

    risk_values = []
    expanded_record_count = 0

    for db_row_number, (numriskyrec, riskyrecs_json) in enumerate(
        database_rows,
        start=1,
    ):
        decoded = decode_json(riskyrecs_json)

        if decoded is None:
            continue

        if isinstance(decoded, dict):
            json_records = [decoded]
        elif isinstance(decoded, list):
            json_records = decoded
        else:
            print(
                f"Skipping type-3 database row {db_row_number}: "
                f"unsupported riskyrecs type {type(decoded).__name__}."
            )
            continue

        # The same parent numriskyrec value is used for every JSON
        # record inside that database row's riskyrecs array.
        for json_record in json_records:
            if not isinstance(json_record, dict):
                continue

            counts_value = pd.to_numeric(
                pd.Series([numriskyrec]),
                errors="coerce",
            ).iloc[0]

            if pd.isna(counts_value):
                risk_values.append(float("nan"))
            else:
                risk_values.append(float(counts_value) / n)

            expanded_record_count += 1

    result = pd.Series(
        risk_values,
        name="population_acquaintance_risk",
        dtype="float64",
    )

    print("\nPopulation acquaintance risk (type 3)")
    print(f"Database rows retrieved: {len(database_rows)}")
    print(f"Denominator n = SUM(numriskyrec): {n}")
    print(f"Expanded JSON records: {expanded_record_count}")
    print(f"First risk values: {result.head(10).tolist()}")
    print(f"Valid population acquaintance values: {result.notna().sum()}")

    return result


def main():
    if not DB_CONFIG["password"]:
        raise ValueError(
            "PostgreSQL password is missing. "
            "Set the PGPASSWORD environment variable before running."
        )

    dataset_text = input("Enter dataset ID: ").strip()
    if not dataset_text.isdigit() or int(dataset_text) <= 0:
        raise ValueError("Dataset ID must be a positive integer.")

    datasetid = int(dataset_text)
    connection = None

    try:
        connection = psycopg2.connect(**DB_CONFIG)

        with connection.cursor() as cursor:
            # Risk type 8: sample uniqueness
            sample_risk = getRiskColumn(
                cursor,
                datasetid,
                SAMPLE_RISK_TYPE_ID,
                "sample_uniqueness_risk",
                "sample_uniqueness_risk",
            )

            # Risk type 1: population uniqueness
            population_risk = getRiskColumn(
                cursor,
                datasetid,
                POPULATION_RISK_TYPE_ID,
                "prAfter",
                "population_uniqueness_risk",
            )

            # Risk type 10: synthetic uniqueness = counts / len(df)
            synthetic_risk = getSyntheticRiskColumn(cursor, datasetid)

            # Risk type 2: sample acquaintance = counts / len(df)
            sample_acquaintance_risk = getSampleAcquaintanceRiskColumn(
                cursor,
                datasetid,
            )

            # Risk type 3: population acquaintance = parent numriskyrec / sum
            # of numriskyrec across all type-3 database rows for this dataset.
            population_acquaintance_risk = getPopulationAcquaintanceRiskColumn(
                cursor,
                datasetid,
            )

            # Risk type 12: AI-based risk
            ai_based_risk = getAIBasedRiskColumn(cursor, datasetid)

            # Risk type 5: Linkable risk
            linkable_risk = getLinkableRiskColumn(cursor, datasetid)

        # Combine columns by row position. If the column lengths differ,
        # pandas fills the missing positions with blank values.
        result_df = pd.concat(
            [
                sample_risk,
                population_risk,
                synthetic_risk,
                sample_acquaintance_risk,
                population_acquaintance_risk,
                ai_based_risk,
                linkable_risk,
            ],
            axis=1,
        )

        if result_df.empty:
            print("No risk values were retrieved; CSV was not created.")
            return

        output_file = OUTPUT_DIR / (
            f"dataset_{datasetid}_seven_risk_columns.csv"
        )
        result_df.to_csv(
            output_file,
            index=False,
            encoding="utf-8-sig",
        )

        print("\nExport summary")
        print(f"Sample uniqueness (type 8): {sample_risk.notna().sum()}")
        print(f"Population uniqueness (type 1): {population_risk.notna().sum()}")
        print(f"Synthetic uniqueness (type 10): {synthetic_risk.notna().sum()}")
        print(
            "Sample acquaintance (type 2): "
            f"{sample_acquaintance_risk.notna().sum()}"
        )
        print(
            "Population acquaintance (type 3): "
            f"{population_acquaintance_risk.notna().sum()}"
        )
        print(
            "AI-based risk (type 12): "
            f"{ai_based_risk.notna().sum()}"
        )
        print(
            "Linkable risk (type 5): "
            f"{linkable_risk.notna().sum()}"
        )
        print(f"CSV saved to: {output_file.resolve()}")

    finally:
        if connection is not None:
            connection.close()


if __name__ == "__main__":
    main()
