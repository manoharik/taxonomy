
import os
import json
import numpy as np
import pandas as pd
import psycopg2
from pathlib import Path


# ============================================================
# 1. POSTGRESQL DATABASE CONNECTION
# ============================================================

# Set these environment variables in Windows before running:
# PGHOST, PGPORT, PGDATABASE, PGUSER, PGPASSWORD

DB_CONFIG = {
    "database": "myTool",
    "user": "postgres",
    "password": "123",
    "host": "localhost",
    "port": "5432"
}


# ============================================================
# 2. RISK TYPE MAPPING
# ============================================================

# Multiple risk type IDs can contribute to one component.
# The acquaintance mappings group the ordinary and conventional
# versions of the corresponding risk calculations.

RISK_COMPONENT_MAP = {
    "sample unique": [8],
    "population_unique": [1],
    "synthetic unique": [10],
    "acquaintance_sample": [2, 6],
    "acqua_popul": [3, 7],
    "AI_based Risk": [12],
    "linkable": [4, 5],
    "background_knowledge": [9]
}


# ============================================================
# 3. HELPER: NORMALIZE ATTRIBUTE VALUES
# ============================================================

def normalize_value(value):

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)

        if number.is_integer():
            return str(int(number))

        return str(number)

    if isinstance(value, (dict, list)):
        return json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False
        )

    return str(value).strip()


# ============================================================
# 4. HELPER: LOAD JSON DATA
# ============================================================

def load_json(value):

    if value is None:
        return None

    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value

    return value


# ============================================================
# 5. GET ORIGINAL DATASET
# ============================================================

def getDataframebyID(dataset_id, cursor):

    sql = """
        SELECT filepath, resords
        FROM public.datasetfile
        WHERE datasetid = %s
        LIMIT 1
    """

    cursor.execute(sql, (dataset_id,))
    row = cursor.fetchone()

    if row is None:
        raise ValueError(
            f"Original dataset not found for dataset ID {dataset_id}"
        )

    filepath, records = row

    if records is not None:

        records = load_json(records)

        if isinstance(records, list):
            df = pd.json_normalize(records)

        elif isinstance(records, dict):
            df = pd.json_normalize(records)

        else:
            raise ValueError(
                "Unexpected format in datasetfile.resords"
            )

    elif filepath:

        path = Path(filepath)

        if not path.exists():
            raise FileNotFoundError(
                f"Original dataset file not found: {filepath}"
            )

        df = pd.read_csv(path)

    else:
        raise ValueError(
            "Neither resords nor filepath contains dataset data."
        )

    if df.empty:
        raise ValueError("Original dataset is empty.")

    df = df.dropna(how="all", axis=1)

    df = df.loc[
        :,
        ~df.columns.astype(str).str.startswith("Unnamed:")
    ]

    return df.reset_index(drop=True)


# ============================================================
# 6. GET ALL RISKY RECORD COMBINATIONS
# ============================================================

def getAllRiskyRecordCombinations(
    dataset_id,
    risktype_id,
    cursor
):

    sql = """
        SELECT combinationcol, riskyrecs
        FROM public.riskyrecords
        WHERE datasetid = %s
          AND risktype = %s
        ORDER BY combinationno
    """

    cursor.execute(sql, (dataset_id, risktype_id))

    rows = cursor.fetchall()

    results = []

    for combination_col, risky_records in rows:

        risky_records = load_json(risky_records)

        if not risky_records:
            continue

        if isinstance(risky_records, dict):
            risky_records = [risky_records]

        if not isinstance(risky_records, list):
            continue

        if isinstance(combination_col, str):
            combination_col = load_json(combination_col)

        if not combination_col:
            continue

        for record in risky_records:

            if isinstance(record, str):
                record = load_json(record)

            if not isinstance(record, dict):
                continue

            results.append({
                "combinationcol": list(combination_col),
                "risky_record": record
            })

    return results


# ============================================================
# 7. CREATE RECORD-LEVEL LOOKUP
# ============================================================

def createLookup(original_df, columns):

    lookup = {}

    # itertuples is faster than iterrows for large datasets.
    for record_index, values in enumerate(
        original_df[columns].itertuples(
            index=False,
            name=None
        )
    ):

        key = tuple(
            normalize_value(value)
            for value in values
        )

        if key not in lookup:
            lookup[key] = []

        lookup[key].append(record_index)

    return lookup


# ============================================================
# 8. PREPARE RECORD-LEVEL COMPONENT RISKS
# ============================================================

def prepareRecordLevelRisk(dataset_id, cursor):

    print("\nRetrieving original dataset...")

    original_df = getDataframebyID(
        dataset_id,
        cursor
    )

    print(
        "Original dataset records:",
        len(original_df)
    )

    print(
        "Original dataset attributes:",
        len(original_df.columns)
    )

    # Preserve the original row number as the record identifier.
    original_df.insert(
        0,
        "record_index",
        np.arange(len(original_df))
    )

    # Initialize eight component-wise risk columns.
    for component in RISK_COMPONENT_MAP:

        original_df[component] = 0

    # Cache original lookup dictionaries.
    # Each unique combination of attributes is indexed once.
    lookup_cache = {}

    # --------------------------------------------------------
    # PROCESS EACH COMPONENT
    # --------------------------------------------------------

    for component, risk_type_ids in RISK_COMPONENT_MAP.items():

        print("\n" + "=" * 60)
        print("Processing component:", component)
        print("=" * 60)

        component_matches = set()

        for risktype_id in risk_type_ids:

            risky_combinations = getAllRiskyRecordCombinations(
                dataset_id,
                risktype_id,
                cursor
            )

            total_combinations = len(risky_combinations)

            print(
                f"Risk type {risktype_id}: "
                f"{total_combinations} risky entries"
            )

            processed = 0
            matched = 0
            skipped = 0

            for item in risky_combinations:

                columns = item["combinationcol"]
                risky_record = item["risky_record"]

                # Use only attributes that exist in the
                # original dataset.
                columns = [
                    col for col in columns
                    if col in original_df.columns
                ]

                if not columns:
                    skipped += 1
                    continue

                # All combination attributes must be present
                # in the risky record.
                if not all(
                    col in risky_record
                    for col in columns
                ):
                    skipped += 1
                    continue

                # Create the original dataset lookup once
                # for each unique attribute combination.
                cache_key = tuple(columns)

                if cache_key not in lookup_cache:

                    print(
                        "  Building lookup for attributes:",
                        columns
                    )

                    lookup_cache[cache_key] = createLookup(
                        original_df,
                        columns
                    )

                # Generate key from the risky record.
                risky_key = tuple(
                    normalize_value(risky_record.get(col))
                    for col in columns
                )

                # Find original records matching the
                # risky attribute combination.
                matching_indices = lookup_cache[
                    cache_key
                ].get(risky_key, [])

                if matching_indices:

                    component_matches.update(
                        matching_indices
                    )

                    matched += 1

                processed += 1

                if processed % 1000 == 0:

                    print(
                        f"  Processed: {processed}/"
                        f"{total_combinations}"
                    )

            print(
                f"  Finished risk type {risktype_id}"
            )

            print(
                f"  Matched combinations: {matched}"
            )

            print(
                f"  Skipped combinations: {skipped}"
            )

        # Mark all matching original records as risky
        # for this component.
        if component_matches:

            original_df.loc[
                list(component_matches),
                component
            ] = 1

        print(
            f"\nTotal risky records for {component}: "
            f"{len(component_matches)}"
        )

    return original_df


# ============================================================
# 9. DISPLAY COMPONENT RISK SUMMARY
# ============================================================

def displayRiskSummary(record_risk_df):

    print("\n")
    print("=" * 65)
    print("RECORD-LEVEL COMPONENT RISK SUMMARY")
    print("=" * 65)

    total_records = len(record_risk_df)

    summary = []

    for component in RISK_COMPONENT_MAP:

        risky_count = int(
            record_risk_df[component].sum()
        )

        risk_percentage = (
            risky_count / total_records * 100
            if total_records > 0
            else 0
        )

        summary.append({
            "Component_Risk": component,
            "Risky_Records": risky_count,
            "Total_Records": total_records,
            "Risk_Percentage": round(
                risk_percentage, 2
            )
        })

        print(
            f"{component:25s} "
            f"{risky_count:8d} "
            f"{risk_percentage:8.2f}%"
        )

    summary_df = pd.DataFrame(summary)

    return summary_df


# ============================================================
# 10. MAIN PROGRAM
# ============================================================

def main():

    connection = None

    try:

        # Connect to PostgreSQL.
        connection = psycopg2.connect(**DB_CONFIG)

        connection.autocommit = True

        cursor = connection.cursor()

        # Select dataset.
        dataset_id = int(
            input("Enter Dataset ID: ")
        )

        # Prepare component-wise record-level risk.
        record_risk_df = prepareRecordLevelRisk(
            dataset_id,
            cursor
        )

        # Generate summary.
        summary_df = displayRiskSummary(
            record_risk_df
        )

        # Output directory.
        output_dir = (
            r"E:\kelani\rret\rret\rret\rret"
        )

        os.makedirs(
            output_dir,
            exist_ok=True
        )

        # Save record-level component risks.
        record_file = os.path.join(
            output_dir,
            f"dataset_{dataset_id}_record_level_risks.csv"
        )

        record_risk_df.to_csv(
            record_file,
            index=False
        )

        # Save component summary.
        summary_file = os.path.join(
            output_dir,
            f"dataset_{dataset_id}_component_risk_summary.csv"
        )

        summary_df.to_csv(
            summary_file,
            index=False
        )

        print("\n")
        print("=" * 65)
        print("PROCESS COMPLETED SUCCESSFULLY")
        print("=" * 65)

        print("Dataset ID:", dataset_id)

        print(
            "Total records:",
            len(record_risk_df)
        )

        print(
            "Record-level file:",
            record_file
        )

        print(
            "Component summary file:",
            summary_file
        )

        print("\nFirst five records:")

        print(
            record_risk_df.head().to_string(index=False)
        )

    except Exception as error:

        print("\nERROR:", str(error))

        raise

    finally:

        if connection is not None:
            connection.close()


# ============================================================
# 11. EXECUTE
# ============================================================

if __name__ == "__main__":
    main()
