import os
import random
from datetime import date
import pandas as pd
from statistics import NormalDist
import numpy as np

from database_access import *
from database_access import getDatabaseId, removeAllSavedRiskyRecords, getDatasetMeta

import array as arr

colHeadreal = []


def colArray(data):
    colHeadreal = []
    for col in data.columns:
        colHeadreal.append(col)
    return colHeadreal


def riskRecSample_sample(dbid, risktypeid, df, colHeadreal, t, dataset_name=None):
    rslt_df = pd.DataFrame()
    if "counts" in colHeadreal:
        colHeadreal.remove("counts")
    if 'counts' in df.columns:
        countIndx = df.columns.get_loc("counts")
        df = df.drop(df.columns[countIndx], axis=1)

    data_count = df.groupby(colHeadreal).size().reset_index(name='counts')
    rslt_df = data_count[data_count['counts'] <= t].copy()
    if not (rslt_df.empty):
        # Calculate record level sample uniqueness risk:
        # For each equivalence class of size counts, individual risk = 1 / counts
        rslt_df['sample_uniqueness_risk'] = (1.0 / rslt_df['counts']).round(4)
        rslt_df['record_level_sample_uniqueness_risk'] = rslt_df['sample_uniqueness_risk']
        rslt_df['is_sample_unique'] = (rslt_df['counts'] == 1).astype(int)
        print("results dataset is printing ")
        print(rslt_df)
        # Retrieve dataset name if not provided
        if dataset_name is None:
            try:
                meta = getDatasetMeta(dbid)
                dataset_name = meta[0] if meta and meta[0] else str(dbid)
            except Exception:
                dataset_name = str(dbid)

        clean_dset_name = str(dataset_name).strip("()',\" ")

        # Write results including record level sample uniqueness risk to results directory
        results_dir = r"E:\kelani\rret\rret\rret\rret\results"
        os.makedirs(results_dir, exist_ok=True)

        date_str = date.today().strftime("%Y%m%d")
        rand_num = f"{random.randint(10, 99)}"
        file_name = f"sampleuniqu{clean_dset_name}{date_str}{rand_num}.csv"
        results_path = os.path.join(results_dir, file_name)

        rslt_df.to_csv(results_path, index=False)
        print(f"Results including record level sample uniqueness risk written to: {results_path}")

        x = rslt_df.shape[1]
        y = rslt_df.shape[0]
        insertRiskyRecords(dbid, risktypeid, x - 1, y, colHeadreal, rslt_df)
        insertRiskSummary(dbid, risktypeid)
        r = check_already_RiskCalSummary(dbid, risktypeid)
        if r is None:
            risk = y / df.shape[0]
            accuracy = 100
            insertRiskCalSummary(dbid, risktypeid, risk, accuracy)

    return rslt_df
