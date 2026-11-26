import pandas as pd
from statistics import NormalDist
import numpy as np

from database_access import *

from database_access import getDatabaseId, removeAllSavedRiskyRecords


'''''
data = pd.read_csv(r"D:\Reidentification risk\Taxonomy\Datasets\marketing campaign\copula-test-mark-data.csv")
df = pd.DataFrame(data)
'''''
import array as arr

colHeadreal = []


def colArray(data):
    colHeadreal = []
    for col in data.columns:
        colHeadreal.append(col)
    return colHeadreal


def riskRecSample_syn(dbid, risktypeid, df, colHeadreal, t):
    rslt_df = []
    if "counts" in colHeadreal:
        colHeadreal.remove("counts")
    if 'counts' in df.columns:
        countIndx = df.columns.get_loc("counts")
        df = df.drop(df.columns[countIndx], axis=1)
    n = df.shape[0]
    syn_df = getpopulation(df, n)
    data_count = syn_df.groupby(colHeadreal).size().reset_index(name='counts')
    rslt_df = data_count[data_count['counts'] <= t]

    if not (rslt_df.empty):
        x = rslt_df.shape[1]
        y = rslt_df.shape[0]
        insertRiskyRecords(dbid, risktypeid, x-1, y, colHeadreal, rslt_df)
        insertRiskSummary(dbid, risktypeid)
        rslt_df.to_csv('synthetic_sample.csv')
        r = check_already_RiskCalSummary(dbid, risktypeid)
        if r is None:
            risk = y / df.shape[0]
            accuracy = 100
            insertRiskCalSummary(dbid, risktypeid, risk, accuracy)
    return rslt_df

