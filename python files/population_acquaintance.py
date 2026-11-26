import pandas as pd
from statistics import NormalDist
import numpy as np
import array as arr
import math as m
from database_access import *
from GaussianCopula import *


def riskRecAcqPop(dbid, risktypeid, df, colHeadreal, t):
    rslt_df = []
    if "calCountAfter" in colHeadreal:
        colHeadreal.remove("calCountAfter")

    data_count = df.groupby(colHeadreal)['calCountAfter'].sum().reset_index()
    rslt_df = data_count[data_count['calCountAfter'] <= t]
    if not (rslt_df.empty):
        x = rslt_df.shape[1]
        y = rslt_df.shape[0]
        insertRiskyRecords(dbid, risktypeid, x, y, colHeadreal, rslt_df)
        insertRiskSummary(dbid, risktypeid)
        r = check_already_RiskCalSummary(dbid, risktypeid)
        if r is None:
            risk = y / df.shape[0]
            accuracy = 100
            insertRiskCalSummary(dbid, risktypeid, risk, accuracy)
        # insertRiskSummary(1,2,250)

    return rslt_df


def prepareDsetPopAcq(df, t):

    rslt_df = df[df['calCountAfter'] <= t]
    if 'count' in rslt_df.columns:
        del rslt_df["count"]
    if 'prBefore' in rslt_df.columns:
        del rslt_df["prBefore"]
    if 'calCount' in rslt_df.columns:
        del rslt_df["calCount"]
    if 'prAfter' in rslt_df.columns:
        del rslt_df["prAfter"]
    if 'cumPr' in rslt_df.columns:
        del rslt_df["cumPr"]

    return rslt_df
    # -----------------------------------


def recRiskPop(dbid, risktype, df1, t):
    for i in range(0, (df1.shape[1] - 2)):
        df_rem = df1.drop(df1.columns[i], axis=1)

        colHeadreal = colArray(df_rem)
        if "counts" in colHeadreal:
            colHeadreal.remove("counts")
        if "calCountAfter" in colHeadreal:
            colHeadreal.remove("calCountAfter")
        x = checkRiskCombAlreadyExist(dbid, risktype, colHeadreal)

        if x == 0:
            df2 = riskRecAcqPop(dbid, risktype, df1, colHeadreal, t)
            if not (df2.empty):
                if (i == (df1.shape[1] - 2)):
                    break
                else:
                    recRiskPop(dbid, risktype, df2, t)
            else:
                if (i == (df1.shape[1] - 2)):
                    break
                else:
                    continue
        else:
            continue
    return 0


def getPopulationAcq(datasetName, risktypeid):

    dbid = getDatabaseId(datasetName)
    removeAllSavedRiskyRecords(dbid, risktypeid)
    removeAllSavedRiskySummary(dbid, risktypeid)
    rr=1
    df = viewRiskyRecordsDF(dbid, rr)


    if len(df)!=0:
        t = getDatasetThreshold(dbid)
        df1 = prepareDsetPopAcq(df, t)
        recRiskPop(dbid, risktypeid, df1, t)
        return 0
    else:
        return 1

