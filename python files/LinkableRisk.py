import pandas as pd
from statistics import NormalDist
from database_access import *
import numpy as np
import array as arr
import math as m


def getFieldEqlDset(datasetId):
    removeAllCommonCol(datasetId)
    dsetMeta = getDatasetMeta(datasetId)
    countryId = 0
    colarray = dsetMeta[3]
    if dsetMeta[1] != None:
        countryId = dsetMeta[1]
    otherColArr = getColumnArray(countryId, datasetId)

    for i in range(0, len(otherColArr) - 1):
        otherCol = otherColArr[i]
        colHead = otherCol[1]
        for value in colarray:
            if value in colHead:
                insertCommonCol(datasetId, value, otherCol[0], value)

    return 1


def getFieldEqlAuxDset(datasetId):
    removeAllAuxCommonCol(datasetId)
    dsetMeta = getDatasetMeta(datasetId)

    countryId = 0
    colarray = dsetMeta[3]
    if dsetMeta[1] != None:
        countryId = dsetMeta[1]
    otherColArr = getAuxColumnArray(countryId, datasetId)
    print(otherColArr)
    print("col array")
    print(colarray)

    for i in range(0, len(otherColArr)):
        otherCol = otherColArr[i]
        colHead = otherCol[1]
        for value in colarray:
            if value in colHead:
                insertAuxCommonCol(datasetId, value, otherCol[0], value)
            else:
                print("No matching columns")

    return 1


def _save_dataframe(df, filename_base):
    """
    Saves a DataFrame to Excel (.xlsx) if it fits within Excel's limits (<= 1,048,576 rows, <= 16,384 cols).
    Otherwise, saves to CSV (.csv) because Excel sheets cannot exceed 1,048,576 rows.
    """
    try:
        if len(df) <= 1048576 and len(df.columns) <= 16384:
            try:
                df.to_excel(f"{filename_base}.xlsx")
            except ValueError:
                df.to_csv(f"{filename_base}.csv")
        else:
            print(f"Warning: Sheet size ({len(df)} rows, {len(df.columns)} cols) exceeds Excel limit of 1,048,576 rows. Saving to '{filename_base}.csv' instead.")
            df.to_csv(f"{filename_base}.csv")
    except Exception as e:
        print(f"Warning: Could not save {filename_base}: {e}")


def getLinkedDataset(datasetId,y):
    #y = viewCommonCol(datasetId)
    df = getDataframebyID(datasetId)
    if len(y) != 0:
        for row in y:
            foreignDatasetId = row[2]
            col = row[0]
            foreignCol = row[3]
            dfforeign = getDataframebyID(foreignDatasetId)
            df = pd.merge(df, dfforeign, how='left', left_on=col, right_on=foreignCol)
        _save_dataframe(df, 'linkMerged')
    return df

def getLinkedAuxDataset(datasetId,y):
    #y = viewCommonAuxCol(datasetId,fdatasetId)
    df = getDataframebyID(datasetId)
    if len(y) != 0:
        for row in y:
            foreignDatasetId = row[2]
            col = row[0]


            foreignCol = row[3]
            dfforeign = getAuxDataframebyID(foreignDatasetId)
            print(" printing foreign df")
            print(dfforeign)

            df = pd.merge(df, dfforeign, how='left', left_on=col, right_on=foreignCol)
        _save_dataframe(df, 'linkMergedAux')
    return df

