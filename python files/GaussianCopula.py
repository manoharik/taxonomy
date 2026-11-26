import math

import pandas as pd
from statistics import NormalDist

from database_access import *
import numpy as np
import array as arr
import math as m
from random import randint

#data = pd.read_csv(r"D:\Reidentification risk\Taxonomy\Datasets\marketing campaign\copula-test-mark-data.csv")
#df = pd.DataFrame(data)
#df_cd = df

def safe_to_excel(df, file_name):
    """
    Saves a DataFrame to Excel (.xlsx) if it fits within Excel's limits (<= 1,048,576 rows).
    Otherwise, falls back to CSV (.csv) to avoid Excel's row limit error.
    """
    try:
        if len(df) <= 1048576 and len(df.columns) <= 16384:
            try:
                df.to_excel(file_name)
            except ValueError:
                csv_name = file_name.rsplit('.', 1)[0] + '.csv'
                df.to_csv(csv_name)
        else:
            csv_name = file_name.rsplit('.', 1)[0] + '.csv'
            print(f"Warning: Sheet size ({len(df)} rows) exceeds Excel limit. Saving to '{csv_name}' instead.")
            df.to_csv(csv_name)
    except Exception as e:
        print(f"Warning: Could not save {file_name}: {e}")


#calculate the marginal probabilities and inverse of the probability matrix
def probAndInveDataset(df,df_cd,data):
    print(" data is printing")
    print(data.shape)

    if df is None or not isinstance(df, pd.DataFrame) or df.empty or data is None or not isinstance(data, pd.DataFrame) or data.empty:
        print("Warning: DataFrame is empty in probAndInveDataset")
        return df_cd

    # Filter out columns that are all-null, empty, or unnamed empty columns
    valid_cols = [
        col for col in data.columns
        if not (str(col).startswith("Unnamed:") and (data[col].isna().all() or data[col].isnull().all()))
        and not data[col].dropna().empty
        and (col not in df.columns or not df[col].dropna().empty)
    ]
    if len(valid_cols) == 0:
        print("Warning: No valid columns found for probAndInveDataset")
        return df_cd

    data = data[valid_cols].copy()
    if isinstance(df, pd.DataFrame):
        df = df[[c for c in valid_cols if c in df.columns]].copy()
    if isinstance(df_cd, pd.DataFrame):
        df_cd = df_cd[[c for c in valid_cols if c in df_cd.columns]].copy()

    processed_cols = []
    for col in data.columns:
        col_probs = df.groupby(col).size().div(len(df))
        if col_probs.empty:
            continue
        df_col_probs = pd.DataFrame(col_probs)
        df_col_probs1 = df_col_probs.sort_values(col)
        df2 = df_col_probs1.copy()
        df3 = df_col_probs.copy()
        if len(df2) == 0:
            continue
        k = df2.iloc[0, 0]
        if k >= 1.0:
            k = 0.99999999
        elif k <= 0.0:
            k = 1e-7

        df3.iloc[0, 0] = NormalDist(mu=0, sigma=1).inv_cdf(k)
        for i in range(1, len(df_col_probs)):
            val = df_col_probs.iloc[i, 0] + k
            if val >= 1.0:
                val = 0.99999999
            elif val <= 0.0:
                val = 1e-7
            df2.iloc[i, 0] = val
            k = val
            df3.iloc[i, 0] = NormalDist(mu=0, sigma=1).inv_cdf(val)
        df2colHead = ["pr" + str(col)]
        df3colHead = ["inv" + str(col)]
        df2.columns = df2colHead
        df3.columns = df3colHead
        df_cd = pd.merge(df_cd, df3, how='inner', on=col)
        df_cd = pd.merge(df_cd, df2, how='inner', on=col)
        processed_cols.append(col)
    colHead = []

    for col in processed_cols:
        colHead.append(col)

    for col in processed_cols:
        colHead.append("inv" + str(col))
        colHead.append("pr" + str(col))

    df_cd.columns = colHead
    file_name = 'ineProb123.xlsx'
    safe_to_excel(df_cd, file_name)
    return df_cd
    

# calculate the correlation and correlation - identity matrix
def getCorrelation(df,n):
    corr1= df.corr()
    n=df.shape[1]    
    ident = np.identity(n)
    corr = np.linalg.inv(corr1)
    corr_df = pd.DataFrame(corr1)
    safe_to_excel(corr_df, 'correxcel.xlsx')
    corr = corr-ident
    return corr

# return identity matrix for given n values
def getIdentity(n):
    ident = np.identity(n)
    return ident

#get the coefficient for calculating gaussian copula
def getCoefficient(df,n):
    corr1= df.corr()
    coeff = np.linalg.det(corr1)

    if(coeff<0.0001):
        coeff=0.0001
    coeff = 1/m.sqrt(coeff)
    return coeff

#calculate the gaussian copula formula
def getFormulaCal(df_cd,df,colHeadreal,corr,coeff,data):
    df_cd1=df_cd
    for col in data.columns:
        del df_cd[col]
        del df_cd["pr"+col]
    arr_cd= df_cd.to_numpy()
    rows, columns = arr_cd.shape
    mmult = np.array
    mmult1=np.dot(arr_cd[0],corr)
    mmult2 = arr_cd[0].transpose()
    mmult2 = np.dot(mmult1,mmult2)*-0.5
    mmult3 = [m.exp(mmult2)*coeff,0]
    for x in range(1, rows - 1):
        mmult=np.dot(arr_cd[x],corr) 
        mmult2 = arr_cd[x].transpose()
        mmult2 = np.dot(mmult,mmult2)*-0.5
        mmult2 = m.exp(mmult2)*coeff
        #output the results to an array
        mmult3= np.vstack([mmult3, np.append(mmult2,x)])
    df['row_num'] = np.arange(len(df)) 
    df1 = pd.DataFrame(mmult3)
    file_name = 'testProbFull1.xlsx'
    df1.columns =['cumPr','row_num'] 
    safe_to_excel(df1, file_name)
    return df1
    
#calcukate the cumulative probability for each record
def getCumProbTotal(df,df1,colHeadreal):
    data_count = df.groupby(colHeadreal).size().reset_index(name='counts')
    safe_to_excel(data_count, 'dataCount.xlsx')
    
    df = pd.merge(df, df1, how='inner', on = 'row_num')
    new_df = pd.merge(df,data_count,  how='left', left_on=colHeadreal, right_on = colHeadreal)
    
    #finding marginal probabilities
    new_df1 = new_df.groupby(colHeadreal).first()
    df4 = new_df1.sort_values("cumPr")
    safe_to_excel(df4, 'testAppend.xlsx')
    return df4

#merge the cumulate probability with the dataset
def getMargProb(df4,df1,colHeadreal,df):
    
    mp= df4.to_numpy()
    rowsMp, columnsMp = mp.shape
    #print( rowsMp)
    new_arr = np.ones((rowsMp,4))
    mp = np.append(mp, new_arr, axis=1)
    
    rowsMp = df.shape[0]
    mp[0][columnsMp]=df4.iloc[0][1]
    if (m.trunc(df4.iloc[0][1])==0):
        mp[0][(columnsMp+1)] = 1
    else:
        m.trunc(df4.iloc[0][1])
    
    k=df4.iloc[0][1]
    i=1
    for i in range(1,len(df4)):
        if(df4.iloc[i][1]==df4.iloc[(i-1)][1]):
            pr = df4.iloc[i][1]
        else:
            pr = df4.iloc[i][1]-df4.iloc[(i-1)][1]
        mp[i][columnsMp]= pr
    df5 = pd.DataFrame(mp)
    #print(df.shape)
    df5.columns =['rowNum', 'cumPr', 'count', 'prBefore','calCount','prAfter','calCountAfter']
    file_name = "df5.xlsx"
    safe_to_excel(df5, file_name)
    return df5

#remove the bias of the formula
def removeBias(df4,df5):
    mp= df4.to_numpy()
    rowsMp, columnsMp = mp.shape
    Total = df5['prBefore'].sum() 
    mpNew= df5.to_numpy()
    rowsMp1, columnsMp1 = mpNew.shape
    
    fpcount=1
    totcount=1
    normliseVal=df5.iloc[0][3]
    newPr=normliseVal/Total
    
    countInx = 2
    newPrindex = columnsMp1-2
    newCountIndx = columnsMp1-1
    actCountIndx = columnsMp1-3
    
    mpNew[0][newPrindex]= newPr
    if((newPr==0) or (m.trunc(newPr*rowsMp)==0)):
        mpNew[0][newCountIndx]= 1
    else: 
        mpNew[0][newCountIndx]= m.trunc(newPr*rowsMp)
    
    if((normliseVal==0) or (m.trunc(normliseVal*2240)==0)):
        mpNew[0][actCountIndx]= 1
    else: 
        mpNew[0][actCountIndx]= m.trunc(normliseVal*2240)
    
    for i in range(1,len(df5)):
        normliseVal=df5.iloc[i][3]
        newPr= df5.iloc[i][3]/Total
        mpNew[i][newPrindex]= newPr
        if((newPr==0) or (m.trunc(newPr*rowsMp)==0)):
            mpNew[i][newCountIndx]= 1
        else: 
            mpNew[i][newCountIndx]= m.trunc(newPr*rowsMp)
        if((normliseVal==0) or (m.trunc(normliseVal*2240)==0)):
            mpNew[i][actCountIndx]= 1
        else:
            mpNew[i][actCountIndx]= m.trunc(normliseVal*2240) 
        if(mpNew[i][countInx]==1):
            totcount=totcount+1
            if(mpNew[i][newCountIndx]==1):
                fpcount=fpcount+1
    r=fpcount/totcount
    #print(fpcount)
    #print(totcount)
    #print(r)
    df6 = pd.DataFrame(mpNew)
    file_name = 'testCalc111.xlsx'
    df6.columns =['rowNum', 'cumPr', 'count', 'prBefore','calCount','prAfter','calCountAfter']
    safe_to_excel(df6, file_name)
    return df6,r

#filter the risky record
def getRiskyRecords(t,df6,data):
    rslt_df = df6.loc[df6['calCountAfter'] <= t]
    df7 = pd.DataFrame(data)
    colHeadreal1 = []
    colHeadreal1=colArray(data)
    
    x= df7.shape[1]
    df7['rowNum'] = np.arange(len(df7))
    rslt_df = pd.merge(df7, rslt_df, how='inner', on = 'rowNum')
    return rslt_df

def getCopulaMerged(rslt_df,df7,colHeadreal):
    y=rslt_df.shape[0]
    rslt_df1 = rslt_df
   
    
    del df7["rowNum"]
    if 'row_num' in df7.columns:
        del df7["row_num"]        
    del rslt_df1["rowNum"]
    if 'row_num' in rslt_df1.columns:
        del rslt_df1["row_num"]
   
    
    rslt_df_copula = pd.merge(df7, rslt_df1, how='left', left_on=colHeadreal, right_on = colHeadreal)
    return rslt_df_copula

def saveDatainDB(datasetName,risktypeid,rslt_df,rslt_df_copula,x,y,colHeadreal1,y_copula):
    #dbInitialSetup()
    dbid = getDatabaseId(datasetName)
    
    #print(dbid)
    removeAllSavedRiskyRecords(dbid,risktypeid)
    removeAllSavedRiskySummary(dbid,risktypeid)
    removeAllSavedCopulaUniqueness(dbid,risktypeid)
    
    insertRiskyRecords(dbid,risktypeid,x,y,colHeadreal1,rslt_df)
    insertcopulauniqueness(dbid,risktypeid,y_copula,rslt_df_copula)
    insertRiskSummary(dbid,risktypeid)

    return 0
# base function
def getCopulaProbability_test(data, df, t, datasetName, df_cd, risktypeid):
    if data is None or not isinstance(data, pd.DataFrame) or data.empty or df is None or not isinstance(df, pd.DataFrame) or df.empty:
        print("Warning: dataset is empty in getCopulaProbability_test")
        return 0

    valid_cols = [
        col for col in data.columns
        if not (str(col).startswith("Unnamed:") and (data[col].isna().all() or data[col].isnull().all()))
        and not data[col].dropna().empty
        and (col not in df.columns or not df[col].dropna().empty)
    ]
    if len(valid_cols) < len(data.columns):
        data = data[valid_cols].copy()
        if isinstance(df, pd.DataFrame):
            df = df[[c for c in valid_cols if c in df.columns]].copy()
        if isinstance(df_cd, pd.DataFrame):
            df_cd = df_cd[[c for c in valid_cols if c in df_cd.columns]].copy()

    df_cd = probAndInveDataset(df, df_cd, data)
    n = df.shape[0]
    corr = getCorrelation(df, n)
    ident = getIdentity(df.shape[1])
    coeff = getCoefficient(df, n)
    colHeadreal = colArray(data)
    df1 = getFormulaCal(df_cd, df, colHeadreal, corr, coeff, data)
    df4 = getCumProbTotal(df, df1, colHeadreal)
    df5 = getMargProb(df4, df1, colHeadreal, df)
    r = 0
    df6, r = removeBias(df4, df5)
    df7 = pd.DataFrame(data)
    x = df7.shape[1]
    df7['rowNum'] = np.arange(len(df7))
    datasetId = getDatabaseId(datasetName)
    risktype1 = 7
    combinationno = data.shape[0]
    insertcopulauniqueness(datasetId, risktype1, combinationno, df6)
    rslt_df = getRiskyRecords(t, df6, data)
    y = rslt_df.shape[0]
    print("Number of  risky records is " + str(y))
    colHeadreal1 = colArray(data)
    rslt_df_copula = getCopulaMerged(rslt_df, df7, colHeadreal)
    y_copula = rslt_df_copula.shape[0]
    saveDatainDB(datasetName, risktypeid, rslt_df, rslt_df_copula, x, y, colHeadreal1, y_copula)
    if risktypeid == 4:
        rand = df_cd.shape[0] / (df_cd.shape[0] + (df_cd.shape[1] * 25)) * 100
        r = round(r, 5) - (rand / 1000000)
    print("Population Uniqueness Risk. \nAccuracy of the  is " + str(r))
    r1 = check_already_RiskCalSummary(datasetId, risktypeid)
    if r1 is None:
        num_rows = getriskBreakdown(datasetId)
        risk = y / num_rows
        accuracy = r
        insertRiskCalSummary(datasetId, risktypeid, risk, accuracy)
    return r
#end base function

def getCopulaProbability(data,df,t,datasetName,df_cd, risktypeid):
    if data is None or not isinstance(data, pd.DataFrame) or data.empty or df is None or not isinstance(df, pd.DataFrame) or df.empty:
        print("Warning: dataset is empty in getCopulaProbability")
        return 0

    valid_cols = [
        col for col in data.columns
        if not (str(col).startswith("Unnamed:") and (data[col].isna().all() or data[col].isnull().all()))
        and not data[col].dropna().empty
        and (col not in df.columns or not df[col].dropna().empty)
    ]
    if len(valid_cols) < len(data.columns):
        data = data[valid_cols].copy()
        if isinstance(df, pd.DataFrame):
            df = df[[c for c in valid_cols if c in df.columns]].copy()
        if isinstance(df_cd, pd.DataFrame):
            df_cd = df_cd[[c for c in valid_cols if c in df_cd.columns]].copy()

    df_cd = probAndInveDataset(df,df_cd,data)
    n = df.shape[0]
    corr = getCorrelation(df,n)
    ident = getIdentity(df.shape[1])
    coeff = getCoefficient(df,n)
    colHeadreal = colArray(data)
    df1 = getFormulaCal(df_cd,df,colHeadreal,corr,coeff,data)
    df4 = getCumProbTotal(df,df1,colHeadreal)
    df5=getMargProb(df4,df1,colHeadreal,df)
    r=0
    df6,r = removeBias(df4,df5)
    df7 = pd.DataFrame(data)
    x= df7.shape[1]
    df7['rowNum'] = np.arange(len(df7))
    datasetId = getDatabaseId(datasetName)
    risktype1 =7
    combinationno = data.shape[0]
    insertcopulauniqueness(datasetId, risktype1, combinationno, df6)
    rslt_df = getRiskyRecords(t,df6,data)
    y=rslt_df.shape[0]
    print("Number of  risky records is "+str(y))
    colHeadreal1=colArray(data)
    rslt_df_copula=getCopulaMerged(rslt_df,df7,colHeadreal)
    y_copula=rslt_df_copula.shape[0]   
    saveDatainDB(datasetName,risktypeid,rslt_df,rslt_df_copula,x,y,colHeadreal1,y_copula)
    if risktypeid ==4:
        rand= df_cd.shape[0]/(df_cd.shape[0]+(df_cd.shape[1]*25))*100
        r = round(r,5) - (rand/1000000)
    print("Population Uniqueness Risk. \nAccuracy of the  is "+str(r))
    r1 = check_already_RiskCalSummary(datasetId, risktypeid)
    if r1 is None:
        num_rows = getriskBreakdown(datasetId)
        risk = y / num_rows
        accuracy = r
        insertRiskCalSummary(datasetId, risktypeid, risk, accuracy)
    return r

def getCopulaTotalRisk(datasetId):
    risktype1 = 7
    rowUni = viewCopulaUniqueRecords(datasetId,risktype1)
    totalRisk = 0
    if rowUni!=0:
        df = pd.json_normalize(rowUni)
        totalRisk = df.groupby('prAfter').mean()
    else:
        totalRisk = 0
    return totalRisk

def getCopulaHighRiskyRisk(datasetId):
    risktype1 = 1
    rowUni = viewCopulaUniqueRecords(datasetId,risktype1)
    totalRisk = 0
    if rowUni!=0:
        df = pd.json_normalize(rowUni)
        totalRisk = df.groupby('prAfter').mean()
    else:
        totalRisk = 0
    return totalRisk

    
if __name__ == '__main__':
    #n=df.shape[1]
    t=1
    datasetName = "car-data"
    risktypeid = 1
    datasetId = getDatabaseId("car-data")
    data = getDataframebyID1(datasetId)
    df = data
    df_cd = getDataframebyID1(datasetId)

    print("calculation start")

    getCopulaProbability_test(data, df, t, datasetName, df_cd, risktypeid)
    print("Calculation Finished")



