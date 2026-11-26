
import pandas as pd
from pathlib import Path
from population_acquaintance import getPopulationAcq
from LinkableRisk import getFieldEqlDset, getLinkedAuxDataset, getLinkedDataset
from sample_uniqueness import riskRecSample_sample
from synthetic_uniqueness import riskRecSample_syn
from sample_acquaintance import sampleAcquaintance, sampleAcquaintance_merged, riskRecSample
from GaussianCopula import getCopulaProbability
from database_access import getDatabaseId, viewRecordsDF, getpopulation, getDatasetThreshold, colArray, \
    updateRiskyRecords, getRiskyRecordDF, viewCommonMainDset, getAuxDatabaseId, viewCommonAuxCol, viewCommonCol, \
    getDataframebyID, getAuxDataframebyID



def uniqueness_risk(dataset_id,dataset_name,sf):
    print('********************************')
    #dataset_id = getDatabaseId(dataset_name)
    df = viewRecordsDF(dataset_id)
    num_rows_df = df.shape[0]
    n=num_rows_df*100/float(sf)
    rounded_val = int(n)
    rounded_val = rounded_val - num_rows_df

    if (int(sf)!=100):
        syndf = getpopulation(df,rounded_val)
        df = pd.concat([df,syndf])
    data = df
    df_cd = df
    t = getDatasetThreshold(dataset_id)
    risktypeid = 1
    colHeadreal = colArray(data)
    x = 1
    x = getCopulaProbability(data, df, t, dataset_name, df_cd, risktypeid)
    if (x != 0):
        txt1 = "Calculation Success Risk type is Population,  \nAccuracy is " + str(x)
        #messagebox.showinfo(title='Success', message='Calculation Success,  Accuracy is ' + str(x))
        if (int(sf) != 100):
            updateRiskyRecords(dataset_id, num_rows_df, rounded_val, 1)
    else:
        txt1 = "Calculation is not Success, Please try again"
        print(txt1)

    return txt1

def uniqueness_risk_merged(df,t,dataset_name):

    dataset_id = getDatabaseId(dataset_name)
    data = df
    df_cd = df
    risktypeid = 4
    colHeadreal = colArray(data)
    x = 1
    x = getCopulaProbability(data, df, t, dataset_name, df_cd, risktypeid)
    if (x != 0):
        txt1 = "\nCalculation Success, Risk type is Linkable Uniqueness  \nAccuracy is " + str(x)
        print(txt1)
        #messagebox.showinfo(title='Success', message='Calculation Success,  Accuracy is ' + str(x))
    else:
        txt1 = "\nCalculation is not Success, Please try again"
        print(txt1)

    return txt1

def sample_acquaintance(dataset_name,t,risk_type):
    dataset_id = getDatabaseId(dataset_name)
    if (risk_type == 'Sample'):
        risktypeid = 2
        x = sampleAcquaintance(dataset_name, t)
    else:
        risktypeid = 3
        x = getPopulationAcq(dataset_name, risktypeid)
    if (x == 0):
        txt1 = "\nCalculation Success,  Risk type is " + risk_type

    else:
        txt1 = "\nCalculation is not Success, Please try again"


    print(txt1)
    return txt1

def sample_uniqueness(dataset_name):
    dataset_id = getDatabaseId(dataset_name)
    df = viewRecordsDF(dataset_id)

    risktypeid = 8
    data = df
    df_cd = df
    t = getDatasetThreshold(dataset_id)

    colHeadreal = colArray(data)
    x = 1
    results_df = riskRecSample_sample(dataset_id, risktypeid, df, colHeadreal, t)
    # x = getCopulaProbability(data, df, t, dataset_name, df_cd, risktypeid)
    if (x != 0):
        txt1 = "Calculation Success,  \nAccuracy is " + str(x)


    else:
        txt1 = "Calculation is not Success, Please try again"
    return txt1

def synthetic_sample_uniqueness(dataset_name):
    dataset_id = getDatabaseId(dataset_name)
    df = viewRecordsDF(dataset_id)

    risktypeid = 10
    data = df
    df_cd = df
    t = getDatasetThreshold(dataset_id)

    colHeadreal = colArray(data)
    x = 1
    results_df = riskRecSample_syn(dataset_id, risktypeid, df, colHeadreal, t)
    # x = getCopulaProbability(data, df, t, dataset_name, df_cd, risktypeid)
    if (x != 0):
        txt1 = "Calculation Success,  \nAccuracy is " + str(x)
    else:
        txt1 = "Calculation is not Success, Please try again"

    return txt1

def acquaintance_background(dataset_name):
    dataset_id = getDatabaseId(dataset_name)
    df = viewRecordsDF(dataset_id)

    risktypeid = 9
    data = df
    df_cd = df
    t = getDatasetThreshold(dataset_id)

    colHeadreal = colArray(data)
    x = 1
    results_df = riskRecSample(dataset_id, risktypeid, df, colHeadreal, t)
    # x = getCopulaProbability(data, df, t, dataset_name, df_cd, risktypeid)
    if (x != 0):
        txt1 = "Calculation Success,  \nAccuracy is " + str(x)


    else:
        txt1 = "Calculation is not Success, Please try again"


    return txt1

def popl_acquaintance(dataset_name,t,risk_type):
    dataset_id = getDatabaseId(dataset_name)
    risktypeid = 3
    x = getPopulationAcq(dataset_name, risktypeid)
    if (x == 0):
        txt1 = "\nCalculation Success,  Risk type is " + risk_type

    else:
        txt1 = "\nCalculation is not Success, Please try again"


    print(txt1)
    return txt1

def sample_acquaintance_merged(dataset_name,df,t,risk_type):
    dataset_id = getDatabaseId(dataset_name)
    if (risk_type == 'Sample'):
        risktypeid = 5
        x= sampleAcquaintance_merged(dataset_name, df, t)
        #x = sampleAcquaintance(dataset_name, t)
    else:
        risktypeid = 3
        x = getPopulationAcq(dataset_name, risktypeid)
    if (x == 0):
        txt1 = "\nCalculation Success,  Risk type is " + risk_type

    else:
        txt1 = "\nCalculation is not Success, Please try again"


    print(txt1)
    return txt1

def checkMain(datasetname):
     aux_datasets = []
     dbid = getDatabaseId(datasetname)
     r = getFieldEqlDset(dbid)
     aux_datasets = viewCommonMainDset(dbid)
     dsetlist = []
     for i in range(1, len(aux_datasets) + 1):
         dsetlist.append(aux_datasets[(i - 1)][0])


     return dsetlist

def calculateLinkableRisk(dataset_name,forei_datasetName,auxOrMain):
    dataset_id = getDatabaseId(dataset_name)
    df = viewRecordsDF(dataset_id)
    t = getDatasetThreshold(dataset_id)


    if auxOrMain != "aux":
        forei_datasetid = getAuxDatabaseId(forei_datasetName)
        commCol = viewCommonAuxCol(dataset_id, forei_datasetid)
        dfforeign = getAuxDataframebyID(forei_datasetid)
        mergedDF = getLinkedAuxDataset(dataset_id, commCol)
    else:
        forei_datasetid = getDatabaseId(forei_datasetName)
        commCol = viewCommonCol(dataset_id, forei_datasetid)
        dfforeign = getDataframebyID(forei_datasetid)
    col = commCol[0][0]
    foreign_col = commCol[0][3]

    df.merge(dfforeign, how='inner', on=col)
    #mergedDF = pd.merge(df, dfforeign, how='inner', on=col)

    #mergedDF = getLinkedDataset(dataset_id, commCol)

    sf=100



    txt1 = uniqueness_risk_merged(df, 1, dataset_name)

    '''''
    risktype = "Uniqueness Risk"
    df = mergedDF
    data = df
    df_cd = df
    risktypeid = 4
    colHeadreal = colArray(data)
    x = 1
    x = getCopulaProbability(data, df, t, dataset_name, df_cd, risktypeid)
    txt1=''
    if (x != 0):
        txt1 = "Calculation Success Population Likable,  Accuracy is " + str(x)
    else:
        txt1 = "Calculation is not Success, Please try again"
    print(txt1)
    '''
    risktype = "Linkable Sample Acquant Risk"
    risktypeid = 5
    txt2 = sample_acquaintance_merged(dataset_name,df, t,risktype)
    '''''
    if (x == 0):
        txt2 = "Calculation Success,  Risk type is " + risktype
    else:
        txt2 = "Calculation is not Success, Please try again"
    print(txt1)
    '''
    txt1 = txt1 + txt2

    risktype = "Linkable Popul Acquant Risk"
    risktypeid = 4
    x = getPopulationAcq(dataset_name, risktypeid)
    if (x == 0):
        txt3 = "\nCalculation Success,  Risk type is" + str(risktype)
    else:
        txt3 = "\nCalculation is not Success, Please try again"
    txt1 = txt1 + txt3
    print(txt3)

    return txt1
def perform_test(dataset_name,sf,t):
    sf = 100
    risk_type = 'Sample'
    dataset_id = getDatabaseId(dataset_name)

    txt1 = uniqueness_risk(dataset_id, dataset_name, sf)
    print('******************')

    txt1 = sample_acquaintance(dataset_name, 1, risk_type)
    print('**************************')

    risk_type = 'Population'
    txt1 = popl_acquaintance(dataset_name, 1, risk_type)
    print('**************************')

    dset_main = checkMain(dataset_name)
    auxOrMain = "aux"
    if len(dset_main)!=0:
        db_forein = dset_main[0]
        calculateLinkableRisk(dataset_name, db_forein, auxOrMain)
    else:
        print("No dataset to link")
    print('*****************************')
    return 0
def auto_func():
    dataset_name ='car-data'
    #dataset_name = 'adult'
    #dataset_name = 'Marketting'
    #dataset_name = 'accident'
    sf = 100
    risk_type = 'Sample'

    dataset_id = getDatabaseId(dataset_name)

    txt1 = uniqueness_risk(dataset_id, dataset_name, sf)
    print('*************************')
    txt1 = sample_acquaintance(dataset_name, 1, risk_type)

    risk_type = 'Sample Uniqueness'
    print('*************************')
    txt2 = sample_uniqueness(dataset_name)

    risk_type = 'Acquaintance Background'
    print('*************************')
    txt2 = acquaintance_background(dataset_name)

    risk_type = 'Sample Uniqueness Synthetic'
    print('*************************')
    txt2 = synthetic_sample_uniqueness(dataset_name)

    risk_type = 'Population'
    print('**************************')
    txt1 = popl_acquaintance(dataset_name, 1, risk_type)

    dset_main = checkMain(dataset_name)
    auxOrMain = "aux"
    if len(dset_main)!=0:
        db_forein = dset_main[0]
        calculateLinkableRisk(dataset_name, db_forein, auxOrMain)
    else:
        print("No dataset to link")

    print('***************************')
    return 0

'''''
#dataset_name ='car-data'
#dataset_name = 'adult'
dataset_name = 'original'
sf = 100
risk_type = 'Sample'

dataset_id = getDatabaseId(dataset_name)

txt1 = uniqueness_risk(dataset_id,dataset_name,sf)
print('******************')
txt1 = sample_acquaintance(dataset_name,1,risk_type)

risk_type='Population'
print('**************************')
txt1 = popl_acquaintance(dataset_name,1,risk_type)

dset_main = checkMain(dataset_name)
auxOrMain = "aux"
if dset_main.shape[0]!=0:
    db_forein = dset_main[0]
    calculateLinkableRisk(dataset_name, db_forein, auxOrMain)
    print('*****************************')
auxOrMain = "main"
'''

