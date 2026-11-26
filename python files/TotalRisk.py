import pandas as pd
from statistics import NormalDist
from database_access import *
import numpy as np
import array as arr
import math as m

from database_access import getriskBreakdown, getTotalrisk


def getTotalRisk(datasetId):
    y = getriskBreakdown(datasetId)
    print(y)
    z = getTotalrisk_asmax(datasetId)
    print(z)
    return z,0

def checkHowmanyCalculated(datasetId):
    r = checkCalculatedFactors(datasetId)
    return r

def getTotalAcquaintanceRisk(datasetId):
    """
    Estimates total acquaintance risk as the maximum across:
    - Average Sample Acquaintance Risk (Risk Type 2)
    - Average Population Acquaintance Risk (Risk Type 3)
    - Average AI-Based Acquaintance Risk (Risk Type 12)
    """
    cursor.execute(
        "SELECT risk FROM public.risk_cal_summary WHERE dataset_id=%s AND risk_type_id=2 ORDER BY id DESC LIMIT 1",
        (datasetId,)
    )
    r2 = cursor.fetchone()
    s_risk = float(r2[0]) if r2 and r2[0] is not None else 0.0

    cursor.execute(
        "SELECT risk FROM public.risk_cal_summary WHERE dataset_id=%s AND risk_type_id=3 ORDER BY id DESC LIMIT 1",
        (datasetId,)
    )
    r3 = cursor.fetchone()
    p_risk = float(r3[0]) if r3 and r3[0] is not None else 0.0

    cursor.execute("SELECT avg(Risk_AI) FROM public.ai_acquaintance_risk WHERE datasetId=%s", (datasetId,))
    r12 = cursor.fetchone()
    if r12 and r12[0] is not None:
        ai_risk = float(r12[0])
    else:
        cursor.execute(
            "SELECT risk FROM public.risk_cal_summary WHERE dataset_id=%s AND risk_type_id=12 ORDER BY id DESC LIMIT 1",
            (datasetId,)
        )
        r12_b = cursor.fetchone()
        ai_risk = float(r12_b[0]) if r12_b and r12_b[0] is not None else 0.0

    tot_risk = max(s_risk, p_risk, ai_risk)
    return tot_risk, s_risk, p_risk, ai_risk

def checkAcquaintanceCalculated(datasetId):
    """Checks how many acquaintance risk types (2, 3, 12) have been calculated."""
    cursor.execute(
        "SELECT count(DISTINCT risk_type_id) FROM public.risk_cal_summary WHERE dataset_id=%s AND risk_type_id IN (2, 3, 12)",
        (datasetId,)
    )
    row = cursor.fetchone()
    return int(row[0]) if row else 0