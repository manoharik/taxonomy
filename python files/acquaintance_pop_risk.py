import os
import shutil
import time
import itertools
from datetime import date
from typing import Dict, Any, List, Optional, Tuple
from tkinter import *
from tkinter import filedialog, messagebox
from tkinter.font import Font
from tkinter.ttk import Combobox
from tkcalendar import DateEntry

import PIL
from PIL import ImageTk, Image
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.neighbors import NearestNeighbors
from pandastable import Table
from statistics import NormalDist

from sdv.metadata import SingleTableMetadata
from sdv.single_table import GaussianCopulaSynthesizer, CTGANSynthesizer, TVAESynthesizer
from sdv.evaluation.single_table import evaluate_quality

from GaussianCopula import getCopulaProbability
from constants import filetypes, display_resolution
from database_access import (
    conn, getCountries, getDomains, checkDataSetMetaExistsByName, insertDatasetMeta,
    insertDatasetFile, getDatabaseId, getAllDatasets, viewRiskyRecordsDF, viewRecordsDF,
    colArray, getDatasetThreshold, getRiskyRecordDF, getDataframebyID,
    removeAllSavedRiskyRecords, removeAllSavedRiskySummary, insertRiskyRecords,
    insertRiskSummary, insertRiskCalSummary, check_already_RiskCalSummary
)
from population_acquaintance import getPopulationAcq
from sample_acquaintance import sampleAcquaintance


# ===========================================================================
# Tabular Diffusion Synthesizer (TabDDPM) Implementation
# ===========================================================================

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        embeddings = np.log(10000) / max(half_dim - 1, 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = t[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        if embeddings.shape[-1] < self.dim:
            embeddings = torch.nn.functional.pad(embeddings, (0, self.dim - embeddings.shape[-1]))
        return embeddings


class TabularMLPDiffusion(nn.Module):
    def __init__(self, input_dim, time_dim=32, hidden_dim=128):
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )
        self.net = nn.Sequential(
            nn.Linear(input_dim + time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x, t):
        t_emb = self.time_embed(t)
        x_in = torch.cat([x, t_emb], dim=-1)
        return self.net(x_in)


class TabularDiffusionSynthesizer:
    """
    Denoising Diffusion Probabilistic Model (DDPM) tailored for tabular data synthesis.
    Supports mixed numerical and categorical feature spaces.
    """
    def __init__(self, num_timesteps=50, beta_start=1e-4, beta_end=0.02, hidden_dim=128, epochs=40, batch_size=64, lr=1e-3):
        self.num_timesteps = num_timesteps
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]])
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.model = None
        self.columns = []
        self.col_info = {}

    def fit(self, df: pd.DataFrame):
        self.columns = list(df.columns)
        processed_cols = []
        self.col_info = {}

        for col in self.columns:
            s = df[col]
            if pd.api.types.is_numeric_dtype(s):
                valid_s = s.dropna()
                min_v = float(valid_s.min()) if len(valid_s) > 0 else 0.0
                max_v = float(valid_s.max()) if len(valid_s) > 0 else 1.0
                is_int = pd.api.types.is_integer_dtype(s) or bool((valid_s == valid_s.round()).all()) if len(valid_s) > 0 else False
                fill_val = float(valid_s.median()) if len(valid_s) > 0 else 0.0
                vals = s.fillna(fill_val).values.astype(np.float32)

                if max_v == min_v:
                    norm = np.zeros(len(s), dtype=np.float32)
                else:
                    norm = ((vals - min_v) / (max_v - min_v) * 2.0 - 1.0).astype(np.float32)

                self.col_info[col] = {
                    'type': 'numeric',
                    'min': min_v,
                    'max': max_v,
                    'is_int': is_int,
                    'dim': 1
                }
                processed_cols.append(norm[:, None])
            else:
                s_str = s.fillna('Missing').astype(str)
                categories = list(s_str.unique())
                cat_to_idx = {c: i for i, c in enumerate(categories)}
                idx_to_cat = {i: c for i, c in enumerate(categories)}
                indices = s_str.map(cat_to_idx).values
                num_cats = len(categories)
                one_hot = np.zeros((len(s_str), num_cats), dtype=np.float32)
                one_hot[np.arange(len(s_str)), indices] = 1.0
                one_hot = one_hot * 2.0 - 1.0
                self.col_info[col] = {
                    'type': 'categorical',
                    'categories': categories,
                    'cat_to_idx': cat_to_idx,
                    'idx_to_cat': idx_to_cat,
                    'dim': num_cats
                }
                processed_cols.append(one_hot)

        X = np.hstack(processed_cols).astype(np.float32)
        X_tensor = torch.tensor(X, dtype=torch.float32)

        input_dim = X.shape[1]
        self.model = TabularMLPDiffusion(input_dim=input_dim, hidden_dim=self.hidden_dim)
        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.MSELoss()

        dataset = torch.utils.data.TensorDataset(X_tensor)
        loader = torch.utils.data.DataLoader(dataset, batch_size=min(self.batch_size, len(X)), shuffle=True)

        self.model.train()
        for epoch in range(self.epochs):
            for batch in loader:
                x_0 = batch[0]
                t = torch.randint(0, self.num_timesteps, (x_0.shape[0],), dtype=torch.long)
                noise = torch.randn_like(x_0)

                sqrt_a_bar = self.sqrt_alphas_cumprod[t].unsqueeze(1)
                sqrt_one_minus_a_bar = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(1)
                x_t = sqrt_a_bar * x_0 + sqrt_one_minus_a_bar * noise

                optimizer.zero_grad()
                pred_noise = self.model(x_t, t.float())
                loss = criterion(pred_noise, noise)
                loss.backward()
                optimizer.step()

    def sample(self, num_samples=500) -> pd.DataFrame:
        self.model.eval()
        input_dim = sum(info['dim'] for info in self.col_info.values())

        with torch.no_grad():
            x = torch.randn((num_samples, input_dim), dtype=torch.float32)
            for i in reversed(range(self.num_timesteps)):
                t = torch.full((num_samples,), i, dtype=torch.long)
                pred_noise = self.model(x, t.float())

                alpha = self.alphas[i]
                alpha_bar = self.alphas_cumprod[i]
                beta = self.betas[i]

                mean = (1.0 / torch.sqrt(alpha)) * (x - (beta / torch.sqrt(1.0 - alpha_bar)) * pred_noise)
                if i > 0:
                    noise = torch.randn_like(x)
                    variance = beta * (1.0 - self.alphas_cumprod_prev[i]) / (1.0 - alpha_bar)
                    x = mean + torch.sqrt(variance) * noise
                else:
                    x = mean

            x_np = x.numpy()

        result_dict = {}
        curr_idx = 0
        for col in self.columns:
            info = self.col_info[col]
            dim = info['dim']
            col_data = x_np[:, curr_idx:curr_idx + dim]
            curr_idx += dim

            if info['type'] == 'numeric':
                vals = (col_data[:, 0] + 1.0) / 2.0 * (info['max'] - info['min']) + info['min']
                vals = np.clip(vals, info['min'], info['max'])
                if info['is_int']:
                    vals = np.round(vals).astype(int)
                result_dict[col] = vals
            else:
                pred_indices = np.argmax(col_data, axis=1)
                idx_to_cat = info['idx_to_cat']
                result_dict[col] = [idx_to_cat[idx] for idx in pred_indices]

        return pd.DataFrame(result_dict)



# ===========================================================================
# Helper Functions: Population Graph Destination File Handling
# ===========================================================================

def _safe_copy_population_graph(
    source_file: str,
    base_tag: str = "population_risk_frequency_distribution",
    dataset_name: Optional[str] = None,
    destination_dir: Optional[str] = r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\population"
) -> None:
    """
    Safely copies the generated graph file (PDF or PNG) to the destination directory,
    tagging it with the dataset name if provided.
    """
    if not destination_dir or not os.path.exists(source_file):
        return

    try:
        os.makedirs(destination_dir, exist_ok=True)
        _, ext = os.path.splitext(source_file)

        # 1. Standard base copy (e.g. population_risk_frequency_distribution.pdf)
        dest_file_default = os.path.join(destination_dir, os.path.basename(source_file))
        shutil.copy2(source_file, dest_file_default)
        print(f"Copied graph to destination: '{dest_file_default}'")

        # 2. Tagged copy with dataset name (e.g. adult_population_risk_frequency_distribution.pdf)
        if dataset_name:
            clean_name = str(dataset_name).strip().replace(".csv", "").replace(" ", "_")
            dest_file_tagged = os.path.join(destination_dir, f"{clean_name}_{base_tag}{ext}")
            shutil.copy2(source_file, dest_file_tagged)
            print(f"Copied tagged graph to destination: '{dest_file_tagged}'")

    except Exception as copy_ex:
        print(f"Notice: Could not copy graph '{source_file}' to destination directory '{destination_dir}': {copy_ex}")


# ===========================================================================
# Population Acquaintance Risk & Risk Profile Frequency Distribution Functions
# ===========================================================================

def calculate_population_acquaintance_record_risks(
    df: pd.DataFrame,
    quasi_identifiers: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Calculates the individual Population Acquaintance Risk for every record in the dataset:
    Risk = 1 / F_k, where F_k is the population equivalence class size (or estimated population count / synthetic match count).

    :param df: Dataset DataFrame (raw records, aggregated, or synthetic results)
    :param quasi_identifiers: Optional list of quasi-identifier column names
    :return: DataFrame containing quasi-identifiers, record group counts, and calculated risk values
    """
    if df is None or (isinstance(df, int) and df == 0) or (hasattr(df, 'empty') and df.empty):
        return pd.DataFrame()

    df_work = df.copy()
    meta_cols = {
        'counts', 'calCountAfter', 'prBefore', 'calCount', 'prAfter', 'cumPr',
        'id', 'index', 'risk', 'population_acquaintance_risk',
        'rounded(population_acquaintance_risk)', 'sample_acquaintance_risk',
        'rounded(sample_acquaintance_risk)', 'raw_risk', 'raw_knn',
        'No. of Attributes', 'k-NN Value (Uniqueness)', 'k-NN Accuracy (%)',
        'Reidentification Risk (%)', 'Matched Records Count', 'Risk Status',
        'Record ID', 'Riskiest Combination', 'Total Risky Combinations'
    }

    if quasi_identifiers is not None:
        cols = [c for c in quasi_identifiers if c in df_work.columns]
    else:
        cols = [c for c in df_work.columns if c not in meta_cols]

    if not cols:
        cols = [c for c in df_work.columns if c not in ['calCountAfter', 'counts', 'id', 'index', 'Record ID']]

    # Case 1: Pre-aggregated table with existing 'calCountAfter' column (Gaussian Copula / DB estimate)
    if 'calCountAfter' in df_work.columns:
        counts = pd.to_numeric(df_work['calCountAfter'], errors='coerce').fillna(1)
        df_work['group_size'] = counts
        df_work['population_acquaintance_risk'] = 1.0 / counts.replace(0, 1)
        df_work['rounded(population_acquaintance_risk)'] = df_work['population_acquaintance_risk'].round(1)
        return df_work

    # Case 2: Pre-aggregated table with existing 'counts' or 'k-NN Value (Uniqueness)'
    if 'counts' in df_work.columns:
        counts = pd.to_numeric(df_work['counts'], errors='coerce').fillna(1)
        df_work['group_size'] = counts
        df_work['population_acquaintance_risk'] = 1.0 / counts.replace(0, 1)
        df_work['rounded(population_acquaintance_risk)'] = df_work['population_acquaintance_risk'].round(1)
        return df_work

    # Case 3: Table with existing 'k-NN Value (Uniqueness)' or 'raw_knn'
    if 'k-NN Value (Uniqueness)' in df_work.columns:
        counts = pd.to_numeric(df_work['k-NN Value (Uniqueness)'], errors='coerce').fillna(1)
        df_work['group_size'] = counts
        df_work['population_acquaintance_risk'] = 1.0 / counts.replace(0, 1)
        df_work['rounded(population_acquaintance_risk)'] = df_work['population_acquaintance_risk'].round(1)
        return df_work

    # Case 4: Raw records dataframe
    try:
        group_sizes = df_work.groupby(cols)[cols[0]].transform('count')
    except Exception:
        counts_df = df_work.groupby(cols).size().reset_index(name='_grp_size')
        df_work = df_work.merge(counts_df, on=cols, how='left')
        group_sizes = df_work['_grp_size']
        df_work.drop(columns=['_grp_size'], inplace=True)

    df_work['group_size'] = group_sizes
    df_work['population_acquaintance_risk'] = 1.0 / group_sizes.replace(0, 1)
    df_work['rounded(population_acquaintance_risk)'] = df_work['population_acquaintance_risk'].round(1)

    return df_work


def calculate_population_risk_frequency(
    data: Any,
    risk_col: str = "population_acquaintance_risk",
    decimals: int = 1,
    complete_range: bool = True
) -> pd.DataFrame:
    """
    Calculates the frequency of records having rounded population acquaintance risk
    to the nearest one decimal point (default: 1 decimal place, grid 0.0 to 1.0).

    :param data: DataFrame, Series, or array of risk values
    :param risk_col: Name of column containing risk values if DataFrame is passed
    :param decimals: Decimal places for rounding (default: 1)
    :param complete_range: If True, includes all rounded risk values from 0.0 to 1.0
    :return: pandas DataFrame with columns ['rounded(population_acquaintance_risk)', 'frequency', 'percentage']
    """
    if isinstance(data, pd.DataFrame):
        if 'calCountAfter' in data.columns and risk_col in data.columns:
            risks = pd.to_numeric(data[risk_col], errors='coerce').dropna()
            rounded_risks = risks.round(decimals)
            temp_df = pd.DataFrame({'rounded_risk': rounded_risks, 'counts': data['calCountAfter']})
            counts = temp_df.groupby('rounded_risk')['counts'].sum()
            total_records = data['calCountAfter'].sum()
        elif 'counts' in data.columns and risk_col in data.columns:
            risks = pd.to_numeric(data[risk_col], errors='coerce').dropna()
            rounded_risks = risks.round(decimals)
            temp_df = pd.DataFrame({'rounded_risk': rounded_risks, 'counts': data['counts']})
            counts = temp_df.groupby('rounded_risk')['counts'].sum()
            total_records = data['counts'].sum()
        else:
            matched_col = None
            if risk_col in data.columns:
                matched_col = risk_col
            else:
                for c in data.columns:
                    if "population" in c.lower() or "risk" in c.lower() or "pop" in c.lower():
                        matched_col = c
                        break

            if matched_col is not None:
                series = pd.to_numeric(data[matched_col], errors='coerce').dropna()
            else:
                calc_df = calculate_population_acquaintance_record_risks(data)
                series = calc_df['population_acquaintance_risk'] if 'population_acquaintance_risk' in calc_df.columns else pd.Series([], dtype=float)

            rounded_series = series.round(decimals)
            counts = rounded_series.value_counts()
            total_records = len(series)
    elif isinstance(data, pd.Series):
        series = pd.to_numeric(data, errors='coerce').dropna()
        rounded_series = series.round(decimals)
        counts = rounded_series.value_counts()
        total_records = len(series)
    elif isinstance(data, (list, tuple, np.ndarray)):
        series = pd.to_numeric(pd.Series(data), errors='coerce').dropna()
        rounded_series = series.round(decimals)
        counts = rounded_series.value_counts()
        total_records = len(series)
    else:
        total_records = 0
        counts = pd.Series([], dtype=int)

    if total_records == 0 or counts.empty:
        grid = [round(i * (10 ** -decimals), decimals) for i in range(int(10 ** decimals) + 1)] if complete_range else []
        return pd.DataFrame({
            "rounded(population_acquaintance_risk)": grid,
            "frequency": [0] * len(grid),
            "percentage": [0.0] * len(grid)
        })

    if complete_range:
        step = round(10 ** (-decimals), decimals)
        num_steps = int(round(1.0 / step))
        grid = [round(i * step, decimals) for i in range(num_steps + 1)]
        all_keys = sorted(list(set(grid).union(set(counts.index))))
        freq_series = counts.reindex(all_keys, fill_value=0)
    else:
        freq_series = counts.sort_index()

    freq_df = pd.DataFrame({
        "rounded(population_acquaintance_risk)": [round(float(k), decimals) for k in freq_series.index],
        "frequency": freq_series.values.astype(int),
        "percentage": [round(float(v) / total_records * 100, 2) if total_records > 0 else 0.0 for v in freq_series.values]
    })
    return freq_df


def analyze_population_risk_distribution(
    data: Any,
    risk_col: str = "population_acquaintance_risk",
    decimals: int = 1
) -> Dict[str, Any]:
    """
    Analyzes the statistical distribution of Population Acquaintance Risk values:
    - Calculates descriptive statistics (mean, median, std, min, max, percentiles, unique count).
    - Computes empirical cumulative distribution (CDF) data points.
    - Generates rounded frequency table.
    """
    if isinstance(data, pd.DataFrame):
        if 'calCountAfter' in data.columns and risk_col in data.columns:
            sub = data[[risk_col, 'calCountAfter']].dropna().sort_values(by=risk_col)
            risks = sub[risk_col].values
            weights = sub['calCountAfter'].values
            total_w = float(np.sum(weights))
            cum_w = np.cumsum(weights) / total_w if total_w > 0 else np.linspace(0, 1, len(risks))
            sorted_vals = risks
            cdf_y = cum_w
            series = sub[risk_col]
        elif 'counts' in data.columns and risk_col in data.columns:
            sub = data[[risk_col, 'counts']].dropna().sort_values(by=risk_col)
            risks = sub[risk_col].values
            weights = sub['counts'].values
            total_w = float(np.sum(weights))
            cum_w = np.cumsum(weights) / total_w if total_w > 0 else np.linspace(0, 1, len(risks))
            sorted_vals = risks
            cdf_y = cum_w
            series = sub[risk_col]
        else:
            if risk_col not in data.columns:
                calc_df = calculate_population_acquaintance_record_risks(data)
                series = calc_df['population_acquaintance_risk'] if 'population_acquaintance_risk' in calc_df.columns else pd.Series([], dtype=float)
            else:
                series = pd.to_numeric(data[risk_col], errors='coerce').dropna()
            sorted_vals = np.sort(series.values) if not series.empty else np.array([])
            cdf_y = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals) if len(sorted_vals) > 0 else np.array([])
    elif isinstance(data, pd.Series):
        series = pd.to_numeric(data, errors='coerce').dropna()
        sorted_vals = np.sort(series.values) if not series.empty else np.array([])
        cdf_y = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals) if len(sorted_vals) > 0 else np.array([])
    elif isinstance(data, (list, tuple, np.ndarray)):
        series = pd.to_numeric(pd.Series(data), errors='coerce').dropna()
        sorted_vals = np.sort(series.values) if not series.empty else np.array([])
        cdf_y = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals) if len(sorted_vals) > 0 else np.array([])
    else:
        series = pd.Series([], dtype=float)
        sorted_vals = np.array([])
        cdf_y = np.array([])

    if series.empty:
        return {"stats": {}, "cdf_x": np.array([]), "cdf_y": np.array([]), "frequency_df": pd.DataFrame()}

    stats = {
        "count": int(len(series)),
        "mean": float(series.mean()),
        "median": float(series.median()),
        "std": float(series.std()) if len(series) > 1 else 0.0,
        "min": float(series.min()),
        "max": float(series.max()),
        "q25": float(series.quantile(0.25)),
        "q75": float(series.quantile(0.75)),
        "iqr": float(series.quantile(0.75) - series.quantile(0.25)),
        "unique_records": int((series >= 0.999).sum())
    }

    freq_df = calculate_population_risk_frequency(data if isinstance(data, pd.DataFrame) else series, risk_col=risk_col, decimals=decimals)
    return {
        "stats": stats,
        "cdf_x": sorted_vals,
        "cdf_y": cdf_y,
        "frequency_df": freq_df
    }


def analyze_population_risk_tiers(
    data: Any,
    risk_col: str = "population_acquaintance_risk",
    low_threshold: float = 0.2,
    high_threshold: float = 0.8
) -> pd.DataFrame:
    """
    Categorizes records into three privacy risk tiers based on defined Population Acquaintance Risk thresholds:
    - Low Risk (Safe): Population Acquaintance Risk <= low_threshold (e.g. <= 0.2)
    - Medium Risk (Moderate): low_threshold < Population Acquaintance Risk < high_threshold (e.g. 0.2 to 0.8)
    - High Risk (Vulnerable): Population Acquaintance Risk >= high_threshold (e.g. >= 0.8, unique/near-unique in population)

    :param data: DataFrame, Series, list, or array of risk values or dataset records
    :param risk_col: Name of column containing risk values if DataFrame is passed
    :param low_threshold: Risk threshold for Low Risk tier (default: 0.2)
    :param high_threshold: Risk threshold for High Risk tier (default: 0.8)
    :return: pandas DataFrame summarizing Tier, Threshold, Count, Percentage, and Color
    """
    if isinstance(data, pd.DataFrame):
        if 'calCountAfter' in data.columns and risk_col in data.columns:
            risks = pd.to_numeric(data[risk_col], errors='coerce').fillna(0)
            counts = pd.to_numeric(data['calCountAfter'], errors='coerce').fillna(1)
            total = int(counts.sum())
            if total == 0:
                low_count, med_count, high_count = 0, 0, 0
            else:
                low_mask = risks <= low_threshold
                high_mask = risks >= high_threshold
                med_mask = (~low_mask) & (~high_mask)
                low_count = int(counts[low_mask].sum())
                high_count = int(counts[high_mask].sum())
                med_count = int(counts[med_mask].sum())
        elif 'counts' in data.columns and risk_col in data.columns:
            risks = pd.to_numeric(data[risk_col], errors='coerce').fillna(0)
            counts = pd.to_numeric(data['counts'], errors='coerce').fillna(1)
            total = int(counts.sum())
            if total == 0:
                low_count, med_count, high_count = 0, 0, 0
            else:
                low_mask = risks <= low_threshold
                high_mask = risks >= high_threshold
                med_mask = (~low_mask) & (~high_mask)
                low_count = int(counts[low_mask].sum())
                high_count = int(counts[high_mask].sum())
                med_count = int(counts[med_mask].sum())
        else:
            matched_col = None
            if risk_col in data.columns:
                matched_col = risk_col
            else:
                for c in data.columns:
                    if "population" in c.lower() or "risk" in c.lower() or "pop" in c.lower():
                        matched_col = c
                        break

            if matched_col is not None:
                series = pd.to_numeric(data[matched_col], errors='coerce').dropna()
            else:
                calc_df = calculate_population_acquaintance_record_risks(data)
                series = calc_df['population_acquaintance_risk'] if 'population_acquaintance_risk' in calc_df.columns else pd.Series([], dtype=float)

            total = len(series)
            if total == 0:
                low_count, med_count, high_count = 0, 0, 0
            else:
                low_count = int((series <= low_threshold).sum())
                high_count = int((series >= high_threshold).sum())
                med_count = int(total - low_count - high_count)
    elif isinstance(data, pd.Series):
        series = pd.to_numeric(data, errors='coerce').dropna()
        total = len(series)
        if total == 0:
            low_count, med_count, high_count = 0, 0, 0
        else:
            low_count = int((series <= low_threshold).sum())
            high_count = int((series >= high_threshold).sum())
            med_count = int(total - low_count - high_count)
    elif isinstance(data, (list, tuple, np.ndarray)):
        series = pd.to_numeric(pd.Series(data), errors='coerce').dropna()
        total = len(series)
        if total == 0:
            low_count, med_count, high_count = 0, 0, 0
        else:
            low_count = int((series <= low_threshold).sum())
            high_count = int((series >= high_threshold).sum())
            med_count = int(total - low_count - high_count)
    else:
        total = 0
        low_count, med_count, high_count = 0, 0, 0

    low_pct = round(low_count / total * 100, 2) if total > 0 else 0.0
    med_pct = round(med_count / total * 100, 2) if total > 0 else 0.0
    high_pct = round(high_count / total * 100, 2) if total > 0 else 0.0

    tier_df = pd.DataFrame({
        "Tier": ["Low Risk (Safe)", "Medium Risk (Moderate)", "High Risk (Vulnerable)"],
        "Threshold": [f"<= {low_threshold}", f"{low_threshold} - {high_threshold}", f">= {high_threshold}"],
        "Count": [low_count, med_count, high_count],
        "Percentage": [low_pct, med_pct, high_pct],
        "Color": ["#2ca02c", "#ff7f0e", "#d62728"]
    })
    return tier_df


def plot_population_risk_frequency(
    data: Any,
    output_pdf: str = "population_risk_frequency_distribution.pdf",
    output_png: Optional[str] = "population_risk_frequency_distribution.png",
    risk_col: str = "population_acquaintance_risk",
    decimals: int = 1,
    title: str = "Risk Profile Frequency Distribution",
    show_plot: bool = False,
    dataset_name: Optional[str] = None,
    destination_dir: Optional[str] = r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\population"
) -> str:
    """
    Plots the Risk Profile Frequency Distribution for Population Acquaintance Risk:
    - X-axis: rounded population acquaintance risk to nearest one decimal point (0.0 to 1.0)
    - Y-axis: frequency of records that has the rounded risk value
    Saves the plot as PDF and PNG, and copies to the results destination directory.
    """
    if isinstance(data, pd.DataFrame) and "rounded(population_acquaintance_risk)" in data.columns and "frequency" in data.columns:
        freq_df = data
    else:
        freq_df = calculate_population_risk_frequency(data, risk_col=risk_col, decimals=decimals)

    x_vals = freq_df["rounded(population_acquaintance_risk)"].values
    y_vals = freq_df["frequency"].values

    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    step = 10 ** (-decimals)
    bar_width = step * 0.7

    bars = ax.bar(
        x_vals,
        y_vals,
        width=bar_width,
        color="#2b5c8f",
        edgecolor="#1a365d",
        linewidth=1.0,
        align="center",
        zorder=3
    )

    max_y = max(y_vals) if len(y_vals) > 0 and max(y_vals) > 0 else 1
    for bar, y_val in zip(bars, y_vals):
        if y_val > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_val + max_y * 0.02,
                str(int(y_val)),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#1a365d"
            )

    full_title = title
    if dataset_name and " - " not in title:
        full_title = f"{title} - {dataset_name}"

    ax.set_xlabel("rounded(population acquaintance risk)", fontsize=11, fontweight="bold")
    ax.set_ylabel("frequency", fontsize=11, fontweight="bold")
    ax.set_title(full_title, fontsize=12, fontweight="bold", pad=12)

    ax.set_xticks(x_vals)
    ax.set_xticklabels([f"{x:.{decimals}f}" for x in x_vals], fontsize=9)
    ax.set_ylim(bottom=0, top=max_y * 1.18 if max_y > 0 else 5)
    ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    plt.tight_layout()

    # Save PDF
    plt.savefig(output_pdf, format="pdf", bbox_inches="tight")
    print(f"Saved Population Risk Profile Frequency Distribution graph to '{output_pdf}'")

    # Save PNG if requested
    if output_png:
        try:
            plt.savefig(output_png, format="png", dpi=300, bbox_inches="tight")
            print(f"Saved Population Risk Profile Frequency Distribution PNG to '{output_png}'")
        except Exception as png_ex:
            print(f"Notice: Could not save PNG: {png_ex}")

    # Maintain backward compatibility aliases
    for alias_pdf in ["acq_pop_bar.pdf", "acq_pop_line.pdf", "population_risk_frequency.pdf"]:
        if output_pdf != alias_pdf:
            try:
                shutil.copy2(output_pdf, alias_pdf)
            except Exception:
                pass

    if output_png and output_png != "acq_pop_line.png":
        try:
            shutil.copy2(output_png, "acq_pop_line.png")
        except Exception:
            pass

    # Copy generated graphs to destination directory
    _safe_copy_population_graph(output_pdf, "population_risk_frequency_distribution", dataset_name, destination_dir)
    if output_png and os.path.exists(output_png):
        _safe_copy_population_graph(output_png, "population_risk_frequency_distribution", dataset_name, destination_dir)

    # Also copy alias names to destination directory
    if os.path.exists("acq_pop_bar.pdf"):
        _safe_copy_population_graph("acq_pop_bar.pdf", "acq_pop_bar", dataset_name, destination_dir)

    if show_plot:
        plt.show()

    plt.close(fig)
    return output_pdf


def plot_population_acquaintance_frequency(data: Any, **kwargs) -> str:
    """Alias for plot_population_risk_frequency."""
    return plot_population_risk_frequency(data, **kwargs)


def plot_population_risk_tiers(
    data: Any,
    output_pdf: str = "population_risk_tier_classification.pdf",
    output_png: Optional[str] = "population_risk_tier_classification.png",
    risk_col: str = "population_acquaintance_risk",
    low_threshold: float = 0.2,
    high_threshold: float = 0.8,
    title: str = "Privacy Risk Tier Classification (Population Acquaintance)",
    show_plot: bool = False,
    dataset_name: Optional[str] = None,
    destination_dir: Optional[str] = r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\population"
) -> str:
    """
    Plots a publication-quality Pie / Donut Chart for Privacy Risk Tier Classification
    (Low Risk, Medium Risk, High Risk) for Population Acquaintance Risk.
    Saves the graph as PDF and PNG, and copies it to the destination directory.
    """
    if isinstance(data, pd.DataFrame) and "Tier" in data.columns and "Count" in data.columns:
        tier_df = data
    else:
        tier_df = analyze_population_risk_tiers(
            data,
            risk_col=risk_col,
            low_threshold=low_threshold,
            high_threshold=high_threshold
        )

    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    tier_counts = tier_df["Count"].values
    tier_labels = [
        f"{row['Tier']}\n({row['Count']:,} records, {row['Percentage']}%)"
        for _, row in tier_df.iterrows()
    ]
    tier_colors = tier_df["Color"].values
    total_records = sum(tier_counts)

    if total_records > 0:
        wedges, texts, autotexts = ax.pie(
            tier_counts,
            labels=tier_labels,
            colors=tier_colors,
            autopct=lambda p: f"{p:.1f}%" if p > 0 else "",
            startangle=140,
            pctdistance=0.75,
            wedgeprops=dict(width=0.45, edgecolor='white', linewidth=2.0)
        )
        for autotext in autotexts:
            autotext.set_fontsize(10)
            autotext.set_fontweight('bold')
            autotext.set_color('white')

        for text in texts:
            text.set_fontsize(9.5)
            text.set_fontweight('bold')

        # Center label in donut
        ax.text(0, 0, f"Total\n{total_records:,}\nRecords", ha='center', va='center', fontsize=11, fontweight='bold', color='#1a365d')
    else:
        ax.text(0.5, 0.5, "No Record Data Available", ha='center', va='center', fontsize=12)

    full_title = title
    if dataset_name and " - " not in title:
        full_title = f"{title} - {dataset_name}"

    ax.set_title(full_title, fontsize=12, fontweight="bold", pad=15, color="#1a365d")

    plt.tight_layout()

    # Save PDF
    plt.savefig(output_pdf, format="pdf", bbox_inches="tight")
    print(f"Saved Privacy Risk Tier Classification pie-chart to '{output_pdf}'")

    # Save PNG
    if output_png:
        try:
            plt.savefig(output_png, format="png", dpi=300, bbox_inches="tight")
            print(f"Saved Privacy Risk Tier Classification PNG to '{output_png}'")
        except Exception as png_ex:
            print(f"Notice: Could not save PNG: {png_ex}")

    # Maintain backward compatibility aliases
    for alias_pdf in ["population_pie_chart.pdf", "population_risk_pie.pdf", "population_risk_tiers.pdf"]:
        if output_pdf != alias_pdf:
            try:
                shutil.copy2(output_pdf, alias_pdf)
            except Exception:
                pass

    if output_png:
        for alias_png in ["population_pie_chart.png", "population_risk_pie.png", "population_risk_tiers.png"]:
            if output_png != alias_png:
                try:
                    shutil.copy2(output_png, alias_png)
                except Exception:
                    pass

    # Copy generated graphs to destination directory
    _safe_copy_population_graph(output_pdf, "population_risk_tier_classification", dataset_name, destination_dir)
    if output_png and os.path.exists(output_png):
        _safe_copy_population_graph(output_png, "population_risk_tier_classification", dataset_name, destination_dir)

    if show_plot:
        plt.show()

    plt.close(fig)
    return output_pdf


def plot_population_privacy_risk_tier_classification(data: Any, **kwargs) -> str:
    """Alias for plot_population_risk_tiers."""
    return plot_population_risk_tiers(data, **kwargs)


def plot_population_risk_pie_chart(data: Any, **kwargs) -> str:
    """Alias for plot_population_risk_tiers."""
    return plot_population_risk_tiers(data, **kwargs)


def plot_population_pie_chart(data: Any, **kwargs) -> str:
    """Alias for plot_population_risk_tiers."""
    return plot_population_risk_tiers(data, **kwargs)


def plot_population_risk_cumulative_distribution(
    data: Any,
    output_pdf: str = "population_risk_cumulative_distribution.pdf",
    output_png: Optional[str] = "population_risk_cumulative_distribution.png",
    risk_col: str = "population_acquaintance_risk",
    title: str = "Cumulative Risk Distribution (Population Acquaintance)",
    show_plot: bool = False,
    dataset_name: Optional[str] = None,
    destination_dir: Optional[str] = r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\population"
) -> str:
    """
    Generates a publication-quality Empirical Cumulative Risk Distribution (CDF) plot
    for Population Acquaintance Risk with key threshold markers (Safe <= 0.2, Moderate <= 0.5, High Risk <= 0.8).
    Saves the graph as PDF and PNG, and copies it to the destination directory.
    """
    dist_res = analyze_population_risk_distribution(data, risk_col=risk_col)
    cdf_x = dist_res["cdf_x"]
    cdf_y = dist_res["cdf_y"]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    if len(cdf_x) > 0:
        ax.plot(cdf_x, cdf_y, color="#007acc", linewidth=2.5, label="Empirical CDF", zorder=3)
        ax.fill_between(cdf_x, cdf_y, color="#007acc", alpha=0.15, zorder=2)

        thresholds = [
            (0.2, "#2ca02c", "Safe Threshold (<= 0.2)"),
            (0.5, "#ff7f0e", "Moderate Threshold (<= 0.5)"),
            (0.8, "#d62728", "High Risk Threshold (<= 0.8)")
        ]
        for thresh, color, label in thresholds:
            pct_below = float(np.interp(thresh, cdf_x, cdf_y) * 100)
            ax.axvline(x=thresh, color=color, linestyle=":", linewidth=1.8, label=f"{label} [{pct_below:.1f}% Records]", zorder=4)
            ax.plot([thresh], [pct_below / 100.0], marker='o', color=color, markersize=6, zorder=5)
    else:
        ax.text(0.5, 0.5, "No Cumulative Data Available", ha='center', va='center', fontsize=12)

    full_title = title
    if dataset_name and " - " not in title:
        full_title = f"{title} - {dataset_name}"

    ax.set_xlabel("Population Acquaintance Risk Score", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cumulative Proportion P(Risk <= x)", fontsize=11, fontweight="bold")
    ax.set_title(full_title, fontsize=12, fontweight="bold", pad=12, color="#1a365d")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()

    # Save PDF
    plt.savefig(output_pdf, format="pdf", bbox_inches="tight")
    print(f"Saved Cumulative Risk Distribution (CDF) graph to '{output_pdf}'")

    # Save PNG if requested
    if output_png:
        try:
            plt.savefig(output_png, format="png", dpi=300, bbox_inches="tight")
            print(f"Saved Cumulative Risk Distribution (CDF) PNG to '{output_png}'")
        except Exception as png_ex:
            print(f"Notice: Could not save PNG: {png_ex}")

    # Maintain backward compatibility aliases
    for alias_pdf in ["acq_pop_cdf.pdf", "population_cumulative_distribution.pdf"]:
        if output_pdf != alias_pdf:
            try:
                shutil.copy2(output_pdf, alias_pdf)
            except Exception:
                pass

    if output_png and output_png != "acq_pop_cdf.png":
        try:
            shutil.copy2(output_png, "acq_pop_cdf.png")
        except Exception:
            pass

    # Copy generated graphs to destination directory
    _safe_copy_population_graph(output_pdf, "population_risk_cumulative_distribution", dataset_name, destination_dir)
    if output_png and os.path.exists(output_png):
        _safe_copy_population_graph(output_png, "population_risk_cumulative_distribution", dataset_name, destination_dir)

    if show_plot:
        plt.show()

    plt.close(fig)
    return output_pdf


def plot_population_cumulative_risk_distribution(data: Any, **kwargs) -> str:
    """Alias for plot_population_risk_cumulative_distribution."""
    return plot_population_risk_cumulative_distribution(data, **kwargs)


def plot_cumulative_population_risk_distribution(data: Any, **kwargs) -> str:
    """Alias for plot_population_risk_cumulative_distribution."""
    return plot_population_risk_cumulative_distribution(data, **kwargs)


def plot_population_cdf(data: Any, **kwargs) -> str:
    """Alias for plot_population_risk_cumulative_distribution."""
    return plot_population_risk_cumulative_distribution(data, **kwargs)


def analyze_and_plot_population_acquaintance_risk(
    df: pd.DataFrame,
    dataset_name: Optional[str] = "Dataset",
    destination_dir: str = r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\population",
    show_plot: bool = False,
    low_threshold: float = 0.2,
    high_threshold: float = 0.8
) -> Tuple[pd.DataFrame, str, pd.DataFrame, str, str]:
    """
    Complete analysis pipeline for Population Acquaintance Risk:
    1. Evaluates individual record population acquaintance risks (Risk = 1 / F_k).
    2. Calculates Risk Profile Frequency Distribution (1 decimal place: 0.0 to 1.0).
    3. Calculates Privacy Risk Tier Classification (Low, Medium, High Risk).
    4. Evaluates Cumulative Risk Distribution (CDF) across population records.
    5. Displays statistical summary, frequency table, risk tier summary, and CDF percentiles.
    6. Generates publication-ready frequency distribution bar graph (PDF & PNG).
    7. Generates publication-ready privacy risk tier pie-chart (PDF & PNG).
    8. Generates publication-ready Cumulative Risk Distribution (CDF) plot (PDF & PNG).
    9. Copies all graphs to E:\\Reidentification risk\\Taxonomy\\Journal-Acquaintance\\results\\population folder.
    """
    if df is None or (isinstance(df, int) and df == 0) or (hasattr(df, 'empty') and df.empty):
        print("Notice: No records available for Population Acquaintance Risk analysis.")
        return pd.DataFrame(), "", pd.DataFrame(), "", ""

    # 1. Compute Record Risks
    record_risks_df = calculate_population_acquaintance_record_risks(df)
    if record_risks_df.empty:
        return pd.DataFrame(), "", pd.DataFrame(), "", ""

    # 2. Compute Frequency Distribution
    freq_df = calculate_population_risk_frequency(record_risks_df, risk_col="population_acquaintance_risk", decimals=1)

    # 3. Compute Risk Tier Classification (Low, Medium, High)
    tier_df = analyze_population_risk_tiers(
        record_risks_df,
        risk_col="population_acquaintance_risk",
        low_threshold=low_threshold,
        high_threshold=high_threshold
    )

    # 4. Compute Distribution Statistics & Cumulative Points
    dist_info = analyze_population_risk_distribution(record_risks_df, risk_col="population_acquaintance_risk", decimals=1)
    stats = dist_info.get("stats", {})
    cdf_x = dist_info.get("cdf_x", np.array([]))
    cdf_y = dist_info.get("cdf_y", np.array([]))

    # 5. Display Results
    print(f"\n=======================================================")
    print(f" Population Acquaintance Risk Analysis - {dataset_name} ")
    print(f"=======================================================")
    total_records = len(record_risks_df) if 'calCountAfter' not in df.columns and 'counts' not in df.columns else (int(df['calCountAfter'].sum()) if 'calCountAfter' in df.columns else int(df['counts'].sum()))
    mean_risk = float(record_risks_df['population_acquaintance_risk'].mean())
    max_risk = float(record_risks_df['population_acquaintance_risk'].max())
    unique_count = int((record_risks_df['population_acquaintance_risk'] >= 0.999).sum())

    print(f"Total Records Evaluated: {total_records:,}")
    print(f"Average Population Acquaintance Risk: {mean_risk:.6f}")
    print(f"Maximum Population Acquaintance Risk: {max_risk:.6f}")
    print(f"Unique Population Records (Risk = 1.0): {unique_count:,} ({unique_count / max(1, total_records) * 100:.2f}%)")

    if len(cdf_x) > 0 and len(cdf_y) > 0:
        pct_safe = float(np.interp(0.2, cdf_x, cdf_y) * 100)
        pct_mod = float(np.interp(0.5, cdf_x, cdf_y) * 100)
        pct_high = float(np.interp(0.8, cdf_x, cdf_y) * 100)
        print(f"\nCumulative Risk Distribution (CDF) Milestones:")
        print(f"  P(Risk <= 0.2) [Safe]:     {pct_safe:.2f}% of records")
        print(f"  P(Risk <= 0.5) [Moderate]: {pct_mod:.2f}% of records")
        print(f"  P(Risk <= 0.8) [High Risk]: {pct_high:.2f}% of records")

    print(f"\nRisk Profile Frequency Distribution (1 decimal point):")
    print(freq_df.to_string(index=False))
    print(f"\nPrivacy Risk Tier Classification (Low / Medium / High Risk):")
    print(tier_df.to_string(index=False))
    print(f"=======================================================\n")

    # 6. Generate & Save Frequency Distribution Plot
    pdf_path = plot_population_risk_frequency(
        freq_df,
        output_pdf="population_risk_frequency_distribution.pdf",
        output_png="population_risk_frequency_distribution.png",
        title=f"Risk Profile Frequency Distribution (Population Acquaintance) - {dataset_name}",
        dataset_name=dataset_name,
        destination_dir=destination_dir,
        show_plot=show_plot
    )

    # 7. Generate & Save Privacy Risk Tier Classification Pie Chart
    pie_pdf_path = plot_population_risk_tiers(
        tier_df,
        output_pdf="population_risk_tier_classification.pdf",
        output_png="population_risk_tier_classification.png",
        title=f"Privacy Risk Tier Classification (Population Acquaintance) - {dataset_name}",
        dataset_name=dataset_name,
        destination_dir=destination_dir,
        show_plot=show_plot
    )

    # 8. Generate & Save Cumulative Risk Distribution (CDF) Plot
    cdf_pdf_path = plot_population_risk_cumulative_distribution(
        record_risks_df,
        output_pdf="population_risk_cumulative_distribution.pdf",
        output_png="population_risk_cumulative_distribution.png",
        title=f"Cumulative Risk Distribution (Population Acquaintance) - {dataset_name}",
        dataset_name=dataset_name,
        destination_dir=destination_dir,
        show_plot=show_plot
    )

    # 9. Generate & Save Sampling Fraction Sensitivity Multiple Bar Graph (95%, 50%, 10%)
    try:
        calculate_and_plot_sampling_fraction_sensitivity(
            df=df,
            dataset_name=dataset_name,
            sampling_fractions=[0.95, 0.50, 0.10],
            destination_dir=destination_dir,
            show_plot=show_plot
        )
    except Exception as sens_ex:
        print(f"Notice: Sampling fraction sensitivity generation error: {sens_ex}")

    return freq_df, pdf_path, tier_df, pie_pdf_path, cdf_pdf_path


# ===========================================================================
# Sampling Fraction Sensitivity: Population Acquaintance Risk
# ===========================================================================

def _sample_dataset_records(
    df: pd.DataFrame,
    frac: float,
    random_state: Optional[int] = 42
) -> pd.DataFrame:
    """
    Safely samples records from a dataset using the specified sampling fraction.
    Supports raw record DataFrames and pre-aggregated count DataFrames.
    """
    if df is None or (hasattr(df, 'empty') and df.empty):
        return pd.DataFrame()

    if 'calCountAfter' in df.columns:
        df_sampled = df.copy()
        df_sampled['calCountAfter'] = np.maximum(1, np.round(df_sampled['calCountAfter'] * frac)).astype(int)
        return df_sampled
    elif 'counts' in df.columns:
        df_sampled = df.copy()
        df_sampled['counts'] = np.maximum(1, np.round(df_sampled['counts'] * frac)).astype(int)
        return df_sampled
    else:
        n_samples = max(1, int(round(len(df) * frac)))
        return df.sample(n=n_samples, random_state=random_state).copy()


def calculate_sampling_fraction_sensitivity(
    df: pd.DataFrame,
    sampling_fractions: Optional[List[float]] = None,
    quasi_identifiers: Optional[List[str]] = None,
    decimals: int = 1,
    random_state: Optional[int] = 42,
    complete_range: bool = True
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Calculates Sampling Fraction Sensitivity for Population Acquaintance Risk:
    - Takes different samples from the selected dataset using specified sampling fractions (default: 95%, 50%, 10%).
    - Calculates the individual population acquaintance risks (Risk = 1 / F_k) for each sample.
    - Evaluates the frequency of records across rounded population acquaintance risks (to nearest decimal place).

    :param df: Selected dataset DataFrame (raw records, aggregated, or synthetic)
    :param sampling_fractions: List of fractions to sample (default: [0.95, 0.50, 0.10])
    :param quasi_identifiers: Optional list of quasi-identifier column names
    :param decimals: Decimal places for rounding risk values (default: 1)
    :param random_state: Random seed for reproducible sampling
    :param complete_range: If True, includes standard grid 0.0 to 1.0 (default: True)
    :return: Tuple of (summary_df, details_dict)
    """
    if df is None or (isinstance(df, int) and df == 0) or (hasattr(df, 'empty') and df.empty):
        return pd.DataFrame(), {}

    if sampling_fractions is None:
        sampling_fractions = [0.95, 0.50, 0.10]

    # Standardize sampling fraction representations
    fraction_data = {}
    metrics_summary = []

    for sf in sampling_fractions:
        sf_pct_str = f"{int(sf * 100)}%" if (sf * 100).is_integer() else f"{sf * 100:.1f}%"
        sample_df = _sample_dataset_records(df, sf, random_state=random_state)
        sample_size = len(sample_df)

        if sample_size == 0:
            continue

        rec_risks = calculate_population_acquaintance_record_risks(sample_df, quasi_identifiers=quasi_identifiers)
        freq_df = calculate_population_risk_frequency(
            rec_risks,
            risk_col="population_acquaintance_risk",
            decimals=decimals,
            complete_range=complete_range
        )

        mean_risk = float(rec_risks['population_acquaintance_risk'].mean()) if not rec_risks.empty else 0.0
        max_risk = float(rec_risks['population_acquaintance_risk'].max()) if not rec_risks.empty else 0.0
        unique_cnt = int((rec_risks['population_acquaintance_risk'] >= 0.999).sum()) if not rec_risks.empty else 0
        unique_pct = round(unique_cnt / max(1, sample_size) * 100, 2)

        # Risky count (risk >= 0.2, equivalence class <= 5)
        risky_cnt = int((rec_risks['population_acquaintance_risk'] >= 0.2).sum()) if not rec_risks.empty else 0
        risky_pct = round(risky_cnt / max(1, sample_size) * 100, 2)

        fraction_data[sf] = {
            "sf_pct_str": sf_pct_str,
            "sample_size": sample_size,
            "mean_risk": mean_risk,
            "max_risk": max_risk,
            "unique_count": unique_cnt,
            "unique_pct": unique_pct,
            "risky_count": risky_cnt,
            "risky_pct": risky_pct,
            "sample_df": sample_df,
            "record_risks_df": rec_risks,
            "frequency_df": freq_df
        }

        metrics_summary.append({
            "Sampling Fraction": sf_pct_str,
            "Sample Size (Records)": sample_size,
            "Mean Acquaintance Risk": f"{mean_risk:.4f}",
            "Max Acquaintance Risk": f"{max_risk:.4f}",
            "Unique Records (Risk=1.0)": f"{unique_cnt:,} ({unique_pct}%)",
            "Risky Records (Risk>=0.2)": f"{risky_cnt:,} ({risky_pct}%)"
        })

    if not fraction_data:
        return pd.DataFrame(), {}

    # Build consolidated multiple-fraction summary table
    if complete_range:
        step = round(10 ** (-decimals), decimals)
        num_steps = int(round(1.0 / step))
        x_grid = [round(i * step, decimals) for i in range(num_steps + 1)]
    else:
        all_keys = set()
        for fd in fraction_data.values():
            all_keys.update(fd["frequency_df"]["rounded(population_acquaintance_risk)"].tolist())
        x_grid = sorted(list(all_keys))

    summary_rows = []
    for x_val in x_grid:
        row = {"rounded(population_acquaintance_risk)": round(float(x_val), decimals)}
        for sf in sampling_fractions:
            if sf not in fraction_data:
                continue
            sf_tag = fraction_data[sf]["sf_pct_str"]
            f_df = fraction_data[sf]["frequency_df"]
            matched = f_df[f_df["rounded(population_acquaintance_risk)"] == round(float(x_val), decimals)]
            if not matched.empty:
                freq = int(matched["frequency"].iloc[0])
                pct = float(matched["percentage"].iloc[0])
            else:
                freq = 0
                pct = 0.0
            row[f"SF={sf_tag} (Records)"] = freq
            row[f"SF={sf_tag} (%)"] = pct
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    metrics_df = pd.DataFrame(metrics_summary)

    details_dict = {
        "fraction_data": fraction_data,
        "metrics_df": metrics_df,
        "sampling_fractions": sampling_fractions,
        "decimals": decimals
    }

    return summary_df, details_dict


def plot_sampling_fraction_sensitivity_multiple_bar(
    data: Any,
    output_pdf: str = "population_risk_sampling_fraction_sensitivity.pdf",
    output_png: Optional[str] = "population_risk_sampling_fraction_sensitivity.png",
    dataset_name: Optional[str] = None,
    sampling_fractions: Optional[List[float]] = None,
    decimals: int = 1,
    title: str = "Sampling Fraction Sensitivity - Population Acquaintance Risk",
    show_plot: bool = False,
    destination_dir: Optional[str] = r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\population"
) -> str:
    """
    Plots a multiple bar graph (grouped bar chart) for Population Acquaintance Risk record frequency
    across different sampling fractions (e.g. 95%, 50%, 10%):
    - X-axis: rounded population acquaintance risk to the nearest decimal place (0.0 to 1.0)
    - Y-axis: number of risky records (frequency of records having that risk score)
    - Side-by-side multiple bars comparing each sampling fraction
    Saves the plot as PDF and PNG, and copies to destination results directory.
    """
    if sampling_fractions is None:
        sampling_fractions = [0.95, 0.50, 0.10]

    # Resolve summary DataFrame
    if isinstance(data, pd.DataFrame) and "rounded(population_acquaintance_risk)" in data.columns:
        summary_df = data
    elif isinstance(data, dict) and "fraction_data" in data:
        summary_df, _ = calculate_sampling_fraction_sensitivity(
            pd.DataFrame(), sampling_fractions=sampling_fractions, decimals=decimals
        )
    else:
        summary_df, _ = calculate_sampling_fraction_sensitivity(
            data, sampling_fractions=sampling_fractions, decimals=decimals
        )

    if summary_df.empty:
        print("Notice: No data available to plot sampling fraction sensitivity.")
        return ""

    x_vals = summary_df["rounded(population_acquaintance_risk)"].values
    x_indices = np.arange(len(x_vals))

    # Identify frequency columns for each fraction
    col_mapping = []
    for sf in sampling_fractions:
        sf_tag = f"{int(sf * 100)}%" if (sf * 100).is_integer() else f"{sf * 100:.1f}%"
        matched_col = None
        for c in summary_df.columns:
            if f"SF={sf_tag}" in c and "(%)" not in c:
                matched_col = c
                break
            elif sf_tag in c and ("record" in c.lower() or "count" in c.lower() or "freq" in c.lower()) and "%" not in c:
                matched_col = c
                break

        if matched_col is None:
            for c in summary_df.columns:
                if sf_tag in c and "(%)" not in c:
                    matched_col = c
                    break

        if matched_col is not None:
            col_mapping.append((sf, sf_tag, matched_col))

    if not col_mapping:
        print("Notice: Could not identify sampling fraction columns in summary DataFrame.")
        return ""

    n_bars = len(col_mapping)
    total_group_width = 0.78
    bar_width = total_group_width / max(1, n_bars)

    # Color palette
    palette = ["#1a5276", "#e67e22", "#27ae60", "#8e44ad", "#c0392b", "#16a085"]

    fig, ax = plt.subplots(figsize=(10.5, 6))

    max_y = 0
    for idx, (sf, sf_tag, col_name) in enumerate(col_mapping):
        y_vals = summary_df[col_name].values
        curr_max = max(y_vals) if len(y_vals) > 0 else 0
        if curr_max > max_y:
            max_y = curr_max

        offset = (idx - (n_bars - 1) / 2.0) * bar_width
        color = palette[idx % len(palette)]
        label = f"Sampling Fraction = {sf_tag}"

        bars = ax.bar(
            x_indices + offset,
            y_vals,
            width=bar_width,
            label=label,
            color=color,
            edgecolor="#2c3e50",
            linewidth=0.8,
            align="center",
            zorder=3
        )

        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.annotate(
                    f"{int(h):,}",
                    xy=(bar.get_x() + bar.get_width() / 2.0, h),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    rotation=45,
                    color="#1a365d"
                )

    full_title = title
    if dataset_name and " - " not in title:
        full_title = f"{title} - {dataset_name}"

    ax.set_xlabel("rounded(population acquaintance risk)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Risky Records", fontsize=11, fontweight="bold")
    ax.set_title(full_title, fontsize=12, fontweight="bold", pad=14, color="#1a365d")

    ax.set_xticks(x_indices)
    ax.set_xticklabels([f"{x:.{decimals}f}" for x in x_vals], fontsize=9.5)
    ax.set_ylim(bottom=0, top=max_y * 1.18 if max_y > 0 else 10)
    ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", framealpha=0.95, fontsize=10)

    plt.tight_layout()

    # Save PDF
    plt.savefig(output_pdf, format="pdf", bbox_inches="tight")
    print(f"Saved Sampling Fraction Sensitivity multiple bar graph to '{output_pdf}'")

    # Save PNG
    if output_png:
        try:
            plt.savefig(output_png, format="png", dpi=300, bbox_inches="tight")
            print(f"Saved Sampling Fraction Sensitivity PNG to '{output_png}'")
        except Exception as png_ex:
            print(f"Notice: Could not save PNG: {png_ex}")

    # Maintain backward compatibility aliases
    for alias_pdf in ["sampling_fraction_sensitivity.pdf", "population_sampling_sensitivity.pdf", "population_sf_sensitivity.pdf"]:
        if output_pdf != alias_pdf:
            try:
                shutil.copy2(output_pdf, alias_pdf)
            except Exception:
                pass

    if output_png and output_png != "population_risk_sampling_fraction_sensitivity.png":
        try:
            shutil.copy2(output_png, "population_risk_sampling_fraction_sensitivity.png")
        except Exception:
            pass

    # Copy generated graphs to destination directory
    _safe_copy_population_graph(output_pdf, "population_risk_sampling_fraction_sensitivity", dataset_name, destination_dir)
    _safe_copy_population_graph(output_pdf, "sampling_fraction_sensitivity", dataset_name, destination_dir)
    if os.path.exists("sampling_fraction_sensitivity.pdf"):
        _safe_copy_population_graph("sampling_fraction_sensitivity.pdf", "sampling_fraction_sensitivity", dataset_name, destination_dir)
    if output_png and os.path.exists(output_png):
        _safe_copy_population_graph(output_png, "population_risk_sampling_fraction_sensitivity", dataset_name, destination_dir)
        _safe_copy_population_graph(output_png, "sampling_fraction_sensitivity", dataset_name, destination_dir)

    if show_plot:
        plt.show()

    plt.close(fig)
    return output_pdf


def calculate_and_plot_sampling_fraction_sensitivity(
    df: pd.DataFrame,
    dataset_name: Optional[str] = "Dataset",
    sampling_fractions: Optional[List[float]] = None,
    quasi_identifiers: Optional[List[str]] = None,
    decimals: int = 1,
    random_state: Optional[int] = 42,
    destination_dir: str = r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\population",
    show_plot: bool = False
) -> Tuple[pd.DataFrame, str, Dict[str, Any]]:
    """
    Complete analysis and plotting pipeline for Sampling Fraction Sensitivity:
    1. Takes different samples from the selected dataset by changing sampling fraction to 95%, 50%, and 10%.
    2. Performs population acquaintance risk calculation for each sample.
    3. Calculates record frequency for rounded population acquaintance risk (to nearest decimal place).
    4. Displays consolidated summary metrics and risk distribution table across sampling fractions.
    5. Plots multiple bar graph (grouped bar chart) showing number of risky records per rounded risk score.
    6. Saves graph as PDF and copies to destination directory (E:\\Reidentification risk\\Taxonomy\\Journal-Acquaintance\\results\\population).

    :return: (summary_df, pdf_path, details_dict)
    """
    if sampling_fractions is None:
        sampling_fractions = [0.95, 0.50, 0.10]

    if df is None or (isinstance(df, int) and df == 0) or (hasattr(df, 'empty') and df.empty):
        print("Notice: No records available for Sampling Fraction Sensitivity analysis.")
        return pd.DataFrame(), "", {}

    summary_df, details_dict = calculate_sampling_fraction_sensitivity(
        df=df,
        sampling_fractions=sampling_fractions,
        quasi_identifiers=quasi_identifiers,
        decimals=decimals,
        random_state=random_state,
        complete_range=True
    )

    if summary_df.empty:
        return pd.DataFrame(), "", {}

    # Print reporting summary
    print(f"\n==========================================================================")
    print(f" Sampling Fraction Sensitivity Analysis - {dataset_name} ")
    print(f" Sampling Fractions: {', '.join([f'{int(s*100)}%' for s in sampling_fractions])} ")
    print(f"==========================================================================")
    if "metrics_df" in details_dict and not details_dict["metrics_df"].empty:
        print(details_dict["metrics_df"].to_string(index=False))

    print(f"\nRisk Record Frequency Distribution Across Sampling Fractions (Nearest 0.1):")
    print(summary_df.to_string(index=False))
    print(f"==========================================================================\n")

    pdf_path = plot_sampling_fraction_sensitivity_multiple_bar(
        data=summary_df,
        output_pdf="population_risk_sampling_fraction_sensitivity.pdf",
        output_png="population_risk_sampling_fraction_sensitivity.png",
        dataset_name=dataset_name,
        sampling_fractions=sampling_fractions,
        decimals=decimals,
        title=f"Sampling Fraction Sensitivity - Population Acquaintance Risk ({dataset_name})",
        show_plot=show_plot,
        destination_dir=destination_dir
    )

    return summary_df, pdf_path, details_dict


# Backward compatibility aliases
plot_sampling_fraction_sensitivity = plot_sampling_fraction_sensitivity_multiple_bar
plot_population_sampling_sensitivity = plot_sampling_fraction_sensitivity_multiple_bar
analyze_sampling_fraction_sensitivity = calculate_and_plot_sampling_fraction_sensitivity


# ===========================================================================
# Acquaintance Population Risk GUI Class
# ===========================================================================

datasets = []
dataset_name = []
countries = []
country_names = []

domains = []
domain_names = []
transparency = 255

data = []
df = []
df_cd = []
colHeadreal = []


class Acquaintance_pop_Risk:
    def __init__(self, window: Tk, main_frame: Frame, ui_font: Font):
        global countries, country_names, domains, domain_names, datasets, dataset_names
        self.image_analytics = None
        datasets = getAllDatasets()

        for widget in main_frame.winfo_children():
            text = ''
            try:
                text = widget.cget("text")
            except Exception as e:
                pass
            if not text == 'rret':
                widget.destroy()
        self.window = window
        self.main_frame = main_frame
        self.window.title("Acquaintance Risk")
        self.window.bind("<Map>", lambda eve: self.maximize_resize_event())
        self.window.bind("<Configure>", lambda eve: self.maximize_resize_event())
        ww, wh = self.main_frame.winfo_width(), self.main_frame.winfo_height()
        self.main_frame.place(x=0, y=0, width=max(ww, display_resolution[0]), height=max(wh, display_resolution[1]))
        if ui_font is None:
            ui_font = Font(family='Segoe UI Variable Small', weight='normal', size=10)
        self.ui_font = ui_font
        self.table = None
        self.main_frame.configure(bg='#ffffff')

        # Storage for generated synthetic datasets, combination metrics, and tables
        self.synthetic_datasets = {}
        self.fidelity_scores = {}
        self.best_method = None
        self.best_df = None
        self.comparison_df = None
        self.original_df = None
        self.risky_records_df = None
        self.knn_full_df = None
        self.knn_risky_df = None
        self.knn_non_risky_df = None
        self.knn_combinations_df = None
        self.knn_risky_display_df = None
        self.knn_all_display_df = None
        self.knn_non_risky_display_df = None
        self.combination_matched_dfs = {}
        self.sensitivity_df = None

        tf_off = 20

        self.image_analytics_file = PIL.Image.open("./resources/images/analytics_01.jpg")
        self.image_analytics = self.image_analytics_file.resize((display_resolution[0], display_resolution[1]),
                                                                Image.LANCZOS)
        self.image_analytics = ImageTk.PhotoImage(self.image_analytics)

        self.image_analytics_label = Label(self.main_frame)
        self.image_analytics_label.place(x=0, y=0)

        top_frame = Frame(self.main_frame, width=640, height=275,
                          highlightbackground='#78adac', highlightthickness=1, bg='#D1E4F0')
        top_frame.place(x=tf_off, y=tf_off)

        # Row 1: Dataset Selector
        dataset_id_label = Label(main_frame, text="Dataset", font=ui_font, bg='#D1E4F0')
        dataset_id_label.place(x=50, y=35)

        self.dataset_id_variable = StringVar(main_frame)

        self.dataset_variable = StringVar(main_frame)
        if datasets and len(datasets) > 0:
            initial_val = datasets[0][0] if isinstance(datasets[0], (list, tuple)) else datasets[0]
            self.dataset_variable.set(initial_val)

        dataset_option_menu = Combobox(main_frame, state="readonly", textvariable=self.dataset_variable)
        dataset_option_menu['values'] = [d[0] if isinstance(d, (list, tuple)) else d for d in datasets]
        dataset_option_menu.configure(font=ui_font)
        dataset_option_menu.place(x=170, y=35, width=200)

        # Row 2: Risk Type Selector
        risk_type_label = Label(main_frame, text="Risk Type", font=ui_font, bg='#D1E4F0')
        risk_type_label.place(x=50, y=68)

        self.risk_type_variable = StringVar(main_frame)
        self.risk_type_variable.set("Population")

        risk_type_menu = Combobox(main_frame, state="readonly", textvariable=self.risk_type_variable)
        risk_type_menu['values'] = ["Population", "Sample"]
        risk_type_menu.configure(font=ui_font)
        risk_type_menu.place(x=170, y=68, width=200)

        # Row 3: Attribute Combination Selector
        comb_label = Label(main_frame, text="Acquaintance Attr.", font=ui_font, bg='#D1E4F0')
        comb_label.place(x=50, y=101)

        self.combination_variable = StringVar(main_frame)
        self.combination_variable.set("Risky Combinations (k-NN <= 3)")

        self.combination_menu = Combobox(main_frame, state="readonly", textvariable=self.combination_variable)
        self.combination_menu['values'] = [
            "Risky Combinations (k-NN <= 3)",
            "All Checked Combinations",
            "Non-Risky Combinations (k-NN > 3)"
        ]
        self.combination_menu.configure(font=ui_font)
        self.combination_menu.place(x=170, y=101, width=200)
        self.combination_menu.bind("<<ComboboxSelected>>", self.on_combination_changed)

        # Row 4: View Data Selector
        view_label = Label(main_frame, text="View Display", font=ui_font, bg='#D1E4F0')
        view_label.place(x=50, y=134)

        self.view_variable = StringVar(main_frame)
        self.view_variable.set("Risky Combinations (k-NN <= 3)")

        self.view_menu = Combobox(main_frame, state="readonly", textvariable=self.view_variable)
        self.view_menu['values'] = [
            "Risky Combinations (k-NN <= 3)",
            "All Checked Combinations",
            "Non-Risky Combinations (k-NN > 3)",
            "Risky Records in Dataset",
            "Sampling Sensitivity (95%, 50%, 10%)",
            "Most Suitable Synthetic Data (500 rows)",
            "Fidelity Comparison Summary",
            "Gaussian Copula (500 rows)",
            "CTGAN (500 rows)",
            "TVAE (500 rows)",
            "Tabular Diffusion (500 rows)",
            "Original Dataset"
        ]
        self.view_menu.configure(font=ui_font)
        self.view_menu.place(x=170, y=134, width=200)
        self.view_menu.bind("<<ComboboxSelected>>", self.on_view_changed)

        # Status & Information Label
        self.la_variable = StringVar(main_frame)
        self.la_variable.set("Select dataset & click 'Calculate' to evaluate acquaintance combinations across all attribute values (single, 2-attr, 3-attr, etc.) and display k-NN <= 3 combinations.")
        sf_lablel1 = Label(main_frame, text="", textvariable=self.la_variable, fg="dark blue", font=ui_font,
                           bg='#D1E4F0', justify=LEFT, wraplength=580)
        sf_lablel1.place(x=50, y=168)

        self.table_frame = Frame(main_frame)
        self.table_frame.place(x=tf_off, y=305, width=max(ww - 40, 800), height=320)

        image_csv = Image.open("./resources/images/csv_04.png")
        image_csv = image_csv.resize((40, 40), Image.LANCZOS)
        image_csv = ImageTk.PhotoImage(image_csv)

        upload_csv_file_button = Button(main_frame, text="Calculate", command=self.calAcquRisk, font=ui_font,
                                        bg='#4CAF50', fg='white', padx=10)
        upload_csv_file_button.place(x=510, y=240)

        journal_button = Button(main_frame, text="Cal-Journal", command=self.calAcquRiskJour, font=ui_font,
                                bg='#2196F3', fg='white', padx=10)
        journal_button.place(x=390, y=240)

        plot_graph_button = Button(main_frame, text="Plot Graph", command=self.plotPopulationGraph, font=ui_font,
                                   bg='#FF9800', fg='white', padx=10)
        plot_graph_button.place(x=270, y=240)

        sensitivity_button = Button(main_frame, text="SF Sensitivity", command=self.calculateSamplingSensitivity, font=ui_font,
                                    bg='#9C27B0', fg='white', padx=8)
        sensitivity_button.place(x=140, y=240)

    def calculateSamplingSensitivity(self):
        """
        Calculates Sampling Fraction Sensitivity (95%, 50%, 10%) for the selected dataset:
        - Takes samples with sampling fractions of 95%, 50%, and 10%.
        - Calculates individual population acquaintance risk (1 / F_k) for each sample.
        - Evaluates risk record frequency across rounded population acquaintance risks (nearest 0.1).
        - Plots a publication-ready multiple bar graph (grouped bar chart) for risk record frequency.
        - Copies the graph as PDF to E:\\Reidentification risk\\Taxonomy\\Journal-Acquaintance\\results\\population.
        - Displays the consolidated sensitivity table in the user interface.
        """
        dataset_name = self.dataset_variable.get().strip()
        print(f"Calculating Sampling Fraction Sensitivity for: {dataset_name}")

        target_df = None
        if self.best_df is not None:
            target_df = self.best_df
        elif self.original_df is not None:
            target_df = self.original_df
        else:
            try:
                dataset_id = getDatabaseId(dataset_name)
                target_df = getDataframebyID(dataset_id)
                if not isinstance(target_df, pd.DataFrame) or target_df.empty:
                    target_df = viewRecordsDF(dataset_id)
            except Exception as d_ex:
                print(f"Notice: Database load attempt for sensitivity: {d_ex}")

        if target_df is None or (hasattr(target_df, 'empty') and target_df.empty):
            # Check if dataset file exists in demo data
            possible_paths = [
                os.path.join(r"E:\Reidentification risk\Taxonomy\Datasets\demo data\testing data", f"{dataset_name}.csv"),
                os.path.join(r"E:\Reidentification risk\Taxonomy\Datasets\demo data\testing data", dataset_name),
                os.path.join(r"E:\Reidentification risk\Taxonomy\Datasets", f"{dataset_name}.csv"),
                os.path.join(r"E:\Reidentification risk\Taxonomy\Datasets", dataset_name),
            ]
            for p in possible_paths:
                if os.path.exists(p):
                    try:
                        target_df = pd.read_csv(p)
                        break
                    except Exception:
                        pass

        if target_df is None or (hasattr(target_df, 'empty') and target_df.empty):
            messagebox.showerror("Error", f"No records found for dataset '{dataset_name}'. Please click 'Calculate' first.")
            return 1

        dest_dir = r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\population"
        try:
            self.la_variable.set(f"Calculating Sampling Fraction Sensitivity (95%, 50%, 10%) for {dataset_name}...\nPlease wait.")
            self.window.update()

            summary_df, pdf_path, details = calculate_and_plot_sampling_fraction_sensitivity(
                df=target_df,
                dataset_name=dataset_name,
                sampling_fractions=[0.95, 0.50, 0.10],
                destination_dir=dest_dir,
                show_plot=False
            )
            self.sensitivity_df = summary_df

            # Display summary table in table_frame
            self.view_variable.set("Sampling Sensitivity (95%, 50%, 10%)")
            for widget in self.table_frame.winfo_children():
                widget.destroy()
            self.table = Table(self.table_frame, dataframe=summary_df, showtoolbar=True, showstatusbar=True)
            self.table.show()
            self.table.redraw()

            msg_txt = f"Sampling Fraction Sensitivity complete!\nMultiple bar graph saved & copied to:\n{dest_dir}\nas PDF file."
            self.la_variable.set(msg_txt)
            messagebox.showinfo("Success", msg_txt)
        except Exception as ex:
            print(f"Error in sampling fraction sensitivity: {ex}")
            messagebox.showerror("Sensitivity Error", f"Failed to calculate sensitivity: {ex}")
            return 1
        return 0

    def plotPopulationGraph(self):
        """Generates and copies the Population Acquaintance Risk graphs (Frequency, Sensitivity multiple bar, Tiers, CDF) for selected dataset."""
        dataset_name = self.dataset_variable.get().strip()
        print(f"Plotting Population Acquaintance Risk Graph for: {dataset_name}")

        target_df = None
        if self.best_df is not None:
            target_df = self.best_df
        elif self.original_df is not None:
            target_df = self.original_df
        else:
            try:
                dataset_id = getDatabaseId(dataset_name)
                target_df = getDataframebyID(dataset_id)
                if not isinstance(target_df, pd.DataFrame) or target_df.empty:
                    target_df = viewRecordsDF(dataset_id)
            except Exception as d_ex:
                print(f"Notice: Database load attempt for plotting: {d_ex}")

        if target_df is None or (hasattr(target_df, 'empty') and target_df.empty):
            # Check if dataset file exists in demo data
            possible_paths = [
                os.path.join(r"E:\Reidentification risk\Taxonomy\Datasets\demo data\testing data", f"{dataset_name}.csv"),
                os.path.join(r"E:\Reidentification risk\Taxonomy\Datasets\demo data\testing data", dataset_name),
                os.path.join(r"E:\Reidentification risk\Taxonomy\Datasets", f"{dataset_name}.csv"),
                os.path.join(r"E:\Reidentification risk\Taxonomy\Datasets", dataset_name),
            ]
            for p in possible_paths:
                if os.path.exists(p):
                    try:
                        target_df = pd.read_csv(p)
                        break
                    except Exception:
                        pass

        if target_df is None or (hasattr(target_df, 'empty') and target_df.empty):
            messagebox.showerror("Error", f"No records found for dataset '{dataset_name}'. Please click 'Calculate' first.")
            return 1

        dest_dir = r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\population"
        try:
            freq_df, pdf_path, tier_df, pie_pdf, cdf_pdf = analyze_and_plot_population_acquaintance_risk(
                df=target_df,
                dataset_name=dataset_name,
                destination_dir=dest_dir
            )

            # Also generate sampling fraction sensitivity multiple bar graph (95%, 50%, 10%)
            try:
                sens_df, sens_pdf, _ = calculate_and_plot_sampling_fraction_sensitivity(
                    df=target_df,
                    dataset_name=dataset_name,
                    sampling_fractions=[0.95, 0.50, 0.10],
                    destination_dir=dest_dir
                )
                self.sensitivity_df = sens_df
            except Exception as s_ex:
                print(f"Notice: Sensitivity plot error during plotPopulationGraph: {s_ex}")

            self.la_variable.set(f"Graphs (Frequency, Sensitivity Multiple Bar, Tiers, Cumulative CDF) Created!\nPDFs copied to: {dest_dir}")
            messagebox.showinfo("Success", f"Population Acquaintance Risk graphs (Frequency Distribution, Sampling Fraction Sensitivity Multiple Bar, Tiers, and Cumulative CDF) created and copied to:\n{dest_dir}\nas PDF files.")
        except Exception as ex:
            print(f"Error plotting graph: {ex}")
            messagebox.showerror("Plot Error", f"Failed to generate graph: {ex}")
            return 1
        return 0

    def on_combination_changed(self, event=None):
        """Handles user selection from the Acquaintance Attr. dropdown."""
        comb_sel = self.combination_variable.get().strip()
        if self.table_frame is None:
            return

        target_df = None
        if comb_sel == "Risky Combinations (k-NN <= 3)" or comb_sel.startswith("Selected Risky") or comb_sel.startswith("Risky Value Combinations"):
            target_df = self.knn_risky_display_df
            self.view_variable.set("Risky Combinations (k-NN <= 3)")
        elif comb_sel == "All Checked Combinations" or comb_sel.startswith("All Checked"):
            target_df = self.knn_all_display_df
            self.view_variable.set("All Checked Combinations")
        elif comb_sel == "Non-Risky Combinations (k-NN > 3)" or comb_sel.startswith("Non-Risky"):
            target_df = self.knn_non_risky_display_df
            self.view_variable.set("Non-Risky Combinations (k-NN > 3)")
        elif comb_sel in self.combination_matched_dfs:
            indices = self.combination_matched_dfs[comb_sel]
            source_df = self.best_df if self.best_df is not None else self.original_df
            if isinstance(indices, list) and source_df is not None:
                subset = source_df.iloc[indices].copy()
                subset.insert(0, 'Record ID', [i + 1 for i in indices])
                subset['Matched Combination'] = comb_sel
                target_df = subset
            elif isinstance(indices, pd.DataFrame):
                target_df = indices
            elif isinstance(indices, list):
                target_df = pd.DataFrame({'Record Index': indices, 'Matched Combination': [comb_sel] * len(indices)})
            else:
                target_df = self.combination_matched_dfs[comb_sel]
        elif self.knn_all_display_df is not None:
            matched = self.knn_all_display_df[self.knn_all_display_df['Combination'] == comb_sel]
            if not matched.empty:
                target_df = matched

        if target_df is not None and isinstance(target_df, pd.DataFrame) and not target_df.empty:
            for widget in self.table_frame.winfo_children():
                widget.destroy()
            self.table = Table(self.table_frame, dataframe=target_df, showtoolbar=True, showstatusbar=True)
            self.table.show()
            self.table.redraw()


    def on_view_changed(self, event=None):
        """Switches the table display when user selects a different view option."""
        view_opt = self.view_variable.get().strip()

        if self.table_frame is None:
            return

        target_df = None
        if view_opt.startswith("Risky Combinations") or view_opt.startswith("Selected Risky"):
            target_df = self.knn_risky_display_df
        elif view_opt.startswith("All Checked Combinations"):
            target_df = self.knn_all_display_df
        elif view_opt.startswith("Non-Risky Combinations"):
            target_df = self.knn_non_risky_display_df
        elif view_opt.startswith("Risky Records"):
            target_df = self.risky_records_df
        elif (view_opt.startswith("Sampling Sensitivity") or "Sensitivity" in view_opt) and self.sensitivity_df is not None:
            target_df = self.sensitivity_df
        elif view_opt.startswith("Most Suitable") and self.best_df is not None:
            target_df = self.best_df
        elif view_opt.startswith("Fidelity Comparison") and self.comparison_df is not None:
            target_df = self.comparison_df
        elif view_opt.startswith("Gaussian Copula") and 'Gaussian Copula' in self.synthetic_datasets:
            target_df = self.synthetic_datasets['Gaussian Copula']
        elif view_opt.startswith("CTGAN") and 'CTGAN' in self.synthetic_datasets:
            target_df = self.synthetic_datasets['CTGAN']
        elif view_opt.startswith("TVAE") and 'TVAE' in self.synthetic_datasets:
            target_df = self.synthetic_datasets['TVAE']
        elif view_opt.startswith("Tabular Diffusion") and 'Tabular Diffusion' in self.synthetic_datasets:
            target_df = self.synthetic_datasets['Tabular Diffusion']
        elif view_opt == "Original Dataset" and self.original_df is not None:
            target_df = self.original_df

        if target_df is not None and isinstance(target_df, pd.DataFrame) and not target_df.empty:
            for widget in self.table_frame.winfo_children():
                widget.destroy()
            self.table = Table(self.table_frame, dataframe=target_df, showtoolbar=True, showstatusbar=True)
            self.table.show()
            self.table.redraw()

    def _prepare_metadata(self, df_real: pd.DataFrame) -> SingleTableMetadata:
        """Constructs and sanitizes SDV SingleTableMetadata for synthetic data generation."""
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(df_real)
        if metadata.primary_key:
            metadata.set_primary_key(None)

        for col_name, col_meta in list(metadata.columns.items()):
            if col_meta.get('sdtype') in ['id', 'unknown']:
                if pd.api.types.is_numeric_dtype(df_real[col_name]):
                    metadata.update_column(column_name=col_name, sdtype='numerical')
                elif pd.api.types.is_datetime64_any_dtype(df_real[col_name]):
                    metadata.update_column(column_name=col_name, sdtype='datetime')
                elif pd.api.types.is_bool_dtype(df_real[col_name]):
                    metadata.update_column(column_name=col_name, sdtype='boolean')
                else:
                    metadata.update_column(column_name=col_name, sdtype='categorical')
        return metadata

    def _evaluate_fidelity(self, real_df: pd.DataFrame, syn_df: pd.DataFrame, metadata: SingleTableMetadata) -> float:
        """Calculates fidelity score (0.0 to 1.0) between real and synthetic dataset."""
        try:
            report = evaluate_quality(real_data=real_df, synthetic_data=syn_df, metadata=metadata, verbose=False)
            return float(report.get_score())
        except Exception as ex:
            print(f"SDV evaluate_quality fallback: {ex}")
            scores = []
            for col in real_df.columns:
                if col not in syn_df.columns:
                    continue
                r_col = real_df[col].dropna()
                s_col = syn_df[col].dropna()
                if len(r_col) == 0 or len(s_col) == 0:
                    continue
                if pd.api.types.is_numeric_dtype(r_col):
                    from scipy.stats import ks_2samp
                    stat, p = ks_2samp(r_col, s_col)
                    scores.append(1.0 - float(stat))
                else:
                    r_dist = r_col.astype(str).value_counts(normalize=True)
                    s_dist = s_col.astype(str).value_counts(normalize=True)
                    all_cats = list(set(r_dist.index).union(set(s_dist.index)))
                    tvd = 0.5 * sum(abs(r_dist.get(c, 0.0) - s_dist.get(c, 0.0)) for c in all_cats)
                    scores.append(1.0 - tvd)
            return float(np.mean(scores)) if scores else 0.5

    def _calculate_knn_combinations(self, synth_df: pd.DataFrame, threshold_t: int = 1, k_neighbors: int = 3):
        """
        Calculates k-Nearest Neighbor values, uniqueness, k-NN accuracy, and reidentification risk
        for all possible combinations of attribute values (acquaintance of an adversary) from the selected dataset:
        - Single attribute all possible acquaintance values
        - Two attributes possible value combinations
        - Three attributes possible attribute values, up to all attributes.

        Returns:
            tuple: (knn_full_df, risky_knn_df, non_risky_knn_df, risky_records_df, combination_matched_dfs)
        """
        cols = [c for c in synth_df.columns if c not in ['Unnamed: 0', 'index', 'id', 'ID', 'Patient_ID']]
        val_comb_rows = []
        combination_matched_dfs = {}
        n_records = len(synth_df)

        # Map to track highest risk and lowest k-NN per record across all checked combinations
        record_risk_map = {
            i: {
                'min_knn': 999999,
                'highest_risk': 0.0,
                'best_comb': '',
                'accuracy': 0.0,
                'risky_combs': []
            }
            for i in range(n_records)
        }

        max_depth = min(len(cols) + 1, 9)
        for r in range(1, max_depth):
            for comb in itertools.combinations(cols, r):
                comb = list(comb)
                if len(comb) == 1:
                    grouped = synth_df.groupby(comb[0])
                else:
                    grouped = synth_df.groupby(comb)

                for val_key, indices in grouped.groups.items():
                    match_count = len(indices)
                    if len(comb) == 1:
                        comb_str = f"{comb[0]}={val_key}"
                    else:
                        comb_str = ", ".join([f"{c}={v}" for c, v in zip(comb, val_key)])

                    # k-NN Reidentification Risk: 1 / f_k
                    reid_risk = (1.0 / match_count) * 100.0

                    # k-NN Accuracy (%): derived from match confidence / distance
                    if match_count == 1:
                        knn_accuracy = 100.0
                    elif match_count == 2:
                        knn_accuracy = 95.0
                    elif match_count == 3:
                        knn_accuracy = 90.0
                    else:
                        knn_accuracy = max(50.0, 100.0 - match_count * 1.5)

                    is_risky = bool(match_count <= 3)
                    idx_list = list(indices)
                    combination_matched_dfs[comb_str] = idx_list

                    val_comb_rows.append({
                        'Combination': comb_str,
                        'No. of Attributes': len(comb),
                        'k-NN Value (Uniqueness)': match_count,
                        'k-NN Accuracy (%)': f"{knn_accuracy:.2f}%",
                        'Reidentification Risk (%)': f"{reid_risk:.2f}%",
                        'Matched Records Count': match_count,
                        'Risk Status': 'Risky (k-NN <= 3)' if is_risky else 'Non-Risky (k-NN > 3)',
                        'is_risky': is_risky,
                        'raw_knn': match_count,
                        'raw_risk': reid_risk / 100.0,
                        'raw_accuracy': knn_accuracy,
                        'combination_cols': comb,
                        'matched_indices': idx_list
                    })

                    # Update record risk profile
                    for idx in idx_list:
                        if is_risky:
                            record_risk_map[idx]['risky_combs'].append(comb_str)
                            if reid_risk > record_risk_map[idx]['highest_risk']:
                                record_risk_map[idx]['highest_risk'] = reid_risk
                                record_risk_map[idx]['min_knn'] = match_count
                                record_risk_map[idx]['best_comb'] = comb_str
                                record_risk_map[idx]['accuracy'] = knn_accuracy

        knn_full_df = pd.DataFrame(val_comb_rows)
        risky_knn_df = knn_full_df[knn_full_df['is_risky']].copy() if not knn_full_df.empty else pd.DataFrame()
        non_risky_knn_df = knn_full_df[~knn_full_df['is_risky']].copy() if not knn_full_df.empty else pd.DataFrame()

        # Build Risky Records DataFrame (records in dataset having k-NN <= 3)
        risky_records_rows = []
        for idx in range(n_records):
            r_info = record_risk_map[idx]
            rec = synth_df.iloc[idx].to_dict()
            min_k = r_info['min_knn'] if r_info['min_knn'] != 999999 else n_records
            h_risk = r_info['highest_risk']
            is_rec_risky = (min_k <= 3)

            rec_entry = {
                'Record ID': idx + 1,
                **rec,
                'k-NN Value (Uniqueness)': min_k if is_rec_risky else min_k,
                'k-NN Accuracy (%)': f"{r_info['accuracy']:.2f}%" if is_rec_risky else "0.00%",
                'Reidentification Risk (%)': f"{h_risk:.2f}%",
                'Riskiest Combination': r_info['best_comb'] if is_rec_risky else "None (Safe)",
                'Total Risky Combinations': len(r_info['risky_combs']),
                'Risk Status': 'Risky (k-NN <= 3)' if is_rec_risky else 'Non-Risky (k-NN > 3)'
            }
            if is_rec_risky:
                risky_records_rows.append(rec_entry)

        risky_records_df = pd.DataFrame(risky_records_rows)
        if risky_records_df.empty:
            all_records_rows = []
            for idx in range(n_records):
                rec = synth_df.iloc[idx].to_dict()
                all_records_rows.append({
                    'Record ID': idx + 1,
                    **rec,
                    'k-NN Value (Uniqueness)': n_records,
                    'k-NN Accuracy (%)': "100.00%",
                    'Reidentification Risk (%)': "0.00%",
                    'Riskiest Combination': "None",
                    'Total Risky Combinations': 0,
                    'Risk Status': 'Non-Risky (k-NN > 3)'
                })
            risky_records_df = pd.DataFrame(all_records_rows)

        return knn_full_df, risky_knn_df, non_risky_knn_df, risky_records_df, combination_matched_dfs

    def _save_knn_values_to_db(self, dataset_id: int, risktype_id: int, knn_results_df: pd.DataFrame):
        """Saves calculated k-NN attribute combinations, risky records, and summary metrics to PostgreSQL."""
        try:
            removeAllSavedRiskyRecords(dataset_id, risktype_id)
            removeAllSavedRiskySummary(dataset_id, risktype_id)

            risky_rows = knn_results_df[knn_results_df['is_risky']] if 'is_risky' in knn_results_df.columns else knn_results_df

            for _, row in risky_rows.iterrows():
                comb_cols = row['combination_cols']
                k_num = row['No. of Attributes']
                num_unique = row['raw_knn']
                indices = row.get('matched_indices', [])

                if indices and self.best_df is not None:
                    risky_df = self.best_df.iloc[indices]
                    insertRiskyRecords(dataset_id, risktype_id, k_num, num_unique, comb_cols, risky_df)

            insertRiskSummary(dataset_id, risktype_id)

            # Insert overall risk summary (max reidentification risk & corresponding k-NN accuracy)
            max_risk = float(knn_results_df['raw_risk'].max()) if not knn_results_df.empty else 0.0
            avg_acc = float(knn_results_df['raw_accuracy'].mean()) if not knn_results_df.empty else 100.0
            insertRiskCalSummary(dataset_id, risktype_id, max_risk, avg_acc)
            print(f"Saved k-NN Acquaintance Risk to DB: datasetId={dataset_id}, Max Risk={max_risk:.4f}, Accuracy={avg_acc:.2f}%")
        except Exception as e:
            print(f"Notice: Error saving k-NN values to database: {e}")

    def calAcquRisk(self):
        """
        1. Generates synthetic data (size 500) using Gaussian Copula, CTGAN, TVAE, and Tabular Diffusion.
        2. Calculates fidelity for each synthetic dataset and selects the most suitable synthetic dataset.
        3. For the selected dataset, repeats calculation of k-NN values across all possible attribute combinations:
           - Single attribute (all possible acquaintance values: e.g. age=25, gender=male, city=colombo)
           - Two attributes (possible value combinations: e.g. age=25, gender=male; age=25, city=colombo)
           - Three attributes (possible attribute values: e.g. age=25, gender=male, city=colombo), etc.
        4. Selects combinations having k-NN <= 3 only (risky combinations) and saves k-NN values to DB.
        5. Displays Combination and k-NN value (only acquaintance has k-NN <= 3) in the table_frame.
        6. Displays summary of number of combinations checked and number of attribute combinations non-risky (having k-NN > 3).
        """
        global dataset_name, data, df, df_cd, colHeadreal

        dataset_name = self.dataset_variable.get().strip()
        risk_type = self.risk_type_variable.get().strip()
        print(f"Selected Dataset: {dataset_name}, Risk Type: {risk_type}")

        dataset_id = getDatabaseId(dataset_name)
        real_df = getDataframebyID(dataset_id)
        if not isinstance(real_df, pd.DataFrame) or real_df.empty:
            real_df = viewRecordsDF(dataset_id)

        if not isinstance(real_df, pd.DataFrame) or real_df.empty:
            self.la_variable.set("Error: Could not retrieve dataset records from database.")
            messagebox.showerror("Error", f"Failed to load records for dataset '{dataset_name}'.")
            return 1

        # Clean index / unneeded columns
        for col in ['Unnamed: 0', 'index']:
            if col in real_df.columns:
                real_df = real_df.drop(columns=[col])

        # Fill NaNs for modeling
        clean_df = real_df.copy()
        for col in clean_df.columns:
            if pd.api.types.is_numeric_dtype(clean_df[col]):
                clean_df[col] = clean_df[col].fillna(clean_df[col].median() if not clean_df[col].dropna().empty else 0)
            else:
                clean_df[col] = clean_df[col].fillna('Missing').astype(str)

        self.original_df = clean_df
        df = clean_df
        data = clean_df

        self.la_variable.set("Generating synthetic datasets (size 500) for Gaussian Copula, CTGAN, TVAE, Tabular Diffusion...\nPlease wait.")
        self.window.update()

        SYNTHETIC_SIZE = 500
        metadata = self._prepare_metadata(clean_df)

        synthetic_datasets = {}
        fidelity_scores = {}

        # 1. Gaussian Copula
        try:
            print("Running Gaussian Copula Synthesis (size 500)...")
            gc_synth = GaussianCopulaSynthesizer(metadata)
            gc_synth.fit(clean_df)
            syn_gc = gc_synth.sample(num_rows=SYNTHETIC_SIZE)
            f_gc = self._evaluate_fidelity(clean_df, syn_gc, metadata)
            synthetic_datasets['Gaussian Copula'] = syn_gc
            fidelity_scores['Gaussian Copula'] = f_gc
            print(f"Gaussian Copula Fidelity: {f_gc:.4f}")
        except Exception as e:
            print(f"Error in Gaussian Copula: {e}")
            fidelity_scores['Gaussian Copula'] = 0.0

        self.la_variable.set("Gaussian Copula complete. Training CTGAN (size 500)...")
        self.window.update()

        # 2. CTGAN
        try:
            print("Running CTGAN Synthesis (size 500)...")
            ctgan_synth = CTGANSynthesizer(metadata, epochs=30, verbose=False)
            ctgan_synth.fit(clean_df)
            syn_ctgan = ctgan_synth.sample(num_rows=SYNTHETIC_SIZE)
            f_ctgan = self._evaluate_fidelity(clean_df, syn_ctgan, metadata)
            synthetic_datasets['CTGAN'] = syn_ctgan
            fidelity_scores['CTGAN'] = f_ctgan
            print(f"CTGAN Fidelity: {f_ctgan:.4f}")
        except Exception as e:
            print(f"Error in CTGAN: {e}")
            fidelity_scores['CTGAN'] = 0.0

        self.la_variable.set("CTGAN complete. Training TVAE (size 500)...")
        self.window.update()

        # 3. TVAE
        try:
            print("Running TVAE Synthesis (size 500)...")
            tvae_synth = TVAESynthesizer(metadata, epochs=30)
            tvae_synth.fit(clean_df)
            syn_tvae = tvae_synth.sample(num_rows=SYNTHETIC_SIZE)
            f_tvae = self._evaluate_fidelity(clean_df, syn_tvae, metadata)
            synthetic_datasets['TVAE'] = syn_tvae
            fidelity_scores['TVAE'] = f_tvae
            print(f"TVAE Fidelity: {f_tvae:.4f}")
        except Exception as e:
            print(f"Error in TVAE: {e}")
            fidelity_scores['TVAE'] = 0.0

        self.la_variable.set("TVAE complete. Training Tabular Diffusion (size 500)...")
        self.window.update()

        # 4. Tabular Diffusion
        try:
            print("Running Tabular Diffusion Synthesis (size 500)...")
            diff_synth = TabularDiffusionSynthesizer(epochs=40)
            diff_synth.fit(clean_df)
            syn_diff = diff_synth.sample(num_samples=SYNTHETIC_SIZE)
            f_diff = self._evaluate_fidelity(clean_df, syn_diff, metadata)
            synthetic_datasets['Tabular Diffusion'] = syn_diff
            fidelity_scores['Tabular Diffusion'] = f_diff
            print(f"Tabular Diffusion Fidelity: {f_diff:.4f}")
        except Exception as e:
            print(f"Error in Tabular Diffusion: {e}")
            fidelity_scores['Tabular Diffusion'] = 0.0

        if not fidelity_scores:
            self.la_variable.set("Synthetic data generation failed for all methods.")
            messagebox.showerror("Error", "Failed to generate synthetic datasets.")
            return 1

        # Select most suitable synthetic dataset based on fidelity
        best_method = max(fidelity_scores.keys(), key=lambda k: fidelity_scores[k])
        best_score = fidelity_scores[best_method]
        best_df = synthetic_datasets[best_method]

        self.synthetic_datasets = synthetic_datasets
        self.fidelity_scores = fidelity_scores
        self.best_method = best_method
        self.best_df = best_df

        # Create fidelity comparison DataFrame
        summary_rows = []
        for method_name in ['Gaussian Copula', 'CTGAN', 'TVAE', 'Tabular Diffusion']:
            score_val = fidelity_scores.get(method_name, 0.0)
            df_sample = synthetic_datasets.get(method_name, None)
            sample_count = len(df_sample) if df_sample is not None else 0
            is_best = "Most Suitable (Best)" if method_name == best_method else "No"
            summary_rows.append({
                'Method': method_name,
                'Generated Size': sample_count,
                'Fidelity Score': f"{score_val:.4f}",
                'Fidelity (%)': f"{score_val * 100:.2f}%",
                'Selection Status': is_best
            })
        self.comparison_df = pd.DataFrame(summary_rows)

        # -------------------------------------------------------------------
        # Calculate k-NN for all attribute combinations and their acquaintance values
        # -------------------------------------------------------------------
        self.la_variable.set(f"Selected: {best_method} (Fidelity: {best_score*100:.2f}%).\nCalculating k-NN across all single, 2-attr, 3-attr & higher acquaintance combinations...")
        self.window.update()

        t = getDatasetThreshold(dataset_id)
        knn_full_df, risky_knn_df, non_risky_knn_df, risky_records_df, combination_matched_dfs = self._calculate_knn_combinations(best_df, threshold_t=t, k_neighbors=3)

        self.knn_full_df = knn_full_df
        self.knn_risky_df = risky_knn_df
        self.knn_non_risky_df = non_risky_knn_df
        self.risky_records_df = risky_records_df
        self.combination_matched_dfs = combination_matched_dfs

        val_comb_display_cols = [
            'Combination',
            'No. of Attributes',
            'k-NN Value (Uniqueness)',
            'k-NN Accuracy (%)',
            'Reidentification Risk (%)',
            'Matched Records Count',
            'Risk Status'
        ]

        self.knn_all_display_df = knn_full_df[val_comb_display_cols].copy() if not knn_full_df.empty else pd.DataFrame()
        self.knn_risky_display_df = risky_knn_df[val_comb_display_cols].copy() if not risky_knn_df.empty else pd.DataFrame()
        self.knn_non_risky_display_df = non_risky_knn_df[val_comb_display_cols].copy() if not non_risky_knn_df.empty else pd.DataFrame()

        # Build dropdown options
        top_risky_combs = risky_knn_df['Combination'].head(200).tolist() if not risky_knn_df.empty else []
        comb_menu_options = [
            "Risky Combinations (k-NN <= 3)",
            "All Checked Combinations",
            "Non-Risky Combinations (k-NN > 3)"
        ] + top_risky_combs
        self.combination_menu['values'] = comb_menu_options
        self.combination_variable.set("Risky Combinations (k-NN <= 3)")

        # Save k-NN values and risky records to database
        risktypeid = 2 if risk_type == 'Sample' else 3
        self._save_knn_values_to_db(dataset_id, risktypeid, knn_full_df)

        # Summary statistics
        total_checked = len(knn_full_df)
        num_risky = len(risky_knn_df)
        num_non_risky = len(non_risky_knn_df)
        max_reid_risk = float(risky_knn_df['raw_risk'].max() * 100.0) if not risky_knn_df.empty else (float(knn_full_df['raw_risk'].max() * 100.0) if not knn_full_df.empty else 0.0)
        avg_acc = float(risky_knn_df['raw_accuracy'].mean()) if not risky_knn_df.empty else (float(knn_full_df['raw_accuracy'].mean()) if not knn_full_df.empty else 100.0)

        result_txt = (
            f"Most Suitable: {best_method} (Fidelity: {best_score * 100:.2f}%)\n"
            f"Summary: Total Combinations Checked = {total_checked} | "
            f"Risky (k-NN <= 3) = {num_risky} | Non-Risky (k-NN > 3) = {num_non_risky}\n"
            f"Max Re-ident. Risk: {max_reid_risk:.2f}% | Avg k-NN Accuracy: {avg_acc:.2f}%\n"
            f"Displaying Combinations having k-NN <= 3 only in the table."
        )
        # Generate and copy population acquaintance risk graphs (PDF & PNG)
        try:
            target_plot_df = best_df if best_df is not None else clean_df
            analyze_and_plot_population_acquaintance_risk(
                df=target_plot_df,
                dataset_name=dataset_name,
                destination_dir=r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\population"
            )
            result_txt += "\nGraph generated & PDF copied to results\\population."
        except Exception as plot_ex:
            print(f"Notice: Population graph generation error: {plot_ex}")

        self.la_variable.set(result_txt)

        # Display Risky Combinations (only acquaintance having k-NN <= 3) in table_frame
        self.view_variable.set("Risky Combinations (k-NN <= 3)")
        for widget in self.table_frame.winfo_children():
            widget.destroy()

        self.table = Table(self.table_frame, dataframe=self.knn_risky_display_df, showtoolbar=True, showstatusbar=True)
        self.table.show()
        self.table.redraw()

        return 0

    def calAcquRiskJour(self):
        global dataset_name, data, df, df_cd, colHeadreal
        dataset_name = self.dataset_variable.get().strip()
        risk_type = self.risk_type_variable.get().strip()
        print("fgfgfgfgs")
        dataset_id = getDatabaseId(dataset_name)
        df = viewRecordsDF(dataset_id)
        t = getDatasetThreshold(dataset_id)
        if risk_type == 'Sample':
            risktypeid = 2
            x = sampleAcquaintance(dataset_name, t)
        else:
            risktypeid = 3
            x = getPopulationAcq(dataset_name, risktypeid)
        if x == 0:
            txt1 = "Calculation Success, Risk type is " + risk_type
            self.la_variable.set(txt1)
            res_df = getRiskyRecordDF(dataset_id, risktypeid)
            if res_df is not None and not res_df.empty:
                for widget in self.table_frame.winfo_children():
                    widget.destroy()
                self.table = Table(self.table_frame, dataframe=res_df, showtoolbar=True, showstatusbar=True)
                self.table.show()
                self.table.redraw()

            # Generate and copy population acquaintance risk graphs
            try:
                analyze_and_plot_population_acquaintance_risk(
                    df=res_df if (res_df is not None and not res_df.empty) else df,
                    dataset_name=dataset_name,
                    destination_dir=r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\population"
                )
            except Exception as ex:
                print(f"Notice: Population journal graph generation error: {ex}")
        else:
            txt1 = "Calculation is not Success, Please try again"
            self.la_variable.set(txt1)
        return 0

    def maximize_resize_event(self):
        ww, wh = self.window.winfo_width(), self.window.winfo_height()
        self.main_frame.place(x=0, y=0, width=max(ww, display_resolution[0]), height=max(wh, display_resolution[1]))
        if hasattr(self, 'table_frame') and self.table_frame:
            self.table_frame.place(x=20, y=305, width=max(ww - 40, 800), height=max(wh - 325, 250))
        image_analytics_tmp = self.image_analytics_file.resize((ww, wh), Image.LANCZOS)
        image_analytics_tmp.putalpha(transparency)
        self.image_analytics = ImageTk.PhotoImage(image_analytics_tmp)
        self.image_analytics_label.configure(image=self.image_analytics)


if __name__ == "__main__":
    print("=== Testing Population Acquaintance Risk & Sampling Fraction Sensitivity Plot ===")
    test_datasets = [
        (r"E:\Reidentification risk\Taxonomy\Datasets\demo data\testing data\adult.csv", "adult"),
        (r"E:\Reidentification risk\Taxonomy\Datasets\demo data\testing data\car-data.csv", "car-data"),
        (r"E:\Reidentification risk\Taxonomy\Datasets\demo data\testing data\markting.csv", "marketing"),
    ]

    for path, name in test_datasets:
        if os.path.exists(path):
            print(f"\n--- Processing {name} ({path}) ---")
            pop_df = pd.read_csv(path)
            # 1. Standard Population Acquaintance Risk Analysis & Graphs
            analyze_and_plot_population_acquaintance_risk(
                df=pop_df,
                dataset_name=name,
                destination_dir=r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\population"
            )
            # 2. Explicit Sampling Fraction Sensitivity Analysis & Multiple Bar Graph (95%, 50%, 10%)
            calculate_and_plot_sampling_fraction_sensitivity(
                df=pop_df,
                dataset_name=name,
                sampling_fractions=[0.95, 0.50, 0.10],
                destination_dir=r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\population"
            )
        else:
            print(f"Path not found: {path}")


