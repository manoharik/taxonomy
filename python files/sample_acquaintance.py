import os
import shutil
from typing import Dict, Any, List, Optional, Tuple
import matplotlib.pyplot as plt
import pandas as pd
from statistics import NormalDist
import numpy as np
import array as arr

from database_access import *
from database_access import getDatabaseId, removeAllSavedRiskyRecords

colHeadreal = []


# ===========================================================================
# Helper Functions: Graph Destination File Handling
# ===========================================================================

def _safe_copy_sample_graph(
    source_file: str,
    base_tag: str = "sample_risk_frequency_distribution",
    dataset_name: Optional[str] = None,
    destination_dir: Optional[str] = r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\sample"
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

        # 1. Standard base copy (e.g. sample_risk_frequency_distribution.pdf)
        dest_file_default = os.path.join(destination_dir, os.path.basename(source_file))
        shutil.copy2(source_file, dest_file_default)
        print(f"Copied graph to destination: '{dest_file_default}'")

        # 2. Tagged copy with dataset name (e.g. adult_sample_risk_frequency_distribution.pdf)
        if dataset_name:
            clean_name = str(dataset_name).strip().replace(".csv", "").replace(" ", "_")
            dest_file_tagged = os.path.join(destination_dir, f"{clean_name}_{base_tag}{ext}")
            shutil.copy2(source_file, dest_file_tagged)
            print(f"Copied tagged graph to destination: '{dest_file_tagged}'")

    except Exception as copy_ex:
        print(f"Notice: Could not copy graph '{source_file}' to destination directory '{destination_dir}': {copy_ex}")


def colArray(data):
    colHeadreal = []
    for col in data.columns:
        colHeadreal.append(col)
    return colHeadreal


# ===========================================================================
# Sample Acquaintance Risk & Risk Profile Frequency Distribution Functions
# ===========================================================================

def calculate_sample_acquaintance_record_risks(
    df: pd.DataFrame,
    quasi_identifiers: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Calculates the individual Sample Acquaintance Risk for every record in the dataset:
    Risk = 1 / f_k, where f_k is the equivalence class size (count of records sharing identical quasi-identifiers in the sample).

    :param df: Dataset DataFrame (raw records or aggregated)
    :param quasi_identifiers: Optional list of quasi-identifier column names
    :return: DataFrame containing quasi-identifiers, record group counts, and calculated risk values
    """
    if df is None or (isinstance(df, int) and df == 0) or (hasattr(df, 'empty') and df.empty):
        return pd.DataFrame()

    df_work = df.copy()
    meta_cols = {'counts', 'calCountAfter', 'prBefore', 'calCount', 'prAfter', 'cumPr', 'id', 'index', 'risk', 'sample_acquaintance_risk', 'rounded(sample_acquaintance_risk)'}

    if quasi_identifiers is not None:
        cols = [c for c in quasi_identifiers if c in df_work.columns]
    else:
        cols = [c for c in df_work.columns if c not in meta_cols]

    if not cols:
        cols = [c for c in df_work.columns if c != 'counts']

    # Case 1: Pre-aggregated table with existing 'counts' column
    if 'counts' in df.columns:
        counts = pd.to_numeric(df_work['counts'], errors='coerce').fillna(1)
        df_work['group_size'] = counts
        df_work['sample_acquaintance_risk'] = 1.0 / counts.replace(0, 1)
        df_work['rounded(sample_acquaintance_risk)'] = df_work['sample_acquaintance_risk'].round(1)
        return df_work

    # Case 2: Raw records dataframe
    try:
        group_sizes = df_work.groupby(cols)[cols[0]].transform('count')
    except Exception:
        counts_df = df_work.groupby(cols).size().reset_index(name='_grp_size')
        df_work = df_work.merge(counts_df, on=cols, how='left')
        group_sizes = df_work['_grp_size']
        df_work.drop(columns=['_grp_size'], inplace=True)

    df_work['group_size'] = group_sizes
    df_work['sample_acquaintance_risk'] = 1.0 / group_sizes.replace(0, 1)
    df_work['rounded(sample_acquaintance_risk)'] = df_work['sample_acquaintance_risk'].round(1)

    return df_work


def calculate_sample_risk_frequency(
    data: Any,
    risk_col: str = "sample_acquaintance_risk",
    decimals: int = 1,
    complete_range: bool = True
) -> pd.DataFrame:
    """
    Calculates the frequency of records having rounded sample acquaintance risk
    to the nearest one decimal point (default: 1 decimal place, grid 0.0 to 1.0).

    :param data: DataFrame, Series, or array of risk values
    :param risk_col: Name of column containing risk values if DataFrame is passed
    :param decimals: Decimal places for rounding (default: 1)
    :param complete_range: If True, includes all rounded risk values from 0.0 to 1.0
    :return: pandas DataFrame with columns ['rounded(sample_acquaintance_risk)', 'frequency', 'percentage']
    """
    if isinstance(data, pd.DataFrame):
        # If pre-aggregated table with counts column and risk column
        if 'counts' in data.columns and risk_col in data.columns:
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
                    if "risk" in c.lower() or "sample" in c.lower():
                        matched_col = c
                        break

            if matched_col is not None:
                series = pd.to_numeric(data[matched_col], errors='coerce').dropna()
            else:
                calc_df = calculate_sample_acquaintance_record_risks(data)
                series = calc_df['sample_acquaintance_risk'] if 'sample_acquaintance_risk' in calc_df.columns else pd.Series([], dtype=float)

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
            "rounded(sample_acquaintance_risk)": grid,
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
        "rounded(sample_acquaintance_risk)": [round(float(k), decimals) for k in freq_series.index],
        "frequency": freq_series.values.astype(int),
        "percentage": [round(float(v) / total_records * 100, 2) if total_records > 0 else 0.0 for v in freq_series.values]
    })
    return freq_df


def analyze_sample_risk_distribution(
    data: Any,
    risk_col: str = "sample_acquaintance_risk",
    decimals: int = 1
) -> Dict[str, Any]:
    """
    Analyzes the statistical distribution of Sample Acquaintance Risk values:
    - Calculates descriptive statistics (mean, median, std, min, max, percentiles, unique count).
    - Generates rounded frequency table.
    """
    if isinstance(data, pd.DataFrame):
        if risk_col not in data.columns:
            calc_df = calculate_sample_acquaintance_record_risks(data)
            series = calc_df['sample_acquaintance_risk'] if 'sample_acquaintance_risk' in calc_df.columns else pd.Series([], dtype=float)
        else:
            series = pd.to_numeric(data[risk_col], errors='coerce').dropna()
    elif isinstance(data, pd.Series):
        series = pd.to_numeric(data, errors='coerce').dropna()
    else:
        series = pd.to_numeric(pd.Series(data), errors='coerce').dropna()

    if series.empty:
        return {"stats": {}, "frequency_df": pd.DataFrame()}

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

    freq_df = calculate_sample_risk_frequency(series, decimals=decimals)
    return {
        "stats": stats,
        "frequency_df": freq_df
    }


def analyze_sample_risk_tiers(
    data: Any,
    risk_col: str = "sample_acquaintance_risk",
    low_threshold: float = 0.2,
    high_threshold: float = 0.8
) -> pd.DataFrame:
    """
    Categorizes records into three privacy risk tiers based on defined Sample Acquaintance Risk thresholds:
    - Low Risk (Safe): Sample Acquaintance Risk <= low_threshold (e.g. <= 0.2, equivalence class size >= 5)
    - Medium Risk (Moderate): low_threshold < Sample Acquaintance Risk < high_threshold (e.g. 0.2 to 0.8, equivalence class size 2 to 4)
    - High Risk (Vulnerable): Sample Acquaintance Risk >= high_threshold (e.g. >= 0.8, equivalence class size = 1, unique/near-unique records)

    :param data: DataFrame, Series, list, or array of risk values or dataset records
    :param risk_col: Name of column containing risk values if DataFrame is passed
    :param low_threshold: Risk threshold for Low Risk tier (default: 0.2)
    :param high_threshold: Risk threshold for High Risk tier (default: 0.8)
    :return: pandas DataFrame summarizing Tier, Threshold, Count, Percentage, and Color
    """
    if isinstance(data, pd.DataFrame):
        if 'counts' in data.columns and risk_col in data.columns:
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
                    if "risk" in c.lower() or "sample" in c.lower():
                        matched_col = c
                        break

            if matched_col is not None:
                series = pd.to_numeric(data[matched_col], errors='coerce').dropna()
            else:
                calc_df = calculate_sample_acquaintance_record_risks(data)
                series = calc_df['sample_acquaintance_risk'] if 'sample_acquaintance_risk' in calc_df.columns else pd.Series([], dtype=float)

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


def plot_sample_risk_frequency(
    data: Any,
    output_pdf: str = "sample_risk_frequency_distribution.pdf",
    output_png: Optional[str] = "sample_risk_frequency_distribution.png",
    risk_col: str = "sample_acquaintance_risk",
    decimals: int = 1,
    title: str = "Risk Profile Frequency Distribution",
    show_plot: bool = False,
    dataset_name: Optional[str] = None,
    destination_dir: Optional[str] = r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\sample"
) -> str:
    """
    Plots the Risk Profile Frequency Distribution for Sample Acquaintance Risk:
    - X-axis: rounded sample acquaintance risk to nearest one decimal point
    - Y-axis: frequency of records that has the rounded risk value
    Saves the plot as PDF and PNG, and copies to the results destination directory.
    """
    if isinstance(data, pd.DataFrame) and "rounded(sample_acquaintance_risk)" in data.columns and "frequency" in data.columns:
        freq_df = data
    else:
        freq_df = calculate_sample_risk_frequency(data, risk_col=risk_col, decimals=decimals)

    x_vals = freq_df["rounded(sample_acquaintance_risk)"].values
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

    ax.set_xlabel("rounded(sample acquaintance risk)", fontsize=11, fontweight="bold")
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
    print(f"Saved Risk Profile Frequency Distribution graph to '{output_pdf}'")

    # Save PNG if requested
    if output_png:
        try:
            plt.savefig(output_png, format="png", dpi=300, bbox_inches="tight")
            print(f"Saved Risk Profile Frequency Distribution PNG to '{output_png}'")
        except Exception as png_ex:
            print(f"Notice: Could not save PNG: {png_ex}")

    # Maintain backward compatibility aliases
    for alias_pdf in ["sample_bar.pdf", "sample_risk_frequency.pdf"]:
        if output_pdf != alias_pdf:
            try:
                shutil.copy2(output_pdf, alias_pdf)
            except Exception:
                pass

    if output_png and output_png != "sample_bar.png":
        try:
            shutil.copy2(output_png, "sample_bar.png")
        except Exception:
            pass

    # Copy generated graphs to destination directory
    _safe_copy_sample_graph(output_pdf, "sample_risk_frequency_distribution", dataset_name, destination_dir)
    if output_png and os.path.exists(output_png):
        _safe_copy_sample_graph(output_png, "sample_risk_frequency_distribution", dataset_name, destination_dir)

    if show_plot:
        plt.show()

    plt.close(fig)
    return output_pdf


def plot_sample_acquaintance_frequency(data: Any, **kwargs) -> str:
    """Alias for plot_sample_risk_frequency."""
    return plot_sample_risk_frequency(data, **kwargs)


def plot_sample_risk_tiers(
    data: Any,
    output_pdf: str = "sample_risk_tier_classification.pdf",
    output_png: Optional[str] = "sample_risk_tier_classification.png",
    risk_col: str = "sample_acquaintance_risk",
    low_threshold: float = 0.2,
    high_threshold: float = 0.8,
    title: str = "Privacy Risk Tier Classification (Sample Acquaintance)",
    show_plot: bool = False,
    dataset_name: Optional[str] = None,
    destination_dir: Optional[str] = r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\sample"
) -> str:
    """
    Plots a publication-quality Pie / Donut Chart for Privacy Risk Tier Classification
    (Low Risk, Medium Risk, High Risk) for Sample Acquaintance Risk.
    Saves the graph as PDF and PNG, and copies it to the destination directory.
    """
    if isinstance(data, pd.DataFrame) and "Tier" in data.columns and "Count" in data.columns:
        tier_df = data
    else:
        tier_df = analyze_sample_risk_tiers(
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
    for alias_pdf in ["sample_pie_chart.pdf", "sample_risk_pie.pdf", "sample_risk_tiers.pdf"]:
        if output_pdf != alias_pdf:
            try:
                shutil.copy2(output_pdf, alias_pdf)
            except Exception:
                pass

    if output_png:
        for alias_png in ["sample_pie_chart.png", "sample_risk_pie.png", "sample_risk_tiers.png"]:
            if output_png != alias_png:
                try:
                    shutil.copy2(output_png, alias_png)
                except Exception:
                    pass

    # Copy generated graphs to destination directory
    _safe_copy_sample_graph(output_pdf, "sample_risk_tier_classification", dataset_name, destination_dir)
    if output_png and os.path.exists(output_png):
        _safe_copy_sample_graph(output_png, "sample_risk_tier_classification", dataset_name, destination_dir)

    # Also copy pie chart alias names to destination directory
    if os.path.exists("sample_pie_chart.pdf"):
        _safe_copy_sample_graph("sample_pie_chart.pdf", "sample_pie_chart", dataset_name, destination_dir)
    if os.path.exists("sample_pie_chart.png"):
        _safe_copy_sample_graph("sample_pie_chart.png", "sample_pie_chart", dataset_name, destination_dir)

    if show_plot:
        plt.show()

    plt.close(fig)
    return output_pdf


def plot_sample_privacy_risk_tier_classification(data: Any, **kwargs) -> str:
    """Alias for plot_sample_risk_tiers."""
    return plot_sample_risk_tiers(data, **kwargs)


def plot_sample_risk_pie_chart(data: Any, **kwargs) -> str:
    """Alias for plot_sample_risk_tiers."""
    return plot_sample_risk_tiers(data, **kwargs)


def plot_sample_pie_chart(data: Any, **kwargs) -> str:
    """Alias for plot_sample_risk_tiers."""
    return plot_sample_risk_tiers(data, **kwargs)


def analyze_and_plot_sample_acquaintance_risk(
    df: pd.DataFrame,
    dataset_name: Optional[str] = "Dataset",
    destination_dir: str = r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\sample",
    show_plot: bool = False,
    low_threshold: float = 0.2,
    high_threshold: float = 0.8
) -> Tuple[pd.DataFrame, str, pd.DataFrame, str]:
    """
    Complete analysis pipeline for Sample Acquaintance Risk:
    1. Evaluates individual record sample acquaintance risks (Risk = 1 / f_k).
    2. Calculates Risk Profile Frequency Distribution (1 decimal place).
    3. Calculates Privacy Risk Tier Classification (Low, Medium, High Risk).
    4. Displays statistical summary, frequency table, and risk tier summary.
    5. Generates publication-ready frequency distribution bar graph (PDF & PNG).
    6. Generates publication-ready privacy risk tier pie-chart (PDF & PNG).
    7. Copies all graphs to E:\\Reidentification risk\\Taxonomy\\Journal-Acquaintance\\results\\sample folder.
    """
    if df is None or (isinstance(df, int) and df == 0) or (hasattr(df, 'empty') and df.empty):
        print("Notice: No records available for Sample Acquaintance Risk analysis.")
        return pd.DataFrame(), "", pd.DataFrame(), ""

    # 1. Compute Record Risks
    record_risks_df = calculate_sample_acquaintance_record_risks(df)
    if record_risks_df.empty:
        return pd.DataFrame(), "", pd.DataFrame(), ""

    # 2. Compute Frequency Distribution
    freq_df = calculate_sample_risk_frequency(record_risks_df, risk_col="sample_acquaintance_risk", decimals=1)

    # 3. Compute Risk Tier Classification (Low, Medium, High)
    tier_df = analyze_sample_risk_tiers(
        record_risks_df,
        risk_col="sample_acquaintance_risk",
        low_threshold=low_threshold,
        high_threshold=high_threshold
    )

    # 4. Display Results
    print(f"\n=======================================================")
    print(f" Sample Acquaintance Risk Analysis - {dataset_name} ")
    print(f"=======================================================")
    total_records = len(record_risks_df) if 'counts' not in df.columns else int(df['counts'].sum())
    mean_risk = float(record_risks_df['sample_acquaintance_risk'].mean())
    max_risk = float(record_risks_df['sample_acquaintance_risk'].max())
    unique_count = int((record_risks_df['sample_acquaintance_risk'] >= 0.999).sum()) if 'counts' not in df.columns else int(record_risks_df[record_risks_df['sample_acquaintance_risk'] >= 0.999]['counts'].sum())

    print(f"Total Records Evaluated: {total_records:,}")
    print(f"Average Sample Acquaintance Risk: {mean_risk:.6f}")
    print(f"Maximum Sample Acquaintance Risk: {max_risk:.6f}")
    print(f"Unique Sample Records (Risk = 1.0): {unique_count:,} ({unique_count / total_records * 100:.2f}%)")
    print(f"\nRisk Profile Frequency Distribution (1 decimal point):")
    print(freq_df.to_string(index=False))
    print(f"\nPrivacy Risk Tier Classification (Low / Medium / High Risk):")
    print(tier_df.to_string(index=False))
    print(f"=======================================================\n")

    # 5. Generate & Save Frequency Distribution Plot
    pdf_path = plot_sample_risk_frequency(
        freq_df,
        output_pdf="sample_risk_frequency_distribution.pdf",
        output_png="sample_risk_frequency_distribution.png",
        title=f"Risk Profile Frequency Distribution (Sample Acquaintance) - {dataset_name}",
        dataset_name=dataset_name,
        destination_dir=destination_dir,
        show_plot=show_plot
    )

    # 6. Generate & Save Privacy Risk Tier Classification Pie Chart
    pie_pdf_path = plot_sample_risk_tiers(
        tier_df,
        output_pdf="sample_risk_tier_classification.pdf",
        output_png="sample_risk_tier_classification.png",
        title=f"Privacy Risk Tier Classification (Sample Acquaintance) - {dataset_name}",
        dataset_name=dataset_name,
        destination_dir=destination_dir,
        show_plot=show_plot
    )

    return freq_df, pdf_path, tier_df, pie_pdf_path


# ===========================================================================
# Core Combination Search & Risk Calculation Algorithms
# ===========================================================================

def riskRecSample(dbid, risktypeid, df, colHeadreal, t):
    rslt_df = []
    if "counts" in colHeadreal:
        colHeadreal.remove("counts")
    if 'counts' in df.columns:
        countIndx = df.columns.get_loc("counts")
        df = df.drop(df.columns[countIndx], axis=1)

    data_count = df.groupby(colHeadreal).size().reset_index(name='counts')
    rslt_df = data_count[data_count['counts'] <= t]
    if not (rslt_df.empty):
        x = rslt_df.shape[1]
        y = rslt_df.shape[0]
        insertRiskyRecords(dbid, risktypeid, x, y, colHeadreal, rslt_df)
        insertRiskSummary(dbid, risktypeid)
        r1 = check_already_RiskCalSummary(dbid, risktypeid)
        if r1 is None:
            num_rows = df.shape[0]
            risk = y / num_rows
            accuracy = 100
            insertRiskCalSummary(dbid, risktypeid, risk, accuracy)

    return rslt_df


def recRisk(dbid, risktypeid, t, df, pidarr, maxarr, df1, df2):
    shape = df.shape[1]

    if (df1.shape[1] == 0):
        k = shape
        while maxarr[k] >= pidarr[k]:
            if pidarr[k] == maxarr[k]:
                k = k - 1
                pidarr[k] = pidarr[k] + 1
                for j in range(k + 1, shape - 1):
                    pidarr[j] = 0
                break
            else:
                pidarr[k] = pidarr[k] + 1
        else:
            pidarr[k]
        df1 = df2
        return 0
    else:
        colHeadreal = colArray(df1)
        if "counts" in colHeadreal:
            colHeadreal.remove("counts")

        x = checkRiskCombAlreadyExist(dbid, risktypeid, colHeadreal)
        if x == 0:
            df3 = riskRecSample(dbid, risktypeid, df, colHeadreal, t)
        colno = df1.shape[1]
        colno = shape - colno
        pidarr[colno] = pidarr[colno] + 1

        for i in range(pidarr[colno], maxarr[colno] + 1):
            df2 = df1
            df1 = df1.drop(df1.columns[i - 1], axis=1)
            colHeadreal = colArray(df1)
            if "counts" in colHeadreal:
                colHeadreal.remove("counts")

            recRisk(dbid, risktypeid, t, df, pidarr, maxarr, df1, df2)
            df1 = df2


def recRiskConventional(dbid, t, df):
    numColumns = df.shape[1]
    risktypeid = 6
    if numColumns == 2:
        remove1element(df, dbid, risktypeid, t)
    if numColumns == 3:
        remove1element(df, dbid, risktypeid, t)
        remove2element(df, dbid, risktypeid, t)
    if numColumns == 4:
        remove1element(df, dbid, risktypeid, t)
        remove2element(df, dbid, risktypeid, t)
        remove3element(df, dbid, risktypeid, t)
    if numColumns == 5:
        remove1element(df, dbid, risktypeid, t)
        remove2element(df, dbid, risktypeid, t)
        remove3element(df, dbid, risktypeid, t)
        remove4element(df, dbid, risktypeid, t)
    if numColumns == 6:
        remove1element(df, dbid, risktypeid, t)
        remove2element(df, dbid, risktypeid, t)
        remove3element(df, dbid, risktypeid, t)
        remove4element(df, dbid, risktypeid, t)
        remove5element(df, dbid, risktypeid, t)
    updateGapAccAlgo(dbid)
    return 0


def pritn(param):
    pass


def remove1element(df, dbid, risktypeid, t):
    colHeadreal1 = colArray(df)
    n = df.shape[1]
    for i in range(0, (n)):
        print("this is when i is " + str(i))
        df1 = df.drop(df.columns[[i]], axis=1)
        colHeadreal = colArray(df1)
        print(colHeadreal)
        x = checkRiskCombAlreadyExist(dbid, risktypeid, colHeadreal)
        if x == 0:
            df2 = riskRecSample(dbid, risktypeid, df1, colHeadreal, t)
        else:
            continue
    print("remove 1 element is ended")
    print("xxxxxxxxxxxxxxxxxxxxxxxxxx")
    return 0


def remove2element(df, dbid, risktypeid, t):
    print("remove 2 element is called")
    n = df.shape[1]
    for i in range(0, (n)):
        for j in range(i + 1, n):
            print("this is when i is " + str(i) + " and when j is " + str(j))
            df1 = df.drop(df.columns[[i, j]], axis=1)
            colHeadreal = colArray(df1)
            print(colHeadreal)
            x = checkRiskCombAlreadyExist(dbid, risktypeid, colHeadreal)
            if x == 0:
                df2 = riskRecSample(dbid, risktypeid, df1, colHeadreal, t)
            else:
                continue
    print("remove 2 element is ended")
    return 0


def remove3element(df, dbid, risktypeid, t):
    n = df.shape[1]
    for i in range(0, (n)):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                df1 = df.drop(df.columns[[i, j, k]], axis=1)
                colHeadreal = colArray(df1)
                print(colHeadreal)
                riskRecSample(dbid, risktypeid, df1, colHeadreal, t)
    return 0


def remove4element(df, dbid, risktypeid, t):
    n = df.shape[1]
    for i in range(0, (n)):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                for l in range(k + 1, n):
                    df1 = df.drop(df.columns[[i, j, k, l]], axis=1)
                    colHeadreal = colArray(df1)
                    print(colHeadreal)
                    x = checkRiskCombAlreadyExist(dbid, risktypeid, colHeadreal)
                    if x == 0:
                        df2 = riskRecSample(dbid, risktypeid, df1, colHeadreal, t)
                    else:
                        continue
    return 0


def remove5element(df, dbid, risktypeid, t):
    n = df.shape[1]
    for i in range(0, (n)):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                for l in range(k + 1, n):
                    for m in range(l + 1, n):
                        df1 = df.drop(df.columns[[i, j, k, l, m]], axis=1)
                        colHeadreal = colArray(df1)
                        print(colHeadreal)
                        x = checkRiskCombAlreadyExist(dbid, risktypeid, colHeadreal)
                        if x == 0:
                            df2 = riskRecSample(dbid, risktypeid, df1, colHeadreal, t)
                        else:
                            continue
    return 0


def sample_Acquaintance(datasetName, t):
    r = sampleConventionalAcquaintance(datasetName, t)
    return r


def sampleAcquaintance(datasetName, t):
    """
    Main entry point for Sample Acquaintance Risk estimation triggered on "Calculate" button:
    1. Runs recursive attribute combination search for risky records.
    2. Runs Risk Profile Frequency Distribution analysis for the dataset.
    3. Generates frequency distribution graph (x-axis: rounded sample acquaintance risk to 1 decimal place, y-axis: frequency).
    4. Copies the graph to E:\\Reidentification risk\\Taxonomy\\Journal-Acquaintance\\results\\sample.
    """
    dbid = getDatabaseId(datasetName)
    df = getDataframebyID(dbid)

    colHeadreal = colArray(df)
    risktypeid = 2
    removeAllSavedRiskyRecords(dbid, risktypeid)
    removeAllSavedRiskySummary(dbid, risktypeid)

    shape = df.shape[1]
    pindexarry = np.ones(shape + 1).astype(int)
    maxarraindex = np.zeros(shape + 1).astype(int)
    r = 0
    while (shape + 1) > r:
        maxarraindex[shape - r] = r
        pindexarry[r] = 0
        r = r + 1

    df1 = df
    df2 = df1
    r = recRisk(dbid, risktypeid, t, df, pindexarry, maxarraindex, df1, df2)

    # Risk Profile Frequency Distribution Analysis & Graph Generation
    try:
        analyze_and_plot_sample_acquaintance_risk(
            df=df,
            dataset_name=datasetName,
            destination_dir=r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\sample"
        )
    except Exception as ex:
        print(f"Notice: Sample Risk Profile Frequency Distribution analysis error: {ex}")

    return 0


def sampleAcquaintance_merged(datasetName, df, t):
    """
    Sample Acquaintance Risk estimation for merged datasets triggered on "Calculate" button.
    """
    dbid = getDatabaseId(datasetName)
    colHeadreal = colArray(df)
    risktypeid = 5
    removeAllSavedRiskyRecords(dbid, risktypeid)
    removeAllSavedRiskySummary(dbid, risktypeid)

    shape = df.shape[1]
    pindexarry = np.ones(shape + 1).astype(int)
    maxarraindex = np.zeros(shape + 1).astype(int)
    r = 0
    while (shape + 1) > r:
        maxarraindex[shape - r] = r
        pindexarry[r] = 0
        r = r + 1

    df1 = df
    df2 = df1
    r = recRisk(dbid, risktypeid, t, df, pindexarry, maxarraindex, df1, df2)

    # Risk Profile Frequency Distribution Analysis & Graph Generation
    try:
        analyze_and_plot_sample_acquaintance_risk(
            df=df,
            dataset_name=datasetName,
            destination_dir=r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\sample"
        )
    except Exception as ex:
        print(f"Notice: Sample Risk Profile Frequency Distribution analysis error: {ex}")

    return 0


def sampleConventional_Acquaintance(datasetName, t):
    r = sampleAcquaintance(datasetName, t)
    return r


def sampleConventionalAcquaintance(datasetName, t):
    """
    Conventional Sample Acquaintance Risk estimation triggered on "Calculate" button:
    1. Runs conventional combination elimination.
    2. Runs Risk Profile Frequency Distribution analysis for the dataset.
    3. Generates frequency distribution graph (x-axis: rounded sample acquaintance risk to 1 decimal place, y-axis: frequency).
    4. Copies the graph to E:\\Reidentification risk\\Taxonomy\\Journal-Acquaintance\\results\\sample.
    """
    dbid = getDatabaseId(datasetName)
    risktypeid = 8
    removeAllSavedRiskyRecords(dbid, risktypeid)
    removeAllSavedRiskySummary(dbid, risktypeid)
    df = getDataframebyID(dbid)
    recRiskConventional(dbid, t, df)

    # Risk Profile Frequency Distribution Analysis & Graph Generation
    try:
        analyze_and_plot_sample_acquaintance_risk(
            df=df,
            dataset_name=datasetName,
            destination_dir=r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\sample"
        )
    except Exception as ex:
        print(f"Notice: Sample Risk Profile Frequency Distribution analysis error: {ex}")

    return 0


if __name__ == "__main__":
    print("=== Testing Sample Acquaintance Risk & Privacy Risk Tier Classification ===")
    test_datasets = [
        (r"E:\Reidentification risk\Taxonomy\Datasets\demo data\testing data\adult.csv", "adult"),
        (r"E:\Reidentification risk\Taxonomy\Datasets\demo data\testing data\car-data.csv", "car-data"),
        (r"E:\Reidentification risk\Taxonomy\Datasets\demo data\testing data\markting.csv", "marketing"),
    ]

    for path, name in test_datasets:
        if os.path.exists(path):
            print(f"\n--- Processing {name} ({path}) ---")
            sample_df = pd.read_csv(path)
            analyze_and_plot_sample_acquaintance_risk(
                df=sample_df,
                dataset_name=name,
                destination_dir=r"E:\Reidentification risk\Taxonomy\Journal-Acquaintance\results\sample"
            )
        else:
            print(f"Path not found: {path}")

