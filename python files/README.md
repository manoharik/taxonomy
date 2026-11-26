# RRET — Re-identification Risk Estimation Tool

RRET is a Python/Tkinter desktop application and analytical toolkit for estimating component-level and holistic (total) re-identification risk on microdata datasets stored in PostgreSQL, evaluating record-level Empirical Cumulative Distributions (ECDF), and generating publication figures.

---

## 1. Prerequisites & Setup

### Environment
- **Python**: Python 3.8 (configured in `.idea/misc.xml`)
- **Database**: PostgreSQL running locally with the schema/tables expected by `rret/database_access.py`:
  - `database='myTool'`
  - `user='postgres'`
  - `password='123'`
  - `host='localhost'`
  - `port='5432'`

### Python Dependencies
Core libraries used across the GUI and scripts:
- `numpy`, `pandas`, `scipy`, `scikit-learn`, `joblib`
- `psycopg2`
- `pandastable`, `pillow`, `tkcalendar`
- `matplotlib`, `seaborn`
- `sdv`, `ctgan` (used in `rret/database_access.py` for synthetic population sampling)

---

## 2. Directory Overview

```text
E:\kelani\rret\rret\rret\
├── generate_synthetic_risk_dataset.py       # Generates synthetic_risk_dataset.csv (x1..x8, total_risk, y)
├── generate_cross_dataset_ecdf_datasets.py  # Generates adult, healthcare, bank_loan risk CSVs & ECDF summary
├── generate_journal_figures.py              # Generates fig1..fig8 PDF/PNG figures (Fig. 4 reads CSVs if present)
├── generate_sweeney_synthetic_1000.py       # Generates synthetic hospital discharge QI records
└── rret/
    ├── rret.py                              # Main Tkinter GUI entry point
    ├── database_access.py                   # PostgreSQL queries, dataset/risk storage, synthetic sampling
    ├── constants.py                         # Display resolution and file dialog filters
    ├── auto_perform.py                      # Batch component risk runners for "Calculate All"
    ├── total_risk.py                        # Predictive Total Risk UI, record-level risk & ECDF export
    ├── TotalRisk.py                         # Legacy total/acquaintance risk DB helpers
    ├── logistic_regression_train.py         # Trains reidentification_logistic_model.pkl & coefficient CSVs
    ├── GaussianCopula.py                    # Copula-based population uniqueness calculation
    ├── uniqueness_risk.py                   # Population Uniqueness UI
    ├── sample_uniqueness.py                 # Sample Uniqueness calculation
    ├── uniqueness_risk_sample.py            # Sample Uniqueness UI
    ├── synthetic_uniqueness.py              # Synthetic Sample Uniqueness calculation
    ├── uniqueness_risk_synthetic.py         # Synthetic Sample Uniqueness UI
    ├── sample_acquaintance.py               # Sample Acquaintance calculation
    ├── acquaintance_risk.py                 # Sample Acquaintance UI
    ├── population_acquaintance.py           # Population Acquaintance calculation
    ├── acquaintance_pop_risk.py             # Population Acquaintance UI & distribution analysis
    ├── ai_acquaintance_risk.py              # AI-Based Acquaintance risk calculation & plots
    ├── acquaintance_risk_aibased.py         # AI-Based Acquaintance UI
    ├── acquaintance_background_risk.py      # Background Acquaintance UI
    ├── Acquantance_conventional.py          # Conventional Acquaintance UI
    ├── LinkableRisk.py                      # Linkable risk DB/column matching helpers
    ├── linkable_risk.py                     # Linkable Risk UI
    ├── upload_data.py                       # Upload main dataset UI
    ├── define_threshold.py                  # Define dataset threshold UI
    ├── upload_aux_data.py                   # Upload auxiliary dataset UI
    ├── upload_transform_data.py             # Transform data UI
    ├── component_risk_dataset.py            # Export component risk columns from PostgreSQL to CSV
    ├── componentrisk_recordwise_y.py        # Export record-level component risks with Y to CSV
    ├── vis_summary_risk.py                  # Risk summary visualization UI
    └── vis_pieplot_risk.py                  # Pie plot visualization UI
```

---

## 3. Running the Desktop GUI (`rret.py`)

Run from inside the `rret/` directory so relative asset and parameter paths (`./resources/images/analytics_01.jpg`, `logistic_regression_coefficient.csv`, `reidentification_logistic_model.pkl`) resolve properly:

```powershell
cd E:\kelani\rret\rret\rret\rret
python rret.py
```

*(If `python` resolves to a Windows Store alias on your system, use the full interpreter path, e.g., `C:\Users\hp\AppData\Local\Programs\Python\Python38\python.exe rret.py`.)*

### Recommended GUI Workflow
1. **Upload & Configure Data (`Upload` menu)**
   - **Upload Data** (`upload_data.py`): Import a dataset CSV and metadata (country, domain).
   - **Define Threshold** (`define_threshold.py`): Set the risk threshold for the dataset.
   - **Upload Auxiliary Data** (`upload_aux_data.py`): Optional auxiliary dataset for external linkage risk.
   - **Transform** (`upload_transform_data.py`): Prepare/transform uploaded records if needed.
2. **Calculate Component Risks (`Risk Calculation` menu)**
   - **Uniqueness**: `Population Uniqueness Risk`, `Sample Uniqueness Risk`, `Sample Uniqueness Risk - Synthetic Data`.
   - **Acquaintance**: `Population Acquaintance Risk`, `Sample Acquaintance Risk`, `AI_Based Acquaintance Risk`, `Background Acquaintance Risk`.
   - **Linkable Risk** & **Acquaintance Conventional Risk**.
3. **Calculate Total Risk & ECDF (`Risk Calculation -> Total Risk`)**
   - Select a dataset from the **Dataset** dropdown (record-level risks load automatically).
   - Optionally adjust **Tech Knowledge**, **Motivation**, **Time Availability** (`0.0`–`1.0`), and **Regularization** (`L2 (Ridge)` / `L1 (Lasso)`).
   - Click **Calculate Total Risk** to compute record-level and mean predictive total risk, or **Calculate All** to run all component risks first and then Total Risk.
   - Switch table views using **Record-Level Risks**, **Total Risk Summary**, and **Interactions Analysis**.
   - Click **ECDF & Export CSV** to compute the Empirical Cumulative Distribution Function of record-level `Total_Risk` at `(0, 0.2, 0.4, 0.6, 0.8, 1)`, display it in the table, and save `rret/<dataset_name>_total_risk_ecdf.csv`.
4. **Visualize (`Visualization` menu)**
   - Open **Risk Summary** or **Pie plot test**.

---

## 4. Command-Line Usage & Scripts

### Export Record-Level Total Risk ECDF from PostgreSQL
To export `<dataset_name>_total_risk_ecdf.csv` programmatically without opening the GUI:

```powershell
cd E:\kelani\rret\rret\rret\rret
python -c "import total_risk; total_risk.export_dataset_total_risk_ecdf_csv('healthcare')"
```

### Generate Synthetic & Benchmark Domain Risk Datasets
From `E:\kelani\rret\rret\rret`:

```powershell
# 1. Generate synthetic_risk_dataset.csv (10,000 samples)
python generate_synthetic_risk_dataset.py

# 2. Generate adult_risk_dataset.csv, healthcare_risk_dataset.csv,
#    bank_loan_risk_dataset.csv, and cross_dataset_ecdf_summary.csv
python generate_cross_dataset_ecdf_datasets.py
```

### Generate Journal Figures (`fig1`–`fig8`)
From `E:\kelani\rret\rret\rret`:

```powershell
python generate_journal_figures.py
```

This writes `fig1_empirical_attack_validation` through `fig8_computational_scalability` (`.pdf` and `.png`) into `E:\kelani\rret\rret\rret\`. Figure 4 (`fig4_record_distribution_tail_vulnerability`) automatically loads `bank_loan_risk_dataset.csv`, `healthcare_risk_dataset.csv`, `adult_risk_dataset.csv`, and `synthetic_risk_dataset.csv` when present.

### Export Component Risk Tables from PostgreSQL
From `E:\kelani\rret\rret\rret\rret`:

```powershell
python component_risk_dataset.py
python componentrisk_recordwise_y.py
```
