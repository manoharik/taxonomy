import pandas as pd
import statsmodels.api as sm
import patsy as pt
import numpy as np
from database_access import conn, cursor


def create_attacks_table():
    """
    Creates the 'attacks' table in PostgreSQL database using credentials from database_access.py.
    Column headings:
    - no: INT / SERIAL PRIMARY KEY
    - attack: VARCHAR(255)
    - how: TEXT
    - dataset: VARCHAR(255)
    - reidentification: TEXT
    - risk_type: VARCHAR(255)
    """
    sql = """
    CREATE TABLE IF NOT EXISTS public.attacks (
        no SERIAL PRIMARY KEY,
        attack VARCHAR(255),
        how TEXT,
        dataset VARCHAR(255),
        reidentification TEXT,
        risk_type VARCHAR(255)
    );
    """
    cursor.execute(sql)
    print("Table 'attacks' created successfully or already exists.")


def insert_attack(attack, how=None, dataset=None, reidentification=None, risk_type=None, no=None):
    """
    Inserts an attack record into the public.attacks table.
    Can accept individual field arguments or a dictionary containing field keys.
    """
    if isinstance(attack, dict):
        no = attack.get('no', attack.get('No'))
        how = attack.get('how', attack.get('How'))
        dataset = attack.get('dataset', attack.get('Dataset'))
        reidentification = attack.get('reidentification', attack.get('Reidentification'))
        risk_type = attack.get('risk_type', attack.get('risk type', attack.get('Risk Type')))
        attack_name = attack.get('attack', attack.get('Attack'))
    else:
        attack_name = attack

    if no is not None:
        sql = """
        INSERT INTO public.attacks (no, attack, how, dataset, reidentification, risk_type)
        VALUES (%s, %s, %s, %s, %s, %s);
        """
        cursor.execute(sql, (no, attack_name, how, dataset, reidentification, risk_type))
    else:
        sql = """
        INSERT INTO public.attacks (attack, how, dataset, reidentification, risk_type)
        VALUES (%s, %s, %s, %s, %s);
        """
        cursor.execute(sql, (attack_name, how, dataset, reidentification, risk_type))
    print(f"Attack '{attack_name}' inserted successfully.")


def insert_coding(coder, category, attack_number=None):
    """
    Inserts a coding record for a rator/coder and category/scenario.
    """
    return insert_attack_coding(attack_number=attack_number, rator_name=coder, scenario_name=category)


def create_attack_coding_table():
    """
    Creates the 'attack_coding' table in PostgreSQL database.
    Column headings:
    - id: SERIAL PRIMARY KEY
    - attack_number: INT REFERENCES public.attacks(no) ON DELETE CASCADE
    - rator_name: VARCHAR(255)
    - scenario_name: VARCHAR(255)
    """
    create_attacks_table()  # Ensure referenced 'attacks' table exists
    sql = """
    CREATE TABLE IF NOT EXISTS public.attack_coding (
        id SERIAL PRIMARY KEY,
        attack_number INT REFERENCES public.attacks(no) ON DELETE CASCADE,
        rator_name VARCHAR(255),
        scenario_name VARCHAR(255)
    );
    """
    cursor.execute(sql)
    print("Table 'attack_coding' created successfully or already exists.")


# ==========================================
# CRUD Operations for 'attack_coding' table
# ==========================================

# 1. CREATE
def insert_attack_coding(attack_number, rator_name=None, scenario_name=None, id=None):
    """
    CREATE: Inserts a new record into the public.attack_coding table.
    Can accept individual parameters or a dictionary.
    
    Parameters:
    -----------
    attack_number : int or dict
        Foreign key referencing public.attacks(no), or a dict containing fields.
    rator_name : str, optional
        Name of the rator / coder.
    scenario_name : str, optional
        Scenario or category name.
    id : int, optional
        Explicit primary key ID (if omitted, SERIAL auto-generates it).

    Returns:
    --------
    int
        The primary key 'id' of the inserted record.
    """
    if isinstance(attack_number, dict):
        d = attack_number
        id = d.get('id', d.get('ID'))
        attack_number = d.get('attack_number', d.get('attack_no', d.get('attack_id', d.get('Attack Number', d.get('no', d.get('No'))))))
        rator_name = d.get('rator_name', d.get('rater_name', d.get('rator', d.get('coder', d.get('Rator Name')))))
        scenario_name = d.get('scenario_name', d.get('scenario', d.get('category', d.get('Scenario Name'))))

    create_attack_coding_table()

    if id is not None:
        sql = """
        INSERT INTO public.attack_coding (id, attack_number, rator_name, scenario_name)
        VALUES (%s, %s, %s, %s)
        RETURNING id;
        """
        cursor.execute(sql, (id, attack_number, rator_name, scenario_name))
    else:
        sql = """
        INSERT INTO public.attack_coding (attack_number, rator_name, scenario_name)
        VALUES (%s, %s, %s)
        RETURNING id;
        """
        cursor.execute(sql, (attack_number, rator_name, scenario_name))

    new_id = cursor.fetchone()[0]
    print(f"Attack coding record created successfully with id: {new_id}.")
    return new_id


create_attack_coding = insert_attack_coding


# 2. READ
def get_attack_coding(coding_id):
    """
    READ: Retrieves a single attack coding record by its id.
    
    Returns:
    --------
    dict or None
        Dictionary of the record's columns, or None if not found.
    """
    sql = "SELECT id, attack_number, rator_name, scenario_name FROM public.attack_coding WHERE id = %s;"
    cursor.execute(sql, (coding_id,))
    row = cursor.fetchone()
    if row:
        colnames = [desc[0] for desc in cursor.description]
        return dict(zip(colnames, row))
    return None


get_attack_coding_by_id = get_attack_coding


def show_attack_coding(as_df=True):
    """
    READ: Retrieves all records from the public.attack_coding table.
    
    Parameters:
    -----------
    as_df : bool, default True
        If True, returns a pandas DataFrame; otherwise returns a list of dictionaries.

    Returns:
    --------
    pandas.DataFrame or list[dict]
    """
    sql = "SELECT * FROM public.attack_coding ORDER BY id;"
    cursor.execute(sql)
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    df = pd.DataFrame(rows, columns=colnames)
    return df if as_df else df.to_dict(orient='records')


get_all_attack_codings = show_attack_coding


def get_attack_codings_by_attack(attack_number, as_df=True):
    """
    READ: Retrieves all attack coding records matching a specific attack_number.
    """
    sql = "SELECT * FROM public.attack_coding WHERE attack_number = %s ORDER BY id;"
    cursor.execute(sql, (attack_number,))
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    df = pd.DataFrame(rows, columns=colnames)
    return df if as_df else df.to_dict(orient='records')


def get_attack_codings_by_rator(rator_name, as_df=True):
    """
    READ: Retrieves all attack coding records for a specific rator_name.
    """
    sql = "SELECT * FROM public.attack_coding WHERE rator_name = %s ORDER BY id;"
    cursor.execute(sql, (rator_name,))
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    df = pd.DataFrame(rows, columns=colnames)
    return df if as_df else df.to_dict(orient='records')


def get_attack_codings_with_details():
    """
    READ: Retrieves attack codings joined with their corresponding attack details.
    """
    sql = """
    SELECT 
        c.id AS coding_id,
        c.attack_number,
        a.attack AS attack_name,
        a.how,
        a.dataset,
        a.reidentification,
        a.risk_type,
        c.rator_name,
        c.scenario_name
    FROM public.attack_coding c
    LEFT JOIN public.attacks a ON c.attack_number = a.no
    ORDER BY c.id;
    """
    cursor.execute(sql)
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    return pd.DataFrame(rows, columns=colnames)


# 3. UPDATE
def update_attack_coding(coding_id, attack_number=None, rator_name=None, scenario_name=None):
    """
    UPDATE: Updates an existing attack coding record by its id.
    Only specified (non-None) parameters will be updated.

    Parameters:
    -----------
    coding_id : int
        The primary key ID of the record to update.
    attack_number : int, optional
        Updated foreign key attack_number.
    rator_name : str, optional
        Updated rator/coder name.
    scenario_name : str, optional
        Updated scenario name.

    Returns:
    --------
    bool
        True if the record was updated, False if not found or no changes made.
    """
    fields = []
    values = []

    if attack_number is not None:
        fields.append("attack_number = %s")
        values.append(attack_number)
    if rator_name is not None:
        fields.append("rator_name = %s")
        values.append(rator_name)
    if scenario_name is not None:
        fields.append("scenario_name = %s")
        values.append(scenario_name)

    if not fields:
        print("No fields provided to update.")
        return False

    values.append(coding_id)
    sql = f"""
    UPDATE public.attack_coding
    SET {', '.join(fields)}
    WHERE id = %s;
    """
    cursor.execute(sql, tuple(values))
    updated = cursor.rowcount > 0
    if updated:
        print(f"Attack coding record with id {coding_id} updated successfully.")
    else:
        print(f"No attack coding record found with id {coding_id}.")
    return updated


# 4. DELETE
def delete_attack_coding(coding_id):
    """
    DELETE: Deletes an attack coding record by its id.

    Parameters:
    -----------
    coding_id : int
        The primary key ID of the record to delete.

    Returns:
    --------
    bool
        True if the record was deleted, False if not found.
    """
    sql = "DELETE FROM public.attack_coding WHERE id = %s;"
    cursor.execute(sql, (coding_id,))
    deleted = cursor.rowcount > 0
    if deleted:
        print(f"Attack coding record with id {coding_id} deleted successfully.")
    else:
        print(f"No attack coding record found with id {coding_id}.")
    return deleted


def delete_attack_codings_by_attack(attack_number):
    """
    DELETE: Deletes all attack coding records matching a given attack_number.

    Returns:
    --------
    int
        Number of records deleted.
    """
    sql = "DELETE FROM public.attack_coding WHERE attack_number = %s;"
    cursor.execute(sql, (attack_number,))
    count = cursor.rowcount
    print(f"Deleted {count} coding record(s) for attack_number {attack_number}.")
    return count


def clear_attack_coding_table():
    """
    DELETE / TRUNCATE: Clears all records from the public.attack_coding table.
    """
    sql = "TRUNCATE TABLE public.attack_coding RESTART IDENTITY;"
    cursor.execute(sql)
    print("Table 'attack_coding' truncated successfully.")


# Excel upload helper for attack_coding
def save_attack_coding_from_excel(file_path=None, sheet_name=0, create_table=True):
    """
    Reads coding data from an Excel file (.xlsx, .xls, .xlsm, .xlsb) or DataFrame
    and saves the records into the public.attack_coding table.
    """
    if file_path is None:
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk._default_root
            created_root = False
            if root is None:
                root = tk.Tk()
                root.withdraw()
                created_root = True
            file_path = filedialog.askopenfilename(
                title="Select Excel File to Upload to Attack Coding Table",
                filetypes=[
                    ("Excel files", "*.xlsx *.xls *.xlsm *.xlsb"),
                    ("All files", "*.*")
                ]
            )
            if created_root:
                root.destroy()
            if not file_path:
                print("No file selected for upload.")
                return pd.DataFrame()
        except Exception as e:
            raise ValueError(f"No file_path provided and unable to open file dialog: {e}")

    if isinstance(file_path, pd.DataFrame):
        df = file_path.copy()
    else:
        df = pd.read_excel(file_path, sheet_name=sheet_name)

    if df.empty:
        print("The Excel file is empty.")
        return df

    if create_table:
        create_attack_coding_table()

    col_map = {}
    aliases = {
        'id': {'id', 'coding_id', 'code_id', 'sl_no', 's_no'},
        'attack_number': {'attack_number', 'attack_no', 'attack_id', 'attack_num', 'attack', 'no', 'number'},
        'rator_name': {'rator_name', 'rater_name', 'rator', 'rater', 'coder', 'coder_name', 'evaluator'},
        'scenario_name': {'scenario_name', 'scenario', 'category', 'scenario_title', 'test_scenario'}
    }

    for orig_col in df.columns:
        norm_col = str(orig_col).strip().lower().replace(' ', '_').replace('-', '_').replace('.', '')
        for target_field, match_set in aliases.items():
            if norm_col in match_set or norm_col == target_field:
                col_map[target_field] = orig_col
                break

    if 'attack_number' not in col_map:
        num_cols = len(df.columns)
        if num_cols >= 3:
            pos_fields = ['attack_number', 'rator_name', 'scenario_name']
            for i, fld in enumerate(pos_fields):
                col_map[fld] = df.columns[i]

    inserted_count = 0
    records_to_insert = []

    for idx, row in df.iterrows():
        def clean_str(val):
            if pd.isna(val) or val is None or str(val).strip().lower() in ('nan', 'none', 'null', 'nat', ''):
                return None
            return str(val).strip()

        id_val = None
        if 'id' in col_map:
            raw_id = row[col_map['id']]
            if pd.notna(raw_id) and raw_id is not None and str(raw_id).strip().lower() not in ('nan', 'none', 'null', ''):
                try:
                    id_val = int(float(raw_id))
                except (ValueError, TypeError):
                    id_val = None

        att_no_val = None
        if 'attack_number' in col_map:
            raw_att = row[col_map['attack_number']]
            if pd.notna(raw_att) and raw_att is not None and str(raw_att).strip().lower() not in ('nan', 'none', 'null', ''):
                try:
                    att_no_val = int(float(raw_att))
                except (ValueError, TypeError):
                    att_no_val = None

        rator_val = clean_str(row[col_map['rator_name']]) if 'rator_name' in col_map else None
        scenario_val = clean_str(row[col_map['scenario_name']]) if 'scenario_name' in col_map else None

        if att_no_val is None and rator_val is None and scenario_val is None:
            continue

        if id_val is not None:
            sql = """
            INSERT INTO public.attack_coding (id, attack_number, rator_name, scenario_name)
            VALUES (%s, %s, %s, %s);
            """
            cursor.execute(sql, (id_val, att_no_val, rator_val, scenario_val))
        else:
            sql = """
            INSERT INTO public.attack_coding (attack_number, rator_name, scenario_name)
            VALUES (%s, %s, %s);
            """
            cursor.execute(sql, (att_no_val, rator_val, scenario_val))

        inserted_count += 1
        records_to_insert.append({
            'id': id_val,
            'attack_number': att_no_val,
            'rator_name': rator_val,
            'scenario_name': scenario_val
        })

    print(f"Successfully saved {inserted_count} record(s) to 'attack_coding' table.")
    return pd.DataFrame(records_to_insert)


def get_rating_conflicts(coder1=None, coder2=None, attack=None):
    """
    Retrieves all attacks that have different scenario names assigned by different coders.
    Returns a table view (pandas DataFrame) containing all columns of the attacks table,
    plus scenario_name1 of coder_name1 and scenario_name2 of coder_name2.

    Parameters:
    -----------
    coder1 : str, optional
        Specific name of the first rator/coder to compare.
    coder2 : str, optional
        Specific name of the second rator/coder to compare.
    attack : int or str, optional
        Specific attack number (int) or attack name (str) to filter by.

    Returns:
    --------
    pandas.DataFrame
        Table view with columns:
        - no
        - attack
        - how
        - dataset
        - reidentification
        - risk_type
        - coder_name1
        - scenario_name1
        - coder_name2
        - scenario_name2
    """
    params = []

    base_sql = """
    SELECT 
        a.no,
        a.attack,
        a.how,
        a.dataset,
        a.reidentification,
        a.risk_type,
        c1.rator_name AS coder_name1,
        c1.scenario_name AS scenario_name1,
        c2.rator_name AS coder_name2,
        c2.scenario_name AS scenario_name2
    FROM public.attacks a
    """

    where_clauses = ["c1.scenario_name IS DISTINCT FROM c2.scenario_name"]

    if coder1 and coder2:
        join_sql = """
        JOIN public.attack_coding c1 ON a.no = c1.attack_number AND c1.rator_name = %s
        JOIN public.attack_coding c2 ON a.no = c2.attack_number AND c2.rator_name = %s
        """
        params.extend([coder1, coder2])
    elif coder1 and not coder2:
        join_sql = """
        JOIN public.attack_coding c1 ON a.no = c1.attack_number AND c1.rator_name = %s
        JOIN public.attack_coding c2 ON a.no = c2.attack_number AND c1.rator_name != c2.rator_name
        """
        params.append(coder1)
    elif coder2 and not coder1:
        join_sql = """
        JOIN public.attack_coding c1 ON a.no = c1.attack_number AND c1.rator_name != c2.rator_name
        JOIN public.attack_coding c2 ON a.no = c2.attack_number AND c2.rator_name = %s
        """
        params.append(coder2)
    else:
        join_sql = """
        JOIN public.attack_coding c1 ON a.no = c1.attack_number
        JOIN public.attack_coding c2 ON a.no = c2.attack_number AND c1.rator_name < c2.rator_name
        """

    if attack is not None:
        if isinstance(attack, int) or (isinstance(attack, str) and str(attack).isdigit()):
            where_clauses.append("a.no = %s")
            params.append(int(attack))
        else:
            where_clauses.append("a.attack = %s")
            params.append(str(attack))

    sql = f"{base_sql} {join_sql} WHERE {' AND '.join(where_clauses)} ORDER BY a.no, c1.rator_name, c2.rator_name;"

    cursor.execute(sql, tuple(params))
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    df = pd.DataFrame(rows, columns=colnames)
    return df


# Aliases for convenience
get_conflicting_attack_codings = get_rating_conflicts
get_attacks_with_different_scenarios = get_rating_conflicts


def correct_conflict(attack, coder1=None, coder2=None, category=None):
    """
    Resolves rating conflicts for an attack by updating the scenario_name
    to the agreed category for the specified coders (or all coders for that attack).

    Parameters:
    -----------
    attack : int or str
        The attack number (int) or attack name (str).
    coder1 : str, optional
        First rator/coder to update.
    coder2 : str, optional
        Second rator/coder to update.
    category : str
        The agreed scenario / category name to set.

    Returns:
    --------
    int
        Number of updated coding records.
    """
    attack_number = None
    if isinstance(attack, int) or (isinstance(attack, str) and str(attack).isdigit()):
        attack_number = int(attack)
    else:
        cursor.execute("SELECT no FROM public.attacks WHERE attack = %s LIMIT 1;", (str(attack),))
        row = cursor.fetchone()
        if row:
            attack_number = row[0]
        else:
            print(f"Attack '{attack}' not found.")
            return 0

    if coder1 and coder2:
        sql = """
        UPDATE public.attack_coding
        SET scenario_name = %s
        WHERE attack_number = %s AND rator_name IN (%s, %s);
        """
        cursor.execute(sql, (category, attack_number, coder1, coder2))
    elif coder1:
        sql = """
        UPDATE public.attack_coding
        SET scenario_name = %s
        WHERE attack_number = %s AND rator_name = %s;
        """
        cursor.execute(sql, (category, attack_number, coder1))
    else:
        sql = """
        UPDATE public.attack_coding
        SET scenario_name = %s
        WHERE attack_number = %s;
        """
        cursor.execute(sql, (category, attack_number))

    count = cursor.rowcount
    print(f"Updated {count} coding record(s) for attack #{attack_number} to scenario '{category}'.")
    return count



def show_taxonomy():
    """
    Retrieves all records from the public.attacks table as a pandas DataFrame.
    """
    sql = "SELECT * FROM public.attacks ORDER BY no;"
    cursor.execute(sql)
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    df = pd.DataFrame(rows, columns=colnames)
    return df


def save_attacks_from_excel(file_path=None, sheet_name=0, create_table=True):
    """
    Reads data from an uploaded Excel file (.xlsx, .xls, .xlsm, .xlsb) or DataFrame
    and saves the records into the public.attacks PostgreSQL table.

    Parameters:
    -----------
    file_path : str, Path, bytes, file-like object, pd.DataFrame, or None
        - Path to the Excel file or uploaded file buffer / stream.
        - If a pandas DataFrame is provided, it is used directly.
        - If None, an interactive file dialog is opened (if Tkinter is available)
          to allow the user to browse and select an Excel file.
    sheet_name : str or int, default 0
        The sheet name or index to read from the Excel workbook.
    create_table : bool, default True
        Whether to ensure the attacks table is created if it does not already exist.

    Returns:
    --------
    pandas.DataFrame
        DataFrame of records inserted into the database.
    """
    if file_path is None:
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk._default_root
            created_root = False
            if root is None:
                root = tk.Tk()
                root.withdraw()
                created_root = True
            file_path = filedialog.askopenfilename(
                title="Select Excel File to Upload to Attacks Table",
                filetypes=[
                    ("Excel files", "*.xlsx *.xls *.xlsm *.xlsb"),
                    ("All files", "*.*")
                ]
            )
            if created_root:
                root.destroy()
            if not file_path:
                print("No file selected for upload.")
                return pd.DataFrame()
        except Exception as e:
            raise ValueError(f"No file_path provided and unable to open file dialog: {e}")

    if isinstance(file_path, pd.DataFrame):
        df = file_path.copy()
    else:
        df = pd.read_excel(file_path, sheet_name=sheet_name)

    if df.empty:
        print("The Excel file is empty.")
        return df

    if create_table:
        create_attacks_table()

    # Column mapping with support for aliases and case-insensitivity
    col_map = {}
    aliases = {
        'no': {'no', 'id', 'attack_no', 'attack_id', 'num', 'number', 'sl_no', 's_no', 'serial_no'},
        'attack': {'attack', 'attack_name', 'attacks', 'name', 'title', 'attack_type', 'threat'},
        'how': {'how', 'how_attack', 'method', 'methodology', 'description', 'technique', 'how_to_attack', 'mechanism', 'details'},
        'dataset': {'dataset', 'dataset_name', 'data', 'datasets', 'target_dataset', 'dataset_used', 'data_source'},
        'reidentification': {'reidentification', 're_identification', 'reidentification_risk', 're_identification_risk', 'reident', 'reidentification_type', 'reidentification_method', 'reid', 're_id'},
        'risk_type': {'risk_type', 'risk', 'risktype', 'risk_category', 'risk_level', 'risk_classification', 'type_of_risk', 'risk_type_label'}
    }

    for orig_col in df.columns:
        norm_col = str(orig_col).strip().lower().replace(' ', '_').replace('-', '_').replace('.', '')
        for target_field, match_set in aliases.items():
            if norm_col in match_set or norm_col == target_field:
                col_map[target_field] = orig_col
                break

    # Fallback to positional mapping if 'attack' is not matched by column name
    if 'attack' not in col_map:
        num_cols = len(df.columns)
        if num_cols == 6:
            pos_fields = ['no', 'attack', 'how', 'dataset', 'reidentification', 'risk_type']
            for i, fld in enumerate(pos_fields):
                col_map[fld] = df.columns[i]
        elif num_cols >= 5:
            pos_fields = ['attack', 'how', 'dataset', 'reidentification', 'risk_type']
            for i, fld in enumerate(pos_fields):
                col_map[fld] = df.columns[i]

    inserted_count = 0
    records_to_insert = []

    for idx, row in df.iterrows():
        def clean_val(val):
            if pd.isna(val) or val is None or str(val).strip().lower() in ('nan', 'none', 'null', 'nat', ''):
                return None
            return str(val).strip()

        no_val = None
        if 'no' in col_map:
            raw_no = row[col_map['no']]
            if pd.notna(raw_no) and raw_no is not None and str(raw_no).strip().lower() not in ('nan', 'none', 'null', ''):
                try:
                    no_val = int(float(raw_no))
                except (ValueError, TypeError):
                    no_val = None

        attack_val = clean_val(row[col_map['attack']]) if 'attack' in col_map else None
        how_val = clean_val(row[col_map['how']]) if 'how' in col_map else None
        dataset_val = clean_val(row[col_map['dataset']]) if 'dataset' in col_map else None
        reid_val = clean_val(row[col_map['reidentification']]) if 'reidentification' in col_map else None
        risk_type_val = clean_val(row[col_map['risk_type']]) if 'risk_type' in col_map else None

        # Skip rows where all fields are empty
        if all(v is None for v in [attack_val, how_val, dataset_val, reid_val, risk_type_val]):
            continue

        if no_val is not None:
            sql = """
            INSERT INTO public.attacks (no, attack, how, dataset, reidentification, risk_type)
            VALUES (%s, %s, %s, %s, %s, %s);
            """
            cursor.execute(sql, (no_val, attack_val, how_val, dataset_val, reid_val, risk_type_val))
        else:
            sql = """
            INSERT INTO public.attacks (attack, how, dataset, reidentification, risk_type)
            VALUES (%s, %s, %s, %s, %s);
            """
            cursor.execute(sql, (attack_val, how_val, dataset_val, reid_val, risk_type_val))

        inserted_count += 1
        records_to_insert.append({
            'no': no_val,
            'attack': attack_val,
            'how': how_val,
            'dataset': dataset_val,
            'reidentification': reid_val,
            'risk_type': risk_type_val
        })

    print(f"Successfully saved {inserted_count} record(s) from Excel to 'attacks' table.")
    return pd.DataFrame(records_to_insert)


# Alias functions for convenience
upload_attacks_from_excel = save_attacks_from_excel
save_data_to_attacks_from_excel = save_attacks_from_excel


def cal_reliability(rator1=None, rator2=None, return_table=False):
    """
    Calculates the Inter-Rater Reliability (percentage of agreement on scenario_name)
    between two coders for the same attack(s).

    If rator1 and rator2 are specified:
        Calculates agreement specifically between the two coders.
        Formula: (Number of Agreed Scenarios / Total Common Attacks Evaluated) * 100

    If rator1 and rator2 are None:
        Calculates the pairwise percentage of agreement for all pairs of raters
        in the attack_coding table.

    Parameters:
    -----------
    rator1 : str, optional
        Name of the first rator / coder.
    rator2 : str, optional
        Name of the second rator / coder.
    return_table : bool, default False
        If True when comparing two specific raters, returns a detailed dictionary
        containing the percentage, counts, and comparison DataFrame.

    Returns:
    --------
    float or pandas.DataFrame or dict
        - If rator1 & rator2 given and return_table=False: float percentage of agreement (e.g. 80.0)
        - If rator1 & rator2 given and return_table=True: dict with summary and detailed DataFrame
        - If rator1 & rator2 are None: pandas.DataFrame containing pairwise agreement for all rater pairs
    """
    if rator1 is not None and rator2 is not None:
        sql = """
        SELECT 
            a.no,
            a.attack,
            a.how,
            a.dataset,
            a.reidentification,
            a.risk_type,
            c1.rator_name AS rator1,
            c1.scenario_name AS scenario1,
            c2.rator_name AS rator2,
            c2.scenario_name AS scenario2,
            (CASE 
                WHEN TRIM(LOWER(c1.scenario_name)) = TRIM(LOWER(c2.scenario_name)) THEN 1 
                ELSE 0 
             END) AS is_agreement
        FROM public.attacks a
        JOIN public.attack_coding c1 ON a.no = c1.attack_number AND c1.rator_name = %s
        JOIN public.attack_coding c2 ON a.no = c2.attack_number AND c2.rator_name = %s
        ORDER BY a.no;
        """
        cursor.execute(sql, (str(rator1), str(rator2)))
        rows = cursor.fetchall()
        colnames = [desc[0] for desc in cursor.description]
        df = pd.DataFrame(rows, columns=colnames)

        total_common = len(df)
        if total_common == 0:
            print(f"No common attacks found coded by both '{rator1}' and '{rator2}'.")
            return 0.0 if not return_table else {'percentage_agreement': 0.0, 'total_common': 0, 'agreed': 0, 'disagreed': 0, 'details': df}

        agreed_count = int(df['is_agreement'].sum())
        disagreed_count = total_common - agreed_count
        percentage_agreement = round((agreed_count / total_common) * 100.0, 2)

        print(f"\n=======================================================")
        print(f" Inter-Rater Reliability: '{rator1}' vs '{rator2}'")
        print(f"=======================================================")
        print(f" Total common attacks evaluated : {total_common}")
        print(f" Agreed scenarios               : {agreed_count}")
        print(f" Disagreed scenarios            : {disagreed_count}")
        print(f" Percentage of Agreement        : {percentage_agreement:.2f}%")
        print(f"=======================================================\n")

        if return_table:
            return {
                'percentage_agreement': percentage_agreement,
                'total_common': total_common,
                'agreed': agreed_count,
                'disagreed': disagreed_count,
                'details': df
            }
        return percentage_agreement

    # Pairwise comparison across all raters
    sql = """
    SELECT DISTINCT rator_name 
    FROM public.attack_coding 
    WHERE rator_name IS NOT NULL 
    ORDER BY rator_name;
    """
    cursor.execute(sql)
    raters = [row[0] for row in cursor.fetchall()]

    if len(raters) < 2:
        print("At least 2 distinct raters are required to calculate pairwise inter-rater reliability.")
        return pd.DataFrame(columns=['rator1', 'rator2', 'total_common_attacks', 'agreed_count', 'disagreed_count', 'agreement_percentage'])

    results = []
    for i in range(len(raters)):
        for j in range(i + 1, len(raters)):
            r1, r2 = raters[i], raters[j]
            pair_sql = """
            SELECT 
                (CASE 
                    WHEN TRIM(LOWER(c1.scenario_name)) = TRIM(LOWER(c2.scenario_name)) THEN 1 
                    ELSE 0 
                 END) AS is_agreement
            FROM public.attacks a
            JOIN public.attack_coding c1 ON a.no = c1.attack_number AND c1.rator_name = %s
            JOIN public.attack_coding c2 ON a.no = c2.attack_number AND c2.rator_name = %s;
            """
            cursor.execute(pair_sql, (r1, r2))
            pair_rows = cursor.fetchall()
            total_pair = len(pair_rows)
            if total_pair > 0:
                agreed_pair = sum(row[0] for row in pair_rows)
                disagreed_pair = total_pair - agreed_pair
                pct_pair = round((agreed_pair / total_pair) * 100.0, 2)
            else:
                agreed_pair = 0
                disagreed_pair = 0
                pct_pair = 0.0

            results.append({
                'rator1': r1,
                'rator2': r2,
                'total_common_attacks': total_pair,
                'agreed_count': agreed_pair,
                'disagreed_count': disagreed_pair,
                'agreement_percentage': pct_pair
            })

    summary_df = pd.DataFrame(results)
    print("\nPairwise Inter-Rater Reliability Summary:")
    print(summary_df.to_string(index=False))
    return summary_df


# Aliases for convenience
calculate_inter_rater_reliability = cal_reliability
cal_inter_rater_reliability = cal_reliability
calculate_reliability = cal_reliability


# ============================================
# Table & CRUD for 'risktype_rating' table
# ============================================

def create_risktype_rating_table():
    """
    Creates the 'risktype_rating' table in PostgreSQL database.
    Column headings:
    - id: SERIAL PRIMARY KEY
    - rator_name: VARCHAR(255)
    - model_name: VARCHAR(255)
    - risk_type1: VARCHAR(255)
    - risk_type2: VARCHAR(255)
    - risk_type3: VARCHAR(255)
    - risk_type4: VARCHAR(255)
    - risk_type5: VARCHAR(255)
    """
    sql = """
    CREATE TABLE IF NOT EXISTS public.risktype_rating (
        id SERIAL PRIMARY KEY,
        rator_name VARCHAR(255),
        model_name VARCHAR(255),
        risk_type1 VARCHAR(255),
        risk_type2 VARCHAR(255),
        risk_type3 VARCHAR(255),
        risk_type4 VARCHAR(255),
        risk_type5 VARCHAR(255)
    );
    """
    cursor.execute(sql)
    print("Table 'risktype_rating' created successfully or already exists.")


# 1. CREATE
def insert_risktype_rating(rator_name=None, model_name=None, risk_type1=None, risk_type2=None, 
                           risk_type3=None, risk_type4=None, risk_type5=None, id=None):
    """
    CREATE: Inserts a new record into the public.risktype_rating table.
    Can accept individual parameters or a dictionary.

    Parameters:
    -----------
    rator_name : str or dict
        Name of the rator / evaluator, or dictionary containing fields.
    model_name : str, optional
        Name of the model being evaluated.
    risk_type1 : str or float/int, optional
        Rating or label for risk type 1.
    risk_type2 : str or float/int, optional
        Rating or label for risk type 2.
    risk_type3 : str or float/int, optional
        Rating or label for risk type 3.
    risk_type4 : str or float/int, optional
        Rating or label for risk type 4.
    risk_type5 : str or float/int, optional
        Rating or label for risk type 5.
    id : int, optional
        Explicit primary key id (if omitted, SERIAL auto-generates it).

    Returns:
    --------
    int
        The primary key 'id' of the inserted record.
    """
    if isinstance(rator_name, dict):
        d = rator_name
        id = d.get('id', d.get('ID'))
        rator_name = d.get('rator_name', d.get('rater_name', d.get('rator', d.get('rater', d.get('coder', d.get('Rator Name'))))))
        model_name = d.get('model_name', d.get('model', d.get('Model Name', d.get('Model'))))
        risk_type1 = d.get('risk_type1', d.get('risk_type_1', d.get('risk1', d.get('Risk Type 1', d.get('Risk 1')))))
        risk_type2 = d.get('risk_type2', d.get('risk_type_2', d.get('risk2', d.get('Risk Type 2', d.get('Risk 2')))))
        risk_type3 = d.get('risk_type3', d.get('risk_type_3', d.get('risk3', d.get('Risk Type 3', d.get('Risk 3')))))
        risk_type4 = d.get('risk_type4', d.get('risk_type_4', d.get('risk4', d.get('Risk Type 4', d.get('Risk 4')))))
        risk_type5 = d.get('risk_type5', d.get('risk_type_5', d.get('risk5', d.get('Risk Type 5', d.get('Risk 5')))))

    create_risktype_rating_table()

    def clean(v):
        if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip().lower() in ('nan', 'none', 'null', ''):
            return None
        return str(v).strip()

    rator_name = clean(rator_name)
    model_name = clean(model_name)
    risk_type1 = clean(risk_type1)
    risk_type2 = clean(risk_type2)
    risk_type3 = clean(risk_type3)
    risk_type4 = clean(risk_type4)
    risk_type5 = clean(risk_type5)

    if id is not None:
        sql = """
        INSERT INTO public.risktype_rating (id, rator_name, model_name, risk_type1, risk_type2, risk_type3, risk_type4, risk_type5)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id;
        """
        cursor.execute(sql, (id, rator_name, model_name, risk_type1, risk_type2, risk_type3, risk_type4, risk_type5))
    else:
        sql = """
        INSERT INTO public.risktype_rating (rator_name, model_name, risk_type1, risk_type2, risk_type3, risk_type4, risk_type5)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        RETURNING id;
        """
        cursor.execute(sql, (rator_name, model_name, risk_type1, risk_type2, risk_type3, risk_type4, risk_type5))

    new_id = cursor.fetchone()[0]
    print(f"Risk type rating record created successfully with id: {new_id}.")
    return new_id


create_risktype_rating = insert_risktype_rating


# 2. READ
def get_risktype_rating(rating_id):
    """
    READ: Retrieves a single risktype_rating record by its id.
    
    Returns:
    --------
    dict or None
        Dictionary of the record, or None if not found.
    """
    sql = "SELECT id, rator_name, model_name, risk_type1, risk_type2, risk_type3, risk_type4, risk_type5 FROM public.risktype_rating WHERE id = %s;"
    cursor.execute(sql, (rating_id,))
    row = cursor.fetchone()
    if row:
        colnames = [desc[0] for desc in cursor.description]
        return dict(zip(colnames, row))
    return None


get_risktype_rating_by_id = get_risktype_rating


def show_risktype_rating(as_df=True):
    """
    READ: Retrieves all records from the public.risktype_rating table.
    
    Parameters:
    -----------
    as_df : bool, default True
        If True, returns a pandas DataFrame; otherwise returns a list of dictionaries.

    Returns:
    --------
    pandas.DataFrame or list[dict]
    """
    sql = "SELECT * FROM public.risktype_rating ORDER BY id;"
    cursor.execute(sql)
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    df = pd.DataFrame(rows, columns=colnames)
    return df if as_df else df.to_dict(orient='records')


get_all_risktype_ratings = show_risktype_rating


def get_risktype_ratings_by_rator(rator_name, as_df=True):
    """
    READ: Retrieves all risk type rating records for a specific rator_name.
    """
    sql = "SELECT * FROM public.risktype_rating WHERE rator_name = %s ORDER BY id;"
    cursor.execute(sql, (str(rator_name),))
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    df = pd.DataFrame(rows, columns=colnames)
    return df if as_df else df.to_dict(orient='records')


def get_risktype_ratings_by_model(model_name, as_df=True):
    """
    READ: Retrieves all risk type rating records for a specific model_name.
    """
    sql = "SELECT * FROM public.risktype_rating WHERE model_name = %s ORDER BY id;"
    cursor.execute(sql, (str(model_name),))
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    df = pd.DataFrame(rows, columns=colnames)
    return df if as_df else df.to_dict(orient='records')


# 3. UPDATE
def update_risktype_rating(rating_id, rator_name=None, model_name=None, 
                           risk_type1=None, risk_type2=None, risk_type3=None, 
                           risk_type4=None, risk_type5=None):
    """
    UPDATE: Updates an existing risktype_rating record by its id.
    Only specified (non-None) parameters will be updated.

    Parameters:
    -----------
    rating_id : int
        The primary key ID of the record to update.
    rator_name : str, optional
        Updated rator name.
    model_name : str, optional
        Updated model name.
    risk_type1 ... risk_type5 : str, optional
        Updated risk ratings for risk types 1-5.

    Returns:
    --------
    bool
        True if the record was updated, False if not found or no changes made.
    """
    fields = []
    values = []

    if rator_name is not None:
        fields.append("rator_name = %s")
        values.append(str(rator_name))
    if model_name is not None:
        fields.append("model_name = %s")
        values.append(str(model_name))
    if risk_type1 is not None:
        fields.append("risk_type1 = %s")
        values.append(str(risk_type1))
    if risk_type2 is not None:
        fields.append("risk_type2 = %s")
        values.append(str(risk_type2))
    if risk_type3 is not None:
        fields.append("risk_type3 = %s")
        values.append(str(risk_type3))
    if risk_type4 is not None:
        fields.append("risk_type4 = %s")
        values.append(str(risk_type4))
    if risk_type5 is not None:
        fields.append("risk_type5 = %s")
        values.append(str(risk_type5))

    if not fields:
        print("No fields provided to update.")
        return False

    values.append(rating_id)
    sql = f"""
    UPDATE public.risktype_rating
    SET {', '.join(fields)}
    WHERE id = %s;
    """
    cursor.execute(sql, tuple(values))
    updated = cursor.rowcount > 0
    if updated:
        print(f"Risk type rating record with id {rating_id} updated successfully.")
    else:
        print(f"No risk type rating record found with id {rating_id}.")
    return updated


# 4. DELETE
def delete_risktype_rating(rating_id):
    """
    DELETE: Deletes a risktype_rating record by its id.

    Parameters:
    -----------
    rating_id : int
        The primary key ID of the record to delete.

    Returns:
    --------
    bool
        True if the record was deleted, False if not found.
    """
    sql = "DELETE FROM public.risktype_rating WHERE id = %s;"
    cursor.execute(sql, (rating_id,))
    deleted = cursor.rowcount > 0
    if deleted:
        print(f"Risk type rating record with id {rating_id} deleted successfully.")
    else:
        print(f"No risk type rating record found with id {rating_id}.")
    return deleted


def delete_risktype_ratings_by_model(model_name):
    """
    DELETE: Deletes all rating records for a given model_name.

    Returns:
    --------
    int
        Number of records deleted.
    """
    sql = "DELETE FROM public.risktype_rating WHERE model_name = %s;"
    cursor.execute(sql, (str(model_name),))
    count = cursor.rowcount
    print(f"Deleted {count} risk type rating record(s) for model '{model_name}'.")
    return count


def delete_risktype_ratings_by_rator(rator_name):
    """
    DELETE: Deletes all rating records for a given rator_name.

    Returns:
    --------
    int
        Number of records deleted.
    """
    sql = "DELETE FROM public.risktype_rating WHERE rator_name = %s;"
    cursor.execute(sql, (str(rator_name),))
    count = cursor.rowcount
    print(f"Deleted {count} risk type rating record(s) for rator '{rator_name}'.")
    return count


def clear_risktype_rating_table():
    """
    DELETE / TRUNCATE: Clears all records from the public.risktype_rating table.
    """
    sql = "TRUNCATE TABLE public.risktype_rating RESTART IDENTITY;"
    cursor.execute(sql)
    print("Table 'risktype_rating' truncated successfully.")


# Excel upload helper for risktype_rating
def save_risktype_rating_from_excel(file_path=None, sheet_name=0, create_table=True):
    """
    Reads risk type rating data from an Excel file (.xlsx, .xls, .xlsm, .xlsb) or DataFrame
    and saves the records into the public.risktype_rating table.
    """
    if file_path is None:
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk._default_root
            created_root = False
            if root is None:
                root = tk.Tk()
                root.withdraw()
                created_root = True
            file_path = filedialog.askopenfilename(
                title="Select Excel File to Upload to Risk Type Rating Table",
                filetypes=[
                    ("Excel files", "*.xlsx *.xls *.xlsm *.xlsb"),
                    ("All files", "*.*")
                ]
            )
            if created_root:
                root.destroy()
            if not file_path:
                print("No file selected for upload.")
                return pd.DataFrame()
        except Exception as e:
            raise ValueError(f"No file_path provided and unable to open file dialog: {e}")

    if isinstance(file_path, pd.DataFrame):
        df = file_path.copy()
    else:
        df = pd.read_excel(file_path, sheet_name=sheet_name)

    if df.empty:
        print("The Excel file is empty.")
        return df

    if create_table:
        create_risktype_rating_table()

    col_map = {}
    aliases = {
        'id': {'id', 'rating_id', 'sl_no', 's_no', 'no'},
        'rator_name': {'rator_name', 'rater_name', 'rator', 'rater', 'coder', 'evaluator', 'user'},
        'model_name': {'model_name', 'model', 'algorithm', 'model_type', 'technique'},
        'risk_type1': {'risk_type1', 'risk_type_1', 'risk1', 'risk_1', 'rt1', 'risktype1'},
        'risk_type2': {'risk_type2', 'risk_type_2', 'risk2', 'risk_2', 'rt2', 'risktype2'},
        'risk_type3': {'risk_type3', 'risk_type_3', 'risk3', 'risk_3', 'rt3', 'risktype3'},
        'risk_type4': {'risk_type4', 'risk_type_4', 'risk4', 'risk_4', 'rt4', 'risktype4'},
        'risk_type5': {'risk_type5', 'risk_type_5', 'risk5', 'risk_5', 'rt5', 'risktype5'}
    }

    for orig_col in df.columns:
        norm_col = str(orig_col).strip().lower().replace(' ', '_').replace('-', '_').replace('.', '')
        for target_field, match_set in aliases.items():
            if norm_col in match_set or norm_col == target_field:
                col_map[target_field] = orig_col
                break

    if 'rator_name' not in col_map or 'model_name' not in col_map:
        num_cols = len(df.columns)
        if num_cols >= 7:
            pos_fields = ['rator_name', 'model_name', 'risk_type1', 'risk_type2', 'risk_type3', 'risk_type4', 'risk_type5']
            for i, fld in enumerate(pos_fields):
                col_map[fld] = df.columns[i]

    inserted_count = 0
    records_to_insert = []

    for idx, row in df.iterrows():
        def clean_str(val):
            if pd.isna(val) or val is None or str(val).strip().lower() in ('nan', 'none', 'null', 'nat', ''):
                return None
            return str(val).strip()

        id_val = None
        if 'id' in col_map:
            raw_id = row[col_map['id']]
            if pd.notna(raw_id) and raw_id is not None and str(raw_id).strip().lower() not in ('nan', 'none', 'null', ''):
                try:
                    id_val = int(float(raw_id))
                except (ValueError, TypeError):
                    id_val = None

        r_name = clean_str(row[col_map['rator_name']]) if 'rator_name' in col_map else None
        m_name = clean_str(row[col_map['model_name']]) if 'model_name' in col_map else None
        rt1 = clean_str(row[col_map['risk_type1']]) if 'risk_type1' in col_map else None
        rt2 = clean_str(row[col_map['risk_type2']]) if 'risk_type2' in col_map else None
        rt3 = clean_str(row[col_map['risk_type3']]) if 'risk_type3' in col_map else None
        rt4 = clean_str(row[col_map['risk_type4']]) if 'risk_type4' in col_map else None
        rt5 = clean_str(row[col_map['risk_type5']]) if 'risk_type5' in col_map else None

        if r_name is None and m_name is None and all(v is None for v in [rt1, rt2, rt3, rt4, rt5]):
            continue

        if id_val is not None:
            sql = """
            INSERT INTO public.risktype_rating (id, rator_name, model_name, risk_type1, risk_type2, risk_type3, risk_type4, risk_type5)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
            """
            cursor.execute(sql, (id_val, r_name, m_name, rt1, rt2, rt3, rt4, rt5))
        else:
            sql = """
            INSERT INTO public.risktype_rating (rator_name, model_name, risk_type1, risk_type2, risk_type3, risk_type4, risk_type5)
            VALUES (%s, %s, %s, %s, %s, %s, %s);
            """
            cursor.execute(sql, (r_name, m_name, rt1, rt2, rt3, rt4, rt5))

        inserted_count += 1
        records_to_insert.append({
            'id': id_val,
            'rator_name': r_name,
            'model_name': m_name,
            'risk_type1': rt1,
            'risk_type2': rt2,
            'risk_type3': rt3,
            'risk_type4': rt4,
            'risk_type5': rt5
        })

    print(f"Successfully saved {inserted_count} record(s) to 'risktype_rating' table.")
    return pd.DataFrame(records_to_insert)


# =========================================================================
# Conflicts & Inter-Rater Reliability for 'risktype_rating' table
# =========================================================================

def get_risktype_rating_conflicts(rator1=None, rator2=None, model_name=None):
    """
    Retrieves all model evaluations where different raters have conflicting risk type ratings.
    Returns a table view (pandas DataFrame) with columns comparing risk_type1 through risk_type5
    for the two raters, highlighting which risk types have conflicts.

    Parameters:
    -----------
    rator1 : str, optional
        Specific name of the first rator to compare.
    rator2 : str, optional
        Specific name of the second rator to compare.
    model_name : str, optional
        Specific model name to filter by.

    Returns:
    --------
    pandas.DataFrame
        Table view comparing ratings and showing conflict indicators.
    """
    params = []
    base_sql = """
    SELECT 
        r1.model_name,
        r1.rator_name AS rator1,
        r2.rator_name AS rator2,
        r1.risk_type1 AS risk1_rator1,
        r2.risk_type1 AS risk1_rator2,
        (CASE WHEN TRIM(LOWER(COALESCE(r1.risk_type1, ''))) <> TRIM(LOWER(COALESCE(r2.risk_type1, ''))) THEN 1 ELSE 0 END) AS conflict_risk1,
        r1.risk_type2 AS risk2_rator1,
        r2.risk_type2 AS risk2_rator2,
        (CASE WHEN TRIM(LOWER(COALESCE(r1.risk_type2, ''))) <> TRIM(LOWER(COALESCE(r2.risk_type2, ''))) THEN 1 ELSE 0 END) AS conflict_risk2,
        r1.risk_type3 AS risk3_rator1,
        r2.risk_type3 AS risk3_rator2,
        (CASE WHEN TRIM(LOWER(COALESCE(r1.risk_type3, ''))) <> TRIM(LOWER(COALESCE(r2.risk_type3, ''))) THEN 1 ELSE 0 END) AS conflict_risk3,
        r1.risk_type4 AS risk4_rator1,
        r2.risk_type4 AS risk4_rator2,
        (CASE WHEN TRIM(LOWER(COALESCE(r1.risk_type4, ''))) <> TRIM(LOWER(COALESCE(r2.risk_type4, ''))) THEN 1 ELSE 0 END) AS conflict_risk4,
        r1.risk_type5 AS risk5_rator1,
        r2.risk_type5 AS risk5_rator2,
        (CASE WHEN TRIM(LOWER(COALESCE(r1.risk_type5, ''))) <> TRIM(LOWER(COALESCE(r2.risk_type5, ''))) THEN 1 ELSE 0 END) AS conflict_risk5
    FROM public.risktype_rating r1
    """

    where_clauses = [
        """(
            TRIM(LOWER(COALESCE(r1.risk_type1, ''))) <> TRIM(LOWER(COALESCE(r2.risk_type1, ''))) OR
            TRIM(LOWER(COALESCE(r1.risk_type2, ''))) <> TRIM(LOWER(COALESCE(r2.risk_type2, ''))) OR
            TRIM(LOWER(COALESCE(r1.risk_type3, ''))) <> TRIM(LOWER(COALESCE(r2.risk_type3, ''))) OR
            TRIM(LOWER(COALESCE(r1.risk_type4, ''))) <> TRIM(LOWER(COALESCE(r2.risk_type4, ''))) OR
            TRIM(LOWER(COALESCE(r1.risk_type5, ''))) <> TRIM(LOWER(COALESCE(r2.risk_type5, '')))
        )"""
    ]

    if rator1 and rator2:
        join_sql = """
        JOIN public.risktype_rating r2 
          ON r1.model_name = r2.model_name 
         AND r1.rator_name = %s 
         AND r2.rator_name = %s
        """
        params.extend([str(rator1), str(rator2)])
    elif rator1 and not rator2:
        join_sql = """
        JOIN public.risktype_rating r2 
          ON r1.model_name = r2.model_name 
         AND r1.rator_name = %s 
         AND r1.rator_name != r2.rator_name
        """
        params.append(str(rator1))
    elif rator2 and not rator1:
        join_sql = """
        JOIN public.risktype_rating r2 
          ON r1.model_name = r2.model_name 
         AND r1.rator_name != r2.rator_name 
         AND r2.rator_name = %s
        """
        params.append(str(rator2))
    else:
        join_sql = """
        JOIN public.risktype_rating r2 
          ON r1.model_name = r2.model_name 
         AND r1.rator_name < r2.rator_name
        """

    if model_name is not None:
        where_clauses.append("r1.model_name = %s")
        params.append(str(model_name))

    sql = f"{base_sql} {join_sql} WHERE {' AND '.join(where_clauses)} ORDER BY r1.model_name, r1.rator_name, r2.rator_name;"
    cursor.execute(sql, tuple(params))
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    df = pd.DataFrame(rows, columns=colnames)
    if not df.empty:
        df['total_conflicts'] = (
            df['conflict_risk1'] + df['conflict_risk2'] + 
            df['conflict_risk3'] + df['conflict_risk4'] + df['conflict_risk5']
        )
    return df


# Aliases for convenience
get_risk_type_conflicts = get_risktype_rating_conflicts
show_risktype_conflicts = get_risktype_rating_conflicts
get_conflicting_risktype_ratings = get_risktype_rating_conflicts


def cal_risktype_reliability(rator1=None, rator2=None, model_name=None, return_table=False):
    """
    Calculates the Inter-Rater Reliability (percentage of agreement across risk_type1 to risk_type5)
    between two raters (or pairwise across all raters) evaluating models.

    Calculations:
    - Per-risk-type percentage agreement for each risk type (1 to 5).
    - Overall percentage agreement across all 5 risk types.
    - Full match percentage (models where all 5 risk types agreed).

    Parameters:
    -----------
    rator1 : str, optional
        Name of the first rator.
    rator2 : str, optional
        Name of the second rator.
    model_name : str, optional
        Specific model name to filter by.
    return_table : bool, default False
        If True when comparing two specific raters, returns a detailed dictionary
        containing summary stats and the comparison DataFrame.

    Returns:
    --------
    float or pandas.DataFrame or dict
        - If rator1 & rator2 given and return_table=False: float overall agreement percentage
        - If rator1 & rator2 given and return_table=True: dict with breakdown and DataFrame
        - If rator1 & rator2 are None: pandas.DataFrame with pairwise reliability matrix
    """
    if rator1 is not None and rator2 is not None:
        params = [str(rator1), str(rator2)]
        model_clause = ""
        if model_name is not None:
            model_clause = "AND r1.model_name = %s"
            params.append(str(model_name))

        sql = f"""
        SELECT 
            r1.model_name,
            r1.rator_name AS rator1,
            r2.rator_name AS rator2,
            r1.risk_type1 AS risk1_r1, r2.risk_type1 AS risk1_r2,
            (CASE WHEN TRIM(LOWER(COALESCE(r1.risk_type1, ''))) = TRIM(LOWER(COALESCE(r2.risk_type1, ''))) THEN 1 ELSE 0 END) AS agree_risk1,
            r1.risk_type2 AS risk2_r1, r2.risk_type2 AS risk2_r2,
            (CASE WHEN TRIM(LOWER(COALESCE(r1.risk_type2, ''))) = TRIM(LOWER(COALESCE(r2.risk_type2, ''))) THEN 1 ELSE 0 END) AS agree_risk2,
            r1.risk_type3 AS risk3_r1, r2.risk_type3 AS risk3_r2,
            (CASE WHEN TRIM(LOWER(COALESCE(r1.risk_type3, ''))) = TRIM(LOWER(COALESCE(r2.risk_type3, ''))) THEN 1 ELSE 0 END) AS agree_risk3,
            r1.risk_type4 AS risk4_r1, r2.risk_type4 AS risk4_r2,
            (CASE WHEN TRIM(LOWER(COALESCE(r1.risk_type4, ''))) = TRIM(LOWER(COALESCE(r2.risk_type4, ''))) THEN 1 ELSE 0 END) AS agree_risk4,
            r1.risk_type5 AS risk5_r1, r2.risk_type5 AS risk5_r2,
            (CASE WHEN TRIM(LOWER(COALESCE(r1.risk_type5, ''))) = TRIM(LOWER(COALESCE(r2.risk_type5, ''))) THEN 1 ELSE 0 END) AS agree_risk5
        FROM public.risktype_rating r1
        JOIN public.risktype_rating r2 
          ON r1.model_name = r2.model_name 
         AND r1.rator_name = %s 
         AND r2.rator_name = %s
        {model_clause}
        ORDER BY r1.model_name;
        """
        cursor.execute(sql, tuple(params))
        rows = cursor.fetchall()
        colnames = [desc[0] for desc in cursor.description]
        df = pd.DataFrame(rows, columns=colnames)

        num_models = len(df)
        if num_models == 0:
            print(f"No common models found evaluated by both '{rator1}' and '{rator2}'.")
            return 0.0 if not return_table else {'overall_agreement_pct': 0.0, 'models_evaluated': 0, 'details': df}

        agree_r1 = int(df['agree_risk1'].sum())
        agree_r2 = int(df['agree_risk2'].sum())
        agree_r3 = int(df['agree_risk3'].sum())
        agree_r4 = int(df['agree_risk4'].sum())
        agree_r5 = int(df['agree_risk5'].sum())

        pct_r1 = round((agree_r1 / num_models) * 100.0, 2)
        pct_r2 = round((agree_r2 / num_models) * 100.0, 2)
        pct_r3 = round((agree_r3 / num_models) * 100.0, 2)
        pct_r4 = round((agree_r4 / num_models) * 100.0, 2)
        pct_r5 = round((agree_r5 / num_models) * 100.0, 2)

        total_items = num_models * 5
        total_agreed = agree_r1 + agree_r2 + agree_r3 + agree_r4 + agree_r5
        overall_pct = round((total_agreed / total_items) * 100.0, 2)

        df['total_agreed_risks'] = (
            df['agree_risk1'] + df['agree_risk2'] + 
            df['agree_risk3'] + df['agree_risk4'] + df['agree_risk5']
        )
        full_match_count = int((df['total_agreed_risks'] == 5).sum())
        full_match_pct = round((full_match_count / num_models) * 100.0, 2)

        print(f"\n============================================================")
        print(f" Inter-Rater Reliability for Risk Types: '{rator1}' vs '{rator2}'")
        print(f"============================================================")
        print(f" Total common models evaluated  : {num_models}")
        print(f" Risk Type 1 Agreement Rate     : {pct_r1:.2f}% ({agree_r1}/{num_models})")
        print(f" Risk Type 2 Agreement Rate     : {pct_r2:.2f}% ({agree_r2}/{num_models})")
        print(f" Risk Type 3 Agreement Rate     : {pct_r3:.2f}% ({agree_r3}/{num_models})")
        print(f" Risk Type 4 Agreement Rate     : {pct_r4:.2f}% ({agree_r4}/{num_models})")
        print(f" Risk Type 5 Agreement Rate     : {pct_r5:.2f}% ({agree_r5}/{num_models})")
        print(f"------------------------------------------------------------")
        print(f" Overall Risk Types Agreement   : {overall_pct:.2f}% ({total_agreed}/{total_items})")
        print(f" Full Model Agreement (5/5 risks): {full_match_pct:.2f}% ({full_match_count}/{num_models})")
        print(f"============================================================\n")

        if return_table:
            return {
                'overall_agreement_pct': overall_pct,
                'full_match_pct': full_match_pct,
                'models_evaluated': num_models,
                'total_items_compared': total_items,
                'total_items_agreed': total_agreed,
                'per_risk_agreement': {
                    'risk_type1': {'agreed': agree_r1, 'total': num_models, 'pct': pct_r1},
                    'risk_type2': {'agreed': agree_r2, 'total': num_models, 'pct': pct_r2},
                    'risk_type3': {'agreed': agree_r3, 'total': num_models, 'pct': pct_r3},
                    'risk_type4': {'agreed': agree_r4, 'total': num_models, 'pct': pct_r4},
                    'risk_type5': {'agreed': agree_r5, 'total': num_models, 'pct': pct_r5},
                },
                'details': df
            }
        return overall_pct

    # Pairwise comparison across all raters
    sql = """
    SELECT DISTINCT rator_name 
    FROM public.risktype_rating 
    WHERE rator_name IS NOT NULL 
    ORDER BY rator_name;
    """
    cursor.execute(sql)
    raters = [row[0] for row in cursor.fetchall()]

    if len(raters) < 2:
        print("At least 2 distinct raters are required to calculate pairwise risk type reliability.")
        return pd.DataFrame(columns=[
            'rator1', 'rator2', 'common_models', 
            'risk_type1_pct', 'risk_type2_pct', 'risk_type3_pct', 'risk_type4_pct', 'risk_type5_pct', 
            'overall_agreement_pct', 'full_match_pct'
        ])

    results = []
    for i in range(len(raters)):
        for j in range(i + 1, len(raters)):
            r1, r2 = raters[i], raters[j]
            pair_sql = """
            SELECT 
                (CASE WHEN TRIM(LOWER(COALESCE(r1.risk_type1, ''))) = TRIM(LOWER(COALESCE(r2.risk_type1, ''))) THEN 1 ELSE 0 END) AS a1,
                (CASE WHEN TRIM(LOWER(COALESCE(r1.risk_type2, ''))) = TRIM(LOWER(COALESCE(r2.risk_type2, ''))) THEN 1 ELSE 0 END) AS a2,
                (CASE WHEN TRIM(LOWER(COALESCE(r1.risk_type3, ''))) = TRIM(LOWER(COALESCE(r2.risk_type3, ''))) THEN 1 ELSE 0 END) AS a3,
                (CASE WHEN TRIM(LOWER(COALESCE(r1.risk_type4, ''))) = TRIM(LOWER(COALESCE(r2.risk_type4, ''))) THEN 1 ELSE 0 END) AS a4,
                (CASE WHEN TRIM(LOWER(COALESCE(r1.risk_type5, ''))) = TRIM(LOWER(COALESCE(r2.risk_type5, ''))) THEN 1 ELSE 0 END) AS a5
            FROM public.risktype_rating r1
            JOIN public.risktype_rating r2 
              ON r1.model_name = r2.model_name 
             AND r1.rator_name = %s 
             AND r2.rator_name = %s;
            """
            cursor.execute(pair_sql, (r1, r2))
            pair_rows = cursor.fetchall()
            n_models = len(pair_rows)
            if n_models > 0:
                s1 = sum(row[0] for row in pair_rows)
                s2 = sum(row[1] for row in pair_rows)
                s3 = sum(row[2] for row in pair_rows)
                s4 = sum(row[3] for row in pair_rows)
                s5 = sum(row[4] for row in pair_rows)
                total_agreed = s1 + s2 + s3 + s4 + s5
                total_items = n_models * 5
                full_matches = sum(1 for row in pair_rows if sum(row) == 5)

                results.append({
                    'rator1': r1,
                    'rator2': r2,
                    'common_models': n_models,
                    'risk_type1_pct': round((s1 / n_models) * 100.0, 2),
                    'risk_type2_pct': round((s2 / n_models) * 100.0, 2),
                    'risk_type3_pct': round((s3 / n_models) * 100.0, 2),
                    'risk_type4_pct': round((s4 / n_models) * 100.0, 2),
                    'risk_type5_pct': round((s5 / n_models) * 100.0, 2),
                    'overall_agreement_pct': round((total_agreed / total_items) * 100.0, 2),
                    'full_match_pct': round((full_matches / n_models) * 100.0, 2)
                })
            else:
                results.append({
                    'rator1': r1,
                    'rator2': r2,
                    'common_models': 0,
                    'risk_type1_pct': 0.0,
                    'risk_type2_pct': 0.0,
                    'risk_type3_pct': 0.0,
                    'risk_type4_pct': 0.0,
                    'risk_type5_pct': 0.0,
                    'overall_agreement_pct': 0.0,
                    'full_match_pct': 0.0
                })

    summary_df = pd.DataFrame(results)
    print("\nPairwise Inter-Rater Reliability for Risk Types Summary:")
    print(summary_df.to_string(index=False))
    return summary_df


# Aliases for convenience
calculate_risktype_reliability = cal_risktype_reliability
cal_risk_type_reliability = cal_risktype_reliability
calculate_risk_type_inter_rater_reliability = cal_risktype_reliability
inter_rater_reliability_risk_types = cal_risktype_reliability


# =========================================================================
# Coverage Analysis for Models over Risk Types in the Taxonomy
# =========================================================================

def is_risk_addressed(val):
    """
    Evaluates whether a rating value indicates that the model addresses the risk type (r_i = 1) or not (r_i = 0).
    """
    if val is None or pd.isna(val):
        return 0
    s = str(val).strip().lower()
    if s in ('0', '0.0', 'false', 'f', 'no', 'n', 'none', 'null', 'not addressed', 'unaddressed', 'not covered', 'na', 'n/a', '-', '', 'nan'):
        return 0
    try:
        num = float(s)
        return 1 if num > 0 else 0
    except ValueError:
        pass
    return 1


def calculate_coverage_analysis(model_name=None, rator_name=None, aggregation='majority', display=True):
    """
    Calculates and displays the Coverage Analysis for models over risk types in the taxonomy.
    
    Formula:
    --------
    For each risk type i (1 to N):
        r_i = 1 if the model addresses risk_type_i, else 0
    Coverage Analysis (Score) = sum(r_i) over all risk types in the taxonomy (i = 1 to N)
    Coverage Percentage = (sum(r_i) / N) * 100%

    Parameters:
    -----------
    model_name : str, optional
        Specific model to calculate coverage for (e.g., 'CTGAN', 'TVAE'). If None, calculates for all models.
    rator_name : str, optional
        Filter ratings by a specific rator. If None, aggregates ratings across raters according to aggregation parameter.
    aggregation : str, default 'majority'
        Method to aggregate ratings across multiple raters for a model:
        - 'majority': r_i = 1 if >= 50% of raters indicated the risk is addressed.
        - 'any': r_i = 1 if at least one rator indicated the risk is addressed.
        - 'all': r_i = 1 if all raters indicated the risk is addressed.
        - 'raw': returns individual evaluations per rator without aggregating.
    display : bool, default True
        If True, prints a formatted table and summary to standard output.

    Returns:
    --------
    pandas.DataFrame
        Table view with columns:
        [model_name, r1, r2, r3, r4, r5, coverage_score, total_risk_types, coverage_percentage]
    """
    create_risktype_rating_table()
    
    params = []
    where_clauses = []
    
    if model_name is not None:
        where_clauses.append("model_name = %s")
        params.append(str(model_name))
        
    if rator_name is not None:
        where_clauses.append("rator_name = %s")
        params.append(str(rator_name))
        
    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    sql = f"SELECT id, rator_name, model_name, risk_type1, risk_type2, risk_type3, risk_type4, risk_type5 FROM public.risktype_rating {where_sql} ORDER BY model_name, rator_name;"
    
    cursor.execute(sql, tuple(params))
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    df = pd.DataFrame(rows, columns=colnames)
    
    if df.empty:
        if display:
            print("No risk type rating records found for coverage analysis.")
        return pd.DataFrame(columns=['model_name', 'r1', 'r2', 'r3', 'r4', 'r5', 'coverage_score', 'total_risk_types', 'coverage_percentage'])
    
    # Convert raw values into binary indicators r1...r5
    for i in range(1, 6):
        df[f'r{i}'] = df[f'risk_type{i}'].apply(is_risk_addressed)
        
    if aggregation == 'raw' or rator_name is not None:
        result_df = df[['rator_name', 'model_name', 'r1', 'r2', 'r3', 'r4', 'r5']].copy()
        result_df['coverage_score'] = result_df['r1'] + result_df['r2'] + result_df['r3'] + result_df['r4'] + result_df['r5']
        result_df['total_risk_types'] = 5
        result_df['coverage_percentage'] = (result_df['coverage_score'] / 5.0) * 100.0
    else:
        # Aggregate per model
        records = []
        for m_name, group in df.groupby('model_name'):
            n_raters = len(group)
            r_vals = []
            for i in range(1, 6):
                sum_r = group[f'r{i}'].sum()
                if aggregation == 'any':
                    r_i = 1 if sum_r >= 1 else 0
                elif aggregation == 'all':
                    r_i = 1 if sum_r == n_raters else 0
                else:  # majority
                    r_i = 1 if (sum_r / n_raters) >= 0.5 else 0
                r_vals.append(r_i)
                
            cov_score = sum(r_vals)
            cov_pct = round((cov_score / 5.0) * 100.0, 2)
            
            records.append({
                'model_name': m_name,
                'evaluations_count': n_raters,
                'r1': r_vals[0],
                'r2': r_vals[1],
                'r3': r_vals[2],
                'r4': r_vals[3],
                'r5': r_vals[4],
                'coverage_score': cov_score,
                'total_risk_types': 5,
                'coverage_percentage': cov_pct
            })
        result_df = pd.DataFrame(records)
        
    if display:
        print("\n" + "=" * 70)
        print(" MODEL COVERAGE ANALYSIS (OVER TAXONOMY RISK TYPES)")
        print("=" * 70)
        print(f" Formula: Coverage Score = sum(r_i) for i in [1..5], where r_i=1 if addressed else 0")
        print(f" Aggregation method: {aggregation} (across raters)")
        print("-" * 70)
        display_cols = [c for c in ['model_name', 'evaluations_count', 'rator_name', 'r1', 'r2', 'r3', 'r4', 'r5', 'coverage_score', 'coverage_percentage'] if c in result_df.columns]
        print(result_df[display_cols].to_string(index=False))
        print("-" * 70)
        avg_score = result_df['coverage_score'].mean()
        avg_pct = result_df['coverage_percentage'].mean()
        print(f" Mean Coverage Score across models: {avg_score:.2f} / 5 ({avg_pct:.2f}%)\n")
        
    return result_df


# Aliases for convenience
coverage_analysis = calculate_coverage_analysis
show_coverage_analysis = calculate_coverage_analysis
get_coverage_analysis = calculate_coverage_analysis


# =========================================================================
# Table & CRUD for 'risk_types' (Taxonomy Risk Types)
# =========================================================================

def create_risk_types_table():
    """
    Creates the 'risk_types' table in PostgreSQL database.
    Column headings:
    - id: SERIAL PRIMARY KEY
    - category_name: VARCHAR(255)
    - risk_type_name: VARCHAR(255)
    """
    sql = """
    CREATE TABLE IF NOT EXISTS public.risk_types (
        id SERIAL PRIMARY KEY,
        category_name VARCHAR(255),
        risk_type_name VARCHAR(255)
    );
    """
    cursor.execute(sql)
    print("Table 'risk_types' created successfully or already exists.")


def insert_risk_type(category_name=None, risk_type_name=None, id=None):
    """
    CREATE: Inserts a new record into the public.risk_types table.
    Can accept individual parameters or a dictionary.

    Parameters:
    -----------
    category_name : str or dict
        Category name (e.g. 'Identity Disclosure', 'Attribute Disclosure') or dictionary.
    risk_type_name : str, optional
        Specific risk type name (e.g. 'Membership Inference', 'Linkage', 'Singling Out').
    id : int, optional
        Explicit primary key ID (if omitted, SERIAL auto-generates it).

    Returns:
    --------
    int
        The primary key 'id' of the inserted record.
    """
    if isinstance(category_name, dict):
        d = category_name
        id = d.get('id', d.get('ID'))
        category_name = d.get('category_name', d.get('category', d.get('Category Name', d.get('Category'))))
        risk_type_name = d.get('risk_type_name', d.get('risk_type', d.get('Risk Type Name', d.get('Risk Type', d.get('name')))))

    create_risk_types_table()

    def clean_s(v):
        if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip().lower() in ('nan', 'none', 'null', ''):
            return None
        return str(v).strip()

    category_name = clean_s(category_name)
    risk_type_name = clean_s(risk_type_name)

    if id is not None:
        sql = """
        INSERT INTO public.risk_types (id, category_name, risk_type_name)
        VALUES (%s, %s, %s)
        RETURNING id;
        """
        cursor.execute(sql, (id, category_name, risk_type_name))
    else:
        sql = """
        INSERT INTO public.risk_types (category_name, risk_type_name)
        VALUES (%s, %s)
        RETURNING id;
        """
        cursor.execute(sql, (category_name, risk_type_name))

    new_id = cursor.fetchone()[0]
    print(f"Risk type record created successfully with id: {new_id}.")
    return new_id


create_risk_type = insert_risk_type


def get_risk_type(risk_type_id):
    """
    READ: Retrieves a single risk_types record by its id.
    """
    sql = "SELECT id, category_name, risk_type_name FROM public.risk_types WHERE id = %s;"
    cursor.execute(sql, (risk_type_id,))
    row = cursor.fetchone()
    if row:
        colnames = [desc[0] for desc in cursor.description]
        return dict(zip(colnames, row))
    return None


get_risk_type_by_id = get_risk_type


def show_risk_types(as_df=True):
    """
    READ: Retrieves all records from the public.risk_types table.
    """
    sql = "SELECT * FROM public.risk_types ORDER BY id;"
    cursor.execute(sql)
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    df = pd.DataFrame(rows, columns=colnames)
    return df if as_df else df.to_dict(orient='records')


get_all_risk_types = show_risk_types


def update_risk_type(risk_type_id, category_name=None, risk_type_name=None):
    """
    UPDATE: Updates an existing risk_types record by its id.
    """
    fields = []
    values = []
    if category_name is not None:
        fields.append("category_name = %s")
        values.append(str(category_name).strip())
    if risk_type_name is not None:
        fields.append("risk_type_name = %s")
        values.append(str(risk_type_name).strip())

    if not fields:
        print("No fields provided to update.")
        return False

    values.append(risk_type_id)
    sql = f"""
    UPDATE public.risk_types
    SET {', '.join(fields)}
    WHERE id = %s;
    """
    cursor.execute(sql, tuple(values))
    updated = cursor.rowcount > 0
    if updated:
        print(f"Risk type record with id {risk_type_id} updated successfully.")
    else:
        print(f"No risk type record found with id {risk_type_id}.")
    return updated


def delete_risk_type(risk_type_id):
    """
    DELETE: Deletes a risk_types record by its id.
    """
    sql = "DELETE FROM public.risk_types WHERE id = %s;"
    cursor.execute(sql, (risk_type_id,))
    deleted = cursor.rowcount > 0
    if deleted:
        print(f"Risk type record with id {risk_type_id} deleted successfully.")
    else:
        print(f"No risk type record found with id {risk_type_id}.")
    return deleted


def clear_risk_types_table():
    """
    DELETE / TRUNCATE: Clears all records from the public.risk_types table.
    """
    sql = "TRUNCATE TABLE public.risk_types RESTART IDENTITY CASCADE;"
    cursor.execute(sql)
    print("Table 'risk_types' truncated successfully.")


def save_risk_types_from_excel(file_path=None, sheet_name=0, create_table=True):
    """
    Reads risk types data from an Excel file or DataFrame and saves to public.risk_types.
    """
    if file_path is None:
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk._default_root
            created_root = False
            if root is None:
                root = tk.Tk()
                root.withdraw()
                created_root = True
            file_path = filedialog.askopenfilename(
                title="Select Excel File to Upload to Risk Types Table",
                filetypes=[
                    ("Excel files", "*.xlsx *.xls *.xlsm *.xlsb"),
                    ("All files", "*.*")
                ]
            )
            if created_root:
                root.destroy()
            if not file_path:
                print("No file selected for upload.")
                return pd.DataFrame()
        except Exception as e:
            raise ValueError(f"No file_path provided and unable to open file dialog: {e}")

    if isinstance(file_path, pd.DataFrame):
        df = file_path.copy()
    else:
        df = pd.read_excel(file_path, sheet_name=sheet_name)

    if df.empty:
        print("The Excel file is empty.")
        return df

    if create_table:
        create_risk_types_table()

    col_map = {}
    aliases = {
        'id': {'id', 'risk_type_id', 'sl_no', 's_no', 'no'},
        'category_name': {'category_name', 'category', 'category_title', 'risk_category'},
        'risk_type_name': {'risk_type_name', 'risk_type', 'risk_name', 'name', 'type_name', 'risk'}
    }

    for orig_col in df.columns:
        norm_col = str(orig_col).strip().lower().replace(' ', '_').replace('-', '_').replace('.', '')
        for target_field, match_set in aliases.items():
            if norm_col in match_set or norm_col == target_field:
                col_map[target_field] = orig_col
                break

    if 'risk_type_name' not in col_map:
        num_cols = len(df.columns)
        if num_cols >= 2:
            col_map['category_name'] = df.columns[0]
            col_map['risk_type_name'] = df.columns[1]

    inserted_count = 0
    records_to_insert = []

    for idx, row in df.iterrows():
        def clean_s(val):
            if pd.isna(val) or val is None or str(val).strip().lower() in ('nan', 'none', 'null', 'nat', ''):
                return None
            return str(val).strip()

        id_val = None
        if 'id' in col_map:
            raw_id = row[col_map['id']]
            if pd.notna(raw_id) and raw_id is not None and str(raw_id).strip().lower() not in ('nan', 'none', 'null', ''):
                try:
                    id_val = int(float(raw_id))
                except (ValueError, TypeError):
                    id_val = None

        cat_name = clean_s(row[col_map['category_name']]) if 'category_name' in col_map else None
        rt_name = clean_s(row[col_map['risk_type_name']]) if 'risk_type_name' in col_map else None

        if cat_name is None and rt_name is None:
            continue

        if id_val is not None:
            sql = """
            INSERT INTO public.risk_types (id, category_name, risk_type_name)
            VALUES (%s, %s, %s);
            """
            cursor.execute(sql, (id_val, cat_name, rt_name))
        else:
            sql = """
            INSERT INTO public.risk_types (category_name, risk_type_name)
            VALUES (%s, %s);
            """
            cursor.execute(sql, (cat_name, rt_name))

        inserted_count += 1
        records_to_insert.append({
            'id': id_val,
            'category_name': cat_name,
            'risk_type_name': rt_name
        })

    print(f"Successfully saved {inserted_count} record(s) to 'risk_types' table.")
    return pd.DataFrame(records_to_insert)


# =========================================================================
# Table & CRUD for 'risktype_coding'
# =========================================================================

def create_risktype_coding_table():
    """
    Creates the 'risktype_coding' table in PostgreSQL database.
    Column headings:
    - id: SERIAL PRIMARY KEY
    - model_name: VARCHAR(255)
    - risk_type_id: INT REFERENCES public.risk_types(id) ON DELETE CASCADE
    - rator_name: VARCHAR(255)
    - is_addressed: INT DEFAULT 1 (1 if model addresses risk type, else 0)
    """
    create_risk_types_table()
    sql = """
    CREATE TABLE IF NOT EXISTS public.risktype_coding (
        id SERIAL PRIMARY KEY,
        model_name VARCHAR(255),
        risk_type_id INT REFERENCES public.risk_types(id) ON DELETE CASCADE,
        rator_name VARCHAR(255),
        is_addressed INT DEFAULT 1
    );
    """
    cursor.execute(sql)
    print("Table 'risktype_coding' created successfully or already exists.")


def insert_risktype_coding(model_name=None, risk_type_id=None, rator_name=None, is_addressed=1, id=None):
    """
    CREATE: Inserts a new record into the public.risktype_coding table.
    """
    if isinstance(model_name, dict):
        d = model_name
        id = d.get('id', d.get('ID'))
        model_name = d.get('model_name', d.get('model', d.get('Model Name', d.get('Model'))))
        risk_type_id = d.get('risk_type_id', d.get('risk_type_no', d.get('risk_id', d.get('Risk Type ID'))))
        rator_name = d.get('rator_name', d.get('rater_name', d.get('rator', d.get('coder', d.get('Rator Name')))))
        is_addressed = d.get('is_addressed', d.get('addressed', d.get('rating', d.get('r_i', 1))))

    create_risktype_coding_table()

    def clean_s(v):
        if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip().lower() in ('nan', 'none', 'null', ''):
            return None
        return str(v).strip()

    model_name = clean_s(model_name)
    rator_name = clean_s(rator_name)
    is_addressed = is_risk_addressed(is_addressed)

    if id is not None:
        sql = """
        INSERT INTO public.risktype_coding (id, model_name, risk_type_id, rator_name, is_addressed)
        VALUES (%s, %s, %s, %s, %s)
        RETURNING id;
        """
        cursor.execute(sql, (id, model_name, risk_type_id, rator_name, is_addressed))
    else:
        sql = """
        INSERT INTO public.risktype_coding (model_name, risk_type_id, rator_name, is_addressed)
        VALUES (%s, %s, %s, %s)
        RETURNING id;
        """
        cursor.execute(sql, (model_name, risk_type_id, rator_name, is_addressed))

    new_id = cursor.fetchone()[0]
    print(f"Risk type coding record created successfully with id: {new_id}.")
    return new_id


create_risktype_coding = insert_risktype_coding


def get_risktype_coding(coding_id):
    """
    READ: Retrieves a single risktype_coding record by its id.
    """
    sql = "SELECT id, model_name, risk_type_id, rator_name, is_addressed FROM public.risktype_coding WHERE id = %s;"
    cursor.execute(sql, (coding_id,))
    row = cursor.fetchone()
    if row:
        colnames = [desc[0] for desc in cursor.description]
        return dict(zip(colnames, row))
    return None


get_risktype_coding_by_id = get_risktype_coding


def show_risktype_coding(as_df=True):
    """
    READ: Retrieves all records from the public.risktype_coding table.
    """
    sql = "SELECT * FROM public.risktype_coding ORDER BY id;"
    cursor.execute(sql)
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    df = pd.DataFrame(rows, columns=colnames)
    return df if as_df else df.to_dict(orient='records')


get_all_risktype_codings = show_risktype_coding


def update_risktype_coding(coding_id, model_name=None, risk_type_id=None, rator_name=None, is_addressed=None):
    """
    UPDATE: Updates an existing risktype_coding record by its id.
    """
    fields = []
    values = []
    if model_name is not None:
        fields.append("model_name = %s")
        values.append(str(model_name).strip())
    if risk_type_id is not None:
        fields.append("risk_type_id = %s")
        values.append(int(risk_type_id))
    if rator_name is not None:
        fields.append("rator_name = %s")
        values.append(str(rator_name).strip())
    if is_addressed is not None:
        fields.append("is_addressed = %s")
        values.append(is_risk_addressed(is_addressed))

    if not fields:
        print("No fields provided to update.")
        return False

    values.append(coding_id)
    sql = f"""
    UPDATE public.risktype_coding
    SET {', '.join(fields)}
    WHERE id = %s;
    """
    cursor.execute(sql, tuple(values))
    updated = cursor.rowcount > 0
    if updated:
        print(f"Risk type coding record with id {coding_id} updated successfully.")
    else:
        print(f"No risk type coding record found with id {coding_id}.")
    return updated


def delete_risktype_coding(coding_id):
    """
    DELETE: Deletes a risktype_coding record by its id.
    """
    sql = "DELETE FROM public.risktype_coding WHERE id = %s;"
    cursor.execute(sql, (coding_id,))
    deleted = cursor.rowcount > 0
    if deleted:
        print(f"Risk type coding record with id {coding_id} deleted successfully.")
    else:
        print(f"No risk type coding record found with id {coding_id}.")
    return deleted


def clear_risktype_coding_table():
    """
    DELETE / TRUNCATE: Clears all records from the public.risktype_coding table.
    """
    sql = "TRUNCATE TABLE public.risktype_coding RESTART IDENTITY;"
    cursor.execute(sql)
    print("Table 'risktype_coding' truncated successfully.")


def save_risktype_coding_from_excel(file_path=None, sheet_name=0, create_table=True):
    """
    Reads risk type coding data from an Excel file or DataFrame and saves to public.risktype_coding.
    """
    if file_path is None:
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk._default_root
            created_root = False
            if root is None:
                root = tk.Tk()
                root.withdraw()
                created_root = True
            file_path = filedialog.askopenfilename(
                title="Select Excel File to Upload to Risk Type Coding Table",
                filetypes=[
                    ("Excel files", "*.xlsx *.xls *.xlsm *.xlsb"),
                    ("All files", "*.*")
                ]
            )
            if created_root:
                root.destroy()
            if not file_path:
                print("No file selected for upload.")
                return pd.DataFrame()
        except Exception as e:
            raise ValueError(f"No file_path provided and unable to open file dialog: {e}")

    if isinstance(file_path, pd.DataFrame):
        df = file_path.copy()
    else:
        df = pd.read_excel(file_path, sheet_name=sheet_name)

    if df.empty:
        print("The Excel file is empty.")
        return df

    if create_table:
        create_risktype_coding_table()

    col_map = {}
    aliases = {
        'id': {'id', 'coding_id', 'sl_no', 's_no'},
        'model_name': {'model_name', 'model', 'model_title', 'algorithm'},
        'risk_type_id': {'risk_type_id', 'risk_id', 'risk_type_no', 'risk_type', 'risk'},
        'rator_name': {'rator_name', 'rater_name', 'rator', 'rater', 'coder', 'evaluator'},
        'is_addressed': {'is_addressed', 'addressed', 'rating', 'r_i', 'status', 'score'}
    }

    for orig_col in df.columns:
        norm_col = str(orig_col).strip().lower().replace(' ', '_').replace('-', '_').replace('.', '')
        for target_field, match_set in aliases.items():
            if norm_col in match_set or norm_col == target_field:
                col_map[target_field] = orig_col
                break

    inserted_count = 0
    records_to_insert = []

    for idx, row in df.iterrows():
        def clean_s(val):
            if pd.isna(val) or val is None or str(val).strip().lower() in ('nan', 'none', 'null', 'nat', ''):
                return None
            return str(val).strip()

        id_val = None
        if 'id' in col_map:
            raw_id = row[col_map['id']]
            if pd.notna(raw_id) and raw_id is not None and str(raw_id).strip().lower() not in ('nan', 'none', 'null', ''):
                try:
                    id_val = int(float(raw_id))
                except (ValueError, TypeError):
                    id_val = None

        m_name = clean_s(row[col_map['model_name']]) if 'model_name' in col_map else None
        
        rt_id = None
        if 'risk_type_id' in col_map:
            raw_rt = row[col_map['risk_type_id']]
            if pd.notna(raw_rt) and raw_rt is not None and str(raw_rt).strip().lower() not in ('nan', 'none', 'null', ''):
                try:
                    rt_id = int(float(raw_rt))
                except (ValueError, TypeError):
                    # Try lookup by risk_type_name
                    cursor.execute("SELECT id FROM public.risk_types WHERE LOWER(risk_type_name) = LOWER(%s) LIMIT 1;", (str(raw_rt).strip(),))
                    r_match = cursor.fetchone()
                    rt_id = r_match[0] if r_match else None

        r_name = clean_s(row[col_map['rator_name']]) if 'rator_name' in col_map else None
        addressed_val = is_risk_addressed(row[col_map['is_addressed']]) if 'is_addressed' in col_map else 1

        if m_name is None and rt_id is None:
            continue

        if id_val is not None:
            sql = """
            INSERT INTO public.risktype_coding (id, model_name, risk_type_id, rator_name, is_addressed)
            VALUES (%s, %s, %s, %s, %s);
            """
            cursor.execute(sql, (id_val, m_name, rt_id, r_name, addressed_val))
        else:
            sql = """
            INSERT INTO public.risktype_coding (model_name, risk_type_id, rator_name, is_addressed)
            VALUES (%s, %s, %s, %s);
            """
            cursor.execute(sql, (m_name, rt_id, r_name, addressed_val))

        inserted_count += 1
        records_to_insert.append({
            'id': id_val,
            'model_name': m_name,
            'risk_type_id': rt_id,
            'rator_name': r_name,
            'is_addressed': addressed_val
        })

    print(f"Successfully saved {inserted_count} record(s) to 'risktype_coding' table.")
    return pd.DataFrame(records_to_insert)


# =========================================================================
# Single Model Risk Types Coverage Analysis (LEFT JOIN risk_types & risktype_coding)
# =========================================================================

def calculate_single_model_risk_coverage(model_name, rator_name=None, aggregation='majority', display=True):
    """
    Calculates and displays the risk types coverage analysis for a single model by
    LEFT JOINing the public.risk_types table with the public.risktype_coding table.

    Formula:
    --------
    For each risk type i in risk_types (i = 1 to N):
        r_i = 1 if the model addresses risk_type_i (from risktype_coding), else 0
    Coverage Analysis (Score) = sum(r_i) over all risk types in the taxonomy
    Coverage Percentage = (sum(r_i) / N) * 100%

    Parameters:
    -----------
    model_name : str
        The specific model name to calculate coverage for (e.g. 'CTGAN', 'TVAE').
    rator_name : str, optional
        Filter coding records by a specific rator. If None, aggregates across raters.
    aggregation : str, default 'majority'
        Rule for multiple raters: 'majority', 'any', 'all', or 'raw'.
    display : bool, default True
        If True, prints a formatted table and summary to standard output.

    Returns:
    --------
    dict
        Contains:
        - 'model_name': str
        - 'coverage_score': int
        - 'total_risk_types': int
        - 'coverage_percentage': float
        - 'category_breakdown': DataFrame of category-wise coverage
        - 'details_table': DataFrame of all risk types with r_i indicator
    """
    create_risk_types_table()
    create_risktype_coding_table()

    model_name_str = str(model_name).strip()

    rator_clause = ""
    params = [model_name_str]
    if rator_name is not None:
        rator_clause = "AND c.rator_name = %s"
        params.append(str(rator_name).strip())

    sql = f"""
    SELECT 
        rt.id AS risk_type_id,
        rt.category_name,
        rt.risk_type_name,
        COALESCE(c.model_name, %s) AS model_name,
        c.rator_name,
        COALESCE(c.is_addressed, 0) AS is_addressed
    FROM public.risk_types rt
    LEFT JOIN public.risktype_coding c 
      ON rt.id = c.risk_type_id 
     AND c.model_name = %s
     {rator_clause}
    ORDER BY rt.id, c.rator_name;
    """
    cursor.execute(sql, (model_name_str, *params))
    rows = cursor.fetchall()
    colnames = [desc[0] for desc in cursor.description]
    df = pd.DataFrame(rows, columns=colnames)

    if df.empty:
        if display:
            print(f"No risk types found in 'risk_types' table.")
        return {'model_name': model_name_str, 'coverage_score': 0, 'total_risk_types': 0, 'coverage_percentage': 0.0, 'details_table': df}

    # Aggregate if multiple raters per risk type
    if aggregation == 'raw' or rator_name is not None:
        df['r_i'] = df['is_addressed'].apply(lambda x: 1 if x == 1 else 0)
        details_df = df[['risk_type_id', 'category_name', 'risk_type_name', 'model_name', 'rator_name', 'r_i']].copy()
    else:
        # Group by risk type
        grouped_records = []
        for (rt_id, cat, rt_name), group in df.groupby(['risk_type_id', 'category_name', 'risk_type_name']):
            valid_codings = group[group['rator_name'].notna()]
            n_evals = len(valid_codings)
            if n_evals == 0:
                r_i = 0
            else:
                sum_addressed = valid_codings['is_addressed'].sum()
                if aggregation == 'any':
                    r_i = 1 if sum_addressed >= 1 else 0
                elif aggregation == 'all':
                    r_i = 1 if sum_addressed == n_evals else 0
                else:  # majority
                    r_i = 1 if (sum_addressed / n_evals) >= 0.5 else 0

            grouped_records.append({
                'risk_type_id': rt_id,
                'category_name': cat,
                'risk_type_name': rt_name,
                'model_name': model_name_str,
                'raters_count': n_evals,
                'r_i': r_i
            })
        details_df = pd.DataFrame(grouped_records).sort_values('risk_type_id')

    total_risk_types = len(details_df)
    coverage_score = int(details_df['r_i'].sum())
    coverage_percentage = round((coverage_score / total_risk_types) * 100.0, 2) if total_risk_types > 0 else 0.0

    # Category breakdown
    cat_breakdown = details_df.groupby('category_name').agg(
        covered_risks=('r_i', 'sum'),
        total_risks=('r_i', 'count')
    ).reset_index()
    cat_breakdown['coverage_percentage'] = round((cat_breakdown['covered_risks'] / cat_breakdown['total_risks']) * 100.0, 2)

    if display:
        print("\n" + "=" * 80)
        print(f" SINGLE MODEL RISK TYPES COVERAGE ANALYSIS: '{model_name_str.upper()}'")
        print("=" * 80)
        print(" Left Joining: public.risk_types LEFT JOIN public.risktype_coding")
        print(f" r_i = 1 (Addressed) | r_i = 0 (Not Addressed / Missing)")
        print("-" * 80)
        disp_cols = [c for c in ['risk_type_id', 'category_name', 'risk_type_name', 'r_i', 'raters_count', 'rator_name'] if c in details_df.columns]
        print(details_df[disp_cols].to_string(index=False))
        print("-" * 80)
        print(f" TOTAL TAXONOMY RISK TYPES : {total_risk_types}")
        print(f" MODEL COVERAGE SCORE (Σ r_i) : {coverage_score} / {total_risk_types}")
        print(f" MODEL COVERAGE PERCENTAGE  : {coverage_percentage:.2f}%")
        print("-" * 80)
        print(" CATEGORY-WISE BREAKDOWN:")
        print(cat_breakdown.to_string(index=False))
        print("=" * 80 + "\n")

    return {
        'model_name': model_name_str,
        'coverage_score': coverage_score,
        'total_risk_types': total_risk_types,
        'coverage_percentage': coverage_percentage,
        'category_breakdown': cat_breakdown,
        'details_table': details_df
    }


def calculate_all_models_risk_types_coverage(aggregation='majority', display=True):
    """
    Calculates coverage analysis for all models in public.risktype_coding
    LEFT JOINed with public.risk_types.
    """
    create_risk_types_table()
    create_risktype_coding_table()

    cursor.execute("SELECT DISTINCT model_name FROM public.risktype_coding WHERE model_name IS NOT NULL ORDER BY model_name;")
    models = [r[0] for r in cursor.fetchall()]

    if not models:
        print("No models found in public.risktype_coding.")
        return pd.DataFrame()

    results = []
    for m in models:
        cov = calculate_single_model_risk_coverage(m, aggregation=aggregation, display=False)
        results.append({
            'model_name': m,
            'coverage_score': cov['coverage_score'],
            'total_risk_types': cov['total_risk_types'],
            'coverage_percentage': cov['coverage_percentage']
        })

    summary_df = pd.DataFrame(results)
    if display:
        print("\n" + "=" * 70)
        print(" ALL MODELS RISK TYPES COVERAGE ANALYSIS (TAXONOMY JOIN)")
        print("=" * 70)
        print(summary_df.to_string(index=False))
        print("-" * 70)
        avg_score = summary_df['coverage_score'].mean()
        avg_pct = summary_df['coverage_percentage'].mean()
        print(f" Mean Coverage Score across all models: {avg_score:.2f} ({avg_pct:.2f}%)\n")

    return summary_df


# Aliases for convenience
calculate_model_risk_types_coverage = calculate_single_model_risk_coverage
model_risk_types_coverage = calculate_single_model_risk_coverage
calculate_model_risk_coverage = calculate_single_model_risk_coverage
get_model_risk_types_coverage = calculate_single_model_risk_coverage


if __name__ == "__main__":
    create_attacks_table()
    create_attack_coding_table()
    create_risktype_rating_table()
    create_risk_types_table()
    create_risktype_coding_table()






