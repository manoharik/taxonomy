import time
from datetime import date
from tkinter import *
from tkinter import filedialog, messagebox
from tkinter.font import Font
from tkinter.ttk import Combobox
from tkcalendar import DateEntry

import PIL
from PIL import ImageTk, Image
import pandas as pd
from pandastable import Table

from GaussianCopula import getCopulaProbability
from constants import filetypes, display_resolution
from database_access import conn, getCountries, getDomains, checkDataSetMetaExistsByName, insertDatasetMeta, \
    insertDatasetFile, getDatabaseId, getAllDatasets, viewRiskyRecordsDF, viewRecordsDF, colArray, getDatasetThreshold, \
    getRiskyRecordDF
from ai_acquaintance_risk import (
    calculate_ai_acquaintance_risk_dataset, get_ai_acquaintance_risk_df,
    calculate_ai_risk_frequency, plot_ai_risk_frequency,
    analyze_ai_risk_distribution, analyze_ai_risk_tiers,
    analyze_ai_confidence_sensitivity, analyze_copula_vs_empirical_methods,
    analyze_attribute_dimension_scaling, analyze_sampling_fraction_sensitivity,
    generate_comprehensive_ai_risk_report
)
from population_acquaintance import getPopulationAcq
from sample_acquaintance import sampleAcquaintance


datasets = []
dataset_name = []
countries = []
country_names = []

domains = []
domain_names = []
transparency = 255

data = []
df =[]
df_cd =[]
colHeadreal=[]
class AIBasedAcquaintanceRisk:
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
        self.window.title("AI-Based Acquaintance Risk")
        self.window.bind("<Map>", lambda eve: self.maximize_resize_event())
        self.window.bind("<Configure>", lambda eve: self.maximize_resize_event())
        self.table = None
        self.main_frame.configure(bg='#ffffff')
        ww, wh = self.main_frame.winfo_width(), self.main_frame.winfo_height()
        self.main_frame.place(x=0, y=0, width=max(ww, display_resolution[0]), height=max(wh, display_resolution[1]))
        ui_font = Font(name='Segoe UI Variable Small', weight='normal', size=10)

        tf_off = 20

        self.image_analytics_file = PIL.Image.open("./resources/images/analytics_01.jpg")
        self.image_analytics = self.image_analytics_file.resize((display_resolution[0], display_resolution[1]),
                                                                Image.LANCZOS)
        self.image_analytics = ImageTk.PhotoImage(self.image_analytics)

        self.image_analytics_label = Label(self.main_frame)
        self.image_analytics_label.place(x=0, y=0)

        top_frame = Frame(self.main_frame, width=500, height=280,
                          highlightbackground='#78adac', highlightthickness=1, bg='#D1E4F0')
        top_frame.place(x=tf_off, y=tf_off)

        dataset_id_label = Label(main_frame, text="Dataset", font=ui_font)
        dataset_id_label.place(x=50, y=50)

        self.dataset_id_variable = StringVar(main_frame)

        self.dataset_variable = StringVar(main_frame)
        if datasets:
            self.dataset_variable.set(datasets[0])

        dataset_option_menu = Combobox(main_frame, state="readonly", textvariable=self.dataset_variable)
        dataset_option_menu['values'] = datasets
        dataset_option_menu.configure(font=ui_font)
        dataset_option_menu.place(x=150, y=50, width=200)

        risk_type_label = Label(main_frame, text="Risk Type", font=ui_font)
        risk_type_label.place(x=50, y=90)

        self.risk_type_variable = StringVar(main_frame)
        self.risk_type_variable.set("Copula")

        risk_type_menu = Combobox(main_frame, state="readonly", textvariable=self.risk_type_variable)
        risk_type_menu['values'] = ["Copula", "Empirical"]
        risk_type_menu.configure(font=ui_font)
        risk_type_menu.place(x=150, y=90, width=200)

        self.la_variable = StringVar(main_frame)
        sf_lablel1 = Label(main_frame, text="", textvariable=self.la_variable,  fg = "dark blue", font=ui_font)
        sf_lablel1.place(x=50, y=150)

        self.table_frame = Frame(main_frame)
        self.table_frame.place(x=tf_off, y=280, height=200)

        image_csv = Image.open("./resources/images/csv_04.png")
        image_csv = image_csv.resize((40, 40), Image.LANCZOS)
        image_csv = ImageTk.PhotoImage(image_csv)

        upload_csv_file_button = Button(main_frame, text="Calculate", command=self.calAcquRisk, font=ui_font)
        upload_csv_file_button.place(x=400, y=215)

        journal_button = Button(main_frame, text="Cal-Journal", command=self.calAcquRiskJour, font=ui_font)
        journal_button.place(x=200, y=215)

    def calAcquRisk(self):
        global dataset_name
        dataset_name = self.dataset_variable.get().strip()
        risk_type = self.risk_type_variable.get().strip()
        print(f"Calculating AI Acquaintance Risk for dataset: {dataset_name}, mode: {risk_type}")
        dataset_id = getDatabaseId(dataset_name)

        use_copula = (risk_type.lower() != 'empirical')
        risktypeid = 12

        x = calculate_ai_acquaintance_risk_dataset(dataset_name, risktypeid=risktypeid, use_copula=use_copula)

        if x == 0:
            txt1 = f"Calculation Success, Risk type is AI-Based ({risk_type})"
            self.la_variable.set(txt1)
            res_df = get_ai_acquaintance_risk_df(dataset_id)
            if res_df is None or res_df.empty:
                res_df = getRiskyRecordDF(dataset_id, risktypeid)
            if res_df is not None and not res_df.empty:
                for widget in self.table_frame.winfo_children():
                    widget.destroy()
                self.table = Table(self.table_frame, dataframe=res_df, showtoolbar=True, showstatusbar=True)
                self.table.show()
        else:
            txt1 = "Calculation is not Success, Please try again"
            self.la_variable.set(txt1)
        return 0

    def calAcquRiskJour(self):
        return self.calAcquRisk()

    def maximize_resize_event(self):
        ww, wh = self.window.winfo_width(), self.window.winfo_height()
        self.main_frame.place(x=0, y=0, width=max(ww, display_resolution[0]), height=max(wh, display_resolution[1]))
        image_analytics_tmp = self.image_analytics_file.resize((ww, wh), Image.LANCZOS)
        image_analytics_tmp.putalpha(transparency)
        self.image_analytics = ImageTk.PhotoImage(image_analytics_tmp)
        self.image_analytics_label.configure(image=self.image_analytics)




