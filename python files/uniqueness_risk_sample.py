import time
from datetime import date
from tkinter import *
from tkinter import filedialog, messagebox, font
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
    getpopulation, updateRiskyRecords, getRiskyRecordDF
from sample_uniqueness import riskRecSample_sample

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
sf = 100


class Sample_Uniqueness_Risk:
    def __init__(self, window: Tk, main_frame: Frame, ui_font: Font):
        global countries, country_names, domains, domain_names, datasets, dataset_names
        self.image_analytics = None
        raw_datasets = getAllDatasets()
        datasets = [d[0] if isinstance(d, (list, tuple)) else d for d in raw_datasets]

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
        self.window.title("Sample Uniqueness Risk")
        self.window.bind("<Map>", lambda eve: self.maximize_resize_event())
        self.window.bind("<Configure>", lambda eve: self.maximize_resize_event())
        self.table = None
        self.main_frame.configure(bg='#ffffff')
        ww, wh = self.main_frame.winfo_width(), self.main_frame.winfo_height()
        self.main_frame.place(x=0, y=0, width=max(ww, display_resolution[0]), height=max(wh, display_resolution[1]))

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

        self.la_variable = StringVar(main_frame)
        sf_lablel1 = Label(main_frame, text="", textvariable=self.la_variable, fg="dark blue", font=ui_font)
        sf_lablel1.place(x=50, y=150)

        self.table_frame = Frame(main_frame, bg='#ffffff', highlightbackground='#78adac', highlightthickness=1)
        self.table_frame.place(x=tf_off, y=305, width=max(ww - 40, 800), height=max(wh - 325, 250))

        image_csv = Image.open("./resources/images/csv_04.png")
        image_csv = image_csv.resize((40, 40), Image.LANCZOS)
        image_csv = ImageTk.PhotoImage(image_csv)

        upload_csv_file_button = Button(main_frame, text="Calculate", command=self.cal_sample_UniqueRisk, font=ui_font)
        upload_csv_file_button.place(x=400, y=215)

    def findfont(self, names):
        "Return name of first font family derived from names."
        for name in names:
            if name.lower() in (x.lower() for x in tkfont.names(root=self)):
                font = tkfont.Font(name=name, exists=True, root=self)
                return font.actual()['family']
            elif name.lower() in (x.lower() for x in tkfont.families(root=self)):
                return name

    def cal_sample_UniqueRisk(self):
        global dataset_name
        global data
        global df
        global df_cd
        global colHeadreal
        global sf

        dataset_name = self.dataset_variable.get().strip()
        dataset_id = getDatabaseId(dataset_name)
        df = viewRecordsDF(dataset_id)
        print("dataset name is "+dataset_name)

        risktypeid = 9
        data = df
        df_cd = df
        t = getDatasetThreshold(dataset_id)

        colHeadreal = colArray(data)
        x = 1
        results_df = riskRecSample_sample(dataset_id, risktypeid, df, colHeadreal, t, dataset_name=dataset_name)
        print(results_df)
        if x != 0:
            txt1 = "Calculation Success,  \nAccuracy is " + str(x)
            if results_df is not None and not results_df.empty:
                for widget in self.table_frame.winfo_children():
                    widget.destroy()
                self.table = Table(self.table_frame, dataframe=results_df,
                                   showtoolbar=True, showstatusbar=True)
                self.table.show()
                self.table.redraw()
            else:
                for widget in self.table_frame.winfo_children():
                    widget.destroy()
                txt1 += " (No Risky Records Found)"
            self.la_variable.set(txt1)
        else:
            txt1 = "Calculation is not Success, Please try again"
            self.la_variable.set(txt1)

        return 0

    def maximize_resize_event(self):
        ww, wh = self.window.winfo_width(), self.window.winfo_height()
        self.main_frame.place(x=0, y=0, width=max(ww, display_resolution[0]), height=max(wh, display_resolution[1]))
        image_analytics_tmp = self.image_analytics_file.resize(
            (max(ww, display_resolution[0]), max(wh, display_resolution[1])), Image.LANCZOS
        )
        image_analytics_tmp.putalpha(transparency)
        self.image_analytics = ImageTk.PhotoImage(image_analytics_tmp)
        self.image_analytics_label.configure(image=self.image_analytics)
        if hasattr(self, 'table_frame') and self.table_frame:
            self.table_frame.place(x=20, y=305, width=max(ww - 40, 800), height=max(wh - 325, 250))
