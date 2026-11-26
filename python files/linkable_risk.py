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
from LinkableRisk import getFieldEqlAuxDset, getFieldEqlDset, getLinkedAuxDataset, getLinkedDataset
from constants import filetypes, display_resolution
from database_access import conn, getCountries, getDomains, checkDataSetMetaExistsByName, insertDatasetMeta, \
    insertDatasetFile, getDatabaseId, getAllDatasets, viewCommonAuxDset, viewCommonMainDset, viewRecordsDF, \
    viewCommonAuxCol, viewCommonCol, getDatasetThreshold, colArray, getAuxDatabaseId, getRiskyRecordDF
from population_acquaintance import getPopulationAcq
from sample_acquaintance import sampleAcquaintance

transparency = 255
datasets = []
aux_datasets = []
datasetname = ''
auxOrMain = ""

data = []
df = []
df_cd = []
colHeadreal = []


class LinkableRisk:
    def __init__(self, window: Tk, main_frame: Frame, ui_font: Font):
        global countries, country_names, domains, domain_names, datasets, aux_datasets, datasetname, auxOrMain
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
        self.window.title("Linkable Risk")
        self.window.bind("<Map>", lambda eve: self.maximize_resize_event())
        self.window.bind("<Configure>", lambda eve: self.maximize_resize_event())
        self.table = None
        self.main_frame.configure(bg='#ffffff')
        ww, wh = self.main_frame.winfo_width(), self.main_frame.winfo_height()
        self.main_frame.place(x=0, y=0, width=max(ww, display_resolution[0]), height=max(wh, display_resolution[1]))
        #ui_font = Font(name='Segoe UI Variable Small', weight='normal', size=10)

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
        dataset_label = Label(main_frame, text="Dataset", font=ui_font)
        dataset_label.place(x=50, y=50)

        self.dataset_variable = StringVar(main_frame)
        self.dataset_variable.set(datasets[0])

        dataset_option_menu = Combobox(main_frame, state="readonly", textvariable=self.dataset_variable)
        dataset_option_menu['values'] = datasets
        dataset_option_menu.configure(font=ui_font)
        dataset_option_menu.place(x=150, y=50, width=200)

        aux_dataset_label = Label(main_frame, text="AuxiliaryDataset", font=ui_font)
        aux_dataset_label.place(x=50, y=90)

        self.aux_dataset_variable = StringVar(main_frame)
        self.aux_dataset_variable.set(datasets[0])

        self.aux_dataset_option_menu = Combobox(main_frame, state="readonly", textvariable=self.aux_dataset_variable)
        self.aux_dataset_option_menu['values'] = aux_datasets
        self.aux_dataset_option_menu.configure(font=ui_font)
        self.aux_dataset_option_menu.place(x=150, y=90, width=200)

        check_aux_file_button = Button(main_frame, text="Check Aux", command=self.checkAux, font=ui_font)
        # upload_csv_file_button.image = image_csv
        check_aux_file_button.place(x=50, y=215)

        check_aux_file_button = Button(main_frame, text="Check Main", command=self.checkMain, font=ui_font)
        # upload_csv_file_button.image = image_csv
        check_aux_file_button.place(x=140, y=215)

        risk_type_label = Label(main_frame, text="Risk Type", font=ui_font)
        risk_type_label.place(x=50, y=130)

        self.risk_type_variable = StringVar(main_frame)
        self.risk_type_variable.set("Risky Records")

        risk_type_menu = Combobox(main_frame, state="readonly", textvariable=self.risk_type_variable)
        risk_type_menu['values'] = ["Uniqueness Risk", "Sample Acquant Risk", "Population Acquant Risk"]
        risk_type_menu.configure(font=ui_font)
        risk_type_menu.place(x=150, y=130, width=200)

        self.la_variable = StringVar(main_frame)
        sf_lablel1 = Label(main_frame, text="", textvariable=self.la_variable, fg="dark blue", font=ui_font)
        sf_lablel1.place(x=50, y=170)

        self.table_frame = Frame(main_frame)
        # self.frame.place(x=50, y=300, width=100, height=100)
        self.table_frame.place(x=tf_off, y=280, height=200)

        image_csv = Image.open("./resources/images/csv_04.png")
        image_csv = image_csv.resize((40, 40), Image.LANCZOS)
        image_csv = ImageTk.PhotoImage(image_csv)

        upload_csv_file_button = Button(main_frame, text="Calculate", font=ui_font, command=self.calculateRisk)
        # upload_csv_file_button.image = image_csv
        upload_csv_file_button.place(x=400, y=215)

    def checkAux(self):
        global datasetname, aux_datasets, auxOrMain

        datasetname = self.dataset_variable.get().strip()
        dbid = getDatabaseId(datasetname)
        r = getFieldEqlAuxDset(dbid)
        aux_datasets = viewCommonAuxDset(dbid)
        if len(aux_datasets)!=0:
            self.aux_dataset_variable.set(aux_datasets[0])
            self.aux_dataset_option_menu['values'] = aux_datasets
        else:
            self.aux_dataset_variable.set("")
        auxOrMain = "aux"

    def checkMain(self):
        global datasetname, aux_datasets

        datasetname = self.dataset_variable.get().strip()
        dbid = getDatabaseId(datasetname)
        r = getFieldEqlDset(dbid)
        aux_datasets = viewCommonMainDset(dbid)
        dsetlist = []

        for i in range(1, len(aux_datasets) + 1):
            print(i)
            print(aux_datasets[(i - 1)][0])
            dsetlist.append(aux_datasets[(i - 1)][0])

        print(dsetlist)
        self.aux_dataset_variable.set(dsetlist[0])
        auxOrMain = "main"

    def calculateRisk(self):
        global dataset_name
        global data
        global df
        global df_cd
        global colHeadreal
        risktype = self.risk_type_variable.get().strip()
        aux_dataset_sel = self.aux_dataset_variable.get().strip()

        dataset_name = self.dataset_variable.get().strip()
        dataset_id = getDatabaseId(dataset_name)
        df = viewRecordsDF(dataset_id)
        forei_datasetName = self.aux_dataset_variable.get().strip()
        t = getDatasetThreshold(dataset_id)
        print(forei_datasetName)
        if auxOrMain == "aux":
            forei_datasetid = getAuxDatabaseId(forei_datasetName)
            commCol = viewCommonAuxCol(dataset_id, forei_datasetid)
            print(commCol)
            mergedDF = getLinkedAuxDataset(dataset_id, commCol)
        else:
            forei_datasetid = getDatabaseId(forei_datasetName)
            commCol = viewCommonCol(dataset_id, forei_datasetid)
            mergedDF = getLinkedDataset(dataset_id, commCol)

        if risktype == "Uniqueness Risk":
            df = mergedDF
            data = df
            df_cd = df

            risktypeid = 4
            colHeadreal = colArray(data)
            x = 1
            x = getCopulaProbability(data, df, t, dataset_name, df_cd, risktypeid)
            if (x != 0):
                txt1 = "Calculation Success,  \nAccuracy is " + str(x)

                #messagebox.showinfo(title='Success', message='Calculation Success,  Accuracy is ' + str(x))
                res_df = getRiskyRecordDF(dataset_id, risktypeid)
                if res_df is not None:
                    self.table = Table(self.table_frame, dataframe=res_df, showtoolbar=True, showstatusbar=True)
                    self.table.show()
                else:
                    self.table.hide()
                    txt1 = txt1+" No Risky Records"
                self.la_variable.set(txt1)
            else:
                txt1 = "Calculation is not Success, Please try again"
                self.la_variable.set(txt1)
                #messagebox.showinfo(title='Fail', message='Calculation is not Success, Please try again')
            return 0

        elif risktype == "Sample Acquant Risk":
            risktypeid = 5
            x = sampleAcquaintance(dataset_name, t)
            if (x == 0):
                txt1 = "Calculation Success,  Risk type is " + risktype

                #messagebox.showinfo(title='Success', message='Calculation Success,  Risk type is ' + risktype)
                res_df = getRiskyRecordDF(dataset_id, risktypeid)
                if res_df is not None:
                    self.table = Table(self.table_frame, dataframe=res_df,showtoolbar=True, showstatusbar=True)
                    self.table.show()
                else:
                    self.table.clearTable()
                    txt1 = txt1+" No Risky Records"
                self.la_variable.set(txt1)
            else:
                #messagebox.showinfo(title='Fail', message='Calculation is not Success, Please try again')
                txt1 = "Calculation is not Success, Please try again"
                self.la_variable.set(txt1)

            return 0
        else:
            risktypeid = 6
            x = getPopulationAcq(dataset_name, risktypeid)
            if (x == 0):
                txt1 = "Calculation Success,  Risk type is " + str(risktypeid)

                #messagebox.showinfo(title='Success', message='Calculation Success,  Risk type is ' + str(risktypeid))
                res_df = getRiskyRecordDF(dataset_id, risktypeid)
                if res_df is not None:
                    self.table = Table(self.table_frame, dataframe=res_df, showtoolbar=True, showstatusbar=True)
                    self.table.show()
                else:
                    self.table.hide()
                    txt1 = txt1+" No Risky Records"
                self.la_variable.set(txt1)
            else:
                txt1 = "Calculation is not Success, Please try again"
                self.la_variable.set(txt1)
                #messagebox.showinfo(title='Fail', message='Calculation is not Success, Please try again')
            return 0

    def maximize_resize_event(self):
        ww, wh = self.window.winfo_width(), self.window.winfo_height()
        self.main_frame.place(x=0, y=0, width=max(ww, display_resolution[0]), height=max(wh, display_resolution[1]))
        image_analytics_tmp = self.image_analytics_file.resize((ww, wh), Image.LANCZOS)
        image_analytics_tmp.putalpha(transparency)
        self.image_analytics = ImageTk.PhotoImage(image_analytics_tmp)
        self.image_analytics_label.configure(image=self.image_analytics)
