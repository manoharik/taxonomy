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

from constants import filetypes, display_resolution
from database_access import conn, getCountries, getDomains, checkDataSetMetaExistsByName, insertDatasetMeta, \
    insertDatasetFile, getDatabaseId, colArray, getAllDatasets, viewRecordsDF, insertOriginaldatasetfile, \
    updatedatasetfile

countries = []
country_names = []
domains = []
domain_names = []
datasetSel = 0
# transparency range 0 - 255
transparency = 255


class UploadTransformData:
    def __init__(self, window: Tk, main_frame: Frame, ui_font: Font):
        global countries, country_names, domains, domain_names, datasets, datasetSel
        datasets = getAllDatasets()
        self.image_analytics = None
        countries, country_names = getCountries()
        domains, domain_names = getDomains()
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
        self.window.title("Upload Data Transformation")
        self.window.bind("<Map>", lambda eve: self.maximize_resize_event())
        self.window.bind("<Configure>", lambda eve: self.maximize_resize_event())
        self.table = None
        self.table12 = None
        self.main_frame.configure(bg='#ffffff')
        ww, wh = self.main_frame.winfo_width(), self.main_frame.winfo_height()
        self.main_frame.place(x=0, y=0, width=max(ww, display_resolution[0]), height=max(wh, display_resolution[1]))
        # ui_font = Font(name='Segoe UI Variable Small', weight='normal', size=10)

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

        name_label = Label(main_frame, text="Select Dataset", font=ui_font)
        name_label.place(x=50, y=50)

        self.dataset_id_variable = StringVar(main_frame)

        # dataset_id_entry = Entry(main_frame, font=ui_font, textvariable=self.dataset_id_variable)
        # dataset_id_entry.place(x=150, y=50, width=200)

        self.dataset_variable = StringVar(main_frame)
        self.dataset_variable.set(datasets[0])

        dataset_option_menu = Combobox(main_frame, state="readonly", textvariable=self.dataset_variable)
        dataset_option_menu['values'] = datasets
        dataset_option_menu.configure(font=ui_font)
        dataset_option_menu.place(x=150, y=50, width=200)

        browse_csv_file_label_1 = Label(main_frame, text="Browse and upload CSV file data with column headers",
                                        font=ui_font,
                                        wraplength=400)
        browse_csv_file_label_1.place(x=50, y=90)

        self.table_frame = Frame(main_frame)
        # self.frame.place(x=50, y=300, width=100, height=100)
        self.table_frame.place(x=tf_off, y=280, height=200)

        self.table_frame1 = Frame(main_frame)
        # self.frame.place(x=50, y=300, width=100, height=100)
        self.table_frame1.place(x=tf_off, y=500, height=200)

        image_csv = Image.open("./resources/images/csv_04.png")
        image_csv = image_csv.resize((40, 40), Image.LANCZOS)
        image_csv = ImageTk.PhotoImage(image_csv)

        upload_csv_file_button = Button(main_frame, text="Upload", image=image_csv, command=self.upload_csv,
                                        font=ui_font)
        upload_csv_file_button.image = image_csv
        upload_csv_file_button.place(x=400, y=90)

    def upload_csv(self):
        global country_names
        global countries
        global domain_names
        global domains, datasetSel

        df,filename = read_csv()
        colHead = colArray(df)
        numrows = df.shape[0]


        datasetSel = self.dataset_variable.get()

        datasetId = getDatabaseId(datasetSel)
        trans_dataset = compareHeaders(df, datasetId)

        self.table = Table(self.table_frame, dataframe=trans_dataset,
                           showtoolbar=True, showstatusbar=True)
        self.table.show()


    def maximize_resize_event(self):
        ww, wh = self.window.winfo_width(), self.window.winfo_height()
        self.main_frame.place(x=0, y=0, width=max(ww, display_resolution[0]), height=max(wh, display_resolution[1]))
        image_analytics_tmp = self.image_analytics_file.resize((ww, wh), Image.LANCZOS)
        image_analytics_tmp.putalpha(transparency)
        self.image_analytics = ImageTk.PhotoImage(image_analytics_tmp)
        self.image_analytics_label.configure(image=self.image_analytics)


'''

    conn.autocommit = True
    cursor = conn.cursor()
    from pandas import DataFrame
    cursor.execute(country_query)
    df = DataFrame(cursor.fetchall())
    df.columns = cursor.keys()
    return
'''


def read_csv():
    filename = filedialog.askopenfilename(filetypes=filetypes)
    df = pd.read_csv(filename, header=0)
    if isinstance(df, pd.DataFrame) and not df.empty:
        df = df.dropna(how='all', axis=1)
        df = df.loc[:, ~df.columns.astype(str).str.startswith('Unnamed:')]
    return df, filename


def compareHeaders(df,datasetid):
    import pandas as pd
    datasetDF = viewRecordsDF(datasetid)
    insertOriginaldatasetfile(datasetid, datasetDF)
    trasfmColHead = df.columns
    dfColHead = datasetDF.columns
    for col in dfColHead:
        if(col in trasfmColHead):
            col_trans = col+"_trans"
            df_new = df[[col, col_trans]]
            datasetDF = pd.merge(datasetDF, df_new, on=col)
        else:
            continue
    for col in dfColHead:
        col_trans = col + "_trans"
        if (col_trans in datasetDF.columns):
            del datasetDF[col]
            datasetDF.rename(columns={ col_trans: col}, inplace=True)
        else:
            continue
    updatedatasetfile(datasetid, datasetDF)
    return datasetDF






