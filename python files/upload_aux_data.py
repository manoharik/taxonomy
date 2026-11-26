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
    insertDatasetFile, getDatabaseId, colArray, insertAuxDatasetMeta, insertAuxDatasetFile, \
    checkAuxDataSetMetaExistsByName, getAuxDatabaseId

countries = []
country_names = []
domains = []
domain_names = []
# transparency range 0 - 255
transparency = 255


class UploadAuxData:
    def __init__(self, window: Tk, main_frame: Frame, ui_font: Font):
        global countries, country_names, domains, domain_names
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
        self.window.title("Upload Data")
        self.window.bind("<Map>", lambda eve: self.maximize_resize_event())
        self.window.bind("<Configure>", lambda eve: self.maximize_resize_event())
        self.table = None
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

        name_label = Label(main_frame, text="Name", font=ui_font)
        name_label.place(x=50, y=50)

        self.name_variable = StringVar(main_frame)

        name_entry = Entry(main_frame, font=ui_font, textvariable=self.name_variable)
        name_entry.place(x=150, y=50, width=200)

        country_label = Label(main_frame, text="Country", font=ui_font)
        country_label.place(x=50, y=90)

        self.country_variable = StringVar(main_frame)
        self.country_variable.set(country_names[0])

        country_option_menu = Combobox(main_frame, state="readonly", textvariable=self.country_variable)
        country_option_menu['values'] = country_names
        country_option_menu.configure(font=ui_font)
        country_option_menu.place(x=150, y=90, width=200)

        domain_label = Label(main_frame, text="Domain", font=ui_font)
        domain_label.place(x=50, y=130)

        self.domain_variable = StringVar(main_frame)
        self.domain_variable.set(domain_names[0])

        domain_option_menu = Combobox(main_frame, state="readonly", textvariable=self.domain_variable)
        domain_option_menu['values'] = domain_names
        domain_option_menu.configure(font=ui_font)
        domain_option_menu.place(x=150, y=130, width=200)

        browse_csv_file_label_1 = Label(main_frame, text="Browse and upload CSV file data with column headers",
                                        font=ui_font,
                                        wraplength=400)
        browse_csv_file_label_1.place(x=50, y=230)

        today = date.today()

        from_date_label = Label(main_frame, text="From Date", font=ui_font, wraplength=400)
        from_date_label.place(x=50, y=170)

        self.from_date_entry = DateEntry(main_frame, selectmode='day', date_pattern='dd/mm/yyyy')
        self.from_date_entry.place(x=150, y=170)

        to_date_label = Label(main_frame, text="To Date", font=ui_font, wraplength=400)
        to_date_label.place(x=280, y=170)

        self.to_date_entry = DateEntry(main_frame, selectmode='day', date_pattern='dd/mm/yyyy')
        self.to_date_entry.place(x=365, y=170)

        self.table_frame = Frame(main_frame)
        # self.frame.place(x=50, y=300, width=100, height=100)
        self.table_frame.place(x=tf_off, y=280, height=200)

        image_csv = Image.open("./resources/images/csv_04.png")
        image_csv = image_csv.resize((40, 40), Image.LANCZOS)
        image_csv = ImageTk.PhotoImage(image_csv)

        upload_csv_file_button = Button(main_frame, text="Upload", image=image_csv, command=self.upload_csv,
                                        font=ui_font)
        upload_csv_file_button.image = image_csv
        upload_csv_file_button.place(x=400, y=215)

    def upload_csv(self):
        global country_names
        global countries
        global domain_names
        global domains
        dataset_name = self.name_variable.get().strip()
        if len(dataset_name) == 0:
            messagebox.showinfo(title='Dataset name is empty', message='Please fill out dataset name field')
            return
        if checkAuxDataSetMetaExistsByName(dataset_name):
            messagebox.showinfo(title='Duplicate Dataset Name',
                                message=f"Dataset name '{dataset_name}' is already exists in table 'dataset_meta'!")
            return
        country = countries[country_names.index(self.country_variable.get())][0]
        domain = domains[domain_names.index(self.domain_variable.get())][0]
        from_date = self.from_date_entry.get_date().strftime("%Y-%m-%d")
        to_date = self.to_date_entry.get_date().strftime("%Y-%m-%d")
        print('dataset name : ', dataset_name, ', country : ', country, ', domain : ', domain
              , ', from_date : ', from_date, ', to_date : ', to_date)

        print("")
        df,filename = read_csv()
        colHead = colArray(df)
        numrows = df.shape[0]

        insertAuxDatasetMeta(dataset_name, country, domain, colHead, numrows)
        print(df)
        self.table = Table(self.table_frame, dataframe=df,
                           showtoolbar=True, showstatusbar=True)
        self.table.show()
        dataset_meta_id = getAuxDatabaseId(dataset_name)
        insertAuxDatasetFile(dataset_meta_id, colHead, df, filename,df)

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



