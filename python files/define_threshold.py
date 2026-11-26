import time
from tkinter import *
from tkinter import filedialog, messagebox
from tkinter.font import Font
from tkinter.ttk import Combobox

import PIL
from PIL import ImageTk, Image
import pandas as pd
from pandastable import Table

from constants import filetypes, display_resolution
from database_access import conn, getAllDatasetMeta, insertDatasetThreshold

dataset_meta = []
dataset_names = []
# transparency range 0 - 255
transparency = 255


class DefineThreshold:
    def __init__(self, window: Tk, main_frame: Frame, ui_font: Font):
        global dataset_meta, dataset_names
        self.image_analytics = None
        dataset_meta, dataset_names = getAllDatasetMeta()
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
        self.window.title("Define Threshold")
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

        top_frame = Frame(self.main_frame, width=480, height=280,
                          highlightbackground='#78adac', highlightthickness=1, bg='#D1E4F0')
        top_frame.place(x=tf_off, y=tf_off)

        title_label = Label(main_frame, text="Define Threshold", font=('Segoe UI Variable Small', 12, 'bold'))
        title_label.place(x=50, y=50)

        select_dataset_label = Label(main_frame, text="Select Dataset", font=ui_font)
        select_dataset_label.place(x=50, y=90)

        self.select_dataset_variable = StringVar(main_frame)
        self.select_dataset_variable.set(dataset_names[0])

        select_dataset_option_menu = Combobox(main_frame, state="readonly", textvariable=self.select_dataset_variable)
        select_dataset_option_menu['values'] = dataset_names
        select_dataset_option_menu.configure(font=ui_font)
        select_dataset_option_menu.place(x=180, y=90, width=200)

        select_threshold_label = Label(main_frame, text="Select Threshold", font=ui_font)
        select_threshold_label.place(x=50, y=130)

        self.select_threshold_variable = StringVar(main_frame)
        self.select_threshold_variable.set('Probability')

        select_threshold_option_menu = Combobox(main_frame, state="readonly",
                                                textvariable=self.select_threshold_variable)
        select_threshold_option_menu['values'] = ['Probability', 'Count']
        select_threshold_option_menu.configure(font=ui_font)
        select_threshold_option_menu.place(x=180, y=130, width=200)

        threshold_label = Label(main_frame, text="Threshold", font=ui_font)
        threshold_label.place(x=50, y=170)

        self.threshold_variable = StringVar(main_frame)

        vcmd = (window.register(self.validate_threshold), '%d', '%i', '%P', '%s', '%S', '%v', '%V', '%W')

        threshold_entry = Entry(main_frame, font=ui_font, textvariable=self.threshold_variable, validate='key',
                                validatecommand=vcmd)
        threshold_entry.place(x=180, y=170, width=200)

        self.table_frame = Frame(main_frame)
        # self.frame.place(x=50, y=300, width=100, height=100)
        self.table_frame.place(x=tf_off, y=280, height=200)

        image_save_2 = Image.open("./resources/images/save_01.png")
        image_save_2 = image_save_2.resize((50, 50), Image.LANCZOS)
        image_save_2 = ImageTk.PhotoImage(image_save_2)

        save_button_2 = Button(main_frame, image=image_save_2,command=self.save_threshold,
                               font=("Segoe UI Variable Small", 12))
        save_button_2.image = image_save_2
        save_button_2.place(x=350, y=220)

    def validate_threshold(self, action, index, value_if_allowed, prior_value, text, validation_type, trigger_type,
                           widget_name):
        self
        if action == '1':
            if text in '0123456789.':
                try:
                    threshold_type = self.select_threshold_variable.get()
                    if threshold_type == 'Probability':
                        if float(value_if_allowed) > 1:
                            messagebox.showinfo(title='Wrong probability value',
                                                message='probability value should be with in 0 - 1')
                    elif threshold_type == 'Count':
                        int(value_if_allowed)
                    return True
                except ValueError:
                    return False
            else:
                return False
        else:
            return True

    def save_threshold(self):
        global dataset_names
        global dataset_meta
        tv_text = self.threshold_variable.get().strip()
        if len(tv_text) == 0:
            messagebox.showinfo(title='Threshold value is empty', message='Please fill out threshold value')
            return
        threshold_value = 0
        threshold_type = self.select_threshold_variable.get()
        if threshold_type == 'Probability':
            p = float(self.threshold_variable.get())
            if p < 0 or p > 1:
                messagebox.showinfo(title='Wrong probability value',
                                    message='probability value should be with in 0 - 1')
                return
            threshold_value = 1 / float(self.threshold_variable.get())
        elif threshold_type == 'Count':
            try:
                threshold_value = int(self.threshold_variable.get())
            except Exception as e:
                messagebox.showinfo(title='Wrong count value',
                                    message='Count value should be an in integer')
                return
        dataset_name = self.select_dataset_variable.get()
        dataset_meta_id = dataset_meta[dataset_names.index(dataset_name)][0]
        threshold_value = round(threshold_value)
        print('dataset name : ', dataset_name, ', dataset_meta_id : ', dataset_meta_id,
              ', threshold_type : ', threshold_type,
              ', threshold_value : ', threshold_value)
        insertDatasetThreshold(dataset_meta_id, threshold_value)
        messagebox.showinfo(title='Threshold Saved',
                            message='Threshold Saved')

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
    return df
