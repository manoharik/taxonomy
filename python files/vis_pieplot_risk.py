import time
from datetime import date
from tkinter import *
from tkinter import filedialog, messagebox
from tkinter.font import Font
from tkinter.ttk import Combobox

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends._backend_tk import NavigationToolbar2Tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from tkcalendar import DateEntry

import PIL
from PIL import ImageTk, Image
import pandas as pd
from pandastable import Table

from GaussianCopula import getCopulaProbability
from constants import filetypes, display_resolution
from data_visual_access import getRiskBreakTypePie, getDatasetNumrows
from database_access import conn, getCountries, getDomains, checkDataSetMetaExistsByName, insertDatasetMeta, \
    insertDatasetFile, getDatabaseId, getAllDatasets, viewRiskyRecordsDF, viewRecordsDF, colArray, getDatasetThreshold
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
class VisPyPlotRisk:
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
        self.window.title("Visual Summary Risk")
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

        #dataset_id_entry = Entry(main_frame, font=ui_font, textvariable=self.dataset_id_variable)
        #dataset_id_entry.place(x=150, y=50, width=200)

        self.dataset_variable = StringVar(main_frame)
        self.dataset_variable.set(datasets[0])

        dataset_option_menu = Combobox(main_frame, state="readonly", textvariable=self.dataset_variable)
        dataset_option_menu['values'] = datasets
        dataset_option_menu.configure(font=ui_font)
        dataset_option_menu.place(x=150, y=50, width=200)

        self.table_frame = Frame(main_frame)
        # self.frame.place(x=50, y=300, width=100, height=100)
        self.table_frame.place(x=tf_off, y=280, height=200)

        image_csv = Image.open("./resources/images/csv_04.png")
        image_csv = image_csv.resize((40, 40), Image.ANTIALIAS)
        image_csv = ImageTk.PhotoImage(image_csv)

        upload_csv_file_button = Button(main_frame, text="Show", command=self.getpiechart, font=ui_font)
        # upload_csv_file_button.image = image_csv
        upload_csv_file_button.place(x=400, y=50)

    def getpiechart(self):

        #messagebox.showinfo(title='Success', message='Calculation Success,  Risk type is ')
        self.main_frame.pie_label = Label(self.main_frame, text='Pie Chart')
        self.main_frame.pie_label.place(x=150, y=80)

        dataset_name = self.dataset_variable.get().strip()
        datasetid = getDatabaseId(dataset_name)
        records = getRiskBreakTypePie(datasetid)
        numrows = getDatasetNumrows(datasetid)

        print(records)

        riskyvale = []
        acq_risk = []
        pop_risk = []
        linkbl_risk =[]
        acq_total =0
        linbl_total = 0
        pop_total = 0
        label = []
        acq_label = []
        for row in records:
            risk_amt = round(row[1])
            l = row[0]
            lableid=row[2]
            riskyvale.append(risk_amt)
            label.append(l)

            if lableid in [2,3]:

                acq_total = acq_total + risk_amt
                acq_risk.append(risk_amt)
                acq_label.append(l)

            elif lableid in [6,5,4]:
                linbl_total = linbl_total + risk_amt
            else :
                pop_risk.append(risk_amt)
                pop_total = pop_total +risk_amt

        linkbl_risk.append(linbl_total)
        notrisk_pop = numrows[0][0] - pop_total
        pop_risk.append(notrisk_pop)
        notrisk_acq = numrows[0][0] - acq_total
        acq_risk.append(notrisk_acq)
        notrisk_link = numrows[0][0] - linbl_total
        linkbl_risk.append(notrisk_link)
        acq_label = ['AcqKT','AcqNKT', 'NoRi']
        pop_label = ['PopUn', 'NoRi']
        link_lable = [ 'Lin', 'NoRi']
        print(acq_risk)
        print(acq_label)
        figure, axis = plt.subplots(2, 2)
        # For Sine Function

        axis[0, 0].pie(riskyvale, labels=label, autopct=lambda p: '{:.0f}%'.format(p),
                shadow=True, startangle=90)
        axis[0, 0].set_title("Risk Type Distribution")

        # For Cosine Function
        axis[0, 1].pie(acq_risk, labels=acq_label, autopct=lambda p: '{:.0f}%'.format(p),
                shadow=True, startangle=90)

        axis[0, 1].set_title("Acquaintance Risk")

        # For Tangent Function
        axis[1, 0].pie(linkbl_risk, labels=link_lable, autopct=lambda p: '{:.0f}%'.format(p),
                shadow=True, startangle=90)
        axis[1, 0].set_title("Linkable Risk")
        print(pop_risk)
        print(pop_label)
        # For Tanh Function
        axis[1, 1].pie(pop_risk, labels=pop_label, autopct=lambda p: '{:.0f}%'.format(p),
                shadow=True, startangle=90)
        axis[1, 1].set_title("Population Uniqueness Risk")

        #Combine all the operations and display
        plt.show()
        '''''
        fig = plt.figure()
        fig.suptitle("Distribution of the Type of Risk", fontweight="bold")

        #l=["NKT","pop","link","KT"]
        #y = np.array([35, 25, 25, 15])

        total = sum(riskyvale)
        plt.pie(riskyvale,labels=label, autopct=lambda p: '{:.0f}%'.format(p),
   shadow=True, startangle=90)
        plt.show()
        '''''
        #plt.plot([0, 1], [2, 3])
        #plt.close(fig)
        '''''
        dummy = plt.figure()
        new_manager = dummy.canvas.manager
        new_manager.canvas.figure = fig
        fig.set_canvas(new_manager.canvas)

        fig.suptitle("""matplotlib.figure.Figure.set_canvas()
        function Example\n\n""", fontweight="bold")

        plt.show()
        '''''
        #c = Canvas()
        #c = Canvas(self.main_frame, width=500, height=500)

        #c.place(x=20, y=110)
        '''''
        def createPieChart(PieV, colV, coord):
            st = 0

            for val, col in zip(PieV, colV):
                c.create_arc(coord, start=st, extent=val * 3.6, fill=col, outline=col)
                st = st + val * 3.6

        dataset_name = self.dataset_variable.get().strip()
        datasetid = getDatabaseId(dataset_name)
        records = getRiskBreakTypePie(datasetid)
        riskyvale = []
        for row in records:
            risk_amt = row[1]
            risk_amt = round(risk_amt)
            riskyvale.append(risk_amt)
        r = len(records)
        print(riskyvale)
        abc = ["#294994", "#2BFFF4", "#E00022", "#7A0871", "#294994", "#FAF402", "#2BFFF4", "#E00022", "#7A0871",
               "#294994"]
        fill = []
        outline = []
        fill = ["red","green", "blue","yellow"]
        #fill = abc[:(r+1)]
        outline = abc[-(r+1):]

        print(fill)
        print(outline)
        coord = 2, 2, 152, 152
        createPieChart(riskyvale, fill, coord)

        for i in range(0, r):
            fill.append(abc[i])
            outline.append(abc[(r - i)])
        PieV = [25, 45, 10, 20]
        colV = ["red", "Blue", "Yellow", "Green"]
        coord = 250, 2, 402, 152
        #createPieChart(PieV, fill, coord)
        '''''

        self.main_frame.mainloop()

    def calAcquRisk(self):
        global dataset_name
        global data
        global df
        global df_cd
        global colHeadreal
        dataset_name = self.dataset_variable.get().strip()
        risk_type = self.risk_type_variable.get().strip()
        print(dataset_name)
        dataset_id = getDatabaseId(dataset_name)
        df = viewRecordsDF(dataset_id)
        t = getDatasetThreshold(dataset_id)
        if(risk_type=='Sample'):
            risktypeid=2
            x=sampleAcquaintance(dataset_name, t)
        else:
            risktypeid=3
            x=getPopulationAcq(dataset_name, risktypeid)
        if(x==0):
            messagebox.showinfo(title='Success', message='Calculation Success,  Risk type is '+risk_type)
        else:
            messagebox.showinfo(title='Fail',
                                message='Calculation is not Success, Please try again')
        return 0

    def maximize_resize_event(self):
        ww, wh = self.window.winfo_width(), self.window.winfo_height()
        self.main_frame.place(x=0, y=0, width=max(ww, display_resolution[0]), height=max(wh, display_resolution[1]))
        image_analytics_tmp = self.image_analytics_file.resize((ww, wh), Image.ANTIALIAS)
        image_analytics_tmp.putalpha(transparency)
        self.image_analytics = ImageTk.PhotoImage(image_analytics_tmp)
        self.image_analytics_label.configure(image=self.image_analytics)




