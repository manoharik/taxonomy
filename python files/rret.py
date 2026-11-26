import tkinter
from tkinter import *
from tkinter.font import Font

import PIL
from PIL import ImageTk, Image

from Acquantance_conventional import AcquaintanceConventionalRisk
from acquaintance_risk import AcquaintanceRisk
from constants import display_resolution
from database_access import conn
from define_threshold import DefineThreshold
from linkable_risk import LinkableRisk
from acquaintance_pop_risk import Acquaintance_pop_Risk
from acquaintance_background_risk import Acquaintance_Background
from acquaintance_risk_aibased import AIBasedAcquaintanceRisk
from uniqueness_risk_synthetic import Synthetic_Uniqueness_Risk
from total_risk import TotalRisk
from upload_aux_data import UploadAuxData
from upload_data import UploadData
from uniqueness_risk import UniquenessRisk
from uniqueness_risk_sample import Sample_Uniqueness_Risk
from upload_transform_data import UploadTransformData
from vis_pieplot_risk import VisPyPlotRisk
from vis_summary_risk import VisSummaryRisk
from visual_pie import VisualPie
from visual_pie_summary import VisualPieChart

conn.autocommit = True
window = Tk()
window.geometry(f"{display_resolution[0]}x{display_resolution[1]}+10+10")
window.minsize(*display_resolution)
ui_font = Font(name='Segoe UI Variable', weight='normal', size=10)
window.title("Risk Estimation Tool")



menu = Menu(window)
window.config(menu=menu)
main_frame = Frame(window)


visualizationMenu = Menu(menu, tearoff=0)
visualizationMenu.add_command(label="Upload Data", font=ui_font, command=lambda: UploadData(window, main_frame, ui_font))
visualizationMenu.add_command(label="Define Threshold", font=ui_font, command=lambda: DefineThreshold(window, main_frame, ui_font))
visualizationMenu.add_command(label="Upload Auxiliary Data", font=ui_font, command=lambda: UploadAuxData(window, main_frame, ui_font))
visualizationMenu.add_command(label="Transform", font=ui_font, command=lambda: UploadTransformData(window, main_frame, ui_font))
menu.add_cascade(label="Upload", menu=visualizationMenu, font=ui_font)

riskCalculationMenu = Menu(menu, tearoff=0)
riskCalculationMenu.add_command(label="Total Risk", font=ui_font, command=lambda: TotalRisk(window, main_frame, ui_font))
#riskCalculationMenu.add_command(label="Uniqueness Risk", font=ui_font, command=lambda: UniquenessRisk(window, main_frame, ui_font))
uniquenessMenu = Menu(menu, tearoff=0)
uniquenessMenu.add_command(label="Population Uniqueness Risk", font=ui_font, command=lambda: UniquenessRisk(window, main_frame, ui_font))
uniquenessMenu.add_command(label="Sample Uniqueness Risk", font=ui_font, command=lambda: Sample_Uniqueness_Risk(window, main_frame, ui_font))
uniquenessMenu.add_command(label="Sample Uniqueness Risk - Synthetic Data", font=ui_font, command=lambda: Synthetic_Uniqueness_Risk(window, main_frame, ui_font))

riskCalculationMenu.add_cascade(label="Uniqueness",menu=uniquenessMenu)
acquaintanceMenu = Menu(menu, tearoff=0)
acquaintanceMenu.add_command(label="Population Acquaintance Risk", font=ui_font, command=lambda: Acquaintance_pop_Risk(window, main_frame, ui_font))
acquaintanceMenu.add_command(label="Sample Acquaintance Risk", font=ui_font, command=lambda: AcquaintanceRisk(window, main_frame, ui_font))
acquaintanceMenu.add_command(label="AI_Based Acquaintance Risk", font=ui_font, command=lambda: AIBasedAcquaintanceRisk(window, main_frame, ui_font))
acquaintanceMenu.add_command(label="Background Acquaintance Risk", font=ui_font, command=lambda: Acquaintance_Background(window, main_frame, ui_font))


riskCalculationMenu.add_cascade(label="Acquaintance",menu=acquaintanceMenu)
#riskCalculationMenu.add_command(label="Acquaintance Risk", font=ui_font, command=lambda: AcquaintanceRisk(window, main_frame, ui_font))
riskCalculationMenu.add_command(label="Acquaintance Conventional Risk", font=ui_font, command=lambda: AcquaintanceConventionalRisk(window, main_frame, ui_font))
riskCalculationMenu.add_command(label="Linkable Risk", font=ui_font, command=lambda: LinkableRisk(window, main_frame, ui_font))
menu.add_cascade(label="Risk Calculation", menu=riskCalculationMenu, font=ui_font)




visualizationMenu = Menu(menu, tearoff=0)
visualizationMenu.add_command(label="Risk Summary", font=ui_font, command=lambda: VisSummaryRisk(window, main_frame, ui_font))
visualizationMenu.add_command(label="Pie plot test", font=ui_font,  command=lambda: VisPyPlotRisk(window, main_frame, ui_font))
menu.add_cascade(label="Visualization", menu=visualizationMenu, font=ui_font)


ww, wh = window.winfo_width(), window.winfo_height()
main_frame.place(x=0, y=0, width=max(ww, display_resolution[0]), height=max(wh, display_resolution[1]))
image_analytics_label = Label(main_frame)
image_analytics_label.place(x=0, y=0)
image_analytics_file = PIL.Image.open("./resources/images/analytics_01.jpg")
image_analytics_tmp2 = image_analytics_file.resize((max(ww, display_resolution[0]), max(wh, display_resolution[1])),
                                                   Image.LANCZOS)
image_analytics = ImageTk.PhotoImage(image_analytics_tmp2)
image_analytics_label.configure(image=image_analytics, text="rret")


def maximize_resize_event():
    global image_analytics, image_analytics_tmp2, image_analytics_label
    w_w, w_h = max(window.winfo_width(), display_resolution[0]), max(window.winfo_height(), display_resolution[1])
    main_frame.place(x=0, y=0, width=w_w, height=w_h)
    image_analytics_tmp2 = image_analytics_file.resize((w_w, w_h), Image.LANCZOS)
    image_analytics = ImageTk.PhotoImage(image_analytics_tmp2)
    image_analytics_label.configure(image=image_analytics, text="rret")


window.bind("<Map>", lambda e: maximize_resize_event())
window.bind("<Configure>", lambda e: maximize_resize_event())

window.mainloop()

'''
ww, wh = window.winfo_width(), window.winfo_height()
main_frame.place(x=0, y=0, width=max(ww, display_resolution[0]), height=max(wh, display_resolution[1]))
image_analytics_label = Label(main_frame)
image_analytics_label.place(x=0, y=0)
image_analytics_tmp = PIL.Image.open("./resources/images/analytics_01.jpg").resize((100, 100), Image.LANCZOS)
image_analytics = ImageTk.PhotoImage(image_analytics_tmp)
image_analytics_label.configure(image=image_analytics)
'''
