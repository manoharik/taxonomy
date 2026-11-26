from tkinter import Tk
from tkinter.font import Font

import psycopg2
display_resolution = (1000, 500)

filetypes = (
    ('csv files', '*.csv'),
    ('text files', '*.txt'),
    ('All files', '*.*')
)

'''
conn = psycopg2.connect(
    database='myTool',
    user='user',
    password='user',
    host='localhost',
    port='5432'
)
'''