import tkinter as tk
from core import utils
from tkinter import ttk

# ------------------------
# UI Sections
# ------------------------
# ---- Console window ----
def build_console_section(parent, app):
    parent.grid_rowconfigure(0, weight=1)
    parent.grid_columnconfigure(0, weight=1)
    app.console_text = tk.Text(parent, height=10, bg='#252526', fg='#d4d4d4', wrap=tk.WORD)
    app.console_text.grid(row=0, column=0, sticky='nsew')
    app.console_text.insert(tk.END, 'Console cleared and initialized...\n')

# ---- Setup console queueing to be thread-safe ----
def poll_console(app, interval=100):
    try:
        while not utils.console_queue.empty():
            message = utils.console_queue.get()
            if hasattr(app, 'console_text'):
                app.console_text.insert('end', message + '\n')
                app.console_text.see('end')
    except Exception as e:
        print(f'[Console Polling Error] {e}')

    # Schedule the next poll (GUI-safe)
    app.root.after(interval, lambda: poll_console(app, interval))

# ---- Progressbar ----
def build_progressbar_section(parent, app):
    parent.grid_rowconfigure(0, weight=1)
    parent.grid_columnconfigure(0, weight=1)
    app.progress = ttk.Progressbar(
        parent,
        style='TProgressbar',
        orient='horizontal',
        mode='determinate'
    )
    app.progress.grid(row=0, column=0, sticky='nsew')