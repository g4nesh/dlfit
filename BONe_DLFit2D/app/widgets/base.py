import tkinter as tk
from tkinter import ttk

# ------------------------
# Reusable Widget Helpers
# ------------------------
def make_styled_entry(parent, var=None, width=10):
    return tk.Entry(
        parent,
        width=width,
        textvariable=var,
        bg='#2b2b2b',
        fg='#d4d4d4',
        insertbackground='white',
        relief='flat',
        highlightthickness=2,
        highlightbackground='#d4d4d4',
        highlightcolor='#4a6984'
    )

def make_decimal_slider_with_entry(parent, label, var, row, from_=0, to=1):
    ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w')
    entry = make_styled_entry(parent, width=8)
    entry.grid(row=row, column=2, padx=5)

    def format_value(*_):
        val = var.get()
        # Use scientific notation for very small or large values, otherwise fixed decimal
        if val != 0 and (abs(val) < 0.001 or abs(val) >= 101):
            formatted = f'{val:.2e}'   # scientific notation with 4 decimal digits
        else:
            formatted = f'{val:.4f}'   # fixed decimal with 4 digits
        if entry.get() != formatted:
            entry.delete(0, tk.END)
            entry.insert(0, formatted)

    var.trace_add('write', format_value)

    def on_entry_change(event):
        try:
            val = float(entry.get())
            var.set(val)
        except ValueError:
            pass

    entry.bind('<FocusOut>', on_entry_change)
    entry.bind('<Return>', on_entry_change)

    ttk.Scale(parent, from_=from_, to=to, variable=var).grid(row=row, column=1)
    format_value()
    return entry

def build_file_input_row(parent, label, row, var_attr, browse_command, app):
    ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w')
    entry = make_styled_entry(parent, width=45)
    setattr(app, var_attr, entry)
    entry.grid(row=row, column=1)
    ttk.Button(parent, text='Browse', command=browse_command).grid(row=row, column=2)