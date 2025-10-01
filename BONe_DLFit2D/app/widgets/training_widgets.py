import tkinter as tk
from tkinter import ttk
from core import utils
from .base import (
    make_styled_entry,
    make_decimal_slider_with_entry,
    build_file_input_row
)

# ------------------------
# UI Sections
# ------------------------
# ---- Data augmentation toggle ----
def build_augmentations_section(parent, app):
    parent.grid_columnconfigure(0, minsize=175)
    ttk.Label(parent, text='Augmentations:').grid(row=0, column=0, sticky='w')
    app.augment_var = tk.IntVar(value=1)
    ttk.Radiobutton(
        parent,
        text='Off',
        variable=app.augment_var,
        value=0
    ).grid(row=0, column=1, sticky='w')
    ttk.Radiobutton(
        parent, 
        text='On', 
        variable=app.augment_var, 
        value=1
    ).grid(row=0, column=2, sticky='w')

# ---- Patch size ----
def build_patch_size_section(parent, app):
    parent.grid_columnconfigure(0, minsize=175)
    def on_scale_move(value):
        val = float(value)
        snapped = round(val / 32) * 32
        app.patch_var.set(snapped)

    ttk.Label(parent, text='Patch Size [px]:').grid(row=0, column=0, sticky='w')
    app.patch_var = tk.IntVar(value=256)
    ttk.Scale(
        parent,
        from_=32,
        to=2048, 
        variable=app.patch_var,
        command=on_scale_move
    ).grid(row=0, column=1, padx=(0,5))
    app.patch_size_entry = make_styled_entry(parent, app.patch_var)
    app.patch_size_entry.grid(row=0, column=2)

# ---- Patches per tile ----
def build_patch_per_tile_section(parent, app):
    parent.grid_columnconfigure(0, minsize=175)
    ttk.Label(parent, text='Patches per tile:').grid(row=0, column=0, sticky='w')
    app.patch_per_tile_var = tk.IntVar(value=4)
    app.patch_per_tile_entry = make_styled_entry(parent, app.patch_per_tile_var, width=5)
    app.patch_per_tile_entry.grid(row=0, column=1)

# ---- Maximum patch overlap ----
def build_patch_overlap_section(parent, app):
    parent.grid_columnconfigure(0, minsize=175)
    app.patch_overlap_var = tk.DoubleVar(value=0.3)
    app.patch_overlap_entry = make_decimal_slider_with_entry(
        parent,
        'Max. patch overlap:',
        app.patch_overlap_var,
        row=0
    )

# ---- Training / Validation split ----
def build_train_val_split_section(parent, app):
    parent.grid_columnconfigure(0, minsize=175)
    app.train_val_split_var = tk.DoubleVar(value=0.8)
    app.train_val_split_entry = make_decimal_slider_with_entry(
        parent,
        'Train/Val split:',
        app.train_val_split_var,
        row=0
    )

# ---- Number of epochs ----
def build_epochs_section(parent, app):
    parent.grid_columnconfigure(0, minsize=175)
    ttk.Label(parent, text='Num. of epochs:').grid(row=0, column=0, sticky='w')
    app.num_epochs_var = tk.IntVar(value=25)
    app.num_epochs_entry = make_styled_entry(parent, app.num_epochs_var, width=7)
    app.num_epochs_entry.grid(row=0, column=1)

# ---- Learning rate ----
def build_learning_rate_section(parent, app):
    parent.grid_columnconfigure(0, minsize=175)
    app.learning_rate_var = tk.DoubleVar(value=0.001)
    app.learning_rate_entry = make_decimal_slider_with_entry(
        parent,
        'Learning rate:',
        app.learning_rate_var,
        row=0,
        from_=1e-15, to=100        
    )

# ---- Batch size ----
def build_batch_size_section(parent, app):
    parent.grid_columnconfigure(0, minsize=175)
    ttk.Label(parent, text='Batch size:').grid(row=0, column=0, sticky='w')
    app.batch_size_var = tk.IntVar(value=32)
    app.batch_size_entry = make_styled_entry(parent, app.batch_size_var, width=7)
    app.batch_size_entry.grid(row=0, column=1)

# ---- Loss function ----
def build_loss_fxn_section(parent, app):
    parent.grid_columnconfigure(0, minsize=175)
    ttk.Label(parent, text='Loss function:').grid(row=0, column=0, sticky='w')
    app.loss_var = tk.IntVar(value=0)
    ttk.Radiobutton(
        parent,
        text='Jaccard',
        variable=app.loss_var,
        value=0
    ).grid(row=0, column=1, sticky='w')

# ---- Save folder ----
def build_save_folder_section(parent, app):
    parent.grid_columnconfigure(0, minsize=175)
    build_file_input_row(
        parent,
        'Save folder',
        0,
        'save_entry',
        app.trainer.browse_save_folder,
        app
    )

# ---- Model filename ----
def build_model_name_section(parent, app):
    parent.grid_columnconfigure(0, minsize=175)
    ttk.Label(parent, text='Model filename:').grid(row=0, column=0, sticky='w')
    app.model_name_var = tk.StringVar(value='')
    app.model_name_entry = make_styled_entry(parent, app.model_name_var, width=45)
    app.model_name_entry.grid(row=0, column=1)

def build_training_buttons(parent, trainer, app):
    ttk.Button(
        parent,
        text='Clear Console',
        command=lambda: utils.clear_console(app)
    ).grid(row=0, column=0, padx=(0,5))
    ttk.Button(
        parent,
        text='Reset to defaults',
        command=lambda: utils.reset_to_defaults(app)
    ).grid(row=0, column=1, padx=5)
    ttk.Button(parent, text='Fit Model', command=lambda: trainer.start()).grid(row=0, column=2, padx=5)
    ttk.Button(parent, text='Stop', command=lambda: trainer.stop()).grid(row=0, column=3, padx=5)