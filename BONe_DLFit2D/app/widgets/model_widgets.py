import tkinter as tk
from tkinter import ttk
from .base import make_styled_entry

# ------------------------
# UI Sections
# ------------------------
# ---- Model architecture menu ----
def build_model_arch_menu_section(parent, app):
    parent.grid_columnconfigure(0, minsize=175)
    ttk.Label(parent, text='Model architecture').grid(row=0, column=0, sticky='w')
    model_arch_vals = [
        'U-Net',
        'UNet++',
        'FPN',
        'PSPNet',
        'DeepLabV3+',
        'Linknet',
        'MAnet',
        'UPerNet',
        'Segformer'
    ]

    app.model_arch_var = tk.StringVar(value=model_arch_vals[0]) # U-Net is default

    model_arch_menu = ttk.Combobox(
        parent,
        values=model_arch_vals,
        state='readonly',
        textvariable=app.model_arch_var,
        width=15
    )

    model_arch_menu.grid(row=0, column=1)
    # selected_model_name = app.model_arch_var.get()
    # selected_index = model_arch_vals.index(selected_model_name)

# ---- Backbone menu ----
def build_backbone_menu_section(parent, app):
    parent.grid_columnconfigure(0, minsize=175)
    ttk.Label(parent, text='Backbone').grid(row=0, column=0, sticky='w')
    backbone_vals = [
        'resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152',
        'resnext50_32x4d', 'resnext101_32x4d', 'resnext101_32x8d', 
        'resnext101_32x16d', 'resnext101_32x32d', 'resnext101_32x48d',
        'dpn68', 'dpn68b', 'dpn92', 'dpn98', 'dpn107', 'dpn131',
        'vgg11', 'vgg11_bn', 'vgg13', 'vgg13_bn', 'vgg16', 'vgg16_bn', 'vgg19', 'vgg19_bn',
        'senet154', 'se_resnet50', 'se_resnet101', 'se_resnet152', 'se_resnext50_32x4d',
        'se_resnext101_32x4d',
        'densenet121', 'densenet169', 'densenet201', 'densenet161',
        'inceptionresnetv2', 'inceptionv4',
        'efficientnet-b0', 'efficientnet-b1', 'efficientnet-b2', 'efficientnet-b3', 'efficientnet-b4',
        'efficientnet-b5', 'efficientnet-b6', 'efficientnet-b7',
        'mobilenet_v2',
        'xception',
        'mit_b0', 'mit_b1', 'mit_b2', 'mit_b3', 'mit_b4', 'mit_b5',
        'mobileone_s0', 'mobileone_s1', 'mobileone_s2', 'mobileone_s3', 'mobileone_s4'
    ]

    app.backbone_var = tk.StringVar(value='resnet18') # resnet-18 is default

    backbone_menu = ttk.Combobox(
        parent,
        values=backbone_vals,
        state='readonly',
        textvariable=app.backbone_var,
        width=15
    )

    backbone_menu.grid(row=0, column=1)

# ---- Weights ----
def build_weights_section(parent, app):
    def _load_cust_weights(event=None):
        # Forget frame_dynamic_cust_weights' grid if empty
        if app.frame_dynamic_cust_weights.winfo_children():
            for child in app.frame_dynamic_cust_weights.winfo_children():
                child.destroy()

        selection = app.weights_var.get()

        if selection == 2:
            app.frame_dynamic_cust_weights.grid()

            frame = ttk.Frame(app.frame_dynamic_cust_weights)
            frame.grid(row=0, column=0, sticky='w')
            frame.grid_columnconfigure(0, minsize=175)
            ttk.Label(frame, text='Load custom weights [.PTH]:').grid(row=0, column=0, sticky='w')
            cust_weights_path = tk.StringVar(value='')
            cust_weights_entry = make_styled_entry(frame, cust_weights_path, width=45)
            cust_weights_entry.grid(row=0, column=1)
            app.cust_weights_entry = cust_weights_entry
            ttk.Button(
                frame,
                text='Browse',
                command=lambda e=cust_weights_entry: app.trainer.browse_pth_dynamic(e)
            ).grid(row=0, column=2, pady=5)
            
        else:
            app.frame_dynamic_cust_weights.grid_remove()

    parent.grid_columnconfigure(0, minsize=175)
    ttk.Label(parent, text='Weights:').grid(row=0, column=0, sticky='w')
    app.weights_var = tk.IntVar(value=0)
    ttk.Radiobutton(
        parent,
        text='Random init.',
        variable=app.weights_var,
        value=0,
        command=_load_cust_weights
    ).grid(row=0, column=1)
    ttk.Radiobutton(
        parent, 
        text='imagenet', 
        variable=app.weights_var, 
        value=1,
        command=_load_cust_weights
    ).grid(row=0, column=2)
    ttk.Radiobutton(
        parent, 
        text='Custom weights', 
        variable=app.weights_var, 
        value=2,
        command=_load_cust_weights
    ).grid(row=0, column=3)

    content_bbox = app.canvas.bbox('all')
    if content_bbox:
        content_height = content_bbox[3]
        new_height = max(content_height, 792)
        app.root.geometry(f'600x{new_height}')