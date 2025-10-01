import tkinter as tk
from tkinter import ttk
from core.trainer import Trainer, load_config, save_config
from core.utils import log_to_console
from .widgets.theme import build_theme
from .widgets.input_widgets import (
    build_input_section,
    build_mask_section,
    build_add_pair_selector_section
)
from .widgets.model_widgets import (
    build_model_arch_menu_section,
    build_backbone_menu_section,
    build_weights_section
)
from .widgets.training_widgets import (
    build_augmentations_section,
    build_patch_size_section,
    build_patch_per_tile_section,
    build_patch_overlap_section,
    build_train_val_split_section,
    build_epochs_section,
    build_learning_rate_section,
    build_batch_size_section,
    build_loss_fxn_section,
    build_save_folder_section,
    build_model_name_section,
    build_training_buttons
)
from .widgets.console_widgets import (
    build_console_section,
    poll_console,
    build_progressbar_section
)

class BONe_DLFit2D:
    def __init__(self, root):
        self.root = root

        # Apply and store the theme
        self.theme = build_theme(self.root)

        # Load configuration and initialize trainer
        self.config = load_config()
        self.trainer = Trainer(self)

        # Make logger aware of the GUI
        log_to_console.app = self

        # Build UI and load config
        self._build_ui()
        self.trainer.load_previous_config(self.config)

    def _build_ui(self):
        # ---- Create Scrollable Canvas Layout ----
        container = ttk.Frame(self.root)
        container.grid(row=0, column=0, sticky='nsew')

        # ---- Configure weight for responsiveness ----
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        # ---- Scrollbar ----
        self.scrollbar = ttk.Scrollbar(container, orient='vertical')
        self.scrollbar.grid(row=0, column=1, sticky='ns')

        # ---- Canvas ----
        self.canvas = tk.Canvas(
            container,
            highlightthickness=0,
            yscrollcommand=self.scrollbar.set,
            bg=self.theme['bg']
        )
        self.canvas.grid(row=0, column=0, sticky='nsew')

        # ---- Link scrollbar command to Canvas ----
        self.scrollbar.config(command=self.canvas.yview)

        # ---- Scrollable Frame ----
        self.scrollable_frame = ttk.Frame(self.canvas)
        self.scroll_window = self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor='nw')

        # ---- Allow resizing content ----
        self.scrollable_frame.grid_columnconfigure(0, weight=1)

        # ---- Binds for Canvas behavior ----
        def _on_mousewheel(event):
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), 'units')

        def on_canvas_configure(event):
            self.canvas.itemconfig(self.scroll_window, width=event.width)

        def on_frame_configure(event):
            self.canvas.configure(scrollregion=self.canvas.bbox('all'))

            # Dynamically show/hide scrollbar
            bbox = self.canvas.bbox('all')
            if bbox:
                content_height = bbox[3]
                if content_height > 820:
                    if not self.scrollbar.winfo_ismapped():
                        self.scrollbar.grid()
                else:
                    if self.scrollbar.winfo_ismapped():
                        self.scrollbar.grid_remove()

        # ---- Event bindings ----
        self.canvas.bind('<Configure>', on_canvas_configure)
        self.scrollable_frame.bind('<Configure>', on_frame_configure)
        self.scrollable_frame.bind('<Enter>', lambda e: self.canvas.bind_all('<MouseWheel>', _on_mousewheel))
        self.scrollable_frame.bind('<Leave>', lambda e: self.canvas.unbind_all('<MouseWheel>'))

        # ---- All UI elements in scrollable frame ----
        self.frame_inputs = ttk.Frame(self.scrollable_frame)
        self.frame_inputs.grid(row=0, column=0, sticky='ew', padx=5, pady=5)

        self.frame_masks = ttk.Frame(self.scrollable_frame)
        self.frame_masks.grid(row=1, column=0, sticky='ew', padx=5, pady=5)

        self.frame_dynamic_inputs = ttk.Frame(self.scrollable_frame)
        self.frame_dynamic_inputs.grid(row=2, column=0, sticky='ew', padx=5)
        self.frame_dynamic_inputs.grid_columnconfigure(0, weight=1)

        self.frame_add_pair_selector = ttk.Frame(self.scrollable_frame)
        self.frame_add_pair_selector.grid(row=3, column=0, sticky='ew', padx=5, pady=5)

        self.frame_aug = ttk.Frame(self.scrollable_frame)
        self.frame_aug.grid(row=4, column=0, sticky='ew', padx=5, pady=5)

        self.frame_patch_size = ttk.Frame(self.scrollable_frame)
        self.frame_patch_size.grid(row=5, column=0, sticky='ew', padx=5, pady=5)

        self.frame_patch_per_tile = ttk.Frame(self.scrollable_frame)
        self.frame_patch_per_tile.grid(row=6, column=0, sticky='ew', padx=5, pady=5)

        self.frame_patch_overlap = ttk.Frame(self.scrollable_frame)
        self.frame_patch_overlap.grid(row=7, column=0, sticky='ew', padx=5, pady=5)

        self.frame_train_val_split = ttk.Frame(self.scrollable_frame)
        self.frame_train_val_split.grid(row=8, column=0, sticky='ew', padx=5, pady=5)

        self.frame_model_arch_menu = ttk.Frame(self.scrollable_frame)
        self.frame_model_arch_menu.grid(row=9, column=0, sticky='ew', padx=5, pady=5)

        self.frame_backbone_menu = ttk.Frame(self.scrollable_frame)
        self.frame_backbone_menu.grid(row=10, column=0, sticky='ew', padx=5, pady=5)

        self.frame_weights = ttk.Frame(self.scrollable_frame)
        self.frame_weights.grid(row=11, column=0, sticky='ew', padx=5, pady=5)

        self.frame_dynamic_cust_weights = ttk.Frame(self.scrollable_frame)
        self.frame_dynamic_cust_weights.grid(row=12, column=0, sticky='ew', padx=5)
        self.frame_dynamic_cust_weights.grid_columnconfigure(0, weight=1)

        self.frame_epochs = ttk.Frame(self.scrollable_frame)
        self.frame_epochs.grid(row=13, column=0, sticky='ew', padx=5, pady=5)

        self.frame_learning_rate = ttk.Frame(self.scrollable_frame)
        self.frame_learning_rate.grid(row=14, column=0, sticky='ew', padx=5, pady=5)

        self.frame_batch_size = ttk.Frame(self.scrollable_frame)
        self.frame_batch_size.grid(row=15, column=0, sticky='ew', padx=5, pady=5)

        self.frame_loss_fxn = ttk.Frame(self.scrollable_frame)
        self.frame_loss_fxn.grid(row=16, column=0, sticky='ew', padx=5, pady=5)

        self.frame_save_folder = ttk.Frame(self.scrollable_frame)
        self.frame_save_folder.grid(row=17, column=0, sticky='ew', padx=5, pady=5)

        self.frame_model_name = ttk.Frame(self.scrollable_frame)
        self.frame_model_name.grid(row=18, column=0, sticky='ew', padx=5, pady=5)

        self.frame_buttons = ttk.Frame(self.scrollable_frame)
        self.frame_buttons.grid(row=19, column=0, sticky='ew', padx=5, pady=5)

        self.frame_console = ttk.Frame(self.scrollable_frame)
        self.frame_console.grid(row=20, column=0, sticky='nsew', padx=5, pady=5)

        self.frame_progressbar = ttk.Frame(self.scrollable_frame)
        self.frame_progressbar.grid(row=21, column=0, sticky='nsew', padx=5, pady=5)

        # ---- Build sections ----
        build_input_section(self.frame_inputs, self)
        build_mask_section(self.frame_masks, self)
        build_add_pair_selector_section(self.frame_add_pair_selector, self)
        build_augmentations_section(self.frame_aug, self)
        build_patch_size_section(self.frame_patch_size, self)
        build_patch_per_tile_section(self.frame_patch_per_tile, self)
        build_patch_overlap_section(self.frame_patch_overlap, self)
        build_train_val_split_section(self.frame_train_val_split, self)
        build_model_arch_menu_section(self.frame_model_arch_menu, self)
        build_backbone_menu_section(self.frame_backbone_menu, self)
        build_weights_section(self.frame_weights, self)
        build_epochs_section(self.frame_epochs, self)
        build_learning_rate_section(self.frame_learning_rate, self)
        build_batch_size_section(self.frame_batch_size, self)
        build_loss_fxn_section(self.frame_loss_fxn, self)
        build_save_folder_section(self.frame_save_folder, self)
        build_model_name_section(self.frame_model_name, self)
        build_training_buttons(self.frame_buttons, self.trainer, self)
        build_console_section(self.frame_console, self)
        build_progressbar_section(self.frame_progressbar, self)

        # ---- Start polling to console after UI is built ----
        poll_console(self)