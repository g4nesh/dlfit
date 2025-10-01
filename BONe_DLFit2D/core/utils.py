import os
import queue
import tkinter as tk

# Create global, thread-safe message queue for logging
console_queue = queue.Queue()

# Define a default log file path (can be customized later)
LOG_FILE_PATH = None

def log_to_console(message):
    formatted = f'{message}'

    # Log to GUI console
    console_queue.put(formatted)

    # Append log to txt file in folder where model will be saved
    try:
        if isinstance(LOG_FILE_PATH, str) and LOG_FILE_PATH.strip():
            with open(LOG_FILE_PATH, 'a', encoding='utf-8') as f:
                f.write(formatted + '\n')
    except Exception as e:
        print(f'[File Logging Error] {e}')

def clear_console(app):
    if hasattr(app, 'console_text'):
        app.console_text.delete('1.0', 'end')
        app.console_text.insert('end', 'Console cleared and initialized...\n')

def reset_to_defaults(app):
    # Clear original input and mask entries
    if hasattr(app, 'input_entry'):
        app.input_entry.delete(0, 'end')
    if hasattr(app, 'mask_entry'):
        app.mask_entry.delete(0, 'end')
    if hasattr(app, 'save_entry'):
        app.save_entry.delete(0, 'end')

    # Reset scalar variables to defaults
    app.augment_var.set(1)
    app.patch_var.set(256)
    app.patch_per_tile_var.set(4)
    app.patch_overlap_var.set(0.3)
    app.train_val_split_var.set(0.8)
    app.model_arch_var.set('U-Net')
    app.backbone_var.set('resnet18')
    app.weights_var.set(0)
    app.num_epochs_var.set(25)
    app.learning_rate_var.set(0.001)
    app.batch_size_var.set(32)
    app.loss_var.set(0)
    app.model_name_var.set('')

    # Reset patch size entry display
    app.patch_var.set(256)
    app.patch_size_entry.delete(0, 'end')
    app.patch_size_entry.insert(0, '256')

    # Reset additional input-mask pairs
    app.num_pairs_var.set(0)
    for frame in getattr(app, 'additional_data_frames', []):
        frame.destroy()
    app.additional_data_frames.clear()

    # Clear any stored dynamic entry attributes
    for attr in dir(app):
        if attr.startswith('input_entry_') or attr.startswith('mask_entry_'):
            setattr(app, attr, None)

    # Resize the window to adjust for removed dynamic content
    app.root.update_idletasks()
    app.root.geometry('')