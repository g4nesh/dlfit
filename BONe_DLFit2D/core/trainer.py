import json
import numpy as np
import os
import segmentation_models_pytorch as smp
import threading
import time
import tkinter as tk
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from pathlib import Path
from tkinter import filedialog
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassJaccardIndex
from core import utils
from .data_preprocess import getarray
from .data_preprocess import ImageTilesDataset
from .model_factory import create_model
from .fitting_loop import run_fitting_loop

# Setup hidden config folder and file
CONFIG_DIR = Path(__file__).parent.parent / '.BONe_DLFit2D'
CONFIG_FILE = CONFIG_DIR / 'config.json'

# Navigate to path of data folders
DATA_FOLDERS = Path(__file__).resolve().parent.parent.parent

def load_config():
    CONFIG_DIR.mkdir(exist_ok=True)
    if CONFIG_FILE.exists():
        return json.loads(CONFIG_FILE.read_text())
    return {
        'input_dirs': [], 'mask_dirs': [],
        'patch_size': 256,
        'training_status': 'Idle'
    }

def save_config(conf: dict):
    CONFIG_DIR.mkdir(exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(conf, indent=4))

class Trainer:
    def __init__(self, app):
        self.app = app
        self.thread = None
        self.stop_event = threading.Event()

    def load_previous_config(self, config):
        self.config = config

    def browse_input(self):
        path = filedialog.askdirectory(
            initialdir=str(DATA_FOLDERS),
            title=f'Select Input Folder'
        )
        if path:
            self.app.input_entry.delete(0, 'end')
            self.app.input_entry.insert(0, path)
            self.config['input_dirs'] = [path]
            save_config(self.config)

    def browse_mask(self):
        path = filedialog.askdirectory(
            initialdir=str(DATA_FOLDERS),
            title=f'Select Mask Folder'
        )
        if path:
            self.app.mask_entry.delete(0, 'end')
            self.app.mask_entry.insert(0, path)
            self.config['mask_dirs'] = [path]
            save_config(self.config)

    def browse_save_folder(self):
        path = filedialog.askdirectory(
            initialdir=str(DATA_FOLDERS), 
            title=f'Select Save Folder'
        )
        if path:
            self.app.save_entry.delete(0, 'end')
            self.app.save_entry.insert(0, path)

    def browse_input_dynamic(self, entry):
        path = filedialog.askdirectory(
            initialdir=str(DATA_FOLDERS),
            title=f'Select Input Folder'
        )
        if path:
            entry.delete(0, tk.END)
            entry.insert(0, path)

    def browse_mask_dynamic(self, entry):
        path = filedialog.askdirectory(
            initialdir=str(DATA_FOLDERS),
            title=f'Select Mask Folder'
        )
        if path:
            entry.delete(0, tk.END)
            entry.insert(0, path)

    def browse_pth_dynamic(self, entry):
        path = filedialog.askopenfilename(
            initialdir=str(DATA_FOLDERS),
            title='Select .pth File',
            filetypes=[('PyTorch Model Files', '*.pth'), ('All Files', '*.*')]
        )
        if path:
            entry.delete(0, tk.END)
            entry.insert(0, path)

    def start(self):
        self.stop_event.clear()

        # Gather static input/mask entries
        input_dirs = [self.app.input_entry.get()]
        mask_dirs = [self.app.mask_entry.get()]

        # Gather dynamically added input/mask entries
        if hasattr(self.app, 'num_pairs_var') and hasattr(self.app, 'additional_data_frames'):
            for i in range(1, self.app.num_pairs_var.get() + 1):
                input_entry = getattr(self.app, f'input_entry_{i}', None)
                mask_entry = getattr(self.app, f'mask_entry_{i}', None)
                if input_entry and mask_entry:
                    input_dirs.append(input_entry.get())
                    mask_dirs.append(mask_entry.get())
                    # log_to_console(f'Total num. of input-mask pairs: {self.app.num_pairs_var.get()+1}')
                    # log_to_console(f'Input dirs: {input_dirs}')
                    # log_to_console(f'Mask dirs: {mask_dirs}')

        # Gather the weights (random/None, 'imagenet', or custom/None)
        weights_var = self.app.weights_var.get()
        if weights_var == 1:
            weights = 'imagenet'
        else:
            weights = None

        # Gather path of custom weights
        if weights_var == 2:
            load_weights_path = (Path(self.app.cust_weights_entry.get())).as_posix()
        else:
            load_weights_path = None

        # Gather name of loss function
        loss_var = self.app.loss_var.get()
        if loss_var == 0:
            loss_name = 'Jaccard'

        # Save to config
        self.config['input_dirs'] = input_dirs
        self.config['mask_dirs'] = mask_dirs
        self.config['num_input_dirs'] = self.app.num_pairs_var.get() + 1
        self.config['augmentation'] = bool(self.app.augment_var.get())
        self.config['patch_size'] = self.app.patch_var.get()
        self.config['num_patches_per_tile'] = self.app.patch_per_tile_var.get()
        self.config['max_overlap'] = self.app.patch_overlap_var.get()
        self.config['train_val_split'] = self.app.train_val_split_var.get()
        self.config['model_arch'] = self.app.model_arch_var.get()
        self.config['backbone'] = self.app.backbone_var.get()
        self.config['load_weights'] = weights
        self.config['load_weights_path'] = load_weights_path
        self.config['num_epochs'] = self.app.num_epochs_var.get()
        self.config['learn_rate'] = self.app.learning_rate_var.get()
        self.config['mini_batch_size'] = self.app.batch_size_var.get()
        self.config['loss_fxn'] = loss_name
        self.config['model_filename'] = self.app.model_name_var.get()
        self.config['save_model_path'] = (
            Path(self.app.save_entry.get()) / self.app.model_name_var.get()
        ).as_posix()
        save_config(self.config)

        # Define log file path based on model path
        log_file_txt = self.config['save_model_path'] + '_log.txt'

        # Ensure directory exists
        os.makedirs(os.path.dirname(log_file_txt), exist_ok=True)

        # Set the global variable in utils
        utils.LOG_FILE_PATH = log_file_txt

        # Start training thread
        self.thread = threading.Thread(target=self._run)
        self.thread.start()

    def _run(self):
        # Load patch size
        patch_size = self.config['patch_size']

        # ---------------------------------------------------------------------------------
        # Load input and mask folders into 3D numpy arrays and record volume mean and stdev
        # ---------------------------------------------------------------------------------
        input_vols = {}
        mask_vols = {}
        volume_stats = {}  # Store per-scan mean/std
        mask_max_values = []  # To check max pixel values across all masks

        for idx, (input_dir, mask_dir) in enumerate(
            zip(self.config['input_dirs'], self.config['mask_dirs']), start=1
        ):
            input_vol = getarray(input_dir)
            mask_vol = getarray(mask_dir)

            # Save to dictionaries
            input_vols[f'input{idx}'] = input_vol
            mask_vols[f'mask{idx}'] = mask_vol

            # Check that patch size does not exceed input H W
            _, H, W = input_vols[f'input{idx}'].shape
            
            if patch_size > H or patch_size > W:
                max_valid_patch_size = min(H, W)

                # Adjust max patch size to nearest lower multiple of 32
                max_valid_patch_size = (max_valid_patch_size // 32) * 32

                raise ValueError(
                    f'Input {idx} is too small.\n'
                    f'Reduce patch size to {max_valid_patch_size} px or less.'
                )

            # Z-score stats for input volume (ignoring zeros)
            nonzero_pixels = input_vol[input_vol > 0]
            if nonzero_pixels.size == 0:
                vol_mean, vol_std = 0.0, 1.0  # Fallback to avoid division by zero
                utils.log_to_console(
                    f'[Pair {idx}] All input pixels are zero — using fallback mean=0.0, std=1.0'
                )
            else:
                vol_mean = np.mean(nonzero_pixels)
                vol_std = np.std(nonzero_pixels)

            volume_stats[f'input{idx}'] = {'mean': vol_mean, 'std': vol_std}

            # Max value in mask
            mask_max = np.max(mask_vol)
            mask_max_values.append(mask_max)

            # Logging
            if input_vol.shape != mask_vol.shape:
                utils.log_to_console(
                    f'[Pair {idx}] Shape mismatch: input {input_vol.shape}, mask {mask_vol.shape}'
                )
            else:
                utils.log_to_console(f'[Pair {idx}] Loaded: shape {input_vol.shape}')
                utils.log_to_console(f'[Pair {idx}] Input mean={vol_mean:.2f}, std={vol_std:.2f}')

        # Verify all mask volumes have same max pixel value
        if len(set(mask_max_values)) > 1:
            utils.log_to_console("Inconsistent max pixel values in mask volumes!")
            for i, val in enumerate(mask_max_values, start=1):
                utils.log_to_console(f"  mask{i}_vol max pixel = {val}")
        else:
            num_classes = int(mask_max_values[0]) + 1
            utils.log_to_console(f"All masks consistent. num_classes = {num_classes}")
            self.config['num_classes'] = num_classes
            save_config(self.config)

        # --------------------------------------------------
        # Setup model by calling model_factory.py
        # --------------------------------------------------
        model = create_model(
            arch=self.config['model_arch'],
            backbone=self.config['backbone'],
            weights=self.config['load_weights'],
            in_channels=1,
            num_classes=self.config['num_classes']
        )

        # ----------------------------------------
        # Manually load custom pre-trained weights
        # ----------------------------------------
        if self.config['load_weights_path'] is not None:
            weights_path = Path(self.config['load_weights_path'])
            checkpoint = torch.load(weights_path, map_location='cpu')

            if 'model_state' in checkpoint:
                metadata = checkpoint['metadata']
                expected = {
                    'model_arch': self.config['model_arch'],
                    'backbone': self.config['backbone'],
                    'num_classes': self.config['num_classes']
                }
                actual = {k: metadata.get(k, None) for k in expected}

                if all(actual[k] == expected[k] for k in expected):
                    model.load_state_dict(checkpoint['model_state'])
                else:
                    raise ValueError(
                        'Weights and settings do not match:\n'
                        f'Expected architecture: {expected['model_arch']}\n'
                        f'Expected backbone: {expected['backbone']}\n'
                        f'Expected classes: {expected['num_classes']}\n'
                        f'Found architecture: {actual['model_arch']}\n'
                        f'Found backbone: {actual['backbone']}\n'
                        f'Found classes: {actual['num_classes']}\n'
                    )
            else:
                raise ValueError('Custom model is not compatible with BONe DLFit2D.')

        # -------------------------------------------------------------------
        # Counts number of CUDA devices and sets up DataParallel if available
        # -------------------------------------------------------------------
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if device.type == 'cpu':
            utils.log_to_console('CUDA not available')
        devices = list(range(torch.cuda.device_count())) if torch.cuda.device_count() > 1 else None

        if torch.cuda.device_count() > 1:
           utils.log_to_console(f'Using {torch.cuda.device_count()} GPU(s) with DataParallel.')
           from torch.nn import DataParallel
           model = DataParallel(model)
        else:
           utils.log_to_console(f'Using {torch.cuda.device_count()} GPU without DataParallel.')

        model = model.to(device)

        # Clear cache if CUDA is available
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Initialize loss function
        if self.config['loss_fxn'] == 'Jaccard':
            criterion = smp.losses.JaccardLoss(mode='multiclass')

        # Save settings to console and log file
        utils.log_to_console(self.config)
        
        # ------------------
        # Initialize dataset
        # ------------------
        # Prepare tuple of dictionaries containing input(s), mask(s), mean(s), and stdev(s)
        input_mask_pairs = [
            (input_vols[f'input{idx}'], 
            mask_vols[f'mask{idx}'], 
            volume_stats[f'input{idx}']['mean'], 
            volume_stats[f'input{idx}']['std'])
            for idx in range(1, len(input_vols) + 1)
        ]

        # Prepare randomized dataset
        dataset = ImageTilesDataset(
            input_mask_pairs=input_mask_pairs,
            transform=self.config['augmentation'],
            patch_size=(self.config['patch_size'], self.config['patch_size']),
            num_patches_per_tile=self.config['num_patches_per_tile'],
            max_overlap=self.config['max_overlap']
        )

        # ----------------------
        # Initialize dataloaders
        # ----------------------
        # Setup
        train_size = int(self.config['train_val_split'] * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
        utils.log_to_console(f'Sampled {len(dataset)} patches from {int(len(dataset) / self.config['num_patches_per_tile'])} image-mask pairs')

        mini_batch_size = self.config['mini_batch_size']

        # Dataloaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=mini_batch_size, 
            shuffle=True, 
            pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=mini_batch_size, 
            shuffle=False, 
            pin_memory=True
        )

        # -------------------------------------------
        # Setup optimizer and learning rate scheduler
        # -------------------------------------------
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config['learn_rate'])

        # Change if user wants to save optimizer state with model weights
        resume_training = None # change to optimizer.state_dict() to resume training

        # Set maximum epoch
        num_epochs = self.config['num_epochs']

        # Initialize the CosineAnnealingLR scheduler
        scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

        # -------------------------------------------
        # Create metadata dictionary for saved model
        # -------------------------------------------
        # Use 'optimizer_state_dict': optimizer.state_dict() to resume training
        metadata = {
            'num_classes': self.config['num_classes'],
            'num_patches': len(dataset),
            'patch_size': self.config['patch_size'],
            'augmentations': 'flips_rot90',
            'batch_size': mini_batch_size,
            'model_arch': self.config['model_arch'],
            'backbone': self.config['backbone'],
            'optimizer': 'Adam',
            'criterion': 'JaccardLoss',
            'metric': 'JaccardIndex'
        }

        # ------------------------
        # Begin model fitting loop
        # ------------------------
        # Initialize progressbar
        self.app.progress['maximum'] = num_epochs
        self.app.progress['value'] = 0

        # Fitting loop
        best_model_state_dict, best_epoch, best_val_score, total_fitting_time, temp_save_path = run_fitting_loop(
            model=model,
            device=device,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            num_epochs=num_epochs,
            config=self.config,
            metadata=metadata,
            progressbar=self.app.progress,
            stop_event=self.stop_event
        )

        # ------------------------------------------------
        # After the fitting loop ends, save the best model
        # ------------------------------------------------
        if not self.stop_event.is_set():
            utils.log_to_console(f'Model fitting completed after {round(total_fitting_time)} seconds.')

            # Remove 'module.' prefix from state_dict if using DataParallel
            if isinstance(model, torch.nn.DataParallel):
                state_dict = best_model_state_dict
                new_state_dict = {}

                for k, v in state_dict.items():
                    new_state_dict[k[7:] if k.startswith('module.') else k] = v

                best_model_state_dict = new_state_dict

            # Save the best model
            suffix = f'_best_epoch_{best_epoch+1}_val_jaccard_{best_val_score:.4f}.pth'
            save_path = self.config['save_model_path'] + suffix

            torch.save({'model_state': best_model_state_dict,'metadata': metadata}, save_path)
            utils.log_to_console(f'Best model found at epoch {best_epoch+1} with validation Jaccard score {best_val_score:.4f}')
            utils.log_to_console(f'Saved to {save_path}')
            self.app.progress['value'] = 0

        else:
            utils.log_to_console('Model was not saved.')
            self.app.progress['value'] = 0

        # Delete temp weights file
        if temp_save_path and os.path.exists(temp_save_path):
            os.remove(temp_save_path)

        # Final clearing of cache if using cuda
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def stop(self):
        self.stop_event.set()
        utils.log_to_console('Model fitting stopped')