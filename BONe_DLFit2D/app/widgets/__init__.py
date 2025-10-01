from .theme import build_theme
from .base import (
    make_styled_entry,
    make_decimal_slider_with_entry,
    build_file_input_row
)
from .input_widgets import (
    build_input_section,
    build_mask_section,
    build_add_pair_selector_section
)
from .model_widgets import (
    build_model_arch_menu_section,
    build_backbone_menu_section,
    build_weights_section
)
from .training_widgets import (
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
from .console_widgets import (
    build_console_section,
    poll_console,
    build_progressbar_section,
)