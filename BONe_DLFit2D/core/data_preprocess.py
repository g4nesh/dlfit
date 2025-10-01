import numpy as np
import os
import random
import tifffile
import torch
from torch.utils.data import Dataset

def getarray(folder_path):
    # ---------------------------------------------------------------------------------------
    # Load sorted 16-bit tiff images from a folder and stack into a 3D numpy array (D, H, W).
    #
    # Args:
    #    folder_path (str or Path): Path to the folder containing the tif/tiff images.
    #    
    # Returns:
    #    np.ndarray: 3D numpy array with shape (D, H, W).
    # ---------------------------------------------------------------------------------------
    # Filter only tif or tiff files and sort alphanumerically
    tif_files = sorted([
        f for f in os.listdir(folder_path)
        if f.lower().endswith(('.tif', '.tiff'))
    ])

    if not tif_files:
        raise FileNotFoundError(f"No .tif or .tiff files found in {folder_path}")

    vol_array = []
    for filename in tif_files:
        image_path = os.path.join(folder_path, filename)
        image = tifffile.imread(image_path)
        vol_array.append(image)

    volume = np.stack(vol_array, axis=0)  # D, H, W
    return volume

class ImageTilesDataset(Dataset):
    def __init__(
        self,
        input_mask_pairs,
        transform=False, 
        patch_size=(256, 256), 
        num_patches_per_tile=1, 
        max_overlap=0.0
    ):
        self.input_mask_pairs = input_mask_pairs
        self.transform = transform
        self.patch_size = patch_size
        self.num_patches_per_tile = num_patches_per_tile
        self.max_overlap = max_overlap

    def __len__(self):
        # Increases length to account for multiple patches per tile
        # Sum the length of all datasets in input_mask_pairs
        total_length = sum(
            [input_vol.shape[0] * self.num_patches_per_tile for input_vol, 
            _, _, _ in self.input_mask_pairs]
        )

        return total_length

    def __getitem__(self, idx):
        # This gives the image index
        current_index = idx
        for input_vol, mask_vol, vol_mean, vol_std in self.input_mask_pairs:
            # Check if the index is within the range of the current dataset
            dataset_len = input_vol.shape[0] * self.num_patches_per_tile

            if current_index < dataset_len:
                # Get the image and mask for this index
                img_idx = current_index // self.num_patches_per_tile
                
                # Get matching image-mask tiles (slice) of numpy dimension order (H,W)
                image = input_vol[img_idx]
                mask = mask_vol[img_idx]

                # Apply random augmentation if transform is True
                if self.transform:
                    image, mask = self.random_augmentation(image, mask)

                # Extract patches
                patches_image, patches_mask = self.random_crop(
                    image, 
                    mask, 
                    self.num_patches_per_tile, 
                    self.max_overlap,
                    vol_mean,
                    vol_std,
                    max_retries=100
                )

                # Convert image and mask to PyTorch tensors
                patches_image = torch.tensor(patches_image.astype(np.float32))
                patches_mask = torch.tensor(patches_mask, dtype=torch.long)

                # Add channel dimension (B, 1, H, W) for each patch
                patches_image = patches_image.unsqueeze(1)

                del image, mask

                return patches_image, patches_mask

            # Move to the next dataset if not found
            current_index -= dataset_len
        
        # If we reach here, it means index is out of range (this shouldn't happen if lengths are correct)
        raise IndexError('Index out of range')

    def random_augmentation(self, image, mask):
        # Define the augmentation probabilities
        augmentations = [
            ('flip_horiz', 0.166),
            ('flip_vert', 0.166),
            ('rotate', 0.5),
            ('none', 0.168)
        ]

        # Choose an augmentation based on the given probabilities
        augmentation_type = random.choices(
            [aug[0] for aug in augmentations],
            [aug[1] for aug in augmentations],
            k=1
        )[0]

        # Apply the chosen augmentation
        if augmentation_type == 'flip_horiz':
            # Horizontal flip
            image = np.flip(image, axis=1)  # Flip horizontally (along width)
            mask = np.flip(mask, axis=1)    # Flip horizontally (along width)
        elif augmentation_type == 'flip_vert':
            # Vertical flip
            image = np.flip(image, axis=0)  # Flip vertically (along height)
            mask = np.flip(mask, axis=0)    # Flip vertically (along height)
        elif augmentation_type == 'rotate':
            # Rotate by 90, 180, or 270 degrees using rot90
            rotation_times = random.choice([1, 2, 3])  # 90, 180, or 270 degrees
            image = np.rot90(image, k=rotation_times, axes=[0, 1])  # Rotate along height and width
            mask = np.rot90(mask, k=rotation_times, axes=[0, 1])    # Rotate along height and width

        return image, mask

    def random_crop(self, image, mask, num_patches, max_overlap=0.3, vol_mean=None, vol_std=None, max_retries=100):
        # Get image and mask dimensions
        img_height, img_width = image.shape
        patch_width, patch_height = self.patch_size

        if img_width < patch_width or img_height < patch_height:
            raise ValueError(f'Image size {image.shape} is smaller than patch size {self.patch_size}')

        patches_image = []
        patches_mask = []
        top_lefts = []

        for _ in range(num_patches):
            retries = 0
            while retries < max_retries:
                # Randomly select top-left corner coordinates
                top = random.randint(0, img_height - patch_height)
                left = random.randint(0, img_width - patch_width)

                # Check overlap with previous patches
                overlap_found = False
                for prev_top, prev_left in top_lefts:
                    # Calculate overlap area
                    overlap_height = max(0, min(top + patch_height, prev_top + patch_height) - max(top, prev_top))
                    overlap_width = max(0, min(left + patch_width, prev_left + patch_width) - max(left, prev_left))
                    overlap_area = overlap_height * overlap_width
                    patch_area = patch_width * patch_height

                    # If the overlap is more than the allowed threshold, skip this patch
                    if overlap_area / patch_area > max_overlap:
                        overlap_found = True
                        break

                if not overlap_found:
                    # No overlap issue, accept this patch
                    top_lefts.append((top, left))
                    break

                retries += 1

            # If we've reached max retries, just accept the patch regardless of overlap
            if retries == max_retries:
                top_lefts.append((top, left))

            # Slice the patches directly from the tensors using advanced indexing
            image_patch = image[top:top + patch_height, left:left + patch_width]
            mask_patch = mask[top:top + patch_height, left:left + patch_width]

            patches_image.append(image_patch)
            patches_mask.append(mask_patch)

        # Stack all patches into a batch dimension (num_patches, patch_height, patch_width)
        patches_image = np.stack(patches_image)
        patches_mask = np.stack(patches_mask)

        # Standardize after stacking (for all patches at once)
        patches_image = (patches_image - vol_mean) / vol_std

        del top_lefts, image, mask

        return patches_image, patches_mask