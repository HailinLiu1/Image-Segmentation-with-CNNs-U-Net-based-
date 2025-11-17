import os
import pandas as pd
from PIL import Image
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Define the commonly used image sizes
IMG_SIZE = 256 

class KneeXrayDataset(Dataset):
    """
    A PyTorch dataset class for X-ray image segmentation of the knee joint.
    """
    def __init__(self, csv_file_path: str, data_root_dir: str, mode: str = 'train'):
        self.df = pd.read_csv(csv_file_path)
        self.data_root = Path(data_root_dir)
        self.mode = mode

        # Transformation of X-ray images
        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            # Normalization of grayscale images
            transforms.Normalize(mean=[0.5], std=[0.5]) 
        ])

        # Mask transformation (scaling only and converting to Tensor
        self.mask_transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        xray_path = self.df.iloc[idx]['xrays']
        
        # Load X-ray image (L: grayscale image, 1 channel)
        image = Image.open(xray_path).convert("L") 
        image_tensor = self.transform(image)
        
        # Make sure that the grayscale image is on channel 1
        if image_tensor.shape[0] != 1:
             image_tensor = image_tensor[0:1, :, :]
             
        if self.mode != 'test':
            mask_path = self.df.iloc[idx]['masks']
            if pd.isna(mask_path):
                 raise FileNotFoundError(f"in {self.mode} model,the mask file for index {idx} does not exist")
            
            # Loading mask
            mask = Image.open(mask_path).convert("L")
            mask_tensor = self.mask_transform(mask)
            
            # The mask is converted to a binary value (0 or 1
            mask_tensor = (mask_tensor > 0).float() 
            
            return image_tensor, mask_tensor
        else:
            return image_tensor, os.path.basename(xray_path)

def create_dataloaders(args):
    csv_dir = Path(args.csv_dir)
    data_root_dir = os.path.dirname(csv_dir)

    train_csv_path = csv_dir / "train.csv"
    train_dataset = KneeXrayDataset(train_csv_path, data_root_dir, mode='train')
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    val_csv_path = csv_dir / "val.csv"
    val_dataset = KneeXrayDataset(val_csv_path, data_root_dir, mode='val')
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    test_csv_path = csv_dir / "test.csv"
    test_dataset = KneeXrayDataset(test_csv_path, data_root_dir, mode='test')
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

    return train_loader, val_loader, test_loader