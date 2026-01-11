import os
import pandas as pd
import pydicom
import numpy as np
from torch.utils.data import Dataset
from PIL import Image

class RSNADataset(Dataset):
    """
    RSNA Pneumonia Dataset Loader (DICOM-based)
    """
    def __init__(self, root_dir, csv_file, transform=None):
        self.root_dir = root_dir
        self.annotations = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        row = self.annotations.iloc[idx]
        dcm_path = os.path.join(self.root_dir, row["image_id"])

        # Load DICOM
        dicom = pydicom.dcmread(dcm_path)
        image = dicom.pixel_array.astype(np.float32)

        # Normalize to [0, 255]
        image -= image.min()
        image /= image.max()
        image *= 255.0
        image = image.astype(np.uint8)

        # Convert to PIL and RGB
        image = Image.fromarray(image).convert("RGB")

        label = int(row["label"])

        if self.transform:
            image = self.transform(image)

        return image, label
