import sys
import os

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from datasets.rsna import RSNADataset
from utils.transforms import get_val_transforms

def test_rsna_dataset():
    dataset = RSNADataset(
        root_dir="data/rsna/images",
        csv_file="data/rsna/labels.csv",
        transform=get_val_transforms()
    )

    image, label = dataset[0]
    print("Image shape:", image.shape)
    print("Label:", label)

if __name__ == "__main__":
    test_rsna_dataset()
