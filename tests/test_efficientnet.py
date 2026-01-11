import sys
import os

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
from models.efficientnet import EfficientNetV2

def test_forward():
    model = EfficientNetV2(num_classes=2)
    x = torch.randn(1, 3, 224, 224)
    y = model(x)
    print("Output shape:", y.shape)

if __name__ == "__main__":
    test_forward()
