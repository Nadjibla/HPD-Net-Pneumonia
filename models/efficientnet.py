import torch.nn as nn
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

class EfficientNetV2(nn.Module):
    """
    EfficientNetV2 baseline for pneumonia classification
    """
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()

        if pretrained:
            weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1
        else:
            weights = None

        self.model = efficientnet_v2_s(weights=weights)

        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)
