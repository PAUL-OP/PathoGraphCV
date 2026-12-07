import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(num_classes=4, pretrained=True):
    """ResNet18 with its final layer replaced by a 4-class output layer."""
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)   # 512 features -> 4 classes
    return model