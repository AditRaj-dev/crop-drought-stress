"""Model factory: ImageNet-pretrained torchvision backbones with a new classification head."""
import torch.nn as nn
from torchvision import models

ARCHS = {
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1, 224),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2, 224),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.IMAGENET1K_V2, 224),
    "efficientnet_b3": (models.efficientnet_b3, models.EfficientNet_B3_Weights.IMAGENET1K_V1, 300),
}


def build_model(arch, num_classes, pretrained=True):
    """Return (model, head_module, input_size). Only the head is new; the rest keeps ImageNet weights."""
    fn, weights, size = ARCHS[arch]
    model = fn(weights=weights if pretrained else None)
    if arch == "resnet50":
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        head = model.fc
    else:  # efficientnet and mobilenet keep the head in model.classifier; replace its last Linear
        last = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last.in_features, num_classes)
        head = model.classifier
    return model, head, size
