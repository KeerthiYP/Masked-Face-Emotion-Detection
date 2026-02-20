import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import (
    resnet18, alexnet, densenet121, vit_b_16, efficientnet_b0
)

# Number of classes (update to 7 for your dataset)
NUM_CLASSES = 7  

# Normalization constants for ImageNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# --------------------------
# Model builders
# --------------------------
def build_resnet18(n_classes=NUM_CLASSES):
    model = resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model

def build_alexnet(n_classes=NUM_CLASSES):
    model = alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, n_classes)
    return model

def build_densenet121(n_classes=NUM_CLASSES):
    model = densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    model.classifier = nn.Linear(model.classifier.in_features, n_classes)
    return model

def build_vit_b_16(n_classes=NUM_CLASSES):
    model = vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    model.heads.head = nn.Linear(model.heads.head.in_features, n_classes)
    return model

def build_efficientnet_b0(n_classes=NUM_CLASSES):
    model = efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
    return model

# Example CNN-LSTM
class CNN_LSTM(nn.Module):
    def __init__(self, n_classes=NUM_CLASSES):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.lstm = nn.LSTM(64*56*56, 128, batch_first=True)
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x):
        b = x.size(0)
        x = self.cnn(x)
        x = x.view(b, 1, -1)  # treat as one sequence
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

def build_cnn_lstm(n_classes=NUM_CLASSES):
    return CNN_LSTM(n_classes=n_classes)

# CNN-BiLSTM
class CNN_BiLSTM(nn.Module):
    def __init__(self, n_classes=NUM_CLASSES):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.lstm = nn.LSTM(64*56*56, 128, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(128*2, n_classes)

    def forward(self, x):
        b = x.size(0)
        x = self.cnn(x)
        x = x.view(b, 1, -1)  # treat as one sequence
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

def build_cnn_bilstm(n_classes=NUM_CLASSES):
    return CNN_BiLSTM(n_classes=n_classes)  # no need to change this
