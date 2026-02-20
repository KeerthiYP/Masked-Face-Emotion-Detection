import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
import os

# -------------------------------
# 1. Transform (same as training)
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# -------------------------------
# 2. Load Test Dataset
# -------------------------------
test_data = datasets.ImageFolder("test3", transform=transform)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=32, shuffle=False)

class_names = test_data.classes
print("Classes:", class_names)

# -------------------------------
# 3. Define models to evaluate
# -------------------------------
model_paths = {
    "resnet18": "resnet18_model.pth",
    "efficientnet_b0": "efficientnet_b0_model.pth",
    "mobilenet_v2": "mobilenet_v2_model.pth"
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(model_name, num_classes, weight_path):
    if model_name == "resnet18":
        model = models.resnet18(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(pretrained=False)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif model_name == "mobilenet_v2":
        model = models.mobilenet_v2(pretrained=False)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.to(device)
    model.eval()
    return model

# -------------------------------
# 4. Evaluate each model
# -------------------------------
all_metrics = {}

for model_name, weight_path in model_paths.items():
    if not os.path.exists(weight_path):
        print(f"❌ Skipping {model_name} (weights not found: {weight_path})")
        continue

    print(f"\n🚀 Evaluating {model_name}...")

    model = load_model(model_name, len(class_names), weight_path)

    y_true, y_pred, y_prob = [], [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_prob.extend(probs.cpu().numpy())

    # Metrics
    cm = confusion_matrix(y_true, y_pred)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted")
    recall = recall_score(y_true, y_pred, average="weighted")
    f1 = f1_score(y_true, y_pred, average="weighted")

    try:
        auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")
    except:
        auc = None

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "auc": auc
    }

    all_metrics[model_name] = metrics

    print(f"\n📊 Results for {model_name}:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    print("Confusion Matrix:\n", cm)

    # Save confusion matrix plot
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.savefig(f"confusion_matrix_{model_name}.png")
    plt.close()

# -------------------------------
# 5. Save all metrics
# -------------------------------
with open("all_metrics.json", "w") as f:
    json.dump(all_metrics, f, indent=4)

print("\n✅ Evaluation complete. Metrics saved to all_metrics.json")
