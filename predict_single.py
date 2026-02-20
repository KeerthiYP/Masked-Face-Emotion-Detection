import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import numpy as np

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
# 2. Load model
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_names = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]  # adjust if different

def load_model(weight_path):
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.to(device)
    model.eval()
    return model

model = load_model("resnet18_model.pth")   # your trained weights

# -------------------------------
# 3. Evaluate Single Image
# -------------------------------
def evaluate_single(image_path, true_label=None):
    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
        pred_class = probs.argmax()
    
    predicted_label = class_names[pred_class]
    prob = probs[pred_class]

    # If true_label is provided → compute metrics
    if true_label and true_label in class_names:
        true_idx = class_names.index(true_label)
        y_true = [true_idx]
        y_pred = [pred_class]
        y_prob = [probs]

        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

        try:
            auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")
        except:
            auc = None
    else:
        accuracy = precision = recall = f1 = auc = None

    return predicted_label, prob, accuracy, precision, recall, f1, auc


# -------------------------------
# 4. Run the script
# -------------------------------
if __name__ == "__main__":
    image_path = "test_images/sample.jpg"   # 👉 put your image path here
    true_label = None                       # 👉 set e.g. "happy" if you know ground truth

    predicted_label, prob, acc, prec, rec, f1, auc = evaluate_single(image_path, true_label)

    print(f"\n✅ Prediction for: {image_path}")
    print(f"Predicted Label : {predicted_label}")
    print(f"Probability     : {prob:.4f}")

    if acc is not None:
        print(f"Accuracy        : {acc:.2f}")
        print(f"Precision       : {prec:.2f}")
        print(f"Recall          : {rec:.2f}")
        print(f"F1-score        : {f1:.2f}")
        print(f"AUC             : {auc}")
