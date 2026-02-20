import tkinter as tk
from tkinter import filedialog, Label, Button, StringVar, OptionMenu
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import numpy as np
from models_def import build_resnet18   # make sure this import is correct

# Define classes
classes = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# ----------------- Load Model -----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_resnet18()
model.load_state_dict(torch.load("resnet18_model.pth", map_location=device))
model.to(device)
model.eval()

# ----------------- Transform -----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ----------------- Single Image Evaluation -----------------
def evaluate_single(image_path, true_label=None):
    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img)
        probs = torch.softmax(outputs, dim=1)
        prob, pred = torch.max(probs, 1)

    predicted_label = classes[pred.item()]
    prob = prob.item()

    # If true label is given → calculate metrics
    if true_label is not None and true_label in classes:
        y_true = [classes.index(true_label)]
        y_pred = [pred.item()]

        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

        # AUC requires probability distribution
        y_true_bin = np.zeros((1, len(classes)))
        y_true_bin[0, y_true[0]] = 1
        auc = roc_auc_score(y_true_bin, probs.cpu().numpy(), multi_class="ovr")

        return predicted_label, prob, acc, prec, rec, f1, auc

    return predicted_label, prob, None, None, None, None, None

# ----------------- GUI -----------------
def open_file():
    file_path = filedialog.askopenfilename()
    if file_path:
        true_label = label_var.get()  # take label from dropdown
        predicted_label, prob, acc, prec, rec, f1, auc = evaluate_single(file_path, true_label)

        result = f"""
Predicted Label : {predicted_label}
Probability     : {prob:.4f}
Accuracy        : {acc if acc is not None else "N/A"}
Precision       : {prec if prec is not None else "N/A"}
Recall          : {rec if rec is not None else "N/A"}
F1-score        : {f1 if f1 is not None else "N/A"}
AUC             : {auc if auc is not None else "N/A"}
"""
        result_label.config(text=result)

# GUI setup
root = tk.Tk()
root.title("Single Image Prediction")

# Dropdown for selecting true label
label_var = StringVar(root)
label_var.set(classes[0])  # default selection
dropdown = OptionMenu(root, label_var, *classes)
dropdown.pack(pady=5)

open_button = Button(root, text="Select Image & Predict", command=open_file, padx=10, pady=5)
open_button.pack()

result_label = Label(root, text="", justify="left", font=("Courier", 10))
result_label.pack()

root.mainloop()
