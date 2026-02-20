import tkinter as tk
from tkinter import filedialog, Label, Button
from PIL import Image, ImageTk
import torch
import torchvision.transforms as transforms
import torchvision.models as models
import torch.nn as nn
import json
import os

# -------------------------------
# Load metrics
# -------------------------------
def load_metrics():
    if os.path.exists("metrics.json"):
        with open("metrics.json", "r") as f:
            return json.load(f)
    else:
        return {
            "accuracy": 0,
            "precision": 0,
            "recall": 0,
            "f1_score": 0,
            "auc": 0
        }

# -------------------------------
# Image transform
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# -------------------------------
# Load model
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 7)
model.load_state_dict(torch.load("resnet18_model.pth", map_location=device))
model.to(device)
model.eval()

class_names = ['AN', 'DI', 'FE', 'HA', 'NE', 'SA', 'SU']

# -------------------------------
# GUI Setup
# -------------------------------
root = tk.Tk()
root.title("Mask Emotion Detection")
root.geometry("500x700")
root.configure(bg="#eaf4fc")  # Light blue-gray background

# Title
title = Label(root, text="Mask Emotion Detection", font=("Helvetica", 20, "bold"),
              bg="#eaf4fc", fg="#2c3e50")
title.pack(pady=20)

# Image display
canvas = tk.Canvas(root, width=224, height=224, bg="white", bd=2, relief="ridge")
canvas.pack(pady=10)

# Result label
result_label = Label(root, text="", font=("Arial", 14, "bold"), bg="#eaf4fc", fg="#2c3e50")
result_label.pack(pady=15)

# Metrics
metrics_label = Label(root, text="", font=("Courier", 12), bg="#eaf4fc", fg="#333", justify="left")
metrics_label.pack(pady=10)

# -------------------------------
# Image prediction logic
# -------------------------------
def predict_image(img_path):
    img = Image.open(img_path).convert("RGB")
    resized_img = img.resize((224, 224))
    img_tk = ImageTk.PhotoImage(resized_img)
    canvas.create_image(0, 0, anchor="nw", image=img_tk)
    canvas.image = img_tk

    image_tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs, 1)
        predicted_class = class_names[predicted.item()]
        result_label.config(text=f"Predicted Emotion: {predicted_class}")

    metrics = load_metrics()
    metrics_text = (
        f"Accuracy : {metrics['accuracy']:.4f}\n"
        f"Precision: {metrics['precision']:.4f}\n"
        f"Recall   : {metrics['recall']:.4f}\n"
        f"F1 Score : {metrics['f1_score']:.4f}\n"
        f"AUC      : {metrics['auc']:.4f}"
    )
    metrics_label.config(text=metrics_text)

# -------------------------------
# Image selection button
# -------------------------------
def select_image():
    file_path = filedialog.askopenfilename()
    if file_path:
        predict_image(file_path)

def on_enter(e):
    e.widget.config(bg="#2e7d32")

def on_leave(e):
    e.widget.config(bg="#4CAF50")

btn = Button(root, text="Select Image", command=select_image,
             font=("Arial", 12), bg="#4CAF50", fg="white", padx=12, pady=6)
btn.pack(pady=25)
btn.bind("<Enter>", on_enter)
btn.bind("<Leave>", on_leave)

# -------------------------------
# Start GUI
# -------------------------------
root.mainloop()
