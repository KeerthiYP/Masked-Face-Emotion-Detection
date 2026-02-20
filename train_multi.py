from __future__ import annotations
import os, argparse, time, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# ---------- utils ----------
def set_seed(seed: int = 42):
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def make_dirs(p: Path): p.mkdir(parents=True, exist_ok=True)

def get_dataloaders(data_root: Path, img_size: int, batch_size: int, val_split: float = 0.15):
    mean, std = [0.485,0.456,0.406], [0.229,0.224,0.225]
    train_tf = transforms.Compose([
        transforms.Resize((img_size,img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean,std),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((img_size,img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean,std),
    ])
    train_ds_full = datasets.ImageFolder(data_root/"train3", transform=train_tf)
    test_ds       = datasets.ImageFolder(data_root/"test3",  transform=test_tf)

    n_total = len(train_ds_full)
    n_val = max(1, int(n_total*val_split)); n_train = n_total - n_val
    train_ds, val_ds = random_split(train_ds_full, [n_train, n_val])

    class_names = train_ds_full.classes
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0),
        DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0),
        DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0),
        class_names
    )

# ---------- sequence variants ----------
class CNN_LSTM(nn.Module):
    """ResNet18 features -> (49,512) tokens -> LSTM/BiLSTM -> classifier"""
    def __init__(self, n_classes: int, bidirectional: bool=False):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.cnn = nn.Sequential(*list(backbone.children())[:-2])     # Bx512x7x7
        self.pool = nn.AdaptiveAvgPool2d((7,7))
        hidden = 256
        self.bi = bidirectional
        self.lstm = nn.LSTM(input_size=512, hidden_size=hidden, num_layers=1,
                            bidirectional=bidirectional, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden*(2 if bidirectional else 1), n_classes)

    def forward(self, x):
        f = self.pool(self.cnn(x))          # Bx512x7x7
        B,C,H,W = f.shape
        seq = f.view(B, C, H*W).transpose(1,2)  # Bx49x512
        out, (h, _) = self.lstm(seq)
        h_last = torch.cat([h[-2],h[-1]],1) if self.bi else h[-1]
        return self.fc(self.dropout(h_last))

# ---------- model builder ----------
def build_model(name: str, n_classes: int, device: torch.device):
    name = name.lower()
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, n_classes); img_size = 224
    elif name == "alexnet":
        m = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, n_classes); img_size = 224
    elif name == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        m.classifier = nn.Linear(m.classifier.in_features, n_classes); img_size = 224
    elif name == "inception_v3":
        m = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
        m.AuxLogits.fc = nn.Linear(m.AuxLogits.fc.in_features, n_classes)
        m.fc = nn.Linear(m.fc.in_features, n_classes); img_size = 299
    elif name in ("vit_b_16","vit","transformer"):
        m = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        m.heads.head = nn.Linear(m.heads.head.in_features, n_classes); img_size = 224
    elif name == "cnn_lstm":
        m = CNN_LSTM(n_classes=n_classes, bidirectional=False); img_size = 224
    elif name == "cnn_bilstm":
        m = CNN_LSTM(n_classes=n_classes, bidirectional=True); img_size = 224
    else:
        raise ValueError(f"Unknown model {name}")
    return m.to(device), img_size

# ---------- train/eval ----------
def train_one_epoch(model, loader, crit, opt, device, use_inception=False):
    model.train(); total=0.0; y_t=[]; p_t=[]
    for x,y in loader:
        x,y = x.to(device), y.to(device)
        opt.zero_grad()
        if use_inception:
            out, aux = model(x); loss = crit(out,y) + 0.4*crit(aux,y)
        else:
            out = model(x); loss = crit(out,y)
        loss.backward(); opt.step()
        total += loss.item()*x.size(0)
        y_t.extend(y.cpu().numpy())
        p_t.extend(torch.softmax(out,1).detach().cpu().numpy())
    return total/len(loader.dataset), np.array(y_t), np.array(p_t)

@torch.no_grad()
def eval_epoch(model, loader, crit, device, use_inception=False):
    model.eval(); total=0.0; y_v=[]; p_v=[]
    for x,y in loader:
        x,y = x.to(device), y.to(device)
        out = model(x) if not use_inception else model(x)[0]
        loss = crit(out,y); total += loss.item()*x.size(0)
        y_v.extend(y.cpu().numpy())
        p_v.extend(torch.softmax(out,1).cpu().numpy())
    return total/len(loader.dataset), np.array(y_v), np.array(p_v)

def compute_metrics(y_true, y_prob):
    y_pred = y_prob.argmax(1)
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob, multi_class="ovr")
    except Exception:
        auc = float("nan")
    return acc,prec,rec,f1,auc,y_pred

def save_cm(y_true, y_pred, class_names, out_png: Path):
    cm = confusion_matrix(y_true, y_pred)
    fig = plt.figure(figsize=(7,6))
    plt.imshow(cm, interpolation='nearest'); plt.title("Confusion Matrix"); plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45); plt.yticks(ticks, class_names)
    plt.xlabel('Predicted'); plt.ylabel('True'); plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight"); plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default=".")
    ap.add_argument("--model", type=str, default="resnet18",
        choices=["resnet18","alexnet","densenet121","inception_v3","vit_b_16","cnn_lstm","cnn_bilstm"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--freeze_backbone", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # discover classes quickly to build model
    tmp_model, tmp_img = build_model(args.model, n_classes=2, device=device)
    tr, va, te, classes = get_dataloaders(Path(args.data_root), tmp_img, args.batch_size)
    n_classes = len(classes)
    model, img_size = build_model(args.model, n_classes=n_classes, device=device)

    if args.freeze_backbone:
        for n,p in model.named_parameters():
            if any(k in n for k in ["fc","classifier","heads.head","AuxLogits.fc"]):
                p.requires_grad = True
            else:
                p.requires_grad = False

    params = [p for p in model.parameters() if p.requires_grad]
    crit = nn.CrossEntropyLoss()
    opt  = optim.Adam(params, lr=args.lr)
    sch  = lr_scheduler.StepLR(opt, step_size=max(1,args.epochs//3), gamma=0.1)
    use_inception = (args.model == "inception_v3")

    runs = Path("runs"); models_dir = Path("models")
    make_dirs(runs); make_dirs(models_dir)
    stamp = int(time.time())
    run_name = f"{args.model}_{stamp}"

    best_f1=-1.0; best_state=None
    for e in range(args.epochs):
        print(f"\nEpoch {e+1}/{args.epochs}")
        tr_loss, y_tr, p_tr = train_one_epoch(model, tr, crit, opt, device, use_inception)
        va_loss, y_va, p_va = eval_epoch(model, va, crit, device, use_inception)
        sch.step()
        tr_m = compute_metrics(y_tr, p_tr)
        va_m = compute_metrics(y_va, p_va)
        print(f"Train: loss={tr_loss:.4f} acc={tr_m[0]:.3f} prec={tr_m[1]:.3f} rec={tr_m[2]:.3f} f1={tr_m[3]:.3f} auc={tr_m[4]:.3f}")
        print(f"Val  : loss={va_loss:.4f} acc={va_m[0]:.3f} prec={va_m[1]:.3f} rec={va_m[2]:.3f} f1={va_m[3]:.3f} auc={va_m[4]:.3f}")
        if va_m[3] > best_f1: best_f1=va_m[3]; best_state=model.state_dict().copy()

    if best_state is not None: model.load_state_dict(best_state)

    te_loss, y_te, p_te = eval_epoch(model, te, crit, device, use_inception)
    acc,prec,rec,f1,auc,y_pred = compute_metrics(y_te, p_te)
    print("\n=== TEST ===")
    print(f"Acc={acc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}  AUC={auc:.4f}")

    # save artifacts
    torch.save(model.state_dict(), models_dir/f"{args.model}.pth")
    save_cm(y_te, y_pred, classes, runs/f"{run_name}_cm.png")
    with open(runs/f"{run_name}_metrics.json","w") as f:
        json.dump({
            "classes": classes,
            "test_metrics": {"accuracy":acc,"precision_macro":prec,"recall_macro":rec,"f1_macro":f1,"auc_ovr":auc},
            "model": args.model,
            "epochs": args.epochs, "batch_size": args.batch_size, "img_size": img_size
        }, f, indent=2)
    print(f"Saved weights -> models/{args.model}.pth")
    print(f"Saved CM      -> runs/{run_name}_cm.png")
    print(f"Saved metrics -> runs/{run_name}_metrics.json")

if __name__ == "__main__":
    main()
