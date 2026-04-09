import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn as nn
import os
from torchvision.models import resnet18
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader  
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
import pandas as pd
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score


global NUM_OF_CLASSES

NUM_OF_CLASSES = 32
class RGBSkeletonDataset(Dataset):
    def __init__(self, skel_root, video_root, frames=32):
        self.data = []
        self.frames = frames

        for i, cls in enumerate(sorted(os.listdir(skel_root))):
            skel_dir = os.path.join(skel_root, cls)
            vid_dir  = os.path.join(video_root, cls)

            for f in os.listdir(skel_dir):
                self.data.append((
                    os.path.join(skel_dir, f),
                    os.path.join(vid_dir, f.replace(".npy", ".mp4")),
                    i
                ))
    
    #FFIX for uneven frames
    def load_video(self, path):
        cap = cv2.VideoCapture(path)
        frames = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (128, 128))
            frames.append(frame)

        cap.release()

        num_frames = len(frames)

        # 🚨 Handle broken / empty videos
        if num_frames == 0:
            # return black frames instead of crashing
            frames = [np.zeros((128, 128, 3), dtype=np.uint8)] * self.frames
        elif num_frames >= self.frames:
            # Uniform sampling
            idx = np.linspace(0, num_frames - 1, self.frames).astype(int)
            frames = [frames[i] for i in idx]
        else:
            # Pad last frame
            pad = self.frames - num_frames
            frames = frames + [frames[-1]] * pad

        frames = np.array(frames, dtype=np.float32) / 255.0
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2)

        return frames

    def __getitem__(self, idx):
        skel_path, vid_path, label = self.data[idx]

        skel = torch.tensor(np.load(skel_path, allow_pickle=True)).float()

        video = self.load_video(vid_path)

        return video, skel, label

    def __len__(self):
        return len(self.data)
    




# class ConformerBlock(nn.Module):
#     def __init__(self, dim=256, heads=4, ff_mult=4, drop=0.3):
#         super().__init__()

#         self.ffn1 = nn.Sequential(
#             nn.LayerNorm(dim),
#             nn.Linear(dim, dim * ff_mult),
#             nn.GELU(),
#             nn.Dropout(drop),
#             nn.Linear(dim * ff_mult, dim),
#             nn.Dropout(drop),
#         )

#         self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

#         self.conv = nn.Sequential(
#             nn.Conv1d(dim, dim, 3, padding=1),
#             nn.GELU()
#         )

#         self.ffn2 = nn.Sequential(
#             nn.LayerNorm(dim),
#             nn.Linear(dim, dim * ff_mult),
#             nn.GELU(),
#             nn.Dropout(drop),
#             nn.Linear(dim * ff_mult, dim),
#             nn.Dropout(drop),
#         )

#         self.norm = nn.LayerNorm(dim)

#     def forward(self, x):
#         x = x + 0.5 * self.ffn1(x)
#         a,_ = self.attn(x, x, x)
#         x = x + a

#         c = self.conv(x.transpose(1,2)).transpose(1,2)
#         x = x + c

#         x = x + 0.5 * self.ffn2(x)
#         return self.norm(x)

#Remove this lightweight traansformer block below if training on main performaance
class ConformerBlock(nn.Module): 
    def __init__(self, dim=128, heads=4): 
        super().__init__() 
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True) 
        self.ffn = nn.Sequential( 
            nn.Linear(dim, dim * 4), 
            nn.GELU(), 
            nn.Linear(dim * 4, dim) ) 
        self.norm1 = nn.LayerNorm(dim) 
        self.norm2 = nn.LayerNorm(dim) 

    def forward(self, x): 
        a, _ = self.attn(x, x, x) 
        x = self.norm1(x + a) 
        x = self.norm2(x + self.ffn(x)) 
        return x


#Temporal LSTM
# class ConformerBlock(nn.Module):
#     def __init__(self, dim=128, layers=2, bidirectional=False):
#         super().__init__()
#         self.lstm = nn.LSTM(
#             input_size=dim,
#             hidden_size=dim,
#             num_layers=layers,      # stack depth = 2
#             batch_first=True,
#             bidirectional=bidirectional
#         )

#         out_dim = dim * (2 if bidirectional else 1)
#         self.proj = nn.Linear(out_dim, dim)

#     def forward(self, x):
#         o, _ = self.lstm(x)   # (B, T, out_dim)
#         o = self.proj(o)      # back to (B, T, 128)
#         return o



class CrossModalAttention(nn.Module):
    def __init__(self, dim=128, heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            batch_first=True
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, q, kv):
        # q attends to kv
        out, _ = self.attn(q, kv, kv)
        return self.norm(q + out)



#ResNet encoder
class RGBEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        base = resnet18(weights="DEFAULT")
        self.backbone = nn.Sequential(*list(base.children())[:-1])
        self.reduce = nn.Linear(512, 128)

        self.temporal = nn.Sequential(
            ConformerBlock(128),
            ConformerBlock(128)
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)

        x = self.backbone(x).squeeze()
        x = self.reduce(x).view(B, T, 128)

        return self.temporal(x)   # (B,T,256)
    
#CNN encoder 18 llayers
# class RGBEncoder(nn.Module):
#     def __init__(self):
#         super().__init__()

#         self.backbone = nn.Sequential(
#             # 1
#             nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # H/2
#             nn.ReLU(),

#             # 2
#             nn.Conv2d(32, 32, kernel_size=3, padding=1),
#             nn.ReLU(),
#             nn.MaxPool2d(2),  # H/4

#             # 3,4  -> go to 64
#             nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # H/8
#             nn.ReLU(),
#             nn.Conv2d(64, 64, kernel_size=3, padding=1),
#             nn.ReLU(),

#             # 5,6  -> go to 128
#             nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # H/16
#             nn.ReLU(),
#             nn.Conv2d(128, 128, kernel_size=3, padding=1),
#             nn.ReLU(),

#             # keep stacking convs at 128 channels
#             # 7
#             nn.Conv2d(128, 128, 3, padding=1),
#             nn.ReLU(),
#             # 8
#             nn.Conv2d(128, 128, 3, padding=1),
#             nn.ReLU(),

#             # 9
#             nn.Conv2d(128, 128, 3, padding=1),
#             nn.ReLU(),
#             #10
#             nn.Conv2d(128, 128, 3, padding=1),
#             nn.ReLU(),

#             #11
#             nn.Conv2d(128, 128, 3, padding=1),
#             nn.ReLU(),
#             #12
#             nn.Conv2d(128, 128, 3, padding=1),
#             nn.ReLU(),

#             #13
#             nn.Conv2d(128, 128, 3, padding=1),
#             nn.ReLU(),
#             #14
#             nn.Conv2d(128, 128, 3, padding=1),
#             nn.ReLU(),

#             #15
#             nn.Conv2d(128, 128, 3, padding=1),
#             nn.ReLU(),
#             #16
#             nn.Conv2d(128, 128, 3, padding=1),
#             nn.ReLU(),

#             #17
#             nn.Conv2d(128, 128, 3, padding=1),
#             nn.ReLU(),

#             # global average pool  -> (B*T, 128, 1, 1)
#             nn.AdaptiveAvgPool2d((1, 1))
#         )

#         # flatten later to (B*T, 128)
#         self.reduce = nn.Identity()

#         # stays 128-dim for temporal modelling
#         self.temporal = ConformerBlock(128, layers=2, bidirectional=True)



#     def forward(self, x):
#         B, T, C, H, W = x.shape
#         x = x.view(B * T, C, H, W)

#         x = self.backbone(x)           # (B*T,128,1,1)
#         x = x.flatten(1)               # (B*T,128)
#         x = self.reduce(x).view(B, T, 128)

#         return self.temporal(x)        # (B,T,128)


class SkeletonEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(225, 128, batch_first=True)

    def forward(self, x):
        B, T, J, C = x.shape
        x = x.view(B, T, -1)
        o, _ = self.lstm(x)     # (B, T, 256)
        return o               # ✅ KEEP TIME



class RGBSkeletonModel(nn.Module):
    def __init__(self, classes):
        super().__init__()

        self.rgb = RGBEncoder()        # outputs (B,T,256)
        self.skel = SkeletonEncoder()  # outputs (B,T,256)

        self.rgb2skel = CrossModalAttention(128)
        self.skel2rgb = CrossModalAttention(128)

        self.classifier = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, classes)
        )

    def forward(self, video, skel):
        rgb_seq = self.rgb(video)     # (B,T,256)
        skel_seq = self.skel(skel)    # (B,T,256)

        # 🔥 Cross-modal attention
        rgb_att = self.rgb2skel(rgb_seq, skel_seq)
        skel_att = self.skel2rgb(skel_seq, rgb_seq)

        # Temporal pooling
        rgb_feat = rgb_att.mean(1)
        skel_feat = skel_att.mean(1)

        fused = torch.cat([rgb_feat, skel_feat], dim=1)
        return self.classifier(fused), rgb_att, skel_att


import torch.nn.functional as F

def temporal_alignment_loss(rgb_seq, skel_seq):
    """
    rgb_seq:  (B, T1, D)
    skel_seq: (B, T2, D)
    """

    # Temporal pooling
    rgb_feat  = rgb_seq.mean(dim=1)    # (B, D)
    skel_feat = skel_seq.mean(dim=1)   # (B, D)

    # Normalize
    rgb_feat  = F.normalize(rgb_feat, dim=-1)
    skel_feat = F.normalize(skel_feat, dim=-1)

    # Cosine distance
    loss = 1 - (rgb_feat * skel_feat).sum(dim=-1)

    return loss.mean()



train_ds = RGBSkeletonDataset(
    skel_root=r"test-dataset2\32frames_augmented_full_skeletons",
    video_root=r"test-dataset2\32frames_augmented_full",
    frames=32
)



paths = train_ds.data

train_p, val_p = train_test_split(
    paths,
    test_size=0.2,
    stratify=[x[2] for x in paths]  # label index
)

train_ds.data = train_p
val_ds = RGBSkeletonDataset(
    skel_root=r"test-dataset2\SKEL_VAL",
    video_root=r"test-dataset2\Half_VAL"
)
val_ds.data = val_p




train_loader = DataLoader(
    train_ds,
    batch_size=4,
    shuffle=True,
    drop_last=True
)

val_loader = DataLoader(
    val_ds,
    batch_size=2,
    shuffle=False
)

model = RGBSkeletonModel(NUM_OF_CLASSES).cuda()
import torch.nn as nn
import torch.optim as optim

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

# Optimizer for frozen ResNet (epochs 0–9)
optimizer_frozen = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=3e-4,
    weight_decay=1e-4
)

# Optimizer for unfrozen ResNet (epochs 10+)
optimizer_unfrozen = optim.AdamW(
    model.parameters(),
    lr=1e-4,              # lower LR
    weight_decay=1e-4
)

optimizer_long = optim.AdamW(
    model.parameters(),
    lr=1e-5,              # lower LR Again
    weight_decay=1e-4
)

optimizer_long2 = optim.AdamW(
    model.parameters(),
    lr=1e-6,              # lower LR Again
    weight_decay=1e-4
)

def grad_norm_module(module):
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total += p.grad.detach().norm(2).item() ** 2
    return total ** 0.5

#ResNettruns = 3
#CCNNruns = 2
#FOR RESNET
writer = SummaryWriter("tb_logs/resnet/runsResNetHalf6/grad_analysis")
#Foor CNN
#writer = SummaryWriter("tb_logs/cnn/runs5/grad_analysis")


def grad_norm_module(module):
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total += p.grad.detach().norm(2).item() ** 2
    return total ** 0.5

#Training Loop
# Do this first when traaaianing
# set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# python training.py


@torch.no_grad()
def validate(model, loader, num_classes):
    model.eval()

    all_preds = []
    all_targets = []
    all_probs = []

    for video, skel, y in loader:
        video = video.cuda()
        skel  = skel.cuda()
        y     = y.cuda()

        logits, _, _ = model(video, skel)   # NO autocast

        probs = torch.softmax(logits, dim=1)

        if not torch.isfinite(probs).all():
            print("⚠️ NaN/Inf in probs, skipping batch")
            continue

        preds = logits.argmax(dim=1)

        all_preds.append(preds.cpu())
        all_targets.append(y.cpu())
        all_probs.append(probs.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()
    all_probs = torch.cat(all_probs).numpy()

    acc = (all_preds == all_targets).mean()

    precision = precision_score(all_targets, all_preds, average="macro", zero_division=0)
    recall    = recall_score(all_targets, all_preds, average="macro", zero_division=0)
    f1        = f1_score(all_targets, all_preds, average="macro", zero_division=0)

    targets_onehot = F.one_hot(
        torch.tensor(all_targets),
        num_classes=num_classes
    ).numpy()

    present_classes = targets_onehot.sum(axis=0) > 0

    mAP = average_precision_score(
        targets_onehot[:, present_classes],
        all_probs[:, present_classes],
        average="macro"
    )

    return acc, precision, recall, f1, mAP



scaler = torch.cuda.amp.GradScaler()

optimizer = optimizer_frozen
best_val_acc = 0.0
best_train_loss = float("inf")
logs = []
loss_records = []
for epoch in range(100):
    print(f"-------- Epoch {epoch:02d} -----------")

    if epoch == 10:
        print(">>> Unfreezing ResNet backbone")
        for p in model.rgb.backbone.parameters():
            p.requires_grad = True
        optimizer = optimizer_unfrozen
    
    if epoch == 30:
        optimizer = optimizer_long

    if epoch == 60:
        optimizer = optimizer_long2

    model.train()
    correct_train = 0
    total_train = 0

    total_loss = 0.0

    sum_resnet_grad = 0.0
    sum_conformer_grad = 0.0
    sum_total_grad = 0.0
    sum_temporal_var = 0.0

    for batch_idx, (video, skel, y) in enumerate(train_loader):
        video = video.cuda(non_blocking=True)
        skel = skel.cuda(non_blocking=True)
        y = y.cuda(non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda"):
            logits, rgb_seq, skel_seq = model(video, skel)
            cls_loss = criterion(logits, y)

        if epoch < 10:
            loss = cls_loss
        else:
            align_loss = temporal_alignment_loss(
                rgb_seq.float(),
                skel_seq.float()
            )
            loss = cls_loss + 0.05 * align_loss
        
        if not torch.isfinite(loss):
            print(f"⚠️ NaN loss at epoch {epoch}, batch {batch_idx}, skipping batch")
            optimizer.zero_grad(set_to_none=True)
            continue

        preds = logits.argmax(dim=1)
        correct_train += (preds == y).sum().item()
        total_train += y.size(0)


        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        

        #Add gradient clipping (MANDATORY for Conformer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        # gradient norms
        resnet_grad = grad_norm_module(model.rgb.backbone)
        conformer_grad = grad_norm_module(model.rgb.temporal)
        total_grad = grad_norm_module(model)
        

        # sum_resnet_grad += resnet_grad
        # sum_conformer_grad += conformer_grad
        # sum_total_grad += total_grad

        if not np.isnan(resnet_grad):
            sum_resnet_grad += resnet_grad
        if not np.isnan(conformer_grad):
            sum_conformer_grad += conformer_grad
        if not np.isnan(total_grad):
            sum_total_grad += total_grad

        rgb_safe = rgb_seq.detach().float()
        if torch.isfinite(rgb_safe).all():
            temporal_var = rgb_safe.var(dim=1).mean().item()
        else:
            temporal_var = 0.0
            
        sum_temporal_var += temporal_var

        scaler.step(optimizer)
        scaler.update()

        loss_value = loss.item()
        total_loss += loss_value

        # 🔴 store per-batch loss in memory
        loss_records.append({
            "epoch": epoch,
            "batch": batch_idx,
            "loss": loss_value
        })

    avg_train_loss = total_loss / len(train_loader)
    train_acc = correct_train / total_train
    avg_resnet_grad = sum_resnet_grad / len(train_loader)
    avg_conformer_grad = sum_conformer_grad / len(train_loader)
    avg_total_grad = sum_total_grad / len(train_loader)
    avg_temporal_var = sum_temporal_var / len(train_loader)
    grad_sum = avg_resnet_grad + avg_conformer_grad + 1e-8
    resnet_ratio = avg_resnet_grad / grad_sum
    conformer_ratio = avg_conformer_grad / grad_sum

    val_acc, val_prec, val_rec, val_f1, val_map = validate(model, val_loader, NUM_OF_CLASSES)

    # best model saving
    is_better = (
        val_acc > best_val_acc or
        (val_acc == best_val_acc and avg_train_loss < best_train_loss)
    )

    if is_better:
        best_val_acc = val_acc
        best_train_loss = avg_train_loss

        print(f">>> New best model saved (Val Acc = {best_val_acc:.3f}, Train Loss = {best_train_loss:.4f})")

        torch.save(model.state_dict(), "best_model_test_inferenceResnetHalf6.pth")
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_acc": best_val_acc,
            "train_loss": best_train_loss,
        }, "best_model_test_chkPointResNettHalf6.pth")

    # ---------- CSV logging ----------
    logs.append({
        "epoch": epoch,
        "train_loss": avg_train_loss,
        "train_acc": train_acc,
        "val_acc": val_acc,
        "val_precision": val_prec,
        "val_recall": val_rec,
        "val_f1": val_f1,
        "val_mAP": val_map,
        "grad_resnet": avg_resnet_grad,
        "grad_conformer": avg_conformer_grad,
        "grad_total": avg_total_grad,
        "temporal_variance": avg_temporal_var
    })

    pd.DataFrame(logs).to_csv("training_ResNetHalf_test_grad_log6.csv", index=False)

    # ---------- TensorBoard logging ----------
    writer.add_scalar("Loss/train", avg_train_loss, epoch)
    writer.add_scalar("Accuracy/train", train_acc, epoch)
    writer.add_scalar("Accuracy/val", val_acc, epoch)
    writer.add_scalar("Gradients/resnet", avg_resnet_grad, epoch)
    writer.add_scalar("Gradients/conformer", avg_conformer_grad, epoch)
    writer.add_scalar("Gradients/Total", avg_total_grad, epoch)
    writer.add_scalar("Temporal/variance", avg_temporal_var, epoch)
    writer.add_scalar("Metrics/precision", val_prec, epoch)
    writer.add_scalar("Metrics/recall", val_rec, epoch)
    writer.add_scalar("Metrics/f1", val_f1, epoch)
    writer.add_scalar("Metrics/mAP", val_map, epoch)
    writer.add_scalar("GradientRatio/ResNet", resnet_ratio, epoch)
    writer.add_scalar("GradientRatio/Temporal", conformer_ratio, epoch)

    print(
        f"Epoch {epoch:02d} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Train Acc: {train_acc:.3f} | "
        f"Acc: {val_acc:.3f} | "
        f"Prec: {val_prec:.3f} | "
        f"Rec: {val_rec:.3f} | "
        f"F1: {val_f1:.3f} | "
        f"mAP: {val_map:.3f} | "
        f"G_CNN: {avg_resnet_grad:.3f} | "
        f"G_LSTM: {avg_conformer_grad:.3f}"
    )

df_losses = pd.DataFrame(loss_records)
df_losses.to_csv("ResNetHalf_batch_losses6.csv", index=False)