import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models.prediction_transformer import PredictionTransformer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensor(x):
    return torch.tensor(x, dtype=torch.float32)


def build_loader(X, y, batch_size=64, shuffle=True):
    ds = TensorDataset(to_tensor(X), to_tensor(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        pred = model(xb)
        loss = criterion(pred, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate_loss(model, loader, criterion):
    model.eval()
    losses = []
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        pred = model(xb)
        losses.append(criterion(pred, yb).item())
    return float(np.mean(losses))


def main():
    # 1) Load train data
    X_train = np.load("data/train_X.npy")
    Y_train = np.load("data/train_Y.npy")

    # Simple validation split
    val_size = int(0.2 * len(X_train))
    X_val, Y_val = X_train[:val_size], Y_train[:val_size]
    X_train, Y_train = X_train[val_size:], Y_train[val_size:]

    train_loader = build_loader(X_train, X_train[:, -1, :], 64, True)
    val_loader = build_loader(X_val, X_val[:, -1, :], 64, False)

    B, T, F = X_train.shape
    model = PredictionTransformer(
        feat_dim=F, d_model=128, nhead=4, nlayers=3, dim_feedforward=256, dropout=0.1
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    criterion = nn.MSELoss(reduction="mean")

    best_val = float("inf")
    patience, waited = 8, 0
    epochs = 50

    for epoch in range(1, epochs + 1):
        tr_loss = train_epoch(model, train_loader, optimizer, criterion)
        va_loss = evaluate_loss(model, val_loader, criterion)
        print(f"[{epoch:03d}/{epochs}] train={tr_loss:.6f}  val={va_loss:.6f}")

        if va_loss < best_val - 1e-6:
            best_val = va_loss
            waited = 0
            torch.save(model.state_dict(), "best_transformer.pt")
        else:
            waited += 1
            if waited >= patience:
                print("Early stopping.")
                break

    print("✅ Training finished, best model saved at best_transformer.pt")


if __name__ == "__main__":
    main()
