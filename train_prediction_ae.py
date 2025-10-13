# train_prediction_ae.py

import os
import torch
import numpy as np
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from models.prediction_autoencoder import PredictionAutoEncoder

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 하이퍼파라미터
INPUT_DIM = 13 # 입력 차원
HIDDEN_DIM = 128
SEQ_LEN = 5
PRED_LEN = 1
NUM_LAYERS = 2
DROPOUT = 0.2
EPOCHS = 50
BATCH_SIZE = 128
LR = 0.001

# ------------------
# 데이터 로드
# ------------------
X_train = np.load("data/train_X.npy")
Y_train = np.load("data/train_Y.npy")
X_val   = np.load("data/val_X.npy")
Y_val   = np.load("data/val_Y.npy")

print("Train:", X_train.shape, Y_train.shape)
print("Val  :", X_val.shape, Y_val.shape)

train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                              torch.tensor(Y_train, dtype=torch.float32))
val_dataset   = TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                              torch.tensor(Y_val, dtype=torch.float32))

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# X_tensor = torch.tensor(X_train, dtype=torch.float32)
# Y_tensor = torch.tensor(Y_train, dtype=torch.float32)

# train_dataset = TensorDataset(X_tensor, Y_tensor)
# train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# 모델 초기화
model = PredictionAutoEncoder(
    input_dim=INPUT_DIM,
    hidden_dim=HIDDEN_DIM,
    seq_len=SEQ_LEN,
    pred_len=PRED_LEN,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT
).to(DEVICE)

optimizer = optim.Adam(model.parameters(), lr=LR)
criterion = nn.MSELoss()

# 학습 루프
os.makedirs("data/models", exist_ok=True)
print("Training starts...\n")

best_val_loss = float("inf")
for epoch in range(1, EPOCHS + 1):
    # Train
    model.train()
    total_loss = 0.0
    for X_batch, Y_batch in train_loader:
        X_batch, Y_batch = X_batch.to(DEVICE), Y_batch.to(DEVICE)

        optimizer.zero_grad()
        Y_pred = model(X_batch)
        loss = criterion(Y_pred, Y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X_batch.size(0)

    avg_train_loss = total_loss / len(train_loader.dataset)

    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for X_batch, Y_batch in val_loader:
            X_batch, Y_batch = X_batch.to(DEVICE), Y_batch.to(DEVICE)
            Y_pred = model(X_batch)
            loss = criterion(Y_pred, Y_batch)
            val_loss += loss.item() * X_batch.size(0)
    avg_val_loss = val_loss / len(val_loader.dataset)

    print(f"[Epoch {epoch:02d}] Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")

    # Best model 저장
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), "data/models/prediction_autoencoder_best.pth")

# 저장
torch.save(model.state_dict(), "data/models/prediction_autoencoder.pth")
print("\nModel saved to data/models/prediction_autoencoder.pth")
