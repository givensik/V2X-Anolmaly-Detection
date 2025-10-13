# test_prediction_ae.py

import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import roc_auc_score, average_precision_score
import seaborn as sns
from sklearn.metrics import (
    fbeta_score, roc_auc_score, precision_recall_curve, auc,
    classification_report, precision_score, recall_score, f1_score
)
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from models.prediction_autoencoder import PredictionAutoEncoder
from torch.utils.data import TensorDataset, DataLoader



def extract_sequence_scenario_ids(df: pd.DataFrame, window_size: int = 20, pred_len: int = 1) -> np.ndarray:
    scenario_ids = []
    for _, group in df.groupby(["station_id", "scenario_id"]):
        group = group.sort_values("timestamp")
        current_ids = group["scenario_id"].values
        for i in range(len(current_ids) - window_size - pred_len + 1):
            scenario_ids.append(current_ids[i + window_size // 2])
    return np.array(scenario_ids)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("results", exist_ok=True)






# Load model
model = PredictionAutoEncoder(input_dim=13, hidden_dim=128, seq_len=5, pred_len=1).to(DEVICE)
model.load_state_dict(torch.load("data/models/prediction_autoencoder.pth"))
model.eval()

# # 기존 방식
# Load data
X_test = np.load("data/test_X.npy")  # (N, 30, 13)
Y_test = np.load("data/test_Y.npy")  # (N, 1, 13)
y_test = np.load("data/test_labels.npy")  # (N,)

X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
Y_test_tensor = torch.tensor(Y_test, dtype=torch.float32).to(DEVICE)


# --- 해결을 위한 핵심 부분 ---
BATCH_SIZE = 128  # GPU 메모리에 맞게 조절 가능한 배치 크기 (예: 64, 128, 256)

# 1. 데이터를 TensorDataset과 DataLoader로 감싸기
# y_test_tensor도 있다면 함께 넣어줍니다. 없다면 X_test_tensor만 넣어도 됩니다.
test_dataset = TensorDataset(X_test_tensor, Y_test_tensor) 
test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)

model.eval()  # 모델을 평가 모드로 설정
outputs = []
total_loss = 0

# 2. torch.no_grad()로 메모리 사용량 최적화 및 배치 단위로 루프 실행
with torch.no_grad():
    for x_batch, y_batch in test_loader:
        # 데이터를 GPU로 이동
        x_batch = x_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)
        
        # 모델 예측 (이제 작은 배치 단위로 처리됨)
        predicted_batch = model(x_batch)
        
        # 결과 및 손실 계산
        loss = torch.nn.functional.mse_loss(predicted_batch, y_batch)
        total_loss += loss.item()
        
        # 예측 결과를 CPU로 옮겨서 리스트에 저장
        outputs.append(predicted_batch.cpu())

# 3. 나눠서 처리된 예측 결과들을 하나로 합치기
predicted = torch.cat(outputs, dim=0)
avg_loss = total_loss / len(test_loader)
# Y_test_tensor를 .cpu()로 이동시켜 연산
errors = torch.mean((Y_test_tensor.cpu() - predicted) ** 2, dim=(1, 2)).numpy()







print(f"Average Test Loss: {avg_loss}")

# =========================
# Station-level Evaluation
# =========================

# 1. station_id 불러오기 (CSV 기준)
df_veremi = pd.read_csv("test/veremi_etsi_standardized2.csv")

# 메시지 시퀀스와 station_id를 정렬된 순서로 맞춰주기
station_ids = []
for _, group in df_veremi.groupby(["station_id", "scenario_id"]):
    group = group.sort_values("timestamp")
    ids = group["station_id"].values
    for i in range(len(ids) - 5 - 1 + 1):  # window_size=5, pred_len=1과 맞춤
        station_ids.append(ids[i + 5 // 2])
station_ids = np.array(station_ids)

# 2. per-frame DataFrame 구성
df_results = pd.DataFrame({
    "station_id": station_ids,
    "mse": errors,
    "is_attacker": y_test
})
# =========================
# Rule-based Detection (Constant Speed)
# =========================

# CAM 원본 로드
df_cam = df_veremi[["station_id", "timestamp", "speed"]].copy()
df_cam = df_cam.sort_values(["station_id", "timestamp"]).reset_index(drop=True)

# speed 변화율 기반 constant-speed 의심 탐지
from collections import deque, defaultdict
buffers_speed = defaultdict(lambda: deque(maxlen=10))
rule_flags = {}

tau_speed_var = 0.05  # 속도 변화가 거의 없을 때 flag

for _, row in df_cam.iterrows():
    sid = row["station_id"]
    buffers_speed[sid].append(row["speed"])
    if len(buffers_speed[sid]) >= 10:
        var_speed = np.var(buffers_speed[sid])
        rule_flags[sid] = 1 if var_speed < tau_speed_var else 0
    else:
        rule_flags[sid] = 0

# DataFrame으로 변환 및 df_results와 병합
df_rule = pd.DataFrame(list(rule_flags.items()), columns=["station_id", "rule_flag"])
df_results = df_results.merge(df_rule, on="station_id", how="left").fillna(0)

# AI + Rule 결합 점수
w_ae, w_rule = 1.0, 0.7
df_results["fusion_score"] = w_ae * df_results["mse"] + w_rule * df_results["rule_flag"]

# threshold 적용 (예: 정상 95% 기준)
t_fusion = np.percentile(df_results.loc[df_results["is_attacker"] == 0, "fusion_score"], 95)
y_pred_fusion = (df_results["fusion_score"] > t_fusion).astype(int)

print("\n[Message-level FUSION: Prediction-AE + Constant-Speed Rule]")
print(f"Threshold: {t_fusion:.6f}")
print(classification_report(df_results["is_attacker"], y_pred_fusion, digits=3))
print("Confusion Matrix:\n", confusion_matrix(df_results["is_attacker"], y_pred_fusion))

# 3. station-level 윈도우 카운트 탐지
from collections import defaultdict, deque

W = 20   # 윈도우 크기
k = 5    # 임계 개수
# thresholds = np.linspace(errors.min(), errors.max(), 500)
# f1_scores = [f1_score(y_val, (errors > t).astype(int)) for t in thresholds]
# best_idx = np.argmax(f1_scores)
# threshold = thresholds[best_idx]

# t_msg = np.percentile(df_results.loc[df_results["is_attacker"]==0, "mse"], 95)
# print("Window size:", W, "Threshold count k:", k, "Message-level threshold t_msg:", t_msg)
# buffers = defaultdict(lambda: deque(maxlen=W))
# station_flags = {}

# for _, row in df_results.iterrows():
#     sid = row["station_id"]
#     is_anom = 1 if row["mse"] > t_msg else 0
#     buffers[sid].append(is_anom)
#     station_flags[sid] = 1 if sum(buffers[sid]) >= k else 0

# --- (A) Percentile 기반 ---
t_msg_unsup = np.percentile(df_results.loc[df_results["is_attacker"]==0, "mse"], 95)
print("\n[Station-level UNSUPERVISED]")
print("Window size:", W, "Threshold count k:", k, "Message-level threshold t_msg:", t_msg_unsup)

buffers = defaultdict(lambda: deque(maxlen=W))
station_flags_unsup = {}

for _, row in df_results.iterrows():
    sid = row["station_id"]
    is_anom = 1 if row["mse"] > t_msg_unsup else 0
    buffers[sid].append(is_anom)
    station_flags_unsup[sid] = 1 if sum(buffers[sid]) >= k else 0

true_flags = df_results.groupby("station_id")["is_attacker"].max().to_dict()
y_true = [true_flags[sid] for sid in true_flags]
y_pred_unsup = [station_flags_unsup.get(sid, 0) for sid in true_flags]

print("Station-level Confusion Matrix:\n", confusion_matrix(y_true, y_pred_unsup))
print("Station-level Report:\n", classification_report(y_true, y_pred_unsup, digits=3))


# --- (A.5) F2-optimal Message-level Threshold + k/N voting ---
print("\n[Station-level SEMI-SUPERVISED (F2-optimal message-level + k/N voting)]")

# 1) 메시지 레벨 기준 F2 최적화 threshold 계산
y_true_msg = df_results["is_attacker"].values
mse_values = df_results["mse"].values
beta = 2

prec, rec, thr = precision_recall_curve(y_true_msg, mse_values)
f2_scores = (1 + beta**2) * (prec * rec) / (beta**2 * prec + rec + 1e-10)
best_idx = np.argmax(f2_scores)
t_msg_f2 = thr[best_idx]

print(f"Best message-level threshold (F2-optimal): {t_msg_f2:.6f}")
print("Window size:", W, "Threshold count k:", k)

# 2) k/N voting 적용 (station 단위)
buffers = defaultdict(lambda: deque(maxlen=W))
station_flags_f2 = {}

for _, row in df_results.iterrows():
    sid = row["station_id"]
    is_anom = 1 if row["mse"] > t_msg_f2 else 0
    buffers[sid].append(is_anom)
    station_flags_f2[sid] = 1 if sum(buffers[sid]) >= k else 0

# 3) station-level 평가
true_flags = df_results.groupby("station_id")["is_attacker"].max().to_dict()
y_true = [true_flags[sid] for sid in true_flags]
y_pred_f2 = [station_flags_f2.get(sid, 0) for sid in true_flags]

print("Station-level Confusion Matrix (F2 message-level):\n", confusion_matrix(y_true, y_pred_f2))
print("Station-level Report (F2 message-level):\n", classification_report(y_true, y_pred_f2, digits=3))



# --- (B) 최적화 기반(station-mean) ---
print("\n[Station-level SEMI-SUPERVISED (F2-optimal)]")
station_mean = df_results.groupby("station_id")["mse"].mean()
station_labels = df_results.groupby("station_id")["is_attacker"].max()

prec, rec, thr = precision_recall_curve(station_labels, station_mean)
f2_scores = (1+2**2) * (prec*rec) / (2**2*prec + rec + 1e-10)
best_idx = np.argmax(f2_scores)
t_station = thr[best_idx]

y_pred_semi = (station_mean > t_station).astype(int)

print("Best station threshold:", t_station)
print("Station-level Confusion Matrix:\n", confusion_matrix(station_labels, y_pred_semi))
print("Station-level Report:\n", classification_report(station_labels, y_pred_semi, digits=3))


print("===============================================  ")
# errors: message-level MSE (shape: N)
# station_ids: station_id aligned with each sequence
# y_test: message-level label (0=normal, 1=attack)
df_eval = pd.DataFrame({
    "station_id": station_ids,
    "mse": errors,
    "label": y_test
})
station_mean = df_eval.groupby("station_id")["mse"].mean()
station_label = df_eval.groupby("station_id")["label"].max()

auc_roc = roc_auc_score(station_label, station_mean)
auc_pr  = average_precision_score(station_label, station_mean)

print(f"Station-level ROC-AUC: {auc_roc:.4f}")
print(f"Station-level PR-AUC : {auc_pr:.4f}")

plt.figure(figsize=(8,5), dpi=300)
plt.hist(station_mean[station_label==0], bins=50, alpha=0.7, label="Normal", color="blue")
plt.hist(station_mean[station_label==1], bins=50, alpha=0.5, label="Attack", color="red")
# from scipy.stats import zscore
# station_mean_z = zscore(station_mean)
# plt.hist(station_mean_z[station_label==0], bins=40, alpha=0.7, label='Normal')
# plt.hist(station_mean_z[station_label==1], bins=40, alpha=0.5, label='Attack')
plt.yscale("log")
plt.xscale("log")
plt.xlabel("Station-level Mean MSE (log scale)")
plt.ylabel("Count (log)")
plt.legend()
plt.title("Station-level Mean MSE Distribution")
plt.tight_layout()
plt.savefig("results/station_mean_mse_distribution.png", dpi=300)
plt.show()


print("==============================================")

# --- (C) F1-score 기반 최적화 ---
print("\n[Station-level SEMI-SUPERVISED (F1-optimal)]")
station_mean = df_results.groupby("station_id")["mse"].mean()
station_labels = df_results.groupby("station_id")["is_attacker"].max()

prec, rec, thr = precision_recall_curve(station_labels, station_mean)
f1_scores = 2 * (prec * rec) / (prec + rec + 1e-10)
best_idx_f1 = np.argmax(f1_scores)
t_station_f1 = thr[best_idx_f1]

y_pred_f1 = (station_mean > t_station_f1).astype(int)

print("Best station threshold (F1):", t_station_f1)
print("Station-level Confusion Matrix (F1):\n", confusion_matrix(station_labels, y_pred_f1))
print("Station-level Report (F1):\n", classification_report(station_labels, y_pred_f1, digits=3))


# ======================
# Message-level Thresholding
# ======================

# (A) Percentile 기반 (Unsupervised)
t_msg_unsup = np.percentile(errors[y_test == 0], 95)
y_pred_unsup = (errors > t_msg_unsup).astype(int)

print("\n[Message-level UNSUPERVISED (percentile)]")
print("Threshold:", t_msg_unsup)
print("Classification Report:\n", classification_report(y_test, y_pred_unsup, digits=3))

cm_unsup = confusion_matrix(y_test, y_pred_unsup)
print("Confusion Matrix:\n", cm_unsup)

# (B) F2 최적화 기반 (Semi-supervised)
precision, recall, thresholds = precision_recall_curve(y_test, errors)
beta = 2
f2_scores = (1+beta**2) * (precision*recall) / (beta**2*precision + recall + 1e-10)
best_idx = np.argmax(f2_scores)
t_msg_semi = thresholds[best_idx]
y_pred_semi = (errors > t_msg_semi).astype(int)

print("\n[Message-level SEMI-SUPERVISED (F2-optimal)]")
print("Threshold:", t_msg_semi)
print("Classification Report:\n", classification_report(y_test, y_pred_semi, digits=3))

cm_semi = confusion_matrix(y_test, y_pred_semi)
print("Confusion Matrix:\n", cm_semi)

# (C) F1-score 기반 최적화 (Semi-supervised)
precision, recall, thresholds = precision_recall_curve(y_test, errors)
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
best_idx_f1 = np.argmax(f1_scores)
t_msg_f1 = thresholds[best_idx_f1]
y_pred_f1 = (errors > t_msg_f1).astype(int)

print("\n[Message-level SEMI-SUPERVISED (F1-optimal)]")
print("Threshold (F1):", t_msg_f1)
print("Classification Report (F1):\n", classification_report(y_test, y_pred_f1, digits=3))

cm_f1 = confusion_matrix(y_test, y_pred_f1)
print("Confusion Matrix (F1):\n", cm_f1)

print("==============================================")


# # Prediction (기존 방식)
# with torch.no_grad():
#     predicted = model(X_test_tensor)
#     errors = torch.mean((Y_test_tensor - predicted) ** 2, dim=(1, 2)).cpu().numpy()


# Thresholding
# threshold = np.percentile(errors[y_test == 0], 90)
# y_pred = (errors > threshold).astype(int)
# thresholds = np.linspace(min(errors), max(errors), 100)
thresholds = np.logspace(np.log10(errors.min()+1e-6), np.log10(errors.max()), 300)
# f1_scores = [f1_score(y_test, (errors > t).astype(int), zero_division=0) for t in thresholds]
# best_idx = np.argmax(f1_scores)
# threshold = thresholds[best_idx]
precision, recall, thresholds = precision_recall_curve(y_test, errors)
# f2_scores = [fbeta_score(y_test, (errors > t).astype(int), beta=2) for t in thresholds]
beta = 2
f2_scores = (1 + beta**2) * (precision * recall) / (beta**2 * precision + recall + 1e-10)

best_idx = np.argmax(f2_scores)
threshold = thresholds[best_idx]
print("Best Threshold (by F2):", threshold)


y_pred = (errors > threshold).astype(int)

print(f"[✔] Best threshold : {threshold:.4f}")
# print(f"[✔] Best F1-score       : {f1_scores[best_idx]:.4f}")

# # -------------------
# # 데이터 로드 및 분리
# # -------------------
# X_all = np.load("z_data/test_X.npy")
# Y_all = np.load("z_data/test_Y.npy")
# y_all = np.load("z_data/test_labels.npy")

# # Validation / Test 분리 (예: 앞 30%는 validation, 나머지는 test)
# split_idx = int(len(X_all) * 0.3)
# X_val, Y_val, y_val = X_all[:split_idx], Y_all[:split_idx], y_all[:split_idx]
# X_test, Y_test, y_test = X_all[split_idx:], Y_all[split_idx:], y_all[split_idx:]

# # Torch tensor 변환
# X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)
# Y_val_tensor = torch.tensor(Y_val, dtype=torch.float32).to(DEVICE)
# X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
# Y_test_tensor = torch.tensor(Y_test, dtype=torch.float32).to(DEVICE)



# # -------------------
# # Validation 에러로 threshold 결정
# # -------------------
# with torch.no_grad():
#     pred_val = model(X_val_tensor)
#     errors_val = torch.mean((Y_val_tensor - pred_val) ** 2, dim=(1, 2)).cpu().numpy()

# # 정상 데이터 기준 threshold (예: 95%)
# threshold = np.percentile(errors_val[y_val == 0], 80)
# print(f"[✔] Validation 기반 Threshold: {threshold:.4f}")

# # Validation에서 threshold 최적화
# # thresholds = np.linspace(errors_val.min(), errors_val.max(), 200)
# # f1_scores = [f1_score(y_val, (errors_val > t).astype(int)) for t in thresholds]
# # best_idx = np.argmax(f1_scores)
# # threshold = thresholds[best_idx]

# # print(f"[✔] Validation 기반 F1 최적 Threshold: {threshold:.4f}")
# # print(f"[✔] Validation F1-score: {f1_scores[best_idx]:.4f}")

# # -------------------
# # Test 평가
# # -------------------
# with torch.no_grad():
#     pred_test = model(X_test_tensor)
#     errors_test = torch.mean((Y_test_tensor - pred_test) ** 2, dim=(1, 2)).cpu().numpy()
# errors = errors_test
y_pred = (errors > threshold).astype(int)





# Load raw VEREMI CSV for scenario ID alignment
df_veremi = pd.read_csv("test/veremi_etsi_standardized2.csv")
scenario_ids = extract_sequence_scenario_ids(df_veremi, window_size=5, pred_len=1)






# Overall Metrics
roc_auc = roc_auc_score(y_test, errors)
precision, recall, _ = precision_recall_curve(y_test, errors)
pr_auc = auc(recall, precision)

print("Classification Report:\n", classification_report(y_test, y_pred))
print(f"ROC-AUC: {roc_auc:.8f}")
print(f"PR-AUC : {pr_auc:.8f}")
print(f"Threshold: {threshold:.8f}")

# Error Distribution
plt.figure(figsize=(10,5), dpi=300)
bins = np.logspace(np.log10(errors.min()+1e-6), np.log10(errors.max()), 300)

plt.hist(errors[y_test==0], bins=bins, color="blue", alpha=0.5, label="Normal", density=False, edgecolor="black", linewidth=0.3)
plt.hist(errors[y_test==1], bins=bins, color="red", alpha=0.3, label="Attack", density=False, edgecolor="black", linewidth=0.3)
# sns.histplot(errors[y_test == 0], label="Normal", color="blue", bins=bins, stat="density", common_norm=False)
# sns.histplot(errors[y_test == 1], label="Attack", color="red", bins=bins, stat="density", common_norm=False, alpha=0.4)

# plt.axvline(threshold, color="black", linestyle="--", label="Threshold")
plt.xscale("log")
plt.yscale("log")   # 👈 y축도 로그
plt.title("Prediction Error Distribution (log scale)")
plt.xlabel("MSE (log)", fontdict={'fontsize': 12})
plt.ylabel("Density (log)", fontdict={'fontsize': 12})
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()
blue_patch = mpatches.Patch(color="blue", alpha=0.5, label="Normal")
red_patch = mpatches.Patch(color="red", alpha=0.3, label="Attack")
plt.legend(handles=[blue_patch, red_patch])
plt.show()
plt.savefig("prediction_error_distribution.png", dpi=300, bbox_inches='tight')  # 또는 .pdf 가능


cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal (0)", "Attack (1)"])
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix (Prediction-AE)")
plt.tight_layout()
plt.savefig("results/prediction_confusion_matrix.png")
plt.show()

print("Confusion Matrix:\n", cm)
tn, fp, fn, tp = cm.ravel()
print(f"True Negatives (TN): {tn}")
print(f"False Positives (FP): {fp}  <- 오탐")
print(f"False Negatives (FN): {fn}  <- 미탐(정탐 실패)")
print(f"True Positives (TP): {tp}  <- 정탐")

# Scenario-wise Evaluation
scenario_metrics = []
for scenario in np.unique(scenario_ids):
    idx = scenario_ids == scenario
    y_true = y_test[idx]
    y_score = errors[idx]
    y_pred_scenario = (y_score > threshold).astype(int)

    if len(np.unique(y_true)) < 2:
        continue

    roc = roc_auc_score(y_true, y_score)
    precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_score)
    pr_auc = auc(recall_vals, precision_vals)
    f1 = f1_score(y_true, y_pred_scenario, zero_division=0)
    precision_s = precision_score(y_true, y_pred_scenario, zero_division=0)
    recall_s = recall_score(y_true, y_pred_scenario, zero_division=0)

    scenario_metrics.append({
        "scenario_id": scenario,
        "precision": precision_s,
        "recall": recall_s,
        "f1_score": f1,
        "roc_auc": roc,
        "pr_auc": pr_auc,
        "support_attack": int(sum(y_true)),
        "support_normal": int(len(y_true) - sum(y_true))
    })





# =========================
# Message vs Station ROC/PR 비교
# =========================
from sklearn.metrics import roc_curve, precision_recall_curve, auc

# Message-level ROC/PR
fpr_msg, tpr_msg, _ = roc_curve(y_test, errors)
prec_msg, rec_msg, _ = precision_recall_curve(y_test, errors)
roc_auc_msg = auc(fpr_msg, tpr_msg)
pr_auc_msg = auc(rec_msg, prec_msg)

# Station-level ROC/PR
fpr_sta, tpr_sta, _ = roc_curve(station_label, station_mean)
prec_sta, rec_sta, _ = precision_recall_curve(station_label, station_mean)
roc_auc_sta = auc(fpr_sta, tpr_sta)
pr_auc_sta = auc(rec_sta, prec_sta)

# Figure
plt.style.use("seaborn-v0_8-paper")
plt.figure(figsize=(9, 4.5), dpi=400)

# ------------------------------
# (a) ROC Curve (정사각형 + 하단 여백 확보)
# ------------------------------
# ------------------------------
# (a) ROC Curve (논문용, 균형비 4:3)
# ------------------------------
plt.figure(figsize=(5, 3.8), dpi=400)

plt.plot(fpr_msg, tpr_msg, label=f"Message-level (AUC={roc_auc_msg:.3f})",
         color="#1f77b4", linestyle="--", linewidth=2)
plt.plot(fpr_sta, tpr_sta, label=f"Station-level (AUC={roc_auc_sta:.3f})",
         color="#ff7f0e", linewidth=2.4)
plt.plot([0, 1], [0, 1], "k--", alpha=0.25, linewidth=1)

plt.xlabel("False Positive Rate", fontsize=10)
plt.ylabel("True Positive Rate", fontsize=10)
plt.title("(a) ROC Curve Comparison", fontsize=11, weight="semibold", pad=10)

plt.legend(loc="lower right", fontsize=9, frameon=False)
plt.grid(alpha=0.3, linewidth=0.5)

# 여백 자동 조정 (legend 가림 방지)
plt.tight_layout(pad=1.2)

# ------------------------------
# (b) Precision-Recall Curve (Message vs Station)
# ------------------------------
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-paper")

# ------------------------------
# (b) Precision-Recall Curve (논문용)
# ------------------------------
plt.figure(figsize=(5, 3.8), dpi=400)

plt.plot(rec_msg, prec_msg, label=f"Message-level (AUC={pr_auc_msg:.3f})",
         color="#1f77b4", linestyle="--", linewidth=2)
plt.plot(rec_sta, prec_sta, label=f"Station-level (AUC={pr_auc_sta:.3f})",
         color="#ff7f0e", linewidth=2.4)

plt.xlabel("Recall", fontsize=10)
plt.ylabel("Precision", fontsize=10)
plt.title("(b) Precision–Recall Curve Comparison", fontsize=11, weight="semibold", pad=10)

plt.legend(loc="lower left", fontsize=9, frameon=False)
plt.grid(alpha=0.3, linewidth=0.5)

# 여백 자동 조정
plt.tight_layout(pad=1.2)

plt.savefig("results/pr_curve_comparison_final.png", dpi=400, bbox_inches="tight")
plt.show()