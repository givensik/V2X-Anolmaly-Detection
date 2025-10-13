# v2x_preprocessing.py

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

WINDOW_SIZE = 5
FEATURES = [
    "pos_x", "pos_y", "pos_z",
    "spd_x", "spd_y", "spd_z",
    "speed", "heading",
    "acl_x", "acl_y", "acl_z",
    # "curvature",
    "dpos_x", "dpos_y",
    # "dspd_x", "dspd_y",
    # "dpos_norm", "speed_consistency"
]

def fit_and_save_scaler(df: pd.DataFrame, feature_cols: list, scaler_path: str):
    X = df[feature_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, scaler_path)
    return X_scaled, scaler


def load_and_transform_scaler(df: pd.DataFrame, feature_cols: list, scaler_path: str):
    scaler = joblib.load(scaler_path)
    X = df[feature_cols].values
    X_scaled = scaler.transform(X)
    return X_scaled


def make_sequences(df: pd.DataFrame, X_scaled: np.ndarray, window_size: int, label_col: str = None):
    sequences = []
    labels = []
    for (station_id, scenario_id), group in df.groupby(["station_id", "scenario_id"]):
        group = group.sort_values("timestamp")
        values = X_scaled[group.index]
        for i in range(len(values) - window_size + 1):
            sequences.append(values[i:i + window_size])
            if label_col:
                label_seq = group[label_col].values[i:i + window_size]
                labels.append(int(np.mean(label_seq) > 0.5))
            else:
                labels.append(0)  # 정상으로 간주
    return np.array(sequences), np.array(labels)

# 예측 기반 시퀀스 생성 함수
# def make_prediction_sequences(df: pd.DataFrame, X_scaled: np.ndarray, window_size: int, pred_len: int, label_col: str = None):
#     X_seq, Y_seq, labels = [], [], []
#     for (station_id, scenario_id), group in df.groupby(["station_id", "scenario_id"]):
#         group = group.sort_values("timestamp")
#         values = X_scaled[group.index]
#         if label_col:
#             label_values = group[label_col].values
#         for i in range(len(values) - window_size - pred_len + 1):
#             X_seq.append(values[i:i + window_size])
#             Y_seq.append(values[i + window_size:i + window_size + pred_len])
#             if label_col:
#                 labels.append(int(np.mean(label_values[i + window_size:i + window_size + pred_len]) > 0.5))
#             else:
#                 labels.append(0)
#     return np.array(X_seq), np.array(Y_seq), np.array(labels)

def make_prediction_sequences(df: pd.DataFrame, X_scaled_df: pd.DataFrame, window_size: int, pred_len: int, label_col: str = None):
    X_seq, Y_seq, labels = [], [], []
    for (station_id, scenario_id), group in df.groupby(["station_id", "scenario_id"]):
        group = group.sort_values("timestamp")
        values = X_scaled_df.loc[group.index].values  # 인덱스 맞춰서 선택
        if label_col:
            label_values = group[label_col].values
        for i in range(len(values) - window_size - pred_len + 1):
            X_seq.append(values[i:i + window_size])
            Y_seq.append(values[i + window_size:i + window_size + pred_len])
            if label_col:
                labels.append(int(np.mean(label_values[i + window_size:i + window_size + pred_len]) > 0.5))
            else:
                labels.append(0)
    return np.array(X_seq), np.array(Y_seq), np.array(labels)

if __name__ == "__main__":
    os.makedirs("data/", exist_ok=True)

    # V2AIX 전처리 (학습용)
    df_v2aix = pd.read_csv("test/v2aix_etsi_standardized2.csv")
    # dpos 추가
    df_v2aix["dpos_x"] = df_v2aix.groupby(["station_id", "scenario_id"])["pos_x"].diff().fillna(0)
    df_v2aix["dpos_y"] = df_v2aix.groupby(["station_id", "scenario_id"])["pos_y"].diff().fillna(0)
    
    # dspeed 추가 (속도 변화량)
    df_v2aix["dspd_x"] = df_v2aix.groupby(["station_id", "scenario_id"])["spd_x"].diff().fillna(0)
    df_v2aix["dspd_y"] = df_v2aix.groupby(["station_id", "scenario_id"])["spd_y"].diff().fillna(0)
    
    # Δpos norm
    df_v2aix["dpos_norm"] = np.sqrt(df_v2aix["dpos_x"]**2 + df_v2aix["dpos_y"]**2)

    # speed vs Δpos consistency
    df_v2aix["speed_consistency"] = df_v2aix["dpos_norm"] - df_v2aix["speed"]

    # scenario 단위로 split (scenario list 기준)
    scenarios = np.unique(df_v2aix["scenario_id"].values)
    RANDOM_SEED = 42
    train_scenarios, val_scenarios = train_test_split(scenarios, test_size=0.2, random_state=RANDOM_SEED)

    df_train = df_v2aix[df_v2aix["scenario_id"].isin(train_scenarios)].copy()
    df_val   = df_v2aix[df_v2aix["scenario_id"].isin(val_scenarios)].copy()

    # 2) 스케일러는 train 데이터로만 fit
    scaler = StandardScaler()
    scaler.fit(df_train[FEATURES].values)
    joblib.dump(scaler, "data/scaler_v2aix.pkl")
    
    # 각각 transform → DataFrame으로 변환 (인덱스 유지!)
    X_scaled_train = pd.DataFrame(
        scaler.transform(df_train[FEATURES].values),
        index=df_train.index,
        columns=FEATURES
    )
    X_scaled_val = pd.DataFrame(
        scaler.transform(df_val[FEATURES].values),
        index=df_val.index,
        columns=FEATURES
    )

    # 4) 시퀀스 생성 (train/val 따로)
    X_train_seq, Y_train_seq, _ = make_prediction_sequences(df_train, X_scaled_train, window_size=WINDOW_SIZE, pred_len=1)
    X_val_seq, Y_val_seq, _     = make_prediction_sequences(df_val,   X_scaled_val,   window_size=WINDOW_SIZE, pred_len=1)

    np.save("data/train_X.npy", X_train_seq)
    np.save("data/train_Y.npy", Y_train_seq)
    np.save("data/val_X.npy",   X_val_seq)
    np.save("data/val_Y.npy",   Y_val_seq)

    # X_scaled_v2aix, _ = fit_and_save_scaler(df_train, FEATURES, "data/scaler_v2aix.pkl")
    # # X_seq_v2aix, y_seq_v2aix = make_sequences(df_v2aix, X_scaled_v2aix, WINDOW_SIZE) # 기존 시퀀스 생성
    # # np.save("data/train_X.npy", X_seq_v2aix)
    # # np.save("data/train_y.npy", y_seq_v2aix)

    # # prediction 시퀀스 생성
    # X_seq_v2aix, Y_seq_v2aix, _ = make_prediction_sequences(df_v2aix, X_scaled_v2aix, window_size=WINDOW_SIZE, pred_len=1)
    # np.save("data/train_X.npy", X_seq_v2aix)
    # np.save("data/train_Y.npy", Y_seq_v2aix)

    # VeReMi 전처리 (테스트용)
    df_veremi = pd.read_csv("test/veremi_etsi_standardized2.csv")
    # 기존 AE 시퀀스 생성
    # X_scaled_veremi = load_and_transform_scaler(df_veremi, FEATURES, "data/scaler_v2aix.pkl")
    # X_seq_veremi, y_seq_veremi = make_sequences(df_veremi, X_scaled_veremi, WINDOW_SIZE, label_col="is_attacker")
    # np.save("data/test_X.npy", X_seq_veremi)
    # np.save("data/test_y.npy", y_seq_veremi)
    # 정상만 필터
    # df_veremi_norm = df_veremi[df_veremi["is_attacker"] == 0].copy()

    df_veremi["dpos_x"] = df_veremi.groupby(["station_id", "scenario_id"])["pos_x"].diff().fillna(0)
    df_veremi["dpos_y"] = df_veremi.groupby(["station_id", "scenario_id"])["pos_y"].diff().fillna(0)

    # Δpos norm
    df_veremi["dpos_norm"] = np.sqrt(df_veremi["dpos_x"]**2 + df_veremi["dpos_y"]**2)

    # speed vs Δpos consistency
    df_veremi["speed_consistency"] = df_veremi["dpos_norm"] - df_veremi["speed"]

     # dspeed 추가 (속도 변화량)
    df_veremi["dspd_x"] = df_veremi.groupby(["station_id", "scenario_id"])["spd_x"].diff().fillna(0)
    df_veremi["dspd_y"] = df_veremi.groupby(["station_id", "scenario_id"])["spd_y"].diff().fillna(0)

    # prediction 시퀀스 생성
    # X_scaled_veremi = load_and_transform_scaler(df_veremi, FEATURES, "data/scaler_v2aix.pkl")
    X_scaled_veremi = pd.DataFrame(
        scaler.transform(df_veremi[FEATURES].values),
        index=df_veremi.index,
        columns=FEATURES
    )
    
    X_seq_veremi, Y_seq_veremi, labels_veremi = make_prediction_sequences(
        df_veremi, X_scaled_veremi, window_size=WINDOW_SIZE, pred_len=1, label_col="is_attacker"
    )

    # 저장: 정상 전용 테스트셋
    # np.save("data/test_X_normal.npy", X_seq_veremi)
    # np.save("data/test_Y_normal.npy", Y_seq_veremi)
    # np.save("data/test_labels_normal.npy", np.zeros(len(X_seq_veremi), dtype=int))

    # 저장: 전체 테스트셋
    np.save("data/test_X.npy", X_seq_veremi)
    np.save("data/test_Y.npy", Y_seq_veremi)
    np.save("data/test_labels.npy", labels_veremi)

