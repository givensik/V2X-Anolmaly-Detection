import base64
import io
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

import os
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
from pathlib import Path

def check_feature_distributions(df, dataset_name=""):
    print(f"\n📊 {dataset_name} Feature Distribution & Outlier Check")

    results = {}

    # 1. Speed 분포 확인
    if "speed" in df.columns:
        speed_stats = df["speed"].describe()
        print("Speed 통계:\n", speed_stats)
        # 비정상 속도 탐지 (예: 80 m/s ≈ 288 km/h 이상은 아웃라이어로 간주)
        high_speed = df[df["speed"] > 80]
        results["high_speed_count"] = len(high_speed)
        if len(high_speed) > 0:
            print(f"⚠️ 비정상 속도 샘플 발견: {len(high_speed)}개 (80 m/s 이상)")
        sns.histplot(df["speed"], bins=50, kde=True)
        plt.title(f"{dataset_name} - Speed Distribution")
        plt.xlabel("Speed (m/s)")
        plt.show()

    # 2. 좌표 범위 확인
    if "pos_x" in df.columns and "pos_y" in df.columns:
        print(f"좌표 범위: X({df['pos_x'].min():.1f} ~ {df['pos_x'].max():.1f}), "
              f"Y({df['pos_y'].min():.1f} ~ {df['pos_y'].max():.1f})")
        sns.scatterplot(x="pos_x", y="pos_y", data=df.sample(min(5000, len(df))))
        plt.title(f"{dataset_name} - Position Scatter (sample)")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.show()

    # 3. 헤딩(heading) 분포 확인
    if "heading" in df.columns:
        heading_stats = df["heading"].describe()
        print("Heading 통계:\n", heading_stats)
        # 범위 확인 (0~360도 범위 벗어난 값 탐지)
        invalid_heading = df[(df["heading"] < 0) | (df["heading"] > 360)]
        results["invalid_heading_count"] = len(invalid_heading)
        if len(invalid_heading) > 0:
            print(f"⚠️ 잘못된 heading 값 발견: {len(invalid_heading)}개")
        sns.histplot(df["heading"], bins=50, kde=False)
        plt.title(f"{dataset_name} - Heading Distribution")
        plt.xlabel("Heading (degree)")
        plt.show()

    # 🚦 시나리오 및 차량별 데이터 분포 분석
    print("="*100)
    print("시나리오별로 분석")
    print("="*100)

    scenario_station_counts = df.groupby("scenario_id")["station_id"].nunique().sort_values(ascending=False)
    print(scenario_station_counts.head(10))
    scenario_station_counts.plot(kind="bar", figsize=(12,4))

    plt.title("vehicle count by scenario")
    plt.ylabel("vehicle count")
    plt.xlabel("Scenario ID")
    plt.tight_layout()
    plt.show()
    
    station_lengths = df.groupby(["scenario_id", "station_id"]).size().sort_values(ascending=False)
    print(station_lengths.describe())

    plt.figure(figsize=(10, 4))
    sns.histplot(station_lengths, bins=50)
    plt.title("message count by vehicle")
    plt.xlabel("CAM message count")
    plt.show()

    # 데이터가 가장 많은 차량 확인
    longest_seq_id = station_lengths.idxmax()
    scenario, station = longest_seq_id

    # 해당 차량 데이터 시각화
    sub_df = df[(df["scenario_id"] == scenario) & (df["station_id"] == station)].sort_values("timestamp")

    plt.figure(figsize=(10,4))
    plt.plot(sub_df["timestamp"].values, marker='o')
    plt.title(f"⏱ Timestamp flow - scenario={scenario}, station_id={station}")
    plt.xlabel("Index")
    plt.ylabel("Timestamp (s)")
    plt.grid()
    plt.show()

    gap_stats = []

    for (scenario, station), group in df.groupby(["scenario_id", "station_id"]):
        ts = group.sort_values("timestamp")["timestamp"].values
        if len(ts) >= 2:
            gaps = np.diff(ts)
            gap_stats.append({
                "scenario_id": scenario,
                "station_id": station,
                "num_samples": len(ts),
                "mean_gap": np.mean(gaps),
                "std_gap": np.std(gaps),
                "max_gap": np.max(gaps)
            })

    gap_df = pd.DataFrame(gap_stats)
    print(gap_df.describe())

    return results


def compare_attacker_vs_normal_to_html(df, scenario_id, save_dir="reports"):
    os.makedirs(save_dir, exist_ok=True)
    html_path = Path(save_dir) / f"{scenario_id}.html"

    # ---- 📊 기존 시각화 ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Scenario: {scenario_id}", fontsize=16)

    # Speed
    normal_speed = df[df["is_attacker"] == 0]["speed"]
    attacker_speed = df[df["is_attacker"] == 1]["speed"]

    if len(normal_speed.unique()) > 1:
        sns.kdeplot(normal_speed, label="Normal", fill=True, ax=axes[0, 0])
    else:
        sns.histplot(normal_speed, label="Normal", bins=10, ax=axes[0, 0], color="blue")

    if len(attacker_speed.unique()) > 1:
        sns.kdeplot(attacker_speed, label="Attacker", fill=True, ax=axes[0, 0], color='orange')
    else:
        sns.histplot(attacker_speed, label="Attacker", bins=10, ax=axes[0, 0], color="orange")

    if len(normal_speed) > 0 or len(attacker_speed) > 0:
        axes[0, 0].legend()

    # Heading
    sns.histplot(df[df["is_attacker"] == 0]["heading"], bins=50, color="blue", alpha=0.5, label="Normal", ax=axes[0, 1])
    sns.histplot(df[df["is_attacker"] == 1]["heading"], bins=50, color="red", alpha=0.5, label="Attacker", ax=axes[0, 1])
    axes[0, 1].set_title("Heading Distribution")
    axes[0, 1].set_xlabel("Heading (degrees)")
    axes[0, 1].legend()

    # Message count
    lengths = df.groupby(["station_id", "is_attacker"]).size().reset_index(name="message_count")
    sns.boxplot(data=lengths, x="is_attacker", y="message_count", ax=axes[1, 0])
    axes[1, 0].set_xticks([0, 1])
    axes[1, 0].set_xticklabels(["Normal", "Attacker"])
    axes[1, 0].set_title("Message Count per Vehicle")
    axes[1, 0].set_ylabel("Number of CAM Messages")

    # Position
    sample_normal = df[df["is_attacker"] == 0].sample(min(3000, sum(df["is_attacker"] == 0)))
    sample_attacker = df[df["is_attacker"] == 1].sample(min(3000, sum(df["is_attacker"] == 1)))
    axes[1, 1].scatter(sample_normal["pos_x"], sample_normal["pos_y"], label="Normal", alpha=0.5, s=10)
    axes[1, 1].scatter(sample_attacker["pos_x"], sample_attacker["pos_y"], label="Attacker", alpha=0.5, s=10, color='red')
    axes[1, 1].set_title("Position Distribution (Sampled)")
    axes[1, 1].set_xlabel("pos_x")
    axes[1, 1].set_ylabel("pos_y")
    axes[1, 1].legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    # ---- 이미지 저장 ----
    image_path = Path(save_dir) / f"{scenario_id}.png"
    fig.savefig(image_path)
    plt.close()

    # ---- HTML 생성 ----
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(f"""
        <html>
        <head><title>VeReMi Analysis Report - {scenario_id}</title></head>
        <body>
            <h1>Scenario: {scenario_id}</h1>
            <p><strong>Vehicle Count:</strong> Normal={sum(df['is_attacker']==0)}, Attacker={sum(df['is_attacker']==1)}</p>
            <img src="{scenario_id}.png" width="100%" />
        </body>
        </html>
        """)
    print(f"✅ HTML 리포트 저장됨: {html_path}")


def generate_single_html_report(df_all, output_path="veremi_report.html"):
    html_parts = ["<html><head><title>VeReMi Scenario Analysis</title></head><body>"]
    html_parts.append("<h1>🚗 VeReMi Scenario Analysis Report</h1>")

    for scenario_id in df_all["scenario_id"].unique():
        print(f"시나리오별 리포트 생성 중... {scenario_id}")
        html_parts.append(f"<h2>Scenario: {scenario_id}</h2>")
        df_scenario = df_all[df_all["scenario_id"] == scenario_id].copy()
        df_scenario["heading"] = (df_scenario["heading"] + 360) % 360  # normalize

        for station_id in df_scenario["station_id"].unique():
            print(f"  차량별 리포트 생성 중... {station_id}")
            df = df_scenario[df_scenario["station_id"] == station_id].copy()
            html_parts.append(f"<h3>Station ID: {station_id}</h3>")

            fig, axes = plt.subplots(3, 2, figsize=(14, 10))
            fig.suptitle(f"Scenario: {scenario_id} | Station: {station_id}", fontsize=16)

            # Speed
            if "is_attacker" in df.columns:
                normal_speed = df[df["is_attacker"] == 0]["speed"]
                attacker_speed = df[df["is_attacker"] == 1]["speed"]

                if len(normal_speed.unique()) > 1:
                    sns.kdeplot(normal_speed, label="Normal", fill=True, ax=axes[0, 0])
                else:
                    sns.histplot(normal_speed, label="Normal", bins=10, ax=axes[0, 0], color="blue")

                if len(attacker_speed.unique()) > 1:
                    sns.kdeplot(attacker_speed, label="Attacker", fill=True, ax=axes[0, 0], color='orange')
                else:
                    sns.histplot(attacker_speed, label="Attacker", bins=10, ax=axes[0, 0], color="orange")

                if len(normal_speed) > 0 or len(attacker_speed) > 0:
                    axes[0, 0].legend()
            axes[0, 0].set_title("Speed Distribution")
            axes[0, 0].set_xlabel("Speed (m/s)")

            # Heading
            if "is_attacker" in df.columns:
                sns.histplot(df[df["is_attacker"] == 0]["heading"], bins=50, color="blue", alpha=0.5, label="Normal", ax=axes[0, 1])
                sns.histplot(df[df["is_attacker"] == 1]["heading"], bins=50, color="red", alpha=0.5, label="Attacker", ax=axes[0, 1])
                axes[0, 1].legend()
            axes[0, 1].set_title("Heading Distribution")
            axes[0, 1].set_xlabel("Heading (degrees)")

            if "speed" in df.columns and "timestamp" in df.columns:
                sorted_df = df.sort_values("timestamp")
                d_speed = np.diff(sorted_df["speed"].values)
                axes[1, 0].hist(d_speed, bins=50, color="green", alpha=0.7)
                axes[1, 0].set_title("ΔSpeed Distribution")
                axes[1, 0].set_xlabel("Δspeed (m/s)")
                axes[1, 0].set_ylabel("Count")

            # Position
            if "is_attacker" in df.columns:
                sample_normal = df[df["is_attacker"] == 0].sample(min(3000, sum(df["is_attacker"] == 0)))
                sample_attacker = df[df["is_attacker"] == 1].sample(min(3000, sum(df["is_attacker"] == 1)))
                axes[1, 1].scatter(sample_normal["pos_x"], sample_normal["pos_y"], label="Normal", alpha=0.5, s=10)
                axes[1, 1].scatter(sample_attacker["pos_x"], sample_attacker["pos_y"], label="Attacker", alpha=0.5, s=10, color='red')
                axes[1, 1].legend()
            axes[1, 1].set_title("Position Distribution (Sampled)")
            axes[1, 1].set_xlabel("pos_x")
            axes[1, 1].set_ylabel("pos_y")

            # 3행: Δpos + Position Replay (수정된 부분)
            if "timestamp" in df.columns and "pos_x" in df.columns and "pos_y" in df.columns:
                sorted_df = df.sort_values("timestamp")
                if len(sorted_df) > 2:
                    # Δpos
                    dx = np.diff(sorted_df["pos_x"].values)
                    dy = np.diff(sorted_df["pos_y"].values)
                    dpos = np.sqrt(dx**2 + dy**2)
                    axes[2, 0].plot(dpos, marker=".", linestyle="-", alpha=0.7, color="orange")
                    axes[2, 0].set_title("ΔPosition per Message")
                    axes[2, 0].set_xlabel("Message index")
                    axes[2, 0].set_ylabel("Δpos (m)")

                    # 좌표 중복 탐지
                    dup_mask = (sorted_df["pos_x"].diff().abs() < 1e-6) & (sorted_df["pos_y"].diff().abs() < 1e-6)
                    repeats = sorted_df[dup_mask]

                    axes[2, 1].plot(sorted_df["timestamp"], sorted_df["pos_x"], label="pos_x")
                    axes[2, 1].plot(sorted_df["timestamp"], sorted_df["pos_y"], label="pos_y")
                    if len(repeats) > 0:
                        axes[2, 1].scatter(repeats["timestamp"], repeats["pos_x"], color="red", label="Repeated pos", s=15)
                    axes[2, 1].legend()
                    axes[2, 1].set_title("Position Replay Detection")
                    axes[2, 1].set_xlabel("Time (s)")
                    axes[2, 1].set_ylabel("Position (m)")
                        
            


            plt.tight_layout(rect=[0, 0.03, 1, 0.95])

            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            buf.seek(0)
            img_base64 = base64.b64encode(buf.read()).decode("utf-8")
            plt.close(fig)

            html_parts.append(f'<img src="data:image/png;base64,{img_base64}" width="100%"/>')

    html_parts.append("</body></html>")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(html_parts))

    print(f"✅ 전체 리포트 저장됨: {output_path}")



if __name__ == "__main__":


    # v2aix_df = pd.read_csv("z_test/v2aix_etsi_standardized.csv")
    # veremi_df = pd.read_csv("z_test/veremi_etsi_standardized.csv")

    # print("V2AIX shape: ", v2aix_df.shape)
    # print("Veremi shape: ", veremi_df.shape)

    # check_feature_distributions(v2aix_df, "V2AIX")
    # check_feature_distributions(veremi_df, "Veremi")

    # html로 공격/정상 비교
    # veremi_df = pd.read_csv("z_test/attackertype1/veremi_etsi_standardized.csv")
    # generate_single_html_report(veremi_df, output_path="veremi_report_attack1.html")
    # veremi_df = pd.read_csv("z_test/attackertype2/veremi_etsi_standardized.csv")
    # generate_single_html_report(veremi_df, output_path="veremi_report_attack2.html")
    # generate_single_html_report(v2aix_df, output_path="v2aix_report.html")

    veremi_type = ["Constant_position","Constant_speed","Data_replay","Disruptive","DoS_disruptive", "Dos_random","DoS","Random_position_offset", "Random_position", "Random_speed_offset","Random_speed", "Traffic_congestion_sybil", "Unknown"]
    for type in veremi_type:
        df = pd.read_csv(f"test/{type}/veremi_etsi_standardized2.csv")    
        generate_single_html_report(df, output_path=f"report/veremi_report_station({type}).html")