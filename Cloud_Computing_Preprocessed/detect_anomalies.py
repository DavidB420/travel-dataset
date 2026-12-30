
import os
import glob
import numpy as np
import pandas as pd

# Change this to your latency folder
DATA_DIR = r"./latency"

OUTPUT_FILE = os.path.join(DATA_DIR, "anomaly_timestamps.csv")

# Detection settings
WINDOW = 300          # 5-minute rolling baseline
MIN_PERIODS = 60      # Minimum baseline observations
Z_THRESHOLD = 3.0     # Anomaly threshold
MAX_GAP_SECONDS = 2   # Merge anomalies separated by at most 2 seconds

results = []

for filepath in glob.glob(os.path.join(DATA_DIR, "*.npy")):

    filename = os.path.basename(filepath)
    print(f"Processing {filename}...")

    try:
        loaded = np.load(filepath, allow_pickle=True)
        obj = loaded.item() if loaded.shape == () else loaded
        info = obj["book_info"]

        sequence = np.asarray(info["Sequence"], dtype=float)
        timestamps = np.asarray(info["time"], dtype=np.int64)

        # Determine entity names
        if "Node_Name" in info:
            names = info["Node_Name"]
            level = "node"
        else:
            names = info["Pod_Name"]
            level = "pod"

        # Keep all columns, including any unnamed extra columns
        entities = list(names)

        for j in range(sequence.shape[1]):
            if j < len(entities):
                entity = entities[j]
            else:
                entity = f"unmapped_column_{j}"

            values = sequence[:, j]

            # Exclude invalid values
            series = pd.Series(values).replace(
                [np.inf, -np.inf], np.nan
            )

            # Rolling baseline using previous observations only
            rolling_mean = (
                series.shift(1)
                .rolling(WINDOW, min_periods=MIN_PERIODS)
                .mean()
            )

            rolling_std = (
                series.shift(1)
                .rolling(WINDOW, min_periods=MIN_PERIODS)
                .std()
            )

            z_scores = (
                (series - rolling_mean) /
                rolling_std.replace(0, np.nan)
            )

            anomaly_mask = z_scores.abs() >= Z_THRESHOLD
            anomaly_indices = np.flatnonzero(
                anomaly_mask.fillna(False).to_numpy()
            )

            if len(anomaly_indices) == 0:
                continue

            # Group consecutive anomalous timestamps into events
            groups = []
            current_group = [anomaly_indices[0]]

            for idx in anomaly_indices[1:]:
                previous = current_group[-1]

                if timestamps[idx] - timestamps[previous] <= MAX_GAP_SECONDS:
                    current_group.append(idx)
                else:
                    groups.append(current_group)
                    current_group = [idx]

            groups.append(current_group)

            # Create one row per anomaly event
            for group in groups:

                start_idx = group[0]
                end_idx = group[-1]

                group_z = z_scores.iloc[group]
                peak_idx = group[int(np.argmax(np.abs(group_z.to_numpy())))]

                peak_z = z_scores.iloc[peak_idx]
                peak_value = values[peak_idx]

                results.append({
                    "metric": filename.replace(".npy", ""),
                    "level": level,
                    "entity": entity,
                    "anomaly_start_utc": pd.to_datetime(
                        timestamps[start_idx], unit="s", utc=True
                    ),
                    "anomaly_end_utc": pd.to_datetime(
                        timestamps[end_idx], unit="s", utc=True
                    ),
                    "peak_timestamp_utc": pd.to_datetime(
                        timestamps[peak_idx], unit="s", utc=True
                    ),
                    "peak_value": peak_value,
                    "peak_zscore": peak_z,
                    "direction": (
                        "high" if peak_z > 0 else "low"
                    ),
                    "anomalous_points": len(group),
                    "duration_seconds": (
                        timestamps[end_idx] - timestamps[start_idx] + 1
                    )
                })

    except Exception as e:
        print(f"Error processing {filename}: {e}")

# Export results
df = pd.DataFrame(results)

if not df.empty:
    df = df.sort_values(
        ["anomaly_start_utc", "metric", "entity"]
    )

df.to_csv(OUTPUT_FILE, index=False)

print("\nDetection complete.")
print(f"Anomaly events detected: {len(df)}")
print(f"Saved to: {OUTPUT_FILE}")

if not df.empty:
    print("\nFirst 20 detected anomalies:")
    print(df.head(20).to_string(index=False))

