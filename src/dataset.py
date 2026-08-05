import os
import kagglehub
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

# Sabitler ve Hiperparametreler
INDEX_COLS = ['engine_id', 'cycle']
SETTING_COLS = ['setting_1', 'setting_2', 'setting_3']
SENSOR_COLS = [f'sensor_{i}' for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS

FEATURE_SENSORS = [
    'sensor_2', 'sensor_3', 'sensor_4', 'sensor_7', 
    'sensor_8', 'sensor_9', 'sensor_11', 'sensor_12', 
    'sensor_13', 'sensor_14', 'sensor_15', 'sensor_17', 
    'sensor_20', 'sensor_21'
]

def load_and_preprocess_data(max_rul_clip=125, smoothing_window=5):
    """NASA C-MAPSS FD001 verisini indirir, yumuşatır, RUL hedeflerini hesaplar ve ölçeklendirir."""
    path = kagglehub.dataset_download("bishals098/nasa-turbofan-engine-degradation-simulation")

    df_train_raw = pd.read_csv(os.path.join(path, 'train_FD001.txt'), sep=r'\s+', header=None, names=ALL_COLS)
    df_test_raw = pd.read_csv(os.path.join(path, 'test_FD001.txt'), sep=r'\s+', header=None, names=ALL_COLS)
    df_rul_raw = pd.read_csv(os.path.join(path, 'RUL_FD001.txt'), sep=r'\s+', header=None, names=['RUL_end'])

    # Sensör Yumuşatma (Rolling Mean)
    for col in FEATURE_SENSORS:
        df_train_raw[col] = df_train_raw.groupby('engine_id')[col].transform(
            lambda x: x.rolling(window=smoothing_window, min_periods=1).mean()
        )
        df_test_raw[col] = df_test_raw.groupby('engine_id')[col].transform(
            lambda x: x.rolling(window=smoothing_window, min_periods=1).mean()
        )

    # Train RUL Hedefi
    max_cycles_train = df_train_raw.groupby('engine_id')['cycle'].max().to_dict()
    df_train_raw['RUL_raw'] = df_train_raw.apply(lambda r: max_cycles_train[r['engine_id']] - r['cycle'], axis=1)
    df_train_raw['RUL_target'] = df_train_raw['RUL_raw'].clip(upper=max_rul_clip)

    # Test RUL Hedefi
    max_cycles_test = df_test_raw.groupby('engine_id')['cycle'].max().reset_index()
    max_cycles_test.columns = ['engine_id', 'max_cycle']
    df_rul_raw['engine_id'] = range(1, len(df_rul_raw) + 1)
    max_cycles_test = max_cycles_test.merge(df_rul_raw, on='engine_id')

    lookup_dict = max_cycles_test.set_index('engine_id').to_dict(orient='index')
    def compute_test_rul(row):
        info = lookup_dict[row['engine_id']]
        rul_raw = (info['max_cycle'] - row['cycle']) + info['RUL_end']
        return min(rul_raw, max_rul_clip)

    df_test_raw['RUL_target'] = df_test_raw.apply(compute_test_rul, axis=1)

    # Ölçeklendirme (MinMaxScaler)
    scaler = MinMaxScaler(feature_range=(0, 1))
    df_train_clean = df_train_raw[INDEX_COLS + FEATURE_SENSORS + ['RUL_target']].copy()
    df_test_clean = df_test_raw[INDEX_COLS + FEATURE_SENSORS + ['RUL_target']].copy()

    df_train_clean[FEATURE_SENSORS] = scaler.fit_transform(df_train_clean[FEATURE_SENSORS])
    df_test_clean[FEATURE_SENSORS] = scaler.transform(df_test_clean[FEATURE_SENSORS])
    df_test_clean[FEATURE_SENSORS] = df_test_clean[FEATURE_SENSORS].clip(0, 1)

    return df_train_clean, df_test_clean


class RULWindowDataset(Dataset):
    """Sliding Window PyTorch Dataset Class."""
    def __init__(self, df, feature_cols, window_size, target_col='RUL_target', engine_col='engine_id', last_cycle_only=False):
        self.windows, self.targets = [], []

        for eid, group in df.groupby(engine_col):
            feat_vals = group[feature_cols].values
            target_vals = group[target_col].values

            if len(feat_vals) < window_size:
                continue

            if last_cycle_only:
                self.windows.append(feat_vals[-window_size:])
                self.targets.append(target_vals[-1])
            else:
                for i in range(len(feat_vals) - window_size + 1):
                    self.windows.append(feat_vals[i : i + window_size])
                    self.targets.append(target_vals[i + window_size - 1])

        self.windows = np.array(self.windows, dtype=np.float32)
        self.targets = np.array(self.targets, dtype=np.float32)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        return torch.tensor(self.windows[idx], dtype=torch.float32), torch.tensor(self.targets[idx], dtype=torch.float32)