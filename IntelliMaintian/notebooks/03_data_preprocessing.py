# notebooks/03_data_preprocessing.py
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent   # IntelliMaintian/


import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# ---------------------------------------------------------------
# 1. Load raw data and prepare it (same as step 3, no plots)
# ---------------------------------------------------------------
from sklearn.model_selection import train_test_split

RENAME = {
    'Air temperature [K]': 'air_temp',
    'Process temperature [K]': 'process_temp',
    'Rotational speed [rpm]': 'rpm',
    'Torque [Nm]': 'torque',
    'Tool wear [min]': 'tool_wear',
}
NUM_COLS = ['air_temp', 'process_temp', 'rpm', 'torque', 'tool_wear',
            'temp_diff', 'power']
CAT_COLS = ['Type']

df = pd.read_csv(BASE_DIR / 'dataset' / 'ai4i2020.csv').rename(columns=RENAME)
df['temp_diff'] = df['process_temp'] - df['air_temp']
df['power'] = df['torque'] * df['rpm'] * 2 * 3.14159 / 60

X = df[CAT_COLS + NUM_COLS]
y = df['Machine failure']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

print("Train:", X_train.shape, "| Test:", X_test.shape)
FEATURES = CAT_COLS + NUM_COLS

def add_features(df):
    df = df.copy()
    df['temp_diff'] = df['process_temp'] - df['air_temp']
    df['power'] = df['torque'] * df['rpm'] * 2 * 3.14159 / 60
    return df

# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
df = pd.read_csv(BASE_DIR / 'dataset' / 'ai4i2020.csv')
print("Shape:", df.shape)

# ---------------------------------------------------------------
# 2. Data quality checks
# ---------------------------------------------------------------
print("\nMissing values:\n", df.isnull().sum())
print("Duplicates:", df.duplicated().sum())
print("Duplicate IDs:", df['UDI'].duplicated().sum())
print("\nData types:\n", df.dtypes)

# ---------------------------------------------------------------
# 3. Rename columns
# ---------------------------------------------------------------
df = df.rename(columns=RENAME)
print("\nColumns:", df.columns.tolist())

# ---------------------------------------------------------------
# 4. Outlier check (box plots)
# ---------------------------------------------------------------
df[['air_temp', 'process_temp', 'rpm', 'torque', 'tool_wear']].plot(
    kind='box', subplots=True, layout=(1, 5), figsize=(16, 4))
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# 5. Target consistency check
# ---------------------------------------------------------------
flags = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
df['any_flag'] = df[flags].sum(axis=1)