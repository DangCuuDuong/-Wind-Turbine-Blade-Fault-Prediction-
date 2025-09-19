import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

# 1. Load dữ liệu
df = pd.read_csv("merged_windturbine_data.csv")

# 2. Feature Engineering
df['Amplitude_abs'] = np.abs(df['Amplitude'])
df['Amplitude_rolling_mean_10'] = df['Amplitude'].rolling(window=10).mean()
df['Amplitude_range_10'] = df['Amplitude'].rolling(window=10).apply(lambda x: np.ptp(x))
df['WindSpeed_diff'] = df['WindSpeed'].diff()
df['WindSpeed_mean_10'] = df['WindSpeed'].rolling(window=10).mean()


df.fillna(0, inplace=True)

# 3. Encode labels
label_encoder = LabelEncoder()
df['Label_encoded'] = label_encoder.fit_transform(df['Label'])

# 4. Chọn đặc trưng và chuẩn hóa
features = ['Amplitude', 'WindSpeed', 'Amplitude_abs', 'Amplitude_rolling_mean_10',
            'Amplitude_range_10', 'WindSpeed_diff', 'WindSpeed_mean_10']
X_all = df[features].values
scaler = StandardScaler()
X_all = scaler.fit_transform(X_all)
y_all = df['Label_encoded'].values

# 6. Shuffle và tách train/test
X, y = shuffle(X_all, y_all, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Using Random Forest for feature importance
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)

importances = rf.feature_importances_
feature_importance = pd.DataFrame({'Feature': features, 'Importance': importances})
feature_importance = feature_importance.sort_values('Importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance)
