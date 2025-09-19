import tensorflow as tf
from tensorflow.keras import Model, layers, regularizers
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils import shuffle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout, BatchNormalization, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix
import os
import random
import numpy as np
import tensorflow as tf
import seaborn as sns

class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super(TransformerBlock, self).__init__()
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation='relu'),
            layers.Dense(embed_dim),
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training=False):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)

        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

class TransformerCNNModel(Model):
    def __init__(self, input_shape, num_classes):
        super(TransformerCNNModel, self).__init__()
        self.conv1 = layers.Conv1D(64, kernel_size=3, activation='relu', padding='same')
        self.conv2 = layers.Conv1D(128, kernel_size=3, activation='relu', padding='same')
        self.pool = layers.MaxPooling1D(pool_size=2)
        self.dropout = layers.Dropout(0.3)

        self.projection = layers.Dense(128)  # để chuẩn hóa chiều input cho Transformer

        self.transformer = TransformerBlock(embed_dim=128, num_heads=4, ff_dim=256, rate=0.3)

        self.global_pool = layers.GlobalAveragePooling1D()
        self.dense = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4))
        self.out = layers.Dense(num_classes, activation='softmax')

    def call(self, inputs, training=False):
        x = self.conv1(inputs)
        x = self.conv2(x)
        x = self.pool(x)
        x = self.dropout(x, training=training)

        x = self.projection(x)
        x = self.transformer(x, training=training)

        x = self.global_pool(x)
        x = self.dense(x)
        return self.out(x)

SEED = 50
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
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
df['Label_encoded'] = LabelEncoder().fit_transform(df['Label'])

# 4. Chọn đặc trưng và chuẩn hóa
features = ['Amplitude', 'WindSpeed', 'Amplitude_abs', 'Amplitude_rolling_mean_10',
            'Amplitude_range_10', 'WindSpeed_diff', 'WindSpeed_mean_10']
X_all = df[features].values

# ✅ Chuẩn hóa dữ liệu
scaler = StandardScaler()
X_all = scaler.fit_transform(X_all)

y_all = df['Label_encoded'].values

# 5. Sliding window
def create_sliding_window(data, labels, window_size=100):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i+window_size])
        y.append(labels[i+window_size-1])
    return np.array(X), np.array(y)

X, y = create_sliding_window(X_all, y_all, window_size=100)
y_cat = to_categorical(y)

from sklearn.model_selection import train_test_split

# ✅ Shuffle toàn bộ dữ liệu trước khi split
X, y_cat = shuffle(X, y_cat, random_state=42)

# ⚙️ Bước 1: chia 80% train và 20% test
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y_cat, test_size=0.2, random_state=42, stratify=np.argmax(y_cat, axis=1)
)

# ⚙️ Bước 2: từ 80% train, chia tiếp 20% cho validation (tức 64% train, 16% val)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=np.argmax(y_train_full, axis=1)
)


# 7. Xây dựng mô hình cải tiến
model = TransformerCNNModel(input_shape=(X_train.shape[1], X_train.shape[2]), num_classes=y.shape[1])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# # 8. Callbacks cải tiến
# early_stop = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, min_delta=0.001)
# lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)

# 9. Huấn luyện
history = model.fit(X_train, y_train, validation_split=0.2, epochs=50, batch_size=32)


# 10. Đánh giá trên tập validation (cũng là test)
# 🎯 Đánh giá trên tập test cuối cùng
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\n✅ Test Accuracy: {test_acc:.4f}")

# 📊 Classification Report cho tập test
y_test_pred_probs = model.predict(X_test)
y_test_pred = np.argmax(y_test_pred_probs, axis=1)
y_test_true = np.argmax(y_test, axis=1)

print("\n📊 Test Classification Report:")
print(classification_report(y_test_true, y_test_pred))

print("\n🧩 Test Confusion Matrix:")
print(confusion_matrix(y_test_true, y_test_pred))


# 11. Vẽ biểu đồ học
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy over Epochs")
plt.grid(True)
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss over Epochs")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()


# 🔥 Vẽ heatmap confusion matrix
cm = confusion_matrix(y_test_true, y_test_pred)

# Lấy tên lớp từ label gốc``
label_names = df['Label'].unique()
label_names_sorted = sorted(label_names, key=lambda x: df[df['Label'] == x]['Label_encoded'].iloc[0])

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_names_sorted, yticklabels=label_names_sorted)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("🔍 Confusion Matrix - CNN + BiLSTM")
plt.tight_layout()
plt.show()
