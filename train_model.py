import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
df = pd.read_csv('data/coffee.csv')

# Pilih fitur
features = [
    'Aroma',
    'Flavor',
    'Aftertaste',
    'Acidity',
    'Body',
    'Balance'
]

# Hapus data kosong
df = df.dropna(subset=features + ['Total.Cup.Points'])

# Membuat kategori kualitas
def quality_label(score):
    if score >= 84:
        return 'High Quality'
    elif score >= 80:
        return 'Medium Quality'
    else:
        return 'Low Quality'

df['Quality'] = df['Total.Cup.Points'].apply(quality_label)

# Data training
X = df[features]
y = df['Quality']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Normalisasi data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model KNN
model = KNeighborsClassifier(n_neighbors=5)

# Training model
model.fit(X_train, y_train)

# Prediksi
pred = model.predict(X_test)

# Akurasi
accuracy = accuracy_score(y_test, pred)

print(f'Akurasi Model: {accuracy * 100:.2f}%')

# Simpan model
joblib.dump(model, 'knn_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print('Model berhasil disimpan!')