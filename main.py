import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import timedelta
import joblib
import plotly.express as px
import shap
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

print("--- Memulai Proses Data Mining ---")

# 1. Load Data
df_customers = pd.read_csv('olist_customers_dataset.csv')
df_orders = pd.read_csv('olist_orders_dataset.csv')
df_items = pd.read_csv('olist_order_items_dataset.csv')
df_payments = pd.read_csv('olist_order_payments_dataset.csv')
df_products = pd.read_csv('olist_products_dataset.csv')

# 2. Merge Data
df = pd.merge(df_orders, df_customers, on='customer_id', how='inner')
df = pd.merge(df, df_items, on='order_id', how='inner')
df = pd.merge(df, df_payments, on='order_id', how='inner')
df = pd.merge(df, df_products, on='product_id', how='inner')

# 3. Clean Datetime (Perbaikan Indentasi Loop)
datetime_cols = ['order_purchase_timestamp', 'order_approved_at', 
                 'order_delivered_carrier_date', 'order_delivered_customer_date', 
                 'order_estimated_delivery_date']

for col in datetime_cols:
    df[col] = pd.to_datetime(df[col])

print("Cek Missing Values:\n", df.isnull().sum())

# 4. Feature Engineering
df['order_month'] = df['order_purchase_timestamp'].dt.to_period('M').astype(str)
snapshot_date = df['order_purchase_timestamp'].max() + timedelta(days=1)

# 5. Analisis RFM
rfm = df.groupby('customer_unique_id').agg({
    'order_purchase_timestamp': lambda x: (snapshot_date - x.max()).days,
    'order_id': 'nunique',
    'price': 'sum'
})

rfm.columns = ['Recency', 'Frequency', 'Monetary']

# Labeling Churn (Target)
rfm['Churn'] = rfm['Recency'].apply(lambda x: 1 if x > 90 else 0)

# 6. Preprocessing untuk Model
X = rfm[['Frequency', 'Monetary']] 
y = rfm['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 7. Training XGBoost
print("Sedang melatih model XGBoost...")
model = XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)

# 8. Evaluasi
y_pred = model.predict(X_test)
print("\n--- Laporan Klasifikasi ---")
print(classification_report(y_test, y_pred))

# 9. SHAP (Dibatasi 100 sampel supaya cepat)
print("Menghitung SHAP Values (Sabar ya)...")
explainer = shap.TreeExplainer(model)
X_test_small = X_test.head(100) # Ambil 100 saja
shap_values = explainer.shap_values(X_test_small)
print("SHAP Berhasil dihitung.")

# --- BAGIAN VISUALISASI (DIMATIKAN BIAR GAK STUCK) ---
# Jika ingin melihat gambar, jalankan satu-satu atau simpan ke file.
# fig.show() -> Diganti jadi print status saja
print("Visualisasi siap, file model akan segera dibuat...")

# 10. SAVE MODEL (Langkah paling krusial buat app.py)
joblib.dump(model, 'churn_model.pkl')

print("\n" + "="*40)
print("BERHASIL! File 'churn_model.pkl' telah dibuat.")
print("Sekarang lo bisa jalankan: python -m streamlit run app.py")
print("="*40)

