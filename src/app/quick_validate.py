import pandas as pd
import numpy as np
import joblib
from pathlib import Path

MODEL_PATH = Path("data/processed/poisson_baseline.pkl")
DATA_PATH  = Path("data/processed/olist_seller_day.csv")

# Seller ID de prueba
SELLER_ID = "0015a82c2db000af6aaaf3ae2ecb0532"

# Cargar datos y modelo
df = pd.read_csv(DATA_PATH, parse_dates=["order_date"])
model = joblib.load(MODEL_PATH)

# Filtrar por seller
df_seller = df[df["seller_id"] == SELLER_ID].sort_values("order_date").copy()

if df_seller.empty:
    print(f"No hay filas para seller_id={SELLER_ID}")
    exit(0)

print("Primeras 5 fechas para este seller:")
print(df_seller["order_date"].head())

# Seleccionamos 3 fechas de ejemplo
dates = df_seller["order_date"].tolist()
samples = [dates[0], dates[len(dates)//2], dates[-1]]

drop_cols = ["seller_id","order_date","orders_count"]
feature_cols = [c for c in df.columns if c not in drop_cols]

for d in samples:
    row = df_seller[df_seller["order_date"] == d]
    if row.empty:
        print(f"Sin fila para {d}")
        continue
    X = row[feature_cols]
    y_true = int(row["orders_count"].iloc[0])
    y_pred = float(model.predict(X)[0])
    print(f"\nFecha: {d.date()}  |  Real: {y_true}  |  Pred: {y_pred:.2f}")
    low = max(0.0, y_pred - 1.96*np.sqrt(y_pred))
    high = y_pred + 1.96*np.sqrt(y_pred)
    print(f"IC 95% Poisson aprox: [{low:.0f}, {high:.0f}]")
