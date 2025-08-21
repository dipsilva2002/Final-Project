import pandas as pd

df = pd.read_csv("data/processed/olist_seller_day.csv", parse_dates=["order_date"])

print("Shape:", df.shape)
print("\nColumnas:\n", df.columns.tolist())
print("\nPrimeras filas:\n", df.head())

# Chequeo del target
print("\nTarget stats (orders_count):")
print(df["orders_count"].describe())

# Cuántas categóricas claves tenemos con no-nulos
cats = ["seller_city","seller_state","top_category","pay_type_mode","season"]
for c in cats:
    if c in df.columns:
        print(f"{c}: n_unique={df[c].nunique()}  na%={(df[c].isna().mean()*100):.2f}%")
