import pandas as pd
from pathlib import Path

BASE = Path("data/raw/olist")

files = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "geo": "olist_geolocation_dataset.csv",
    "cat_tr": "product_category_name_translation.csv",
}

dfs = {k: pd.read_csv(BASE / v) for k, v in files.items()}

for name, df in dfs.items():
    print(f"{name:12s} -> shape={df.shape}")

orders = dfs["orders"].copy()
for col in ["order_purchase_timestamp", "order_approved_at",
            "order_delivered_customer_date", "order_delivered_carrier_date"]:
    if col in orders.columns:
        orders[col] = pd.to_datetime(orders[col], errors="coerce")

print("\nRango de compra:",
      orders["order_purchase_timestamp"].min(),
      "->", orders["order_purchase_timestamp"].max())
