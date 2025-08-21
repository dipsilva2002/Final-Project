import pandas as pd
from pathlib import Path
from sqlalchemy import create_engine

BASE = Path("data/raw/olist")
DB_PATH = "data/olist.db"
engine = create_engine(f"sqlite:///{DB_PATH}", echo=False)

files = {
    "olist_orders": "olist_orders_dataset.csv",
    "olist_order_items": "olist_order_items_dataset.csv",
    "olist_products": "olist_products_dataset.csv",
    "olist_sellers": "olist_sellers_dataset.csv",
    "olist_order_payments": "olist_order_payments_dataset.csv",
    "olist_order_reviews": "olist_order_reviews_dataset.csv",
    "olist_customers": "olist_customers_dataset.csv",
    "olist_geolocation": "olist_geolocation_dataset.csv",
    "product_category_name_translation": "product_category_name_translation.csv",
}

for table, fname in files.items():
    df = pd.read_csv(BASE / fname)
    df.to_sql(table, engine, if_exists="replace", index=False)
    print(f"Cargada tabla {table} ({df.shape[0]} filas) en {DB_PATH}")
