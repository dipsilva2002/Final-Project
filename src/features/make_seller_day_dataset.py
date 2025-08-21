import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from pathlib import Path

DB_PATH = "data/olist.db"
OUT_CSV = Path("data/processed/olist_seller_day.csv")

engine = create_engine(f"sqlite:///{DB_PATH}", echo=False)

# -------------------------------
# 1) Cargar tablas necesarias
# -------------------------------
orders = pd.read_sql("SELECT * FROM olist_orders", engine)
order_items = pd.read_sql("SELECT * FROM olist_order_items", engine)
sellers = pd.read_sql("SELECT * FROM olist_sellers", engine)
payments = pd.read_sql("SELECT * FROM olist_order_payments", engine)
products = pd.read_sql("SELECT * FROM olist_products", engine)
reviews = pd.read_sql("SELECT * FROM olist_order_reviews", engine)

# Convertir fechas de orders
date_cols = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]
for c in date_cols:
    if c in orders.columns:
        orders[c] = pd.to_datetime(orders[c], errors="coerce")

# -------------------------------
# 2) Elegimos el nivel: seller × day
#    Para eso, unimos order_items (tiene seller_id) con orders (fechas)
# -------------------------------
oi = order_items.merge(
    orders[["order_id", "order_purchase_timestamp", "order_status"]],
    on="order_id",
    how="left"
)

# Nos quedamos con fecha de compra (día)
oi["order_date"] = oi["order_purchase_timestamp"].dt.date
oi["order_date"] = pd.to_datetime(oi["order_date"])

# Filtramos órdenes canceladas si deseas (opcional)
# oi = oi[oi["order_status"].isin(["delivered", "shipped", "invoiced", "processing", "approved"])]

# -------------------------------
# 3) Agregaciones base por seller × day (target y métricas de valor)
# -------------------------------
grp = oi.groupby(["seller_id", "order_date"])

# Target (conteo de pedidos únicos por seller×day)
orders_count = grp["order_id"].nunique().rename("orders_count")

# Métricas de ítems/precios
total_items = grp["order_item_id"].count().rename("total_items")
sum_price = grp["price"].sum().rename("sum_price")
mean_price = grp["price"].mean().rename("mean_price")
sum_freight = grp["freight_value"].sum().rename("sum_freight")
mean_freight = grp["freight_value"].mean().rename("mean_freight")

base_df = pd.concat(
    [orders_count, total_items, sum_price, mean_price, sum_freight, mean_freight],
    axis=1
).reset_index()

# -------------------------------
# 4) Categóricas del seller (ciudad/estado)
# -------------------------------
seller_info = sellers[["seller_id", "seller_city", "seller_state"]].drop_duplicates()
base_df = base_df.merge(seller_info, on="seller_id", how="left")

# -------------------------------
# 5) Variables de tiempo (día de la semana, mes, fin de semana, etc.)
# -------------------------------
base_df["dow"] = base_df["order_date"].dt.dayofweek          # 0=Lunes ... 6=Domingo
base_df["month"] = base_df["order_date"].dt.month
base_df["is_weekend"] = (base_df["dow"].isin([5, 6])).astype(int)
base_df["is_month_start"] = base_df["order_date"].dt.is_month_start.astype(int)
base_df["is_month_end"] = base_df["order_date"].dt.is_month_end.astype(int)
# Estación simple (H. Sur aproximado con meses de Brasil)
base_df["season"] = pd.cut(
    base_df["month"],
    bins=[0,3,6,9,12],
    labels=["summer","autumn","winter","spring"],
    include_lowest=True
)

# -------------------------------
# 6) Variables de producto (categoría) por seller×day
#    Tomamos la categoría más frecuente (modo) y nº de categorías distintas
# -------------------------------
oi_prod = oi.merge(products[["product_id", "product_category_name"]], on="product_id", how="left")
grp_prod = oi_prod.groupby(["seller_id", "order_date"])

# Categoría más frecuente (modo)
def mode_or_nan(x):
    m = x.mode(dropna=True)
    return m.iloc[0] if len(m) else np.nan

top_category = grp_prod["product_category_name"].apply(mode_or_nan).rename("top_category")
n_categories = grp_prod["product_category_name"].nunique().rename("n_categories")

prod_feats = pd.concat([top_category, n_categories], axis=1).reset_index()
base_df = base_df.merge(prod_feats, on=["seller_id", "order_date"], how="left")

# -------------------------------
# 7) Pagos: sumar y promediar por seller×day
# -------------------------------
pay = payments.merge(orders[["order_id", "order_purchase_timestamp"]], on="order_id", how="left")
pay["order_date"] = pd.to_datetime(pay["order_purchase_timestamp"].dt.date)

pay_seller = oi[["order_id","seller_id","order_date"]].drop_duplicates()
pay = pay.merge(pay_seller, on=["order_id","order_date"], how="inner")

grp_pay = pay.groupby(["seller_id","order_date"])
pay_value_sum = grp_pay["payment_value"].sum().rename("pay_value_sum")
installments_mean = grp_pay["payment_installments"].mean().rename("installments_mean")

# Tipo de pago más usado (modo)
pay_type_mode = grp_pay["payment_type"].apply(mode_or_nan).rename("pay_type_mode")

pay_feats = pd.concat([pay_value_sum, installments_mean, pay_type_mode], axis=1).reset_index()
base_df = base_df.merge(pay_feats, on=["seller_id", "order_date"], how="left")

# -------------------------------
# 8) Reseñas (promedio por seller×day)
# -------------------------------
rev = reviews.merge(orders[["order_id", "order_purchase_timestamp"]], on="order_id", how="left")
rev["order_date"] = pd.to_datetime(rev["order_purchase_timestamp"].dt.date)

rev = rev.merge(pay_seller, on=["order_id","order_date"], how="inner")
grp_rev = rev.groupby(["seller_id","order_date"])
review_mean = grp_rev["review_score"].mean().rename("review_mean")
review_count = grp_rev["review_score"].count().rename("review_count")

rev_feats = pd.concat([review_mean, review_count], axis=1).reset_index()
base_df = base_df.merge(rev_feats, on=["seller_id","order_date"], how="left")

# -------------------------------
# 9) Tiempos logísticos (aprobación y entrega) promedio por seller×day
# -------------------------------
tmp = orders[[
    "order_id","order_purchase_timestamp","order_approved_at",
    "order_delivered_customer_date"
]].copy()

# join con seller/date
tmp = tmp.merge(pay_seller, on="order_id", how="inner")

# diferencias de tiempos
tmp["approval_time_hours"] = (
    (pd.to_datetime(tmp["order_approved_at"]) - pd.to_datetime(tmp["order_purchase_timestamp"]))
    .dt.total_seconds() / 3600
)

tmp["delivery_time_days"] = (
    (pd.to_datetime(tmp["order_delivered_customer_date"]) - pd.to_datetime(tmp["order_purchase_timestamp"]))
    .dt.total_seconds() / (3600*24)
)

grp_time = tmp.groupby(["seller_id","order_date"])
approval_time_mean = grp_time["approval_time_hours"].mean().rename("approval_time_mean")
delivery_time_mean = grp_time["delivery_time_days"].mean().rename("delivery_time_mean")

time_feats = pd.concat([approval_time_mean, delivery_time_mean], axis=1).reset_index()
base_df = base_df.merge(time_feats, on=["seller_id","order_date"], how="left")

# -------------------------------
# 10) Lags y medias móviles del target (para ≥20 features)
# -------------------------------
base_df = base_df.sort_values(["seller_id","order_date"]).reset_index(drop=True)

def add_lags_ma(df, col="orders_count"):
    df = df.copy()
    df["y_lag1"] = df.groupby("seller_id")[col].shift(1)
    df["y_lag7"] = df.groupby("seller_id")[col].shift(7)
    df["ma7"] = df.groupby("seller_id")[col].rolling(7, min_periods=1).mean().reset_index(level=0, drop=True)
    df["ma14"] = df.groupby("seller_id")[col].rolling(14, min_periods=1).mean().reset_index(level=0, drop=True)
    return df

base_df = add_lags_ma(base_df, "orders_count")

# -------------------------------
# 11) Limpieza final y selección de columnas
# -------------------------------
# Asegurar tipos
for c in ["sum_price","mean_price","sum_freight","mean_freight","pay_value_sum",
          "installments_mean","review_mean","approval_time_mean","delivery_time_mean"]:
    if c in base_df.columns:
        base_df[c] = pd.to_numeric(base_df[c], errors="coerce")

# Orden de columnas
cols = [
    "seller_id","order_date",
    # target
    "orders_count",
    # numéricas de items/pago/logística
    "total_items","sum_price","mean_price","sum_freight","mean_freight",
    "pay_value_sum","installments_mean",
    "review_mean","review_count",
    "approval_time_mean","delivery_time_mean",
    # categóricas
    "seller_city","seller_state","top_category","pay_type_mode","season",
    # temporales
    "dow","month","is_weekend","is_month_start","is_month_end",
    # lags
    "y_lag1","y_lag7","ma7","ma14",
    # diversidad
    "n_categories"
]
cols = [c for c in cols if c in base_df.columns]
base_df = base_df[cols].copy()

# Guardar CSV procesado
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
base_df.to_csv(OUT_CSV, index=False)
print(f"✅ Dataset guardado: {OUT_CSV} | filas={base_df.shape[0]}, cols={base_df.shape[1]}")

# También podemos crear una vista en SQLite (opcional)
with engine.begin() as con:
    base_df.to_sql("olist_seller_day", con, if_exists="replace", index=False)
    print("✅ Tabla 'olist_seller_day' creada en SQLite.")
