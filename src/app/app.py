import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="Olist Poisson Forecast", page_icon="🛒", layout="centered")

MODEL_PATH = Path("data/processed/poisson_baseline.pkl")
DATA_PATH  = Path("data/processed/olist_seller_day.csv")

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["order_date"])
    return df

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    return model

def main():
    st.title("🛒 Predicción de pedidos diarios (Poisson) — Olist")
    st.caption("Baseline con PoissonRegressor. Datos a nivel vendedor×día.")

    # Cargar
    df = load_data()
    model = load_model()

    st.sidebar.header("Modo de uso")
    mode = st.sidebar.radio(
        "Selecciona un modo",
        ("Validación con datos reales", "Entrada manual (simulación)")
    )

    drop_cols = ["seller_id","order_date","orders_count"]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    if mode == "Validación con datos reales":
        st.subheader("🔎 Predicción vs Real (fila del dataset)")
        # Selección de seller y fecha existentes
        seller_ids = df["seller_id"].unique()
        seller_id = st.selectbox("seller_id", options=seller_ids, index=0)

        df_seller = df[df["seller_id"] == seller_id].sort_values("order_date")
        dates = df_seller["order_date"].dt.date.unique()
        if len(dates) == 0:
            st.warning("No hay fechas para este seller.")
            return
        sel_date = st.selectbox("Fecha", options=dates, index=len(dates)//2)

        row = df_seller[df_seller["order_date"].dt.date == sel_date]
        if row.empty:
            st.warning("No se encontró la fila seleccionada.")
            return

        X = row[feature_cols].copy()
        y_true = row["orders_count"].iloc[0]
        y_pred = float(model.predict(X)[0])

        st.write("**Características (resumen):**")
        show_cols = ["seller_state","seller_city","top_category","pay_type_mode","season",
                     "total_items","sum_price","sum_freight","review_mean","y_lag1","y_lag7","ma7","ma14"]
        show_cols = [c for c in show_cols if c in X.columns]
        st.dataframe(X[show_cols].reset_index(drop=True))

        st.metric("Predicción (λ̂)", f"{y_pred:.2f}")
        st.metric("Valor real", f"{y_true:.0f}")
        st.caption("λ̂ es el conteo esperado de pedidos para ese vendedor y día.")

    else:
        st.subheader("🧪 Simulación de entrada manual")
        st.caption("Rellena los campos. Los vacíos usarán valores típicos (mediana/moda).")

        # Defaults a partir del dataset
        med = df[feature_cols].select_dtypes(include=[np.number]).median()
        mode = df[["seller_city","seller_state","top_category","pay_type_mode","season"]].mode().iloc[0]

        # Widgets básicos (categóricas)
        seller_state = st.selectbox("seller_state", sorted(df["seller_state"].dropna().unique()), index=0)
        seller_city  = st.selectbox("seller_city",  sorted(df["seller_city"].dropna().unique())[:500], index=0)  # limitar lista
        top_category = st.selectbox("top_category", ["(dejar en blanco)"] + sorted(df["top_category"].dropna().unique().tolist()))
        pay_type_mode = st.selectbox("pay_type_mode", sorted(df["pay_type_mode"].dropna().unique()))
        season = st.selectbox("season", sorted(df["season"].dropna().unique()))

        col1, col2, col3 = st.columns(3)
        with col1:
            dow = st.number_input("dow (0=Lun..6=Dom)", min_value=0, max_value=6, value=int(df["dow"].median()))
            month = st.number_input("month (1..12)", min_value=1, max_value=12, value=int(df["month"].median()))
            is_weekend = st.selectbox("is_weekend", [0,1], index=0)
        with col2:
            is_month_start = st.selectbox("is_month_start", [0,1], index=0)
            is_month_end   = st.selectbox("is_month_end",   [0,1], index=0)
            n_categories   = st.number_input("n_categories", min_value=0, value=int(df["n_categories"].median()))
        with col3:
            installments_mean = st.number_input("installments_mean", min_value=0.0, value=float(med.get("installments_mean", 1.0)))
            review_mean       = st.number_input("review_mean", min_value=0.0, value=float(med.get("review_mean", 4.0)))
            review_count      = st.number_input("review_count", min_value=0.0, value=float(med.get("review_count", 1.0)))

        st.markdown("**Montos y logística**")
        col4, col5 = st.columns(2)
        with col4:
            total_items   = st.number_input("total_items", min_value=0.0, value=float(med.get("total_items", 1.0)))
            sum_price     = st.number_input("sum_price", min_value=0.0, value=float(med.get("sum_price", 100.0)))
            mean_price    = st.number_input("mean_price", min_value=0.0, value=float(med.get("mean_price", 100.0)))
        with col5:
            sum_freight   = st.number_input("sum_freight", min_value=0.0, value=float(med.get("sum_freight", 20.0)))
            mean_freight  = st.number_input("mean_freight", min_value=0.0, value=float(med.get("mean_freight", 20.0)))
            pay_value_sum = st.number_input("pay_value_sum", min_value=0.0, value=float(med.get("pay_value_sum", 100.0)))

        st.markdown("**Lags / Medias móviles**")
        col6, col7 = st.columns(2)
        with col6:
            y_lag1 = st.number_input("y_lag1", min_value=0.0, value=float(med.get("y_lag1", 1.0)))
            y_lag7 = st.number_input("y_lag7", min_value=0.0, value=float(med.get("y_lag7", 1.0)))
        with col7:
            ma7    = st.number_input("ma7", min_value=0.0, value=float(med.get("ma7", 1.0)))
            ma14   = st.number_input("ma14", min_value=0.0, value=float(med.get("ma14", 1.0)))

        st.markdown("**Tiempos logísticos (promedios)**")
        col8, col9 = st.columns(2)
        with col8:
            approval_time_mean = st.number_input("approval_time_mean (hrs)", min_value=0.0, value=float(med.get("approval_time_mean", 24.0)))
        with col9:
            delivery_time_mean = st.number_input("delivery_time_mean (días)", min_value=0.0, value=float(med.get("delivery_time_mean", 10.0)))

        # Crear fila de entrada con todas las columnas que espera el modelo
        input_dict = {
            "seller_state": seller_state,
            "seller_city": seller_city,
            "top_category": None if top_category == "(dejar en blanco)" else top_category,
            "pay_type_mode": pay_type_mode,
            "season": season,
            "dow": int(dow),
            "month": int(month),
            "is_weekend": int(is_weekend),
            "is_month_start": int(is_month_start),
            "is_month_end": int(is_month_end),
            "n_categories": float(n_categories),
            "installments_mean": float(installments_mean),
            "review_mean": float(review_mean),
            "review_count": float(review_count),
            "total_items": float(total_items),
            "sum_price": float(sum_price),
            "mean_price": float(mean_price),
            "sum_freight": float(sum_freight),
            "mean_freight": float(mean_freight),
            "pay_value_sum": float(pay_value_sum),
            "y_lag1": float(y_lag1),
            "y_lag7": float(y_lag7),
            "ma7": float(ma7),
            "ma14": float(ma14),
            "approval_time_mean": float(approval_time_mean),
            "delivery_time_mean": float(delivery_time_mean),
        }

        # Asegurar que las columnas de entrada coincidan con feature_cols
        for col in feature_cols:
            if col not in input_dict:
                # si falta, usa mediana/moda del dataset
                if col in df.columns and df[col].dtype.kind in "biufc":
                    input_dict[col] = float(df[col].median())
                else:
                    input_dict[col] = df[col].mode().iloc[0] if col in df.columns else None

        X_manual = pd.DataFrame([input_dict], columns=feature_cols)

        if st.button("Predecir"):
            y_pred = float(model.predict(X_manual)[0])
            st.success(f"Conteo esperado (λ̂) ≈ **{y_pred:.2f}** pedidos")

            st.caption("Nota: El modelo realiza imputación interna y one-hot encoding para las categóricas.")

    st.divider()
    st.caption("© Proyecto final ML — Olist Poisson Forecast")

if __name__ == "__main__":
    main()
