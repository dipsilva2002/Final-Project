import pandas as pd
import numpy as np
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib
import sklearn

# -----------------------------
# 1. Cargar dataset
# -----------------------------
df = pd.read_csv("data/processed/olist_seller_day.csv", parse_dates=["order_date"])

# División temporal train/test
split_date = "2018-01-01"
train = df[df["order_date"] < split_date].copy()
test  = df[df["order_date"] >= split_date].copy()

# -----------------------------
# 2. Definir features y target
# -----------------------------
target = "orders_count"
y_train = train[target].values
y_test  = test[target].values

drop_cols = ["seller_id", "order_date", target]
X_train = train.drop(columns=drop_cols)
X_test  = test.drop(columns=drop_cols)

# Identificar columnas numéricas y categóricas
num_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
cat_features = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

# -----------------------------
# 3. Preprocesamiento con imputación
# -----------------------------
num_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

cat_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_transformer, num_features),
        ("cat", cat_transformer, cat_features),
    ],
    remainder="drop"
)

# -----------------------------
# 4. Definir modelo Poisson
# -----------------------------
# alpha muy pequeño para baseline; puedes tunear luego
poisson = PoissonRegressor(alpha=1e-6, max_iter=2000)


model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", poisson)
])

# -----------------------------
# 5. Entrenar
# -----------------------------
model.fit(X_train, y_train)

# -----------------------------
# 6. Evaluar
# -----------------------------
pred_train = model.predict(X_train)
pred_test  = model.predict(X_test)

def metrics(y_true, y_pred, label=""):
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)  
    rmse = np.sqrt(mse)
    print(f"{label} -> MAE={mae:.4f}, RMSE={rmse:.4f}")

print("Columnas numéricas:", len(num_features), "| Categóricas:", len(cat_features))
metrics(y_train, pred_train, "Train")
metrics(y_test,  pred_test,  "Test")

# -----------------------------
# 7. Guardar modelo
# -----------------------------
joblib.dump(model, "data/processed/poisson_baseline.pkl")
print("Modelo Poisson guardado en data/processed/poisson_baseline.pkl")

