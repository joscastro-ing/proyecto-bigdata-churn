"""Utilidades compartidas del proyecto Churn (modelos y validación de entradas)."""
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

# LightGBM avisa por nombres de columnas al recibir matrices de NumPy; el orden de columnas es fijo.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

COLS_NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
COLS_BIN_NUM = ["SeniorCitizen"]
COLS_CAT = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
            "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
            "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
VARIABLES = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService", "MultipleLines",
             "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
             "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
             "MonthlyCharges", "TotalCharges"]


class BoostingConES(ClassifierMixin, BaseEstimator):
    """Gradient boosting con early stopping dentro del entrenamiento recibido.

    1. Separa `frac_val` (estratificado) del entrenamiento recibido como validación interna.
    2. Ajusta el modelo con early stopping (logloss) para elegir el número de árboles.
    3. Si `refit_completo`, reentrena preprocesamiento y modelo con todo el entrenamiento recibido.
    Nunca usa datos externos al `fit`, por lo que es seguro dentro de la validación cruzada.
    """

    def __init__(self, algoritmo="lightgbm", params=None, frac_val=0.15, max_iter=2000,
                 paciencia=50, random_state=42, n_jobs=-1, refit_completo=True):
        self.algoritmo = algoritmo
        self.params = params
        self.frac_val = frac_val
        self.max_iter = max_iter
        self.paciencia = paciencia
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.refit_completo = refit_completo

    # ---------- piezas internas ----------
    def _preprocesador(self):
        if self.algoritmo == "catboost":
            return None  # CatBoost recibe las categorías como texto
        return ColumnTransformer([
            ("num", "passthrough", COLS_NUM + COLS_BIN_NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), COLS_CAT),
        ])

    def _modelo(self, n_arboles, early_stopping):
        p = dict(self.params or {})
        if self.algoritmo == "xgboost":
            from xgboost import XGBClassifier
            extra = {"early_stopping_rounds": self.paciencia} if early_stopping else {}
            return XGBClassifier(n_estimators=n_arboles, tree_method="hist", eval_metric="logloss",
                                 random_state=self.random_state, n_jobs=self.n_jobs, verbosity=0, **extra, **p)
        if self.algoritmo == "lightgbm":
            from lightgbm import LGBMClassifier
            return LGBMClassifier(n_estimators=n_arboles, random_state=self.random_state,
                                  n_jobs=self.n_jobs, verbose=-1, **p)
        if self.algoritmo == "catboost":
            from catboost import CatBoostClassifier
            extra = {"od_type": "Iter", "od_wait": self.paciencia} if early_stopping else {}
            return CatBoostClassifier(iterations=n_arboles, loss_function="Logloss", random_seed=self.random_state,
                                      thread_count=self.n_jobs, verbose=0, allow_writing_files=False,
                                      cat_features=COLS_CAT, **extra, **p)
        raise ValueError(f"Algoritmo no soportado: {self.algoritmo}")

    def _transformar(self, prep, X):
        X = pd.DataFrame(X)[VARIABLES]
        if prep is None:
            X = X.copy()
            X[COLS_CAT] = X[COLS_CAT].astype(str)
            return X
        return prep.transform(X)

    def _ajustar(self, X, y, n_arboles, X_val=None, y_val=None):
        prep = self._preprocesador()
        if prep is not None:
            prep = clone(prep).fit(pd.DataFrame(X)[VARIABLES])
        Xt = self._transformar(prep, X)
        es = X_val is not None
        modelo = self._modelo(n_arboles, early_stopping=es)
        if not es:
            modelo.fit(Xt, y)
        else:
            Xv = self._transformar(prep, X_val)
            if self.algoritmo == "xgboost":
                modelo.fit(Xt, y, eval_set=[(Xv, y_val)], verbose=False)
            elif self.algoritmo == "lightgbm":
                import lightgbm as lgb
                modelo.fit(Xt, y, eval_set=[(Xv, y_val)], eval_metric="binary_logloss",
                           callbacks=[lgb.early_stopping(self.paciencia, verbose=False)])
            else:
                modelo.fit(Xt, y, eval_set=(Xv, y_val), use_best_model=True)
        return prep, modelo

    @staticmethod
    def _mejor_iteracion(modelo, algoritmo):
        if algoritmo == "xgboost":
            return int(modelo.best_iteration) + 1
        if algoritmo == "lightgbm":
            return int(modelo.best_iteration_ or modelo.n_estimators)
        return int(modelo.get_best_iteration()) + 1

    # ---------- API de scikit-learn ----------
    def fit(self, X, y):
        X = pd.DataFrame(X).reset_index(drop=True)
        y = np.asarray(y).astype(int)
        Xa, Xv, ya, yv = train_test_split(X, y, test_size=self.frac_val, stratify=y,
                                          random_state=self.random_state)
        prep, modelo = self._ajustar(Xa, ya, self.max_iter, Xv, yv)
        self.best_iteration_ = max(1, self._mejor_iteracion(modelo, self.algoritmo))
        if self.refit_completo:
            prep, modelo = self._ajustar(X, y, self.best_iteration_)
        self.prep_, self.modelo_ = prep, modelo
        self.classes_ = np.array([0, 1])
        self.feature_names_in_ = np.array(VARIABLES, dtype=object)
        return self

    def predict_proba(self, X):
        return self.modelo_.predict_proba(self._transformar(self.prep_, X))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def transformar(self, X):
        """Datos en el espacio que ve el modelo (útil para SHAP)."""
        return self._transformar(self.prep_, X)

    def nombres_transformados(self):
        if self.prep_ is None:
            return list(VARIABLES)
        return [n.split("__", 1)[1] for n in self.prep_.get_feature_names_out()]


# ---------------- Validación de entradas (usada por la app) ----------------
CATEGORIAS = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": [0, 1],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": ["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"],
}
RANGOS = {"tenure": (0, 120), "MonthlyCharges": (0.0, 500.0), "TotalCharges": (0.0, 60000.0)}


def validar_entrada(df):
    """Valida tipos, rangos y categorías. Devuelve (datos_limpios, errores, filas_validas).
    Las filas con errores se excluyen y se informan con su número de fila (base 1)."""
    errores = []
    df = pd.DataFrame(df).copy()
    faltantes = [c for c in VARIABLES if c not in df.columns]
    if faltantes:
        return None, [f"Faltan columnas obligatorias: {faltantes}"], np.zeros(len(df), dtype=bool)
    valido = np.ones(len(df), dtype=bool)
    for c in COLS_NUM:
        bruto = df[c].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})
        num = pd.to_numeric(bruto, errors="coerce")
        if c == "TotalCharges":  # mismo tratamiento que en la Fase 2: vacío con tenure = 0 -> 0
            ten = pd.to_numeric(df["tenure"], errors="coerce")
            num = num.where(~(num.isna() & ten.eq(0)), 0.0)
        lo, hi = RANGOS[c]
        malo = num.isna() | (num < lo) | (num > hi)
        for i in np.flatnonzero(malo.to_numpy()):
            errores.append(f"Fila {i + 1}: {c} debe ser numérico entre {lo} y {hi} (valor: {df[c].iloc[i]!r})")
        valido &= ~malo.to_numpy()
        df[c] = num
    sc = pd.to_numeric(df["SeniorCitizen"].astype(str).str.strip().replace({"Yes": "1", "No": "0"}), errors="coerce")
    malo = ~sc.isin([0, 1])
    for i in np.flatnonzero(malo.to_numpy()):
        errores.append(f"Fila {i + 1}: SeniorCitizen debe ser 0 o 1 (valor: {df['SeniorCitizen'].iloc[i]!r})")
    valido &= ~malo.to_numpy()
    df["SeniorCitizen"] = sc
    for c in COLS_CAT:
        df[c] = df[c].astype(str).str.strip()
        malo = ~df[c].isin(CATEGORIAS[c])
        for i in np.flatnonzero(malo.to_numpy()):
            errores.append(f"Fila {i + 1}: {c}={df[c].iloc[i]!r} no es una categoría válida {CATEGORIAS[c]}")
        valido &= ~malo.to_numpy()
    limpio = df.loc[valido].copy()
    if len(limpio):
        limpio["SeniorCitizen"] = limpio["SeniorCitizen"].astype(int)
        limpio["tenure"] = limpio["tenure"].astype(int)
    return limpio, errores, valido


def puntuar(artefacto, datos):
    """Probabilidad calibrada, clasificación con el umbral del artefacto y prioridad (1 = mayor riesgo)."""
    prob = artefacto["modelo"].predict_proba(datos[VARIABLES])[:, 1]
    salida = datos.copy()
    salida["prob_abandono"] = prob
    salida["clasificacion"] = np.where(prob >= artefacto["umbral"], "Riesgo de abandono", "Permanece")
    salida["prioridad"] = salida["prob_abandono"].rank(ascending=False, method="first").astype(int)
    return salida.sort_values("prioridad")


# ---------------- Explicación individual (usada por la app) ----------------
def _espacio_modelo(explicativo, datos):
    """Devuelve (matriz transformada, nombres, estimador final) para cualquier finalista del proyecto."""
    if hasattr(explicativo, "transformar"):  # BoostingConES
        return explicativo.transformar(datos), explicativo.nombres_transformados(), explicativo.modelo_
    prep = explicativo.named_steps["prep"]
    z = prep.transform(datos[VARIABLES])
    nombres = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    return np.asarray(z, dtype=float), nombres, explicativo.named_steps["modelo"]


def explicar(artefacto, datos, top=10):
    """Contribuciones por variable (log-odds) para las filas de `datos`, agregando las columnas one-hot
    en su variable original. Devuelve un DataFrame (filas = clientes, columnas = variables)."""
    import shap
    z, nombres, est = _espacio_modelo(artefacto["explicativo"], datos)
    if hasattr(est, "coef_"):
        ref = np.asarray(_espacio_modelo(artefacto["explicativo"], artefacto["fondo"])[0], dtype=float).mean(0)
        valores = (np.asarray(z, dtype=float) - ref) * est.coef_.ravel()
    else:
        e = shap.TreeExplainer(est)(z)
        valores = e.values[:, :, 1] if e.values.ndim == 3 else e.values
    contrib = pd.DataFrame(valores, columns=nombres, index=datos.index)
    original = [next((v for v in VARIABLES if n == v or n.startswith(v + "_")), n) for n in nombres]
    return contrib.T.groupby(original).sum().T
