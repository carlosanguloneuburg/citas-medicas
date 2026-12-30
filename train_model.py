# train_model.py

import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from collections import Counter
import json

# Importa funciones desde tus módulos
from src.data_processing import preprocess_data_for_modeling, create_preprocessor_pipeline, save_preprocessor, split_by_patient
from src.model_training import (
    train_random_forest_model, train_xgboost_model,
    tune_random_forest_hyperparameters, tune_xgboost_hyperparameters,
    save_model
)
from src.model_evaluation import evaluate_classification_model, plot_feature_importances, roc_auc_score

# --- CONFIGURACIÓN DE RUTAS ---
DATA_PATH = Path(__file__).parent / "Data" / "dataset.csv"
PREPROCESSOR_PATH = Path(__file__).parent / "Models" / "column_transformer.joblib"
OPTIMIZED_RF_MODEL_PATH = Path(__file__).parent / "Models" / "optimized_random_forest_model.joblib"
OPTIMIZED_XGB_MODEL_PATH = Path(__file__).parent / "Models" / "optimized_xgboost_model.joblib"
BEST_MODEL_INFO_PATH = Path(__file__).parent / "Models" / "best_model_info.json"

# Asegurarse de que la carpeta 'Models' exista dentro del directorio del proyecto
(Path(__file__).parent / "Models").mkdir(parents=True, exist_ok=True)

# --- 1. Carga del Dataset ---
data = pd.read_csv(DATA_PATH, sep=',')
print("Dataset cargado. Forma:", data.shape)

# --- 2. Preprocesamiento Inicial y Creación de Características ---
data_initial_processed = preprocess_data_for_modeling(data.copy(), preprocessor=None)
print("Datos con preprocesamiento inicial (características de tiempo incluidas). Forma:", data_initial_processed.shape)

# --- 3. Separar X e y (variable objetivo) ---
# Convertir 'Absent' de 'Yes'/'No' a 1/0
# Asumimos que 'Yes' significa No-show (1) y 'No' significa Asistió (0)
data_initial_processed['Absent'] = data_initial_processed['Absent'].map({'Yes': 1, 'No': 0})
print("Columna 'Absent' codificada numéricamente.")

X = data_initial_processed.drop(columns=['Absent'])
y = data_initial_processed['Absent']

# --- 4. División del dataset en entrenamiento y prueba, sin repetir pacientes ---
patients = data['PatientId']
train_idx, test_idx = split_by_patient(y, patients)
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# La validación cruzada también separa pacientes
cv_folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
    X_train, y_train, groups=patients.iloc[train_idx]
))
print(f"X_train forma: {X_train.shape}, y_train forma: {y_train.shape}")
print(f"X_test forma: {X_test.shape}, y_test forma: {y_test.shape}")

# --- 5. Crear y Ajustar el ColumnTransformer ---
final_preprocessor = create_preprocessor_pipeline(X_train)
print("\nPreprocesador final (ColumnTransformer) creado y ajustado.")

# --- 6. Transformar los datos de entrenamiento y prueba ---
X_train_transformed = final_preprocessor.transform(X_train)
X_test_transformed = final_preprocessor.transform(X_test)

# Obtener los nombres de las características después del preprocesamiento
feature_names_after_preprocessing = final_preprocessor.get_feature_names_out()

print(f"X_train transformado forma: {X_train_transformed.shape}")
print(f"X_test transformado forma: {X_test_transformed.shape}")

# --- 7. Guardar el preprocesador ajustado ---
save_preprocessor(final_preprocessor, PREPROCESSOR_PATH)

# --- ENTRENAMIENTO Y OPTIMIZACIÓN DE MODELOS ---
best_model_performance = {} # Diccionario para almacenar el rendimiento de los mejores modelos

# --- Búsqueda de Hiperparámetros para Random Forest ---
print("\n--- Procesando Random Forest ---")
param_grid_rf = {
    'n_estimators': [150, 250],
    'max_depth': [8, 15],
    'min_samples_split': [2, 4],
    'min_samples_leaf': [1, 2]
}
best_rf_model, cv_auc_rf = tune_random_forest_hyperparameters(
    X_train_transformed,
    y_train,
    param_grid=param_grid_rf,
    scoring='roc_auc',
    cv=cv_folds,
    n_jobs=-1
)
save_model(best_rf_model, OPTIMIZED_RF_MODEL_PATH)

# Evaluación y visualización
y_pred_proba_optimized_rf = best_rf_model.predict_proba(X_test_transformed)
y_pred_optimized_rf = best_rf_model.predict(X_test_transformed)
evaluate_classification_model(y_test, y_pred_optimized_rf, y_pred_proba_optimized_rf, model_name="Random Forest Optimizado")

# Obtener y guardar la métrica ROC-AUC para Random Forest
roc_auc_rf = roc_auc_score(y_test, y_pred_proba_optimized_rf[:, 1])
best_model_performance['random_forest'] = {
    'path': OPTIMIZED_RF_MODEL_PATH.name,
    'cv_roc_auc': cv_auc_rf,
    'roc_auc': roc_auc_rf,
    'model_name': 'Random Forest'
}


# --- Búsqueda de Hiperparámetros para XGBoost ---
print("\n--- Procesando XGBoost ---")
param_grid_xgb = {
    'n_estimators': [150, 300],
    'max_depth': [3, 6],
    'learning_rate': [0.05, 0.15],
    'subsample': [0.7, 0.9],
    'colsample_bytree': [0.7, 0.9]
}
best_xgb_model, cv_auc_xgb = tune_xgboost_hyperparameters(
    X_train_transformed,
    y_train,
    param_grid=param_grid_xgb,
    scoring='roc_auc',
    cv=cv_folds,
    n_jobs=-1
)
save_model(best_xgb_model, OPTIMIZED_XGB_MODEL_PATH)

# Evaluación y visualización
y_pred_proba_optimized_xgb = best_xgb_model.predict_proba(X_test_transformed)
y_pred_optimized_xgb = best_xgb_model.predict(X_test_transformed)
evaluate_classification_model(y_test, y_pred_optimized_xgb, y_pred_proba_optimized_xgb, model_name="XGBoost Optimizado")

# Obtener y guardar la métrica ROC-AUC para XGBoost
roc_auc_xgb = roc_auc_score(y_test, y_pred_proba_optimized_xgb[:, 1])
best_model_performance['xgboost'] = {
    'path': OPTIMIZED_XGB_MODEL_PATH.name,
    'cv_roc_auc': cv_auc_xgb,
    'roc_auc': roc_auc_xgb,
    'model_name': 'XGBoost'
}

# --- Seleccionar y guardar la información del mejor modelo ---
# Se elige con la validación cruzada. Los datos de prueba solo se usan para informar el resultado.
if best_model_performance['random_forest']['cv_roc_auc'] >= best_model_performance['xgboost']['cv_roc_auc']:
    chosen_model_info = best_model_performance['random_forest']
else:
    chosen_model_info = best_model_performance['xgboost']

# Guardar la información del mejor modelo en un archivo JSON
with open(BEST_MODEL_INFO_PATH, 'w') as f:
    json.dump(chosen_model_info, f, indent=4)

print(f"\nInformación del mejor modelo ({chosen_model_info['model_name']} con AUC-ROC: {chosen_model_info['roc_auc']:.4f}) guardada en: {BEST_MODEL_INFO_PATH}")

print("\n--- Flujo de entrenamiento completo para modelos de árbol ---")
print("Los modelos quedaron guardados en 'Models/'.")
