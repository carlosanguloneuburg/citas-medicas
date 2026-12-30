# src/model_training.py

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
import joblib
from pathlib import Path
from collections import Counter

def train_random_forest_model(X_train, y_train, model_params: dict = None):
    """
    Entrena un modelo RandomForestClassifier.

    Args:
        X_train (pd.DataFrame o np.array): Características de entrenamiento.
        y_train (pd.Series o np.array): Variable objetivo de entrenamiento.
        model_params (dict, optional): Diccionario de hiperparámetros para RandomForestClassifier.
                                       Ej: {'n_estimators': 100, 'max_depth': 10, 'random_state': 42}.
                                       Si es None, usa parámetros por defecto con random_state=42.

    Returns:
        RandomForestClassifier: El modelo RandomForestClassifier entrenado.
    """
    if model_params is None:
        model_params = {'random_state': 42}

    rf_model = RandomForestClassifier(**model_params)
    rf_model.fit(X_train, y_train)
    print("Modelo RandomForestClassifier entrenado exitosamente.")
    return rf_model

def tune_random_forest_hyperparameters(X_train, y_train, param_grid: dict = None, scoring: str = 'roc_auc', cv=5, n_jobs: int = -1):
    """
    Realiza una búsqueda de hiperparámetros con GridSearchCV para un modelo RandomForestClassifier.

    Args:
        X_train (pd.DataFrame o np.array): Características de entrenamiento.
        y_train (pd.Series o np.array): Variable objetivo de entrenamiento.
        param_grid (dict, optional): Diccionario de parámetros a probar.
                                      Si es None, usa una cuadrícula predefinida.
        scoring (str): Métrica de scoring para GridSearchCV (ej., 'roc_auc', 'accuracy', 'f1').
        cv (int o lista): Número de folds, o lista de divisiones ya hechas (por ejemplo, por paciente).
        n_jobs (int): Número de trabajos paralelos a ejecutar. -1 usa todos los procesadores.

    Returns:
        tuple: el mejor RandomForestClassifier y su puntaje de validación cruzada.
    """
    if param_grid is None:
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
            'bootstrap': [True]
        }

    rf = RandomForestClassifier(random_state=42, class_weight='balanced')

    print(f"\nIniciando búsqueda de hiperparámetros para RandomForestClassifier con scoring='{scoring}'...")
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid,
                               scoring=scoring, cv=cv, n_jobs=n_jobs, verbose=1)

    grid_search.fit(X_train, y_train)

    print(f"Búsqueda de hiperparámetros completada.")
    print(f"Mejores parámetros encontrados: {grid_search.best_params_}")
    print(f"Mejor score de validación cruzada ({scoring}): {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_, grid_search.best_score_


def train_xgboost_model(X_train, y_train, model_params: dict = None):
    """
    Entrena un modelo XGBClassifier.

    Args:
        X_train (pd.DataFrame o np.array): Características de entrenamiento.
        y_train (pd.Series o np.array): Variable objetivo de entrenamiento.
        model_params (dict, optional): Diccionario de hiperparámetros para XGBClassifier.
                                       Ej: {'n_estimators': 200, 'learning_rate': 0.1, 'random_state': 42}.
                                       Si es None, usa parámetros por defecto con random_state=42.

    Returns:
        XGBClassifier: El modelo XGBClassifier entrenado.
    """
    if model_params is None:
        model_params = {'random_state': 42, 'eval_metric': 'logloss'} # Se quitó use_label_encoder por un warning

    xgb_model = XGBClassifier(**model_params)
    xgb_model.fit(X_train, y_train)
    print("Modelo XGBClassifier entrenado exitosamente.")
    return xgb_model

def tune_xgboost_hyperparameters(X_train, y_train, param_grid: dict = None, scoring: str = 'roc_auc', cv=5, n_jobs: int = -1):
    """
    Realiza una búsqueda de hiperparámetros con GridSearchCV para un modelo XGBClassifier.

    Args:
        X_train (pd.DataFrame o np.array): Características de entrenamiento.
        y_train (pd.Series o np.array): Variable objetivo de entrenamiento.
        param_grid (dict, optional): Diccionario de parámetros a probar.
                                      Si es None, usa una cuadrícula predefinida.
        scoring (str): Métrica de scoring para GridSearchCV (ej., 'roc_auc', 'accuracy', 'f1').
        cv (int o lista): Número de folds, o lista de divisiones ya hechas (por ejemplo, por paciente).
        n_jobs (int): Número de trabajos paralelos a ejecutar. -1 usa todos los procesadores.

    Returns:
        tuple: el mejor XGBClassifier y su puntaje de validación cruzada.
    """
    if param_grid is None:
        param_grid = {
            'n_estimators': [100, 200, 500],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.7, 0.8, 1.0],
            'colsample_bytree': [0.7, 0.8, 1.0]
        }

    # Calcular scale_pos_weight para el balance de clases
    counter = Counter(y_train)
    neg, pos = counter[0], counter[1]
    scale_pos_weight_value = neg / pos if pos > 0 else 1

    # Definición del modelo base para GridSearchCV
    # Se quitó use_label_encoder por un warning
    xgb = XGBClassifier(
        objective='binary:logistic',
        eval_metric='auc',
        random_state=42,
        scale_pos_weight=scale_pos_weight_value
    )

    print(f"\nIniciando búsqueda de hiperparámetros para XGBClassifier con scoring='{scoring}'...")
    grid_search = GridSearchCV(estimator=xgb, param_grid=param_grid,
                               scoring=scoring, cv=cv, n_jobs=n_jobs, verbose=1)

    grid_search.fit(X_train, y_train)

    print(f"Búsqueda de hiperparámetros completada.")
    print(f"Mejores parámetros encontrados: {grid_search.best_params_}")
    print(f"Mejor score de validación cruzada ({scoring}): {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_, grid_search.best_score_


def save_model(model, filepath: Path):
    """
    Guarda un modelo de scikit-learn (o XGBoost) entrenado en un archivo.
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, filepath)
    print(f"Modelo guardado en: {filepath}")

def load_model(filepath: Path):
    """
    Carga un modelo de scikit-learn (o XGBoost) desde un archivo.
    """
    model = joblib.load(filepath)
    print(f"Modelo cargado de: {filepath}")
    return model
