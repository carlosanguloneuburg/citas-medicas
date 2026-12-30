# src/model_evaluation.py

import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score, confusion_matrix, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_classification_model(y_true, y_pred, y_pred_proba=None, model_name: str = "Modelo"):
    """
    Evalúa un modelo de clasificación e imprime métricas clave y la matriz de confusión.

    Args:
        y_true (array-like): Etiquetas reales.
        y_pred (array-like): Predicciones del modelo.
        y_pred_proba (array-like, optional): Probabilidades predichas por el modelo (para AUC-ROC).
                                            Debe ser el array de probabilidades para la clase positiva.
        model_name (str): Nombre del modelo para los mensajes de salida.
    """
    print(f"\n--- Resultados de {model_name} ---")
    print("Reporte de Clasificación:\n", classification_report(y_true, y_pred))
    print("Precisión (Accuracy):", accuracy_score(y_true, y_pred))

    if y_pred_proba is not None and y_pred_proba.ndim == 2 and y_pred_proba.shape[1] == 2:
        roc_auc = roc_auc_score(y_true, y_pred_proba[:, 1])
        print("AUC-ROC:", roc_auc)
    elif y_pred_proba is not None:
        print("Advertencia: y_pred_proba no tiene el formato esperado (array 2D con 2 columnas) para calcular AUC-ROC.")


    # Matriz de Confusión (para EDA/reporte, no para la API)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=['Asistió', 'No Asistió'], yticklabels=['Asistió', 'No Asistió'])
    plt.xlabel('Predicho')
    plt.ylabel('Real')
    plt.title(f'Matriz de Confusión ({model_name})')
    plt.show()

def plot_feature_importances(model, feature_names: list, model_name: str = "Model"):
    """
    Plots the feature importances of a tree-based model (e.g., RandomForest, XGBoost).

    Args:
        model: Trained tree-based model with a .feature_importances_ attribute.
        feature_names (list): List of feature names corresponding to the model's input.
        model_name (str): Name of the model for the plot title.
    """
    if not hasattr(model, 'feature_importances_'):
        print(f"Advertencia: {model_name} no tiene el atributo feature_importances_.")
        return

    importances = model.feature_importances_

    # Create a DataFrame for organizing the information
    feature_importances = pd.DataFrame({'Feature': feature_names, 'Importance': importances})

    # Sort by importance
    feature_importances = feature_importances.sort_values(by='Importance', ascending=False)

    # Visualization
    plt.figure(figsize=(10, 7))
    sns.barplot(x='Importance', y='Feature', data=feature_importances.head(20), palette='viridis', hue='Feature', legend=False) # Cambios para quitar warning
    plt.title(f'Top 20 Importancias de Características - {model_name}')
    plt.xlabel('Importancia')
    plt.ylabel('Característica')
    plt.tight_layout()
    plt.show()

    print(f"\nTop 10 Importancias de Características para {model_name}:")
    print(feature_importances.head(10).to_string(index=False))
