# src/data_processing.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
import joblib
import datetime # Asegúrate de importar datetime para la ingeniería de características
from pathlib import Path

def preprocess_data_for_modeling(df: pd.DataFrame, preprocessor=None) -> pd.DataFrame:
    """
    Realiza el preprocesamiento inicial y la ingeniería de características del dataset.

    Args:
        df (pd.DataFrame): El DataFrame original o un subconjunto de él.
        preprocessor: No se usa en esta función directamente.

    Returns:
        pd.DataFrame: El DataFrame preprocesado con nuevas características.
    """
    # Renombrar columnas para consistencia y facilidad de uso
    df = df.rename(columns={'No-show': 'Absent', 'Handcap': 'Handicap'})

    # Convertir columnas de fecha a datetime
    df['ScheduledDay'] = pd.to_datetime(df['ScheduledDay'])
    df['AppointmentDay'] = pd.to_datetime(df['AppointmentDay'])

    # Extraer características de tiempo (como numéricas/ordinales)
    df['ScheduledHour'] = df['ScheduledDay'].dt.hour
    df['ScheduledDayOfWeek'] = df['ScheduledDay'].dt.dayofweek
    df['ScheduledMonth'] = df['ScheduledDay'].dt.month
    df['AppointmentDayOfWeek'] = df['AppointmentDay'].dt.dayofweek
    df['AppointmentMonth'] = df['AppointmentDay'].dt.month

    # Días de calendario entre el agendamiento y la cita.
    # Se comparan solo las fechas: AppointmentDay viene sin hora, y restar las marcas
    # completas contaba las citas del día siguiente como del mismo día.
    df['TimeDiff'] = (df['AppointmentDay'].dt.normalize() - df['ScheduledDay'].dt.normalize()).dt.days
    df['TimeDiff'] = df['TimeDiff'].apply(lambda x: x if x >= 0 else 0) # Asegurar no negativos

    # Crear una característica binaria para indicar si la cita fue el mismo día
    df['SameDayAppointment'] = (df['TimeDiff'] == 0).astype(int)

    # Eliminar columnas originales no necesarias o transformadas
    # Las columnas de ID y las fechas originales.
    df = df.drop(columns=['PatientId', 'AppointmentID', 'ScheduledDay', 'AppointmentDay'])

    return df

def split_by_patient(y: pd.Series, patients: pd.Series, n_splits: int = 5, random_state: int = 42):
    """
    Separa entrenamiento (80%) y prueba (20%) sin repetir pacientes entre ambos.

    Un paciente puede tener varias citas. Si quedan repartidas en los dos grupos,
    el modelo se evalúa con personas que ya conoce y el resultado sale optimista.

    Returns:
        tuple: posiciones de entrenamiento y posiciones de prueba.
    """
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return next(folds.split(np.zeros(len(y)), y, groups=patients))

def create_preprocessor_pipeline(df: pd.DataFrame):
    """
    Crea y ajusta un ColumnTransformer para el preprocesamiento de características.
    Este preprocesador encapsula el escalado numérico y la codificación de variables categóricas.

    Args:
        df (pd.DataFrame): El DataFrame completo (o X_train) para ajustar el preprocesador.

    Returns:
        ColumnTransformer: El preprocesador ajustado.
    """
    # Columnas categóricas que necesitan OneHotEncoding para modelos de árbol
    # Sólo Gender y Neighbourhood, ya que las variables de tiempo son manejadas de otra forma.
    categorical_cols_ohe = [
        'Gender',
        'Neighbourhood'
    ]

    # Columnas numéricas para escalar
    # Incluimos Age, TimeDiff, y las variables de tiempo extraídas (como numéricas/ordinales)
    numerical_cols = [
        'Age',
        'TimeDiff',
        'ScheduledHour',
        'ScheduledDayOfWeek',
        'ScheduledMonth',
        'AppointmentDayOfWeek',
        'AppointmentMonth'
    ]

    # Las columnas binarias (Scholarship, Hipertension, Diabetes, Alcoholism, Handicap, SMS_received, SameDayAppointment)
    # pasarán directamente gracias a `remainder='passthrough'`.

    # Asegúrate de que las columnas existan en el DataFrame antes de usarlas
    numerical_cols = [col for col in numerical_cols if col in df.columns]
    categorical_cols_ohe = [col for col in categorical_cols_ohe if col in df.columns]

    # Definir los transformadores para ColumnTransformer
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')), # Imputación para categóricas
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # Crear el ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols_ohe)
        ],
        remainder='passthrough' # Mantiene las columnas no especificadas (ej. binarias)
    )

    # Ajustar el preprocesador a los datos de entrenamiento
    preprocessor.fit(df)

    return preprocessor

def save_preprocessor(preprocessor: ColumnTransformer, filepath: Path):
    """
    Guarda el preprocesador ColumnTransformer ajustado en un archivo.
    """
    filepath.parent.mkdir(parents=True, exist_ok=True) # Asegura que el directorio exista
    joblib.dump(preprocessor, filepath)
    print(f"Preprocesador guardado en: {filepath}")

def load_preprocessor(filepath: Path) -> ColumnTransformer:
    """
    Carga un preprocesador ColumnTransformer desde un archivo.
    """
    preprocessor = joblib.load(filepath)
    print(f"Preprocesador cargado de: {filepath}")
    return preprocessor
