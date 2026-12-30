# api/main.py

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
from pathlib import Path
import joblib
import json # Importa json

# Importar funciones desde tus módulos
from src.data_processing import preprocess_data_for_modeling, load_preprocessor
from src.model_training import load_model

# --- CONFIGURACIÓN DE RUTAS ---
PREPROCESSOR_PATH = Path(__file__).parent.parent / "Models" / "column_transformer.joblib"
BEST_MODEL_INFO_PATH = Path(__file__).parent.parent / "Models" / "best_model_info.json" # Nueva ruta para la información del mejor modelo


# --- Carga Global de Recursos (al iniciar la API) ---
app = FastAPI(
    title="API de Predicción de Asistencia a Citas Médicas",
    description="Una API para predecir si un paciente asistirá o no a su cita médica.",
    version="1.0.0"
)

# Variables globales para almacenar el preprocesador y el modelo
global_preprocessor = None
global_model = None
global_model_name = "Desconocido" # Para mostrar en el health check

@app.on_event("startup")
async def load_resources():
    """
    Carga el preprocesador y el modelo al inicio de la aplicación,
    seleccionando el mejor modelo basado en la información guardada.
    """
    global global_preprocessor, global_model, global_model_name
    try:
        global_preprocessor = load_preprocessor(PREPROCESSOR_PATH)

        # Cargar la información del mejor modelo
        if not BEST_MODEL_INFO_PATH.exists():
            raise FileNotFoundError(f"El archivo de información del mejor modelo no se encontró en: {BEST_MODEL_INFO_PATH}")

        with open(BEST_MODEL_INFO_PATH, 'r') as f:
            best_model_info = json.load(f)

        # Obtener la ruta del mejor modelo desde la información cargada
        model_to_load_path = BEST_MODEL_INFO_PATH.parent / best_model_info['path']
        global_model = load_model(model_to_load_path) # Carga el modelo joblib
        global_model_name = best_model_info.get('model_name', 'Modelo Optimizado') # Obtiene el nombre si está disponible

        print(f"Recursos (preprocesador y {global_model_name}) cargados exitosamente para la API.")
    except Exception as e:
        print(f"ERROR: No se pudieron cargar los recursos necesarios. Deteniendo la aplicación. Error: {e}")
        raise RuntimeError(f"Failed to load resources: {e}")


# --- Definición del Esquema de Datos de Entrada (para la API) ---
class AppointmentInput(BaseModel):
    PatientId: float = Field(..., description="ID único del paciente.")
    AppointmentID: float = Field(..., description="ID único de la cita.")
    Gender: str = Field(..., description="Género del paciente (M/F).")
    ScheduledDay: str = Field(..., description="Fecha y hora en que la cita fue programada (YYYY-MM-DDTHH:MM:SSZ).")
    AppointmentDay: str = Field(..., description="Fecha de la cita (YYYY-MM-DDTHH:MM:SSZ).")
    Age: int = Field(..., description="Edad del paciente.")
    Neighbourhood: str = Field(..., description="Barrio donde vive el paciente.")
    Scholarship: int = Field(..., description="Indica si el paciente tiene beca (0: No, 1: Sí).")
    Hipertension: int = Field(..., description="Indica si el paciente tiene hipertensión (0: No, 1: Sí).")
    Diabetes: int = Field(..., description="Indica si el paciente tiene diabetes (0: No, 1: Sí).")
    Alcoholism: int = Field(..., description="Indica si el paciente es alcohólico (0: No, 1: Sí).")
    Handcap: int = Field(..., description="Número de discapacidades (0: ninguna, 1: una o más).")
    SMS_received: int = Field(..., description="Número de SMS recibidos (0: ninguno, 1: uno o más).")


# --- Endpoint de Salud (Health Check) ---
@app.get("/health")
async def health_check():
    if global_preprocessor is not None and global_model is not None:
        return {"status": "ok", "message": f"API is healthy and {global_model_name} resources are loaded."}
    else:
        raise HTTPException(status_code=503, detail="API is not ready: resources not loaded.")


# --- Endpoint de Predicción ---
@app.post("/predict")
async def predict_no_show(data_input: AppointmentInput):
    """
    Realiza una predicción sobre la asistencia a una cita médica.

    Recibe los datos de una cita y predice si el paciente asistirá (0) o no asistirá (1).
    """
    if global_preprocessor is None or global_model is None:
        raise HTTPException(status_code=503, detail="Modelo o preprocesador no cargados. Intente de nuevo más tarde o contacte al administrador.")

    try:
        # 1. Convertir los datos de entrada Pydantic a un DataFrame de Pandas
        input_dict = data_input.model_dump()
        # Renombrar 'Handcap' a 'Handicap' si es necesario para coincidir con la función de preprocesamiento
        if 'Handcap' in input_dict:
            input_dict['Handicap'] = input_dict.pop('Handcap')
        input_df = pd.DataFrame([input_dict])

        # 2. Realizar el preprocesamiento inicial y la ingeniería de características
        initial_processed_df = preprocess_data_for_modeling(input_df.copy(), preprocessor=None)

        # 3. Asegurarse de que el input para el ColumnTransformer tenga solo las columnas
        # que se usaron durante el entrenamiento y en el mismo orden.
        features_for_transformer = list(global_preprocessor.feature_names_in_)
        X_input_aligned = initial_processed_df[features_for_transformer]

        # 4. Aplicar el ColumnTransformer ajustado globalmente
        X_transformed_inference = global_preprocessor.transform(X_input_aligned)

        # 5. Realizar la predicción
        y_pred_proba_raw = global_model.predict_proba(X_transformed_inference)[0][1] # Probabilidad de la clase 1 (No-show)
        prediction = global_model.predict(X_transformed_inference)[0]

        # 6. Devolver el resultado
        return {
            "prediction": int(prediction), # 0: Asistió, 1: No Asistió
            "prediction_label": "No Asistió" if prediction == 1 else "Asistió",
            "probability_no_show": round(float(y_pred_proba_raw), 4) # Probabilidad de que el paciente no asista
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error interno durante la predicción: {e}")
