# app_gui.py
import tkinter as tk
from tkinter import messagebox, filedialog
import pandas as pd
from pathlib import Path
import joblib
import json  
from datetime import datetime

# Importa las funciones de tus módulos existentes
from src.data_processing import preprocess_data_for_modeling
from src.model_training import load_model

# --- CONFIGURACIÓN DE RUTAS ---
PREPROCESSOR_PATH = Path(__file__).parent / "Models" / "column_transformer.joblib"
BEST_MODEL_INFO_PATH = Path(__file__).parent / "Models" / "best_model_info.json"

# --- Carga Global de Recursos ---
preprocessor = None
model = None

try:
    # Cargar el preprocesador
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    # Cargar la información del mejor modelo
    with open(BEST_MODEL_INFO_PATH, 'r') as f:
        best_model_info = json.load(f)

    # Cargar el mejor modelo
    model_path = BEST_MODEL_INFO_PATH.parent / best_model_info['path']
    model = load_model(model_path)
    print("Recursos cargados exitosamente.")

except FileNotFoundError as e:
    messagebox.showerror("Error de Archivos", f"No se pudieron encontrar los archivos necesarios. Asegúrate de haber ejecutado 'train_model.py'. Error: {e}")
except Exception as e:
    messagebox.showerror("Error de Carga", f"Ocurrió un error al cargar los recursos del modelo. Error: {e}")

# --- Lógica de Predicción ---
def predict_single_appointment():
    """
    Función que se ejecuta al presionar el botón de predicción manual.
    Recupera los datos de la GUI, los procesa y muestra el resultado.
    """
    if preprocessor is None or model is None:
        messagebox.showerror("Error", "El modelo no se cargó correctamente. No se puede predecir.")
        return

    try:
        # 1. Recuperar los datos de los campos de entrada de la GUI
        input_data = {
            'PatientId': float(patient_id_entry.get()),
            'AppointmentID': float(appointment_id_entry.get()),
            'Gender': gender_var.get(),
            'ScheduledDay': f"{scheduled_day_entry.get().strip()}T{scheduled_hour_entry.get().strip()}",
            'AppointmentDay': appointment_day_entry.get(),
            'Age': int(age_entry.get()),
            'Neighbourhood': neighbourhood_entry.get(),
            'Scholarship': int(scholarship_var.get()),
            'Hipertension': int(hipertension_var.get()),
            'Diabetes': int(diabetes_var.get()),
            'Alcoholism': int(alcoholism_var.get()),
            'Handcap': int(handcap_var.get()),
            'SMS_received': int(sms_var.get())
        }

        # 2. Convertir a DataFrame de Pandas
        input_df = pd.DataFrame([input_data])

        # 3. Preprocesamiento inicial y transformación
        initial_processed_df = preprocess_data_for_modeling(input_df.copy(), preprocessor=None)
        features_for_transformer = list(preprocessor.feature_names_in_)
        X_input_aligned = initial_processed_df[features_for_transformer]
        X_transformed_inference = preprocessor.transform(X_input_aligned)

        # 4. Realizar la predicción
        prediction = model.predict(X_transformed_inference)[0]
        y_pred_proba = model.predict_proba(X_transformed_inference)[0][1]

        # 5. Mostrar el resultado
        result_text = f"Predicción: {'No Asistió' if prediction == 1 else 'Asistió'}\nProbabilidad de No Asistir: {y_pred_proba:.2f}"
        result_label.config(text=result_text)

    except Exception as e:
        messagebox.showerror("Error de Predicción", f"Ocurrió un error: {e}")


def predict_multiple_appointments():
    """
    Función que se ejecuta al presionar el botón de predicción en lote.
    Pide un archivo CSV, lo procesa y guarda las predicciones en una carpeta predefinida.
    """
    if preprocessor is None or model is None:
        messagebox.showerror("Error", "El modelo no se cargó correctamente. No se puede predecir.")
        return

    # 1. Abrir el cuadro de diálogo para seleccionar el archivo de entrada
    input_file_path = filedialog.askopenfilename(
        title="Seleccionar archivo de datos",
        filetypes=[("Archivos CSV", "*.csv")]
    )

    if not input_file_path:
        return # El usuario canceló la selección

    try:
        # 2. Cargar el DataFrame desde el archivo CSV
        input_df = pd.read_csv(input_file_path)

        # 3. Preprocesar los datos y hacer predicciones
        initial_processed_df = preprocess_data_for_modeling(input_df.copy(), preprocessor=None)
        features_for_transformer = list(preprocessor.feature_names_in_)
        X_input_aligned = initial_processed_df[features_for_transformer]
        X_transformed_inference = preprocessor.transform(X_input_aligned)
        
        predictions = model.predict(X_transformed_inference)
        probabilities = model.predict_proba(X_transformed_inference)[:, 1]

        # 4. Crear un DataFrame con los resultados
        results_df = pd.DataFrame({
            'PatientId': input_df['PatientId'],
            'AppointmentID': input_df['AppointmentID'],
            'Prediccion': ['No Asistió' if p == 1 else 'Asistió' for p in predictions],
            'Probabilidad_No_Asistir': [f"{p:.2f}" for p in probabilities]
        })
        # Definir la ruta de la carpeta de salida relativa a la aplicación
        # '__file__' apunta al script, y '.parent' sube un nivel al directorio de la aplicación
        output_dir = Path(__file__).parent / "Predicciones_Guardadas"
        
        # Crear la carpeta si no existe
        output_dir.mkdir(exist_ok=True)

        # Generar un nombre de archivo único con la fecha y hora
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_filename = f"Predicciones_{timestamp}.csv"
        output_file_path = output_dir / output_filename
        
        # Guardar el archivo
        results_df.to_csv(output_file_path, index=False)
        
        messagebox.showinfo(
            "Proceso Completado", 
            f"Las predicciones han sido guardadas en:\n{output_file_path}"
        )

    except Exception as e:
        messagebox.showerror("Error en Lote", f"Ocurrió un error al procesar el archivo. Asegúrate de que las columnas coincidan con las de tu modelo. Error: {e}")


# --- Configuración de la Interfaz Gráfica con Tkinter ---
root = tk.Tk()
root.title("Predicción de Asistencia a Citas Médicas")

main_frame = tk.Frame(root, padx=20, pady=10)
main_frame.pack(expand=True, fill="both")

# --- Sección de Predicción de un solo registro ---
manual_frame = tk.LabelFrame(main_frame, text="Predicción de un solo registro", padx=10, pady=10)
manual_frame.pack(pady=10, fill="x")

# Variables de control para RadioButtons
gender_var = tk.StringVar(value="F")
scholarship_var = tk.BooleanVar(value=False)
hipertension_var = tk.BooleanVar(value=False)
diabetes_var = tk.BooleanVar(value=False)
alcoholism_var = tk.BooleanVar(value=False)
handcap_var = tk.BooleanVar(value=False)
sms_var = tk.BooleanVar(value=False)

row_counter = 0

# Fila 0: ID de Paciente
tk.Label(manual_frame, text="ID de Paciente:").grid(row=row_counter, column=0, sticky="W", pady=2)
patient_id_entry = tk.Entry(manual_frame)
patient_id_entry.grid(row=row_counter, column=1, sticky="EW", padx=5)
row_counter += 1

# Fila 1: ID de Cita
tk.Label(manual_frame, text="ID de Cita:").grid(row=row_counter, column=0, sticky="W", pady=2)
appointment_id_entry = tk.Entry(manual_frame)
appointment_id_entry.grid(row=row_counter, column=1, sticky="EW", padx=5)
row_counter += 1

# Fila 2: Género
tk.Label(manual_frame, text="Género:").grid(row=row_counter, column=0, sticky="W", pady=2)
gender_frame = tk.Frame(manual_frame)
gender_frame.grid(row=row_counter, column=1, sticky="W")
tk.Radiobutton(gender_frame, text="F", variable=gender_var, value="F").pack(side="left")
tk.Radiobutton(gender_frame, text="M", variable=gender_var, value="M").pack(side="left")
row_counter += 1

# Fila 3: Fecha programada (ScheduledDay)
tk.Label(manual_frame, text="Día programado (YYYY-MM-DD):").grid(row=row_counter, column=0, sticky="W", pady=2)
scheduled_day_entry = tk.Entry(manual_frame)
scheduled_day_entry.grid(row=row_counter, column=1, sticky="EW", padx=5)
scheduled_day_entry.insert(0, datetime.now().strftime("%Y-%m-%d"))
row_counter += 1

# Fila 4: Hora de agendamiento
tk.Label(manual_frame, text="Hora de agendamiento (HH:MM):").grid(row=row_counter, column=0, sticky="W", pady=2)
scheduled_hour_entry = tk.Entry(manual_frame)
scheduled_hour_entry.grid(row=row_counter, column=1, sticky="EW", padx=5)
scheduled_hour_entry.insert(0, datetime.now().strftime("%H:%M"))
row_counter += 1

# Fila 5: Fecha de Cita (AppointmentDay)
tk.Label(manual_frame, text="Día de la cita (YYYY-MM-DD):").grid(row=row_counter, column=0, sticky="W", pady=2)
appointment_day_entry = tk.Entry(manual_frame)
appointment_day_entry.grid(row=row_counter, column=1, sticky="EW", padx=5)
appointment_day_entry.insert(0, datetime.now().strftime("%Y-%m-%d"))
row_counter += 1

# Fila 6: Edad
tk.Label(manual_frame, text="Edad:").grid(row=row_counter, column=0, sticky="W", pady=2)
age_entry = tk.Entry(manual_frame)
age_entry.grid(row=row_counter, column=1, sticky="EW", padx=5)
row_counter += 1

# Fila 7: Barrio (Neighbourhood)
tk.Label(manual_frame, text="Barrio:").grid(row=row_counter, column=0, sticky="W", pady=2)
neighbourhood_entry = tk.Entry(manual_frame)
neighbourhood_entry.grid(row=row_counter, column=1, sticky="EW", padx=5)
row_counter += 1

# Fila 8: Beca (Scholarship)
tk.Label(manual_frame, text="Beca:").grid(row=row_counter, column=0, sticky="W", pady=2)
tk.Checkbutton(manual_frame, variable=scholarship_var).grid(row=row_counter, column=1, sticky="W")
row_counter += 1

# Fila 9: Hipertensión
tk.Label(manual_frame, text="Hipertensión:").grid(row=row_counter, column=0, sticky="W", pady=2)
tk.Checkbutton(manual_frame, variable=hipertension_var).grid(row=row_counter, column=1, sticky="W")
row_counter += 1

# Fila 10: Diabetes
tk.Label(manual_frame, text="Diabetes:").grid(row=row_counter, column=0, sticky="W", pady=2)
tk.Checkbutton(manual_frame, variable=diabetes_var).grid(row=row_counter, column=1, sticky="W")
row_counter += 1

# Fila 11: Alcoholismo
tk.Label(manual_frame, text="Alcoholismo:").grid(row=row_counter, column=0, sticky="W", pady=2)
tk.Checkbutton(manual_frame, variable=alcoholism_var).grid(row=row_counter, column=1, sticky="W")
row_counter += 1

# Fila 12: Discapacidad (Handcap)
tk.Label(manual_frame, text="Discapacidad:").grid(row=row_counter, column=0, sticky="W", pady=2)
tk.Checkbutton(manual_frame, variable=handcap_var).grid(row=row_counter, column=1, sticky="W")
row_counter += 1

# Fila 13: SMS recibido
tk.Label(manual_frame, text="SMS recibido:").grid(row=row_counter, column=0, sticky="W", pady=2)
tk.Checkbutton(manual_frame, variable=sms_var).grid(row=row_counter, column=1, sticky="W")
row_counter += 1


# Botón de Predicción
predict_button = tk.Button(manual_frame, text="Realizar Predicción", command=predict_single_appointment)
predict_button.grid(row=row_counter, columnspan=2, pady=15)
row_counter += 1

# Etiqueta para mostrar el resultado
result_label = tk.Label(manual_frame, text="Resultado de la predicción:", font=("Arial", 12))
result_label.grid(row=row_counter, columnspan=2, pady=10)

# --- Sección de Predicción en Lote ---
batch_frame = tk.LabelFrame(main_frame, text="Predicción para múltiples registros", padx=10, pady=10)
batch_frame.pack(pady=10, fill="x")

tk.Label(batch_frame, text="Selecciona un archivo CSV con tus datos y guarda los resultados.").pack()

predict_batch_button = tk.Button(batch_frame, text="Procesar Archivo CSV", command=predict_multiple_appointments)
predict_batch_button.pack(pady=10)


# Iniciar el bucle principal de la GUI
root.mainloop()
