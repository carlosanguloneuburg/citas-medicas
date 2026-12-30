# Predicción de inasistencia a citas médicas

Modelo de clasificación que estima la probabilidad de que un paciente falte a su cita. Se puede usar desde una API o desde una aplicación de escritorio, con una cita o con un archivo completo.

**Herramientas:** Python, pandas, scikit-learn, XGBoost, FastAPI y Tkinter.

## Resultados

Medidos en 22.421 citas de pacientes que el modelo nunca vio, donde faltó el 20,5%:

| Método | Inasistencias detectadas (recall) | Alertas correctas (precisión) | Citas marcadas | AUC |
|---|---|---|---|---|
| Marcar toda cita que no sea del mismo día | 92,3% | 29,0% | 65,2% | no aplica |
| RandomForest | 81,9% | 31,2% | 53,8% | 0,735 |
| **XGBoost (elegido)** | **78,1%** | **32,0%** | **50,1%** | **0,737** |

Detecta cerca de 8 de cada 10 inasistencias, pero solo 1 de cada 3 alertas es correcta. Sirve para priorizar recordatorios, no para cancelar ni reasignar horas. Frente a la regla simple, marca menos citas a cambio de detectar menos inasistencias.

### ¿Funciona igual para todos?

No. La mayor diferencia es por edad:

| Edad | Inasistencias detectadas | Alertas correctas | Citas marcadas |
|---|---|---|---|
| 0 a 17 | 84,7% | 32,6% | 56,2% |
| 18 a 39 | 89,4% | 34,7% | 60,2% |
| 40 a 59 | 76,3% | 30,4% | 49,3% |
| 60 o más | 45,0% | 25,5% | 28,1% |

En personas de 60 años o más se le escapa más de la mitad de las inasistencias, así que no conviene usarlo como único criterio con ellas. Por sexo casi no hay diferencia (78,4% en mujeres y 77,5% en hombres). También detecta más entre quienes reciben beca (87,9%) que entre quienes no (76,8%), y entre barrios va de 53,7% a 95,2%.

## Cómo funciona

1. **Preparación:** 110.527 citas. Se calculan los días de espera, la hora de agendamiento y el día de la semana.
2. **Separación por paciente:** 80% para entrenar y 20% para probar, sin que ningún paciente aparezca en ambos. La validación cruzada también los separa.
3. **Transformación:** escalado de variables numéricas y codificación de sexo y barrio, ajustados solo con los datos de entrenamiento.
4. **Desbalance:** pesos por clase en ambos modelos.
5. **Ajuste y selección:** búsqueda en grilla con validación cruzada de 5 particiones. Se elige el modelo con mayor AUC en esa validación (XGBoost 0,739 y RandomForest 0,736), y los datos de prueba solo se usan para informar el resultado.

## Cómo ejecutarlo

Con Python 3.12. En Mac, XGBoost necesita además `brew install libomp`.

```bash
pip install -r requirements.txt
```

El modelo ya viene entrenado, así que puedes abrir la aplicación o la API:

```bash
python app_gui.py
uvicorn Api.main:app
```

La documentación de la API queda en `http://127.0.0.1:8000/docs`.

Para volver a entrenar, descarga [los datos de Kaggle](https://www.kaggle.com/datasets/joniarroba/noshowappointments), guárdalos como `Data/dataset.csv` y ejecuta `python train_model.py`. Con `python evaluar_grupos.py` se repite la medición por sexo, edad, beca y barrio.

## Limitaciones

- **Precisión:** 2 de cada 3 alertas son falsas. El umbral se debe ajustar según el costo de un recordatorio y el de una hora perdida.
- **Diferencias entre grupos:** detecta mucho menos en personas de 60 años o más. Está medido, no corregido.
- **Alcance:** son seis semanas de 2016 en una sola ciudad de Brasil. No se puede asumir que funcione igual en otro lugar.

## Origen y créditos

Datos públicos: [Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments), de JoniHoppen, con licencia [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.es). Son citas de Vitória, Brasil, entre el 29 de abril y el 8 de junio de 2016. No se incluyen en este repositorio.

Este repositorio se comparte con la misma licencia.

## Uso de IA

Me apoyé en herramientas de IA para depurar el código. También usé Claude Code para corregir el cálculo de los días de espera, la carga del modelo y la separación por paciente, volver a medir los resultados y redactar esta documentación.

## Autor

Carlos Angulo Neuburg · [LinkedIn](https://www.linkedin.com/in/carlosanguloneuburg)
