# Detección de Incendios Forestales en Imágenes Satelitales (Deep Learning)

**Autor:** Diego Alvarez Román  
**Materia:** Aprendizaje Profundo · **Docente:** Dra. Lorena Díaz  
**Fecha:** Diciembre 2026  

Proyecto final de clasificación binaria de imágenes satelitales RGB (`wildfire` vs. `nowildfire`) comparando cuatro arquitecturas de aprendizaje profundo: **MLP sin convoluciones**, **CNN personalizada desde cero**, **Transfer Learning (ResNet50)** y **Fine-Tuning en dos fases (EfficientNetB0)**, incluyendo auditoría de integridad/fuga de datos, ablaciones de hiperparámetros (*Batch Size* y *Learning Rate*) y análisis de distribución de probabilidades por clase.

---

## 1. Conjunto de Datos y Auditoría

* **Dataset:** *Wildfire Prediction Dataset (Satellite Images)* — Abdelghani Aaba (Kaggle)  
  **Enlace de descarga:** https://www.kaggle.com/datasets/abdelghaniaaba/wildfire-prediction-dataset
* **Auditoría técnica (`clean_manifest.csv`):**
  * **42,850** imágenes JPEG RGB originales (`350 × 350` px) escaneadas con `LOAD_TRUNCATED_IMAGES = False`.
  * **2** archivos corruptos/truncados eliminados y **34** duplicados exactos (MD5) depurados sin fuga hacia prueba (`0` traslapes `train–test` y `valid–test`).
  * **Total limpio:** **42,814 imágenes** — `train`: 30,220 (70.58%), `valid`: 6,295 (14.70%), `test`: 6,299 (14.71%); balance 53.04% `wildfire` / 46.96% `nowildfire`.

---

## 2. Resultados Finales en Prueba (`test`, n = 6,299)

| Modelo | Parám. totales | Entrenables | Accuracy | Balanced Acc | Precision | Recall (`wf`) | F1-Score | F1-Macro | ROC-AUC | FN | FP | Entren. (min) | Inferencia (ms/img, T4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. MLP (Baseline, 64×64)** | 3,180,161 | 3,179,393 | 90.38% | 89.88% | 88.69% | 94.65% | 91.57% | 90.18% | 0.9680 | 186 | 420 | 1.31* | 0.330 |
| **1. CNN desde cero** | 423,265 | 422,049 | 97.24% | 97.32% | 98.42% | 96.55% | 97.48% | 97.21% | 0.9934 | 120 | 54 | 17.58 | 0.615 |
| **2. ResNet50 (Transfer)** | 23,850,497 | 262,529 | 98.49% | 98.54% | 99.19% | 98.07% | 98.63% | 98.48% | 0.9987 | 67 | 28 | 15.40 | 2.945 |
| **3. EfficientNetB0 (FineTune)** | 4,214,052 | 1,647,585 | **98.67%** | **98.71%** | **99.25%** | **98.33%** | **98.79%** | **98.65%** | **0.9989** | **58** | **26** | **13.46** | 2.042 |

*\*Las tres CNN se entrenaron en GPU NVIDIA L4; el MLP, las ablaciones de hiperparámetros y la evaluación unificada de inferencia se ejecutaron en NVIDIA T4 High-RAM.*

### Hallazgos clave
* **Valor de las convoluciones 2D:** Con **7.51× más parámetros** que la CNN desde cero, el MLP pierde **6.86 puntos porcentuales** en exactitud y comete **3.48× más errores** (606 vs. 174). Frente al MLP, **EfficientNetB0** reduce los errores totales en **86.1%** (606 → 84).
* **Efecto del *Batch Size* (`128 → 512` en MLP):** Aceleró el entrenamiento (`0.55 min` vs. `1.31 min`), pero provocó fuerte inestabilidad inicial en validación (`45.10%` en época 1), peor óptimo (`89.32%` vs. `90.20%`) y sobreajuste temprano detenido por `EarlyStopping` en época 8.
* **Efecto del *Learning Rate* (`1e-5 → 1e-3` en Fine-Tuning de EfficientNetB0):** Mantener `lr = 1e-3` al descongelar las últimas 30 capas desplomó la pérdida de entrenamiento (`0.116 → 0.040`) pero indujo sobreajuste y oscilaciones tras la época 8 (`val_loss` rebotó a `0.081`), confirmando por qué el ajuste fino requiere `lr = 1e-5` (brecha train–valid nula: `0.0829` vs. `0.0826`).
* **Calibración de probabilidades:** EfficientNetB0 concentra sus predicciones correctas en los extremos (`nowildfire` mediana `0.0001`; `wildfire` mediana `0.9984`), mientras el MLP produce distribuciones mucho más dispersas (`0.0488` y `0.9061`). Los errores residuales corresponden principalmente a zonas visualmente ambiguas en RGB (puentes, tramas urbanas y parcelas agrícolas).

---

## 3. Estructura del Repositorio

* `Detección_de_Incendios_Forestales_en_Imágenes_Satelitales.ipynb`: Cuaderno completo con EDA, auditoría MD5, entrenamiento, ablaciones y evaluación unificada.
* `Deteccion_de_Incendios_Forestales_Entrega_Final.pptx`: Presentación final del proyecto.
* `resultados_finales_comparativa.csv` y `resultados_distribucion_probabilidades.csv`: Tablas finales de métricas y calibración por clase.
* Gráficas finales (`final_01_*.png` a `final_06_*.png`): Curvas de aprendizaje, ablaciones, matrices de confusión, curvas ROC, distribución de probabilidades y errores residuales.

*(Los pesos `.keras` y las imágenes crudas del dataset no se incluyen por tamaño; el cuaderno descarga el dataset automáticamente vía `kagglehub` y regenera todos los modelos.)*

---

## 4. Instrucciones para Reproducir

1. Abrir `Detección_de_Incendios_Forestales_en_Imágenes_Satelitales.ipynb` en **Google Colab**.
2. Seleccionar aceleración por hardware: **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU (L4 o T4 con RAM alta)**.
3. Ejecutar las celdas en orden secuencial. La celda inicial instala `kagglehub`, habilita precisión mixta (`mixed_float16`) y descarga automáticamente el dataset de Kaggle.
4. Al finalizar, los resultados, tablas CSV, gráficas y checkpoints `.keras` se guardan en `/content/resultados_wildfire` y se empaquetan en un archivo `.zip`.

---

## 5. Declaración de Recursos y Herramientas de IA Generativa

* **Recursos de cómputo y software:** Google Colab Pro (GPU NVIDIA L4 de 24 GB VRAM y NVIDIA T4 High-RAM de 16 GB VRAM), TensorFlow/Keras (`keras.applications` con pesos preentrenados en ImageNet para ResNet50 y EfficientNetB0), `scikit-learn`, `pandas`, `NumPy`, `Pillow`, `matplotlib`, `seaborn` y `kagglehub`.
* **Uso de herramientas de IA generativa:** Se utilizó **Google Gemini** como asistente técnico para apoyar en la optimización del *pipeline* `tf.data` con `mixed_float16`, estructurar código de visualización y evaluación, revisar la redacción técnica del cuaderno/presentación y profundizar en conceptos teóricos (escalado compuesto en EfficientNet, congelamiento de capas *BatchNormalization* y auditoría de fuga de datos). El diseño experimental, la ejecución en Colab, la verificación de métricas, el análisis crítico de errores y la defensa oral fueron realizados y validados íntegramente por el autor.
