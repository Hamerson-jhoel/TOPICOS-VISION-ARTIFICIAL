# 🧠 Brain Tumor AI 2D

## Clasificación de tumores cerebrales mediante Deep Learning y Grad-CAM

**Universidad Nacional de Colombia – Sede Manizales**  
**Programa:** Ingeniería Electrónica

**Integrantes:**
- Hamerson Jhoel Piarpuezan
- Leandro Zapata Marín

## 📌 Descripción del proyecto

Este proyecto implementa un sistema de clasificación de imágenes de resonancia magnética cerebral mediante redes neuronales convolucionales, utilizando ResNet50, técnicas de interpretabilidad Grad-CAM y un atlas cerebral 3D de referencia.

## 📂 Contenido del repositorio

### 1. 💻 Aplicación interactiva

[Acceder al código de la aplicación Brain Tumor AI](./Brain_Tumor_AI_3D)

Contiene el código fuente de la aplicación desarrollada en Python y Streamlit. Permite realizar:

- Clasificación de resonancias magnéticas.
- Visualización de probabilidades por clase.
- Generación de mapas de activación Grad-CAM.
- Visualización interactiva del atlas cerebral 3D.
- Consulta de los resultados del entrenamiento.

Dentro de esta carpeta se encuentra un [README con las instrucciones de instalación y ejecución](./Brain_Tumor_AI_3D/README.md) en Visual Studio Code.

Los pesos del modelo ResNet50 están alojados en GitHub Releases y la aplicación está diseñada para descargarlos automáticamente al realizar la primera clasificación.

### 2. 🖼️ Imágenes de resonancia magnética

[Acceder a las imágenes de prueba](./Resonancias%20Magneticas-%20probar%20en%20la%20aplicacion%20de%20streamlit)

Esta carpeta contiene imágenes de resonancia magnética que pueden utilizarse para probar el funcionamiento de la aplicación.

### 3. 🧪 Entrenamiento de las redes neuronales

[Consultar cuaderno de entrenamiento](./Cuaderno_Clasificacion_MRI.ipynb)

Cuaderno de Python desarrollado en Google Colab, correspondiente al proceso de clasificación de resonancias magnéticas cerebrales. Permite consultar el desarrollo experimental, el entrenamiento y la evaluación de los modelos utilizados en el proyecto.

No es necesario ejecutar nuevamente este cuaderno para utilizar la aplicación, puesto que ResNet50 ya se encuentra entrenada.

### 4. 📊 Presentación del proyecto

[Consultar presentación en PDF](./Presentacion%20Proyecto%20HAMERSON-LEANDRO.pdf)

Contiene la presentación académica del proyecto, donde se explica:

- Planteamiento del problema y justificación.
- Objetivos.
- Conjunto de datos y preprocesamiento.
- Arquitecturas CNN y ResNet50.
- Metodología de entrenamiento.
- Resultados y comparación de modelos.
- Interpretabilidad mediante Grad-CAM.
- Conclusiones y limitaciones.

## 🚀 ¿Cómo probar el proyecto?

1. Descargar el repositorio desde la rama principal mediante **Code → Download ZIP** y descomprimirlo.
2. Abrir la carpeta `Brain_Tumor_AI_3D` en Visual Studio Code.
3. Seguir las instrucciones de su archivo `README.md`.
4. Ejecutar la aplicación.
5. Utilizar las resonancias magnéticas proporcionadas para realizar las pruebas.

No es necesario volver a entrenar las redes neuronales. Se requiere conexión a Internet para la instalación y las descargas iniciales.

---

**Nota:** Proyecto desarrollado con fines académicos y educativos. La aplicación no constituye una herramienta de diagnóstico clínico.
