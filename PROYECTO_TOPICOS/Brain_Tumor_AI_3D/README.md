# 🧠 Brain Tumor AI 2D

Aplicación interactiva para la clasificación de tumores cerebrales mediante ResNet50, Grad-CAM y visualización de un atlas cerebral 3D de referencia.

## 1. Requisitos previos

- Python 3.11 (recomendado).
- Visual Studio Code.
- Conexión a Internet para la primera ejecución.

## 2. Descargar el proyecto

Descargar el repositorio desde GitHub mediante:

**Code → Download ZIP**

Descomprimir el archivo y abrir en Visual Studio Code la carpeta:

`PROYECTO_TOPICOS/Brain_Tumor_AI_3D`

## 3. Instalar las dependencias

Abrir una terminal en Visual Studio Code y ejecutar:

```bash
python -m pip install -r requirements.txt
```

Esperar hasta que finalice la instalación.

## 4. Ejecutar la aplicación

Una vez instaladas las dependencias, ejecutar el siguiente comando en la terminal de Visual Studio Code:

```bash
python -m streamlit run app.py
```

Streamlit iniciará un servidor local y abrirá automáticamente la aplicación en el navegador.

Si el navegador no se abre automáticamente, copiar y abrir la dirección local que aparece en la terminal.

**Importante:** la terminal debe permanecer abierta y el código debe estar en ejecución para poder utilizar la aplicación.

Para detener la aplicación, presionar `Ctrl + C` en la terminal.


## 5. Descarga automática del modelo ResNet50

No es necesario descargar manualmente los pesos del modelo ni realizar un nuevo entrenamiento.

Al clasificar la primera imagen, la aplicación descargará automáticamente el modelo entrenado (aproximadamente 90 MB) desde GitHub Releases.

- Versión: v1.0.
- Archivo: modelo_resnet50.pth.
- Verificación de integridad: SHA-256.
- Carpeta de almacenamiento: models/.

[Enlace del modelo entrenado](https://github.com/Hamerson-jhoel/TOPICOS-VISION-ARTIFICIAL/releases/download/v1.0/modelo_resnet50.pth)

El modelo quedará almacenado localmente, por lo que no será necesario descargarlo nuevamente en las siguientes ejecuciones.

El atlas cerebral también requiere conexión a Internet durante su descarga inicial.

## 6. Consideraciones

- No se requiere GPU.
- No se requiere Google Colab.
- No se requiere volver a entrenar ResNet50.
- Se admiten imágenes de resonancia magnética en formato JPG, JPEG y PNG.
- La aplicación es un prototipo académico y no constituye una herramienta de diagnóstico clínico.

La metodología, arquitectura y resultados del proyecto se encuentran detallados en la presentación adjunta al repositorio.

