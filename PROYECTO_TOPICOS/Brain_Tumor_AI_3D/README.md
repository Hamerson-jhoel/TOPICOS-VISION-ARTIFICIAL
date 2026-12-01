# 🧠 Brain Tumor AI 2D

Aplicación interactiva para la clasificación de tumores cerebrales mediante ResNet50, Grad-CAM y visualización de un atlas cerebral 3D de referencia.

## 1. Requisitos previos

- Python 3.11 (recomendado).
- Visual Studio Code.
- Conexión a Internet durante la instalación y primera ejecución.

## 2. Descargar el proyecto

1. Ingresar al repositorio de GitHub.
2. Seleccionar **Code → Download ZIP**.
3. Descomprimir el archivo descargado.
4. Abrir Visual Studio Code.
5. Seleccionar **File → Open Folder**.
6. Abrir la siguiente carpeta del proyecto:

   `PROYECTO_TOPICOS/Brain_Tumor_AI_3D`

## 3. Instalar las dependencias

Abrir una terminal en Visual Studio Code mediante **Terminal → New Terminal**.

Asegurarse de estar dentro de la carpeta `Brain_Tumor_AI_3D` y ejecutar el siguiente comando:

```bash
python -m pip install -r requirements.txt
```

Este comando instalará automáticamente todas las librerías necesarias para el funcionamiento de la aplicación, incluyendo PyTorch, Streamlit y las herramientas de procesamiento y visualización de imágenes.

Esperar hasta que finalice la instalación antes de continuar.

## 4. Ejecutar la aplicación

En la misma terminal de Visual Studio Code, ejecutar:

```bash
python -m streamlit run app.py
```

Streamlit iniciará un servidor local y abrirá automáticamente la aplicación en el navegador.

Si el navegador no se abre automáticamente, copiar y abrir la dirección local que aparece en la terminal.

**Importante:** la terminal debe permanecer abierta y el código debe estar en ejecución mientras se utiliza la aplicación.

## 5. Primera clasificación y descarga automática de ResNet50

El modelo ResNet50 ya se encuentra entrenado y sus pesos están almacenados en GitHub Releases, versión v1.0.

Una vez abierta la aplicación en el navegador, seguir estos pasos:

1. Ingresar a la pestaña **Clasificación 2D**.
2. Cargar una imagen de resonancia magnética en formato JPG, JPEG o PNG.
3. La aplicación comprobará automáticamente si los pesos de ResNet50 existen en la carpeta `models/`.
4. Si el archivo no existe, la aplicación iniciará su descarga automática desde GitHub Releases.
5. Se mostrará una barra de progreso durante la descarga del modelo, cuyo tamaño es de aproximadamente 90 MB.
6. Se verificará la integridad del archivo descargado mediante SHA-256.
7. El modelo se almacenará automáticamente en:

   `models/modelo_resnet50.pth`

8. Una vez descargado y cargado el modelo, se realizará la clasificación de la resonancia magnética, se generará el mapa Grad-CAM y se actualizará la referencia cerebral 3D.

**No es necesario descargar manualmente el modelo ni volver a entrenar ResNet50.**

La descarga automática se realiza al cargar la primera imagen de resonancia magnética, no durante la instalación de las dependencias ni al iniciar Streamlit.

La primera clasificación puede tardar más dependiendo de la velocidad de conexión a Internet.

### 5.1. Descarga manual del modelo (opcional)

En caso de que falle la descarga automática, los pesos del modelo entrenado se pueden descargar directamente desde el siguiente enlace:

[Descargar modelo ResNet50 entrenado (90 MB)](https://github.com/Hamerson-jhoel/TOPICOS-VISION-ARTIFICIAL/releases/download/v1.0/modelo_resnet50.pth)

Una vez descargado, colocar el archivo `modelo_resnet50.pth` dentro de la carpeta `models/`.

La estructura de la carpeta deberá quedar de la siguiente manera:

```text
Brain_Tumor_AI_3D/
│
├── models/
│   ├── config.json
│   └── modelo_resnet50.pth
│
├── results/
├── app.py
├── brain_3d.py
├── requirements.txt
└── README.md
```

Posteriormente, volver a ejecutar la aplicación:

```bash
python -m streamlit run app.py
```

Este procedimiento es únicamente una alternativa en caso de que falle la descarga automática.

## 6. Visualización del atlas cerebral 3D

El atlas cerebral de referencia también requiere conexión a Internet durante su descarga inicial.

Una vez disponible, el atlas permitirá visualizar de manera interactiva una referencia anatómica cerebral vinculada con la clasificación 2D y la región dominante del mapa Grad-CAM.

## 7. Ejecuciones posteriores

Una vez descargado el modelo ResNet50, sus pesos permanecerán almacenados localmente en el computador.

Para volver a utilizar la aplicación, únicamente será necesario abrir la carpeta del proyecto en Visual Studio Code y ejecutar:

```bash
python -m streamlit run app.py
```

No será necesario volver a instalar las dependencias si se conserva el mismo entorno de Python, ni descargar nuevamente el modelo si se conserva el archivo de pesos.

## 8. Detener la aplicación

Para finalizar la ejecución, presionar:

`Ctrl + C`

En la terminal de Visual Studio Code.

## 9. Consideraciones importantes

- No se requiere una GPU dedicada.
- No se requiere Google Colab.
- No se requiere volver a entrenar ResNet50.
- La descarga de los pesos del modelo es automática.
- Se requiere Internet para la descarga inicial del modelo y del atlas cerebral.
- La metodología, arquitectura, entrenamiento, resultados y conclusiones se encuentran detallados en la presentación adjunta al repositorio.

---

**Nota:** Esta aplicación es un prototipo académico desarrollado con fines educativos y de investigación. No constituye una herramienta de diagnóstico clínico.

