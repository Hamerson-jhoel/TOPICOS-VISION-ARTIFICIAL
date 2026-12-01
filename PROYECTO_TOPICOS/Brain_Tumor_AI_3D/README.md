# Brain Tumor AI 3D — atlas anatómico fsaverage5

Esta versión conserva la clasificación ResNet50, Grad-CAM y las métricas de la versión anterior, y reemplaza las superficies cerebrales artificiales por **superficies piales anatómicas de referencia del atlas FreeSurfer fsaverage5**.

## Versión 4

Solo clasificación 2D, Grad-CAM, atlas 3D ilustrativo vinculado a la clase y resultados del entrenamiento. No requiere Colab, MONAI ni archivos NIfTI.

## Instalación en Windows / VS Code

1. Descomprime el ZIP y abre la **carpeta interior** `Brain_Tumor_AI_3D` que contiene `app.py` y `requirements.txt`.
2. Abre Terminal → Nueva terminal.
3. Ejecuta:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

4. Abre http://localhost:8501 y selecciona «Cerebro 3D de referencia».

**Importante:** la primera vez, `nilearn` necesita **Internet** para descargar el atlas `fsaverage5`; lo guarda en caché para usos posteriores. Si aparece un error de descarga, comprueba la conexión y vuelve a cargar la página.

## Limitaciones

- El atlas muestra un **cerebro anatómico genérico**, no una reconstrucción del paciente.
- El marcador rojo es una **posición ilustrativa fija** según la clase; **no** se calcula a partir de la imagen subida ni de Grad-CAM.
- Un JPG de una sola sección no permite reconstruir la forma, profundidad ni volumen real del tumor.
- La segmentación 3D real necesita MRI volumétrica compatible (NIfTI/DICOM) y máscaras o un segmentador validado.
- La aplicación es un **prototipo académico, no un dispositivo diagnóstico**.

## Atlas

Se descarga mediante `nilearn.datasets.fetch_surf_fsaverage(mesh='fsaverage5')` y se leen las superficies `pial_left` y `pial_right`. Conserva las condiciones y atribución de las fuentes del atlas FreeSurfer.


V5: proyección didáctica del centro de la región dominante Grad-CAM en vista superior (supone corte axial). Sin registro, profundidad ni tamaño medidos.
