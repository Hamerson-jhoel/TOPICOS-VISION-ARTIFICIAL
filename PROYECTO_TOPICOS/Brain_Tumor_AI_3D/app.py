import io
import hashlib
import tempfile
from urllib.request import urlopen
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import streamlit as st
import torch
from torchvision import models, transforms
from brain_3d import build_brain_figure, activation_center

BASE = Path(__file__).resolve().parent
CONFIG = json.loads((BASE / "models" / "config.json").read_text(encoding="utf-8"))
CLASSES = CONFIG["clases"]
DISPLAY = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "Sin tumor", "pituitary": "Tumor pituitario"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = BASE / "models" / "modelo_resnet50.pth"
MODEL_URL = "https://github.com/Hamerson-jhoel/TOPICOS-VISION-ARTIFICIAL/releases/download/v1.0/modelo_resnet50.pth"
MODEL_SHA256 = "d9030aa78088e53cd0869786b9bc873ac04e33bfefc2911ffceb05d81a494a40"


def ensure_model():
    if MODEL_PATH.is_file():
        with MODEL_PATH.open("rb") as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() == MODEL_SHA256:
            return MODEL_PATH
        st.warning("Los pesos locales no coinciden con la versión publicada. Se descargarán nuevamente.")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    progress = st.progress(0, text="Descargando ResNet50 desde GitHub...")
    temp_path = None
    try:
        digest = hashlib.sha256()
        with urlopen(MODEL_URL, timeout=60) as response:
            total = int(response.headers.get("Content-Length") or 0)
            received = 0
            with tempfile.NamedTemporaryFile(dir=MODEL_PATH.parent, suffix=".part", delete=False) as f:
                temp_path = Path(f.name)
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    digest.update(chunk)
                    received += len(chunk)
                    progress.progress(min(received / total, 1.0) if total else 0,
                                      text=f"Descargando ResNet50: {received / 1024**2:.1f} MB")
        if digest.hexdigest() != MODEL_SHA256:
            raise ValueError("La verificación SHA-256 del modelo descargado falló.")
        temp_path.replace(MODEL_PATH)
        progress.progress(1.0, text="Modelo descargado y verificado correctamente.")
        return MODEL_PATH
    except Exception as exc:
        raise RuntimeError(f"No se pudo descargar el modelo. Comprueba Internet y el acceso a GitHub Releases. {exc}") from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        progress.empty()


@st.cache_resource
def load_model():
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(2048, len(CLASSES)))
    weights = torch.load(ensure_model(), map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    model.to(DEVICE).eval()
    return model

transform = transforms.Compose([
    transforms.Resize((CONFIG["tam_img"], CONFIG["tam_img"])),
    transforms.ToTensor(),
    transforms.Normalize(mean=CONFIG["media"], std=CONFIG["std"]),
])

def predict_and_gradcam(model, image):
    x = transform(image).unsqueeze(0).to(DEVICE)
    activations, gradients = {}, {}
    layer = model.layer4[-1]
    def save_activation(module, inputs, output):
        activations["value"] = output.detach()
    def save_gradient(module, grad_input, grad_output):
        gradients["value"] = grad_output[0].detach()
    handle_a = layer.register_forward_hook(save_activation)
    handle_g = layer.register_full_backward_hook(save_gradient)
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
            idx = int(np.argmax(probs))
            logits[0, idx].backward()
            a = activations["value"][0]
            g = gradients["value"][0]
            weights = g.mean(dim=(1, 2), keepdim=True)
            heat = torch.relu((weights * a).sum(dim=0)).cpu().numpy()
    finally:
        handle_a.remove()
        handle_g.remove()
        model.zero_grad(set_to_none=True)
    heat -= heat.min()
    heat /= max(float(heat.max()), 1e-8)
    heat_img = Image.fromarray(np.uint8(heat * 255)).resize(image.size, Image.Resampling.BILINEAR)
    heat = np.asarray(heat_img, dtype=np.float32) / 255.0
    cmap = plt.get_cmap("jet")
    rgb_heat = (cmap(heat)[..., :3] * 255).astype(np.uint8)
    overlay = Image.blend(image.convert("RGB"), Image.fromarray(rgb_heat), 0.38)
    return idx, probs, overlay, activation_center(heat, image)

st.set_page_config(page_title="Brain Tumor AI 3D", page_icon="🧠", layout="wide")

# --- Presentación y utilidades de interpretación (no diagnóstico) ---
st.markdown("""<style>
.stApp {background: radial-gradient(ellipse at 85% 0%, rgba(21,91,120,.22), transparent 45%),
radial-gradient(ellipse at 0% 42%, rgba(52,48,112,.14), transparent 45%), #0b1321; color:#e6eef8;}
[data-testid="stHeader"] {background:rgba(11,19,33,.78)}
[data-testid="stMetric"] {background:rgba(25,48,70,.56); border:1px solid rgba(95,171,201,.25);
border-radius:14px; padding:15px;}
.stTabs [data-baseweb="tab-list"] {gap:12px;}
.stTabs [data-baseweb="tab"] {background:rgba(36,61,83,.52);border-radius:11px 11px 0 0;padding:10px 17px;}
[data-testid="stFileUploader"] {border-radius:14px;}
</style>""", unsafe_allow_html=True)

st.title("🧠 Brain Tumor AI 3D")
st.caption("Laboratorio interactivo de IA para resonancias magnéticas · Prototipo académico, no apto para diagnóstico clínico")
st.markdown("""**Clasifica imágenes cerebrales 2D con ResNet50 y explora su referencia anatómica 3D.** El atlas es ilustrativo, no una localización individualizada.""")
tab1, tab2, tab3 = st.tabs(["Clasificación 2D", "Cerebro 3D de referencia", "Resultados del entrenamiento"])
with tab1:
    st.info("Admite imágenes JPG y PNG de una sola sección de resonancia. Grad-CAM muestra influencia en la clasificación, no segmentación ni ubicación anatómica precisa del tumor.")
    uploaded = st.file_uploader("Selecciona una imagen MRI", type=["jpg", "jpeg", "png"])
    for key in ("ultima_clase_3d", "ultima_nombre_2d", "ultima_prob_2d", "centro_cam"):
        st.session_state.pop(key, None)
    if uploaded:
        try:
            img = Image.open(io.BytesIO(uploaded.getvalue())).convert("RGB")
            model = load_model()
            with st.spinner("Analizando imagen..."):
                idx, probs, overlay, centro = predict_and_gradcam(model, img)
            st.subheader(f"Predicción del modelo: {DISPLAY[CLASSES[idx]]}")
            st.metric("Probabilidad softmax de la clase predicha", f"{probs[idx] * 100:.1f} %")
            st.caption("Esta probabilidad no es una medida calibrada de certeza clínica.")
            c1, c2 = st.columns(2)
            with c1:
                st.image(img, caption="Imagen original", use_container_width=True)
            with c2:
                st.image(overlay, caption="Mapa Grad-CAM superpuesto", use_container_width=True)
            st.subheader("Probabilidades por clase")
            st.bar_chart({DISPLAY[k]: float(v) for k, v in zip(CLASSES, probs)}, horizontal=True)
            st.session_state["centro_cam"] = centro
            st.session_state["ultima_clase_3d"] = CLASSES[idx]
            st.session_state["ultima_nombre_2d"] = uploaded.name
            st.session_state["ultima_prob_2d"] = float(probs[idx])
            st.success(f"Referencia 3D actualizada para la clase: {DISPLAY[CLASSES[idx]]}. Abre la pestaña «Cerebro 3D de referencia».")
            st.info("El marcador 3D sigue la región dominante de Grad-CAM en la imagen, con profundidad ilustrativa. Una imagen 2D aislada no proporciona coordenadas 3D fiables.")
        except Exception as exc:
            st.error(f"No se pudo analizar la imagen: {exc}")
with tab2:
    st.subheader("Atlas cerebral interactivo vinculado a la clasificación 2D")
    st.warning("**Referencia didáctica, no localización del paciente.** Una sola imagen JPG/PNG y una etiqueta de clase no permiten estimar coordenadas 3D del tumor. Los gliomas y meningiomas pueden aparecer en múltiples localizaciones.")
    clase_actual = st.session_state.get("ultima_clase_3d", "notumor")
    if "ultima_clase_3d" in st.session_state:
        st.success(f"Última imagen: {st.session_state.get('ultima_nombre_2d','MRI')} · Clase predicha: **{DISPLAY[clase_actual]}** · Softmax: {st.session_state.get('ultima_prob_2d',0)*100:.1f} %")
    else:
        st.info("Primero clasifica una imagen en la pestaña «Clasificación 2D». Aquí también puedes explorar ejemplos por clase.")
    seguir = st.toggle("Seguir automáticamente la última predicción 2D", value=True, key="follow_2d")
    if seguir and "ultima_clase_3d" in st.session_state:
        seleccion = clase_actual
        st.write(f"**Ejemplo anatómico de:** {DISPLAY[seleccion]}")
    else:
        seleccion = st.selectbox("Explorar ejemplo anatómico", CLASSES,
            index=CLASSES.index(clase_actual), format_func=lambda k: DISPLAY[k],
            help="Representaciones didácticas predefinidas, no estimadas a partir de la imagen.")
    explicaciones = {
        "glioma": "Glioma: ejemplo en tejido cerebral. Puede localizarse en distintas regiones; este punto no indica dónde está el tumor del paciente.",
        "meningioma": "Meningioma: ejemplo cerca de la superficie y las meninges. Su localización real es variable.",
        "pituitary": "Tumor pituitario: ejemplo de la región de la hipófisis, en la base del cerebro.",
        "notumor": "Sin tumor: el atlas no muestra ninguna lesión ilustrativa. No descarta patología real."
    }
    st.info(explicaciones[seleccion])
    izquierda, derecha = st.columns(2)
    with izquierda:
        transparencia = st.slider("Opacidad del cerebro (1 = sólido)", 0.15, 1.0, 0.35, 0.05)
    with derecha:
        mostrar = st.checkbox("Mostrar marcador ilustrativo", value=True, disabled=seleccion=="notumor")
    vista = st.selectbox("Vista anatómica", ["Superior", "Oblicua", "Lateral derecha", "Lateral izquierda", "Frontal", "Posterior"])
    try:
        with st.spinner("Cargando atlas fsaverage5 (primera vez requiere Internet)..."):
            centro = st.session_state.get("centro_cam") if seguir else None
            fig_3d = build_brain_figure(seleccion, transparencia, mostrar, vista, centro, seguir and "ultima_clase_3d" in st.session_state)
        st.plotly_chart(fig_3d, use_container_width=True)
    except Exception as exc:
        st.error("No se pudo cargar el atlas cerebral. La primera ejecución necesita Internet.")
        st.code(str(exc))
    st.caption("Atlas fsaverage5: anatomía de referencia. Marcador sintético guiado por Grad-CAM cuando se sigue la predicción; no es segmentación ni localización anatómica real. Vista superior conserva los lados visuales de la imagen, suponiendo corte axial.")

with tab3:
    metrics = json.loads((BASE / "results" / "metricas.json").read_text(encoding="utf-8"))
    a, b = st.columns(2)
    a.metric("Exactitud ResNet50 (prueba)", f"{metrics['resnet50']['accuracy'] * 100:.2f} %")
    b.metric("F1 macro (prueba)", f"{metrics['resnet50']['f1_macro']:.3f}")
    st.write(f"Imágenes de prueba: {metrics['dataset']['test']}")
    for filename, caption in [("curvas_resnet50.png", "Entrenamiento y validación"), ("matrices_confusion.png", "Matrices de confusión")]:
        path = BASE / "results" / filename
        if path.exists():
            st.image(str(path), caption=caption, use_container_width=True)
    st.warning("Evaluación sobre el conjunto de prueba del proyecto. No demuestra desempeño clínico ni generalización a otros hospitales o pacientes.")
st.divider()
st.caption("Prototipo académico: la clasificación 2D y el atlas ilustrativo no constituyen una reconstrucción del paciente. Ningún resultado es diagnóstico clínico.")
