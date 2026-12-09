import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

st.set_page_config(page_title="AgroCloud AI - Diagnóstico de Cultivos", page_icon="🌱", layout="centered")

@st.cache_resource
def cargar_modelo_y_clases():
    modelo = tf.keras.models.load_model("modelo.keras")
    with open("clases.json", "r", encoding="utf-8") as f:
        clases = json.load(f)
    return modelo, clases

model, class_names = cargar_modelo_y_clases()

def obtener_protocolo(clase_predicha):
    nombre_limpio = clase_predicha.replace("___", " - ").replace("_", " ")
    
    if "healthy" in clase_predicha.lower():
        return {
            "diagnostico": nombre_limpio,
            "estado": "Sana (Sin enfermedad detectada)",
            "urgencia": "🟢 BAJA — Monitoreo rutinario",
            "tratamiento": "No requiere aplicación de fungicidas ni bactericidas. Mantener riego equilibrado y fertilización orgánica.",
            "prevencion": "Continuar con inspección visual semanal, buena ventilación entre plantas y control preventivo de malezas."
        }
    elif "virus" in clase_predicha.lower() or "mosaic" in clase_predicha.lower() or "curl" in clase_predicha.lower():
        return {
            "diagnostico": nombre_limpio,
            "estado": "Infección Viral Detectada",
            "urgencia": "🔴 ALTA — Acción inmediata para evitar propagación",
            "tratamiento": "Aislar o retirar cuidadosamente las plantas severamente afectadas para evitar contagio. Controlar insectos vectores con jabón potásico o aceite de neem.",
            "prevencion": "Desinfectar herramientas de poda con alcohol o cloro diluido, usar mallas anti-insectos y semillas certificadas."
        }
    elif "bacterial" in clase_predicha.lower():
        return {
            "diagnostico": nombre_limpio,
            "estado": "Infección Bacteriana Detectada",
            "urgencia": "🟠 MEDIA-ALTA — Aplicar control en las próximas 24-48 horas",
            "tratamiento": "Podar las hojas inferiores afectadas y aplicar bactericida a base de cobre según dosis técnica.",
            "prevencion": "Evitar el riego por aspersión que moja el follaje; preferir riego por goteo y rotar cultivos cada temporada."
        }
    else:
        return {
            "diagnostico": nombre_limpio,
            "estado": "Infección Fúngica (Hongos) Detectada",
            "urgencia": "🟠 MEDIA-ALTA — Tratamiento fungicida recomendado",
            "tratamiento": "Eliminar hojas con manchas severas sin sacudirlas. Aplicar fungicida específico (ej. Mancozeb o extracto de azufre).",
            "prevencion": "Mejorar el drenaje del suelo, aumentar la distancia de siembra para reducir humedad y evitar exceso de nitrógeno."
        }

st.title("🌱 AgroCloud AI")
st.subheader("Sistema Inteligente de Diagnóstico de Cultivos en la Nube")
st.write("Sube una fotografía de la hoja de tu cultivo para identificar enfermedades y recibir un protocolo técnico inmediato.")

archivo_subido = st.file_uploader("Selecciona la imagen de la hoja (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])

if archivo_subido is not None:
    imagen = Image.open(archivo_subido).convert("RGB")
    st.image(imagen, caption="Imagen cargada para análisis", use_container_width=True)

    if st.button("🔍 Analizar Cultivo", type="primary"):
        with st.spinner("Analizando imagen..."):
            img_redimensionada = imagen.resize((128, 128))
            img_array = tf.keras.preprocessing.image.img_to_array(img_redimensionada)
            img_array = tf.expand_dims(img_array, 0)

            predicciones = model.predict(img_array, verbose=0)
            indice = int(np.argmax(predicciones[0]))
            confianza = float(np.max(predicciones[0])) * 100
            clase_ganadora = class_names[indice]

            protocolo = obtener_protocolo(clase_ganadora)

        st.divider()
        st.success(f"**Diagnóstico:** {protocolo['diagnostico']} ({confianza:.1f}% de confianza)")
        
        col1, col2 = st.columns(2)
        col1.metric("Estado del Cultivo", protocolo["estado"])
        col2.metric("Nivel de Urgencia", protocolo["urgencia"])

        st.info(f"**🩺 Tratamiento Recomendado:**\n\n{protocolo['tratamiento']}")
        st.warning(f"**🛡️ Medidas de Prevención:**\n\n{protocolo['prevencion']}")
