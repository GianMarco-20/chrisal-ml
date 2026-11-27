import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Chrisal-Lab | IA en Marketing", layout="wide")

@st.cache_resource
def cargar(nombre):
    return joblib.load(f"models/{nombre}.joblib")

conv, churn = cargar("conversion"), cargar("churn")
pacientes = pd.read_csv("data/pacientes.csv")
distritos = ["Mala", "Asia", "Chilca", "San Antonio", "Cañete", "Imperial", "Nuevo Imperial"]

def mostrar_metricas(art):
    m = art["metricas"]
    c1, c2, c3 = st.columns(3)
    c1.metric("AUC-ROC", f"{m['auc']:.3f}")
    c2.metric("Precisión", f"{m['precision']:.3f}")
    c3.metric("Recall", f"{m['recall']:.3f}")
    g1, g2 = st.columns(2)
    roc = go.Figure(go.Scatter(x=m["fpr"], y=m["tpr"], mode="lines", name="ROC"))
    roc.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash"))
    roc.update_layout(title="Curva ROC", xaxis_title="FPR", yaxis_title="TPR")
    g1.plotly_chart(roc, use_container_width=True)
    cm = px.imshow(m["cm"], text_auto=True, x=["Pred 0", "Pred 1"], y=["Real 0", "Real 1"],
                   title="Matriz de confusión", color_continuous_scale="Blues")
    g2.plotly_chart(cm, use_container_width=True)

st.sidebar.title("Chrisal-Lab S.A.C.")
pagina = st.sidebar.radio("Sección", ["Contexto", "Modelo de Conversión", "Modelo de Churn"])

# ---------------- CONTEXTO ----------------
if pagina == "Contexto":
    st.title("Modelos de Conversión y Churn para campañas digitales")
    st.caption("Policlínico Chrisal-Lab S.A.C. — Mala, Cañete | UNDC 2026")
    st.subheader("Factura Meta Ads FBADS-064-106461265 (8 sep. 2026)")
    fac = pd.DataFrame({"Campaña": ["Urología Especializada", "Cuida tus pies (podología)"],
                        "Impresiones": [2503, 1554], "Costo (S/)": [8.57, 10.56]})
    fac["Costo por 1000 impresiones (S/)"] = (fac["Costo (S/)"] / fac["Impresiones"] * 1000).round(2)
    st.dataframe(fac, hide_index=True, use_container_width=True)
    st.metric("Total pagado (IVA incluido)", "S/ 22.57")
    st.info("Hoy solo se mide «impresiones». Los modelos permiten medir conversión (citas) y retención.")

# ---------------- CONVERSIÓN ----------------
elif pagina == "Modelo de Conversión":
    st.title("Modelo de Conversión")
    st.write("¿Qué usuarios alcanzados por una campaña tienen mayor probabilidad de agendar cita?")
    with st.form("f_conv"):
        a, b, c = st.columns(3)
        edad = a.slider("Edad", 18, 80, 40)
        sexo = a.selectbox("Sexo", ["F", "M"])
        distrito = a.selectbox("Distrito", distritos)
        campana = b.selectbox("Campaña", ["Urología", "Podología", "Laboratorio"])
        clics = b.number_input("Clics", 0, 20, 2)
        mensajes = c.number_input("Mensajes", 0, 10, 0)
        comentarios = c.number_input("Comentarios", 0, 10, 0)
        previas = c.number_input("Visitas previas", 0, 10, 1)
        ok = st.form_submit_button("Calcular probabilidad")
    if ok:
        fila = pd.DataFrame([dict(edad=edad, sexo=sexo, distrito=distrito, campana=campana,
                                  clics=clics, mensajes=mensajes, comentarios=comentarios,
                                  visitas_previas=previas)])
        p = conv["pipe"].predict_proba(fila)[0, 1]
        st.metric("Probabilidad de agendar cita", f"{p:.1%}")
        st.progress(float(p))
    st.divider()
    st.subheader("Confiabilidad del modelo")
    mostrar_metricas(conv)

# ---------------- CHURN ----------------
else:
    st.title("Modelo de Churn")
    st.write("¿Qué pacientes tienen mayor riesgo de no regresar?")
    X = pacientes.drop(columns="churn")
    pacientes["riesgo"] = churn["pipe"].predict_proba(X)[:, 1]
    umbral = st.slider("Umbral de riesgo para campaña de retención", 0.1, 0.9, 0.6, 0.05)
    en_riesgo = pacientes[pacientes.riesgo >= umbral].sort_values("riesgo", ascending=False)
    c1, c2 = st.columns(2)
    c1.metric("Pacientes en riesgo", len(en_riesgo))
    c2.metric("% de la base", f"{len(en_riesgo) / len(pacientes):.1%}")
    st.plotly_chart(px.histogram(pacientes, x="riesgo", nbins=30, title="Distribución del riesgo"),
                    use_container_width=True)
    st.subheader("Pacientes prioritarios para retención")
    st.dataframe(en_riesgo.head(20), use_container_width=True)
    st.divider()
    st.subheader("Confiabilidad del modelo")
    mostrar_metricas(churn)