import io
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Paleta de la app (se reutiliza en todos los gráficos y tablas)
VERDE_OSCURO, VERDE_MEDIO, VERDE_CLARO = "#0F6E56", "#1D9E75", "#E1F5EE"
NARANJA = "#D85A30"
GRIS_REFERENCIA = "#B4B2A9"
PLANTILLA = "plotly_white"
# Riesgo: (fondo, texto) por nivel
RIESGO_ALTO = ("#FCEBEB", "#791F1F")    # 80 % o más
RIESGO_MEDIO = ("#FAEEDA", "#633806")   # 60 a 79 %
RIESGO_BAJO = ("#E1F5EE", "#085041")    # menos de 60 %

st.set_page_config(page_title="Chrisal-Lab — Modelos de conversión y churn",
                   page_icon="🩺", layout="wide")

# Datos reales de la factura Meta Ads FBADS-064-106461265 (None = sin datos)
FACTURA = {
    "Urología":    {"inversion": 8.57,  "impresiones": 2503, "cpm": 3.42},
    "Podología":   {"inversion": 10.56, "impresiones": 1554, "cpm": 6.80},
    "Laboratorio": {"inversion": None,  "impresiones": None, "cpm": None},
}

@st.cache_resource
def cargar(nombre):
    return joblib.load(f"models/{nombre}.joblib")

conv, churn = cargar("conversion"), cargar("churn")
pacientes = pd.read_csv("data/pacientes.csv")
distritos = ["Mala", "Asia", "Chilca", "San Antonio", "Cañete", "Imperial", "Nuevo Imperial"]

# Estilo: valores de las métricas en el verde principal
st.markdown(f"<style>[data-testid='stMetricValue'] {{ color: {VERDE_OSCURO}; }}</style>",
            unsafe_allow_html=True)

def acento():
    """Línea de acento (48 x 3 px) antes de cada encabezado de sección."""
    st.markdown(f"<div style='width:48px;height:3px;background:{VERDE_OSCURO};margin:1rem 0 .25rem'></div>",
                unsafe_allow_html=True)

def titulo(texto):
    acento()
    st.title(texto)

def seccion(texto):
    acento()
    st.subheader(texto)

def pct(x, d=1):
    """Porcentaje a la manera castellana: 83,9 %"""
    return f"{x * 100:.{d}f}".replace(".", ",") + " %"

def dec(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")

NOMBRES = {"edad": "Edad", "sexo": "Sexo", "distrito": "Distrito", "canal": "Canal",
           "especialidad": "Especialidad", "n_visitas": "Número de visitas",
           "inasistencias": "Inasistencias", "dias_ultima_visita": "Días desde la última visita",
           "resultados_pendientes": "Resultados pendientes", "riesgo": "Riesgo",
           "campana": "Campaña", "clics": "Clics", "mensajes": "Mensajes",
           "comentarios": "Comentarios", "visitas_previas": "Visitas previas"}

def nombre_variable(v):
    """'distrito = Mala' -> 'Distrito: Mala'; 'clics (+1 desv. est.)' -> 'Clics (+1 desviación estándar)'."""
    if " = " in v:
        col, cat = v.split(" = ", 1)
        return f"{NOMBRES.get(col, col)}: {cat}"
    return f"{NOMBRES.get(v.split(' (')[0], v)} (+1 desviación estándar)"

# Textos según el evento que predice cada modelo
TEXTOS = {
    "conversion": dict(evento="agendan", sujeto="personas", negativo="No agenda", positivo="Agenda",
                       col="clics", unidad="clics más",
                       frase="un usuario con {n} {u} multiplica por {r} su posibilidad de agendar cita"),
    "churn": dict(evento="abandonan", sujeto="pacientes", negativo="No abandona", positivo="Abandona",
                  col="dias_ultima_visita", unidad="días más sin venir",
                  frase="un paciente con {n} {u} multiplica por {r} su riesgo de no regresar"),
}
datos_modelo = {"conversion": pd.read_csv("data/usuarios_campana.csv"), "churn": pacientes}

def mostrar_confiabilidad(art, clave):
    m, t = art["metricas"], TEXTOS[clave]
    with st.container(border=True):
        st.success(f"**{dec(m['lift'])} veces mejor que contactar sin criterio** "
                   f"(tasa base {pct(m['tasa_base'])} → precisión del modelo {pct(m['precision'])})")
        st.metric("Mejora frente a contactar sin criterio", f"{dec(m['lift'])} veces",
                  help=f"Tasa base de positivos en los datos: {pct(m['tasa_base'])}. "
                       f"Se calcula como precisión del modelo / tasa base.")
    with st.container(border=True):
        st.markdown("**Métricas sobre el conjunto de prueba**")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("AUC-ROC", pct(m["auc"]))
        c1.caption(f"Capacidad del modelo para distinguir entre quienes {t['evento']} y quienes no.")
        c2.metric("Precisión", pct(m["precision"]))
        c2.caption(f"De cada 100 {t['sujeto']} que el modelo señala, cuántas realmente {t['evento']}.")
        c3.metric("Exhaustividad", pct(m["recall"]))
        c3.caption(f"De cada 100 que {t['evento']}, cuántas detecta el modelo.")
        c4.metric("Exactitud", pct(m["exactitud"]))
        c4.caption("De cada 100 casos, cuántos clasifica bien el modelo.")
    g1, g2 = st.columns(2)
    roc = go.Figure(go.Scatter(x=m["fpr"], y=m["tpr"], mode="lines", name="Modelo",
                                 line=dict(color=VERDE_OSCURO, width=3)))
    roc.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color=GRIS_REFERENCIA))
    roc.update_layout(template=PLANTILLA, title="Curva ROC", xaxis_title="Falsos positivos (proporción)",
                      yaxis_title="Verdaderos positivos (proporción)")
    with g1.container(border=True):
        st.plotly_chart(roc, width='stretch')
    cm = px.imshow(m["cm"], text_auto=True,
                   x=[f"Predice: {t['negativo']}", f"Predice: {t['positivo']}"],
                   y=[f"Real: {t['negativo']}", f"Real: {t['positivo']}"],
                   title="Matriz de confusión", color_continuous_scale=[VERDE_CLARO, VERDE_OSCURO],
                   template=PLANTILLA)
    with g2.container(border=True):
        st.plotly_chart(cm, width='stretch')
    with st.container(border=True):
        with st.expander("Comparación de algoritmos (validación cruzada, 5 pliegues)"):
            comp = m["comparacion"]
            st.dataframe(pd.DataFrame({
                "Algoritmo": comp["algoritmo"],
                "AUC-ROC (media)": comp["AUC-ROC media"].map(pct),
                "Variación entre pliegues (puntos)": comp["AUC-ROC desv. est."].map(lambda x: dec(x * 100))}),
                hide_index=True, width='stretch')

def mostrar_variables(art, clave):
    m, t = art["metricas"], TEXTOS[clave]
    co = m["coeficientes"].copy()
    razon = co.loc[co["variable"] == f"{t['col']} (+1 desv. est.)", "razon_momios"].iloc[0]
    sd = datos_modelo[clave][t["col"]].std(ddof=0)   # lo que equivale a "+1 desv. est."
    n = f"{sd:.0f}" if sd >= 10 else dec(sd)
    co["Variable"] = co["variable"].map(nombre_variable)
    seccion("Qué variables pesan más")
    graf = co.sort_values("coeficiente", key=abs, ascending=True)
    fig = px.bar(graf, x="coeficiente", y="Variable", orientation="h", color="efecto",
                 color_discrete_map={"Sube la probabilidad": VERDE_MEDIO, "Baja la probabilidad": NARANJA},
                 template=PLANTILLA,
                 title="Peso de cada variable (de mayor a menor)",
                 labels={"coeficiente": "Peso en el modelo (coeficiente)", "efecto": "Efecto"})
    with st.container(border=True):
        st.info("Ejemplo: " + t["frase"].format(n=n, u=t["unidad"], r=dec(razon)) + ".")
        st.caption("Es una aproximación: la razón de momios compara chances, no porcentajes exactos.")
        st.plotly_chart(fig, width='stretch')
    with st.container(border=True):
        st.dataframe(pd.DataFrame({"Variable": co["Variable"], "Efecto": co["efecto"],
                                   "Coeficiente": co["coeficiente"].map(lambda x: dec(x, 2)),
                                   "Razón de momios": co["razon_momios"].map(lambda x: dec(x, 2))}),
                     hide_index=True, width='stretch')
        st.caption("Variables numéricas: efecto de subir 1 desviación estándar. Categorías: efecto de "
                   "pertenecer a esa categoría frente al resto. Razón de momios mayor que 1 sube la "
                   "probabilidad; menor que 1 la baja.")

# Columnas que necesita el modelo de churn
COLUMNAS_CATEGORICAS = ["sexo", "distrito", "canal", "especialidad"]
COLUMNAS_NUMERICAS = ["edad", "n_visitas", "inasistencias", "dias_ultima_visita", "resultados_pendientes"]
COLUMNAS_REQUERIDAS = ["edad", "sexo", "distrito", "canal", "especialidad", "n_visitas",
                       "inasistencias", "dias_ultima_visita", "resultados_pendientes"]

def leer_archivo(archivo):
    """Lee CSV (separador y codificación detectados) o Excel .xlsx."""
    if archivo.name.lower().endswith(".xlsx"):
        return pd.read_excel(archivo)
    contenido = archivo.getvalue()
    for codificacion in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(contenido), sep=None, engine="python", encoding=codificacion)
        except UnicodeDecodeError:
            continue
    raise ValueError("No se pudo leer el archivo como CSV.")

def validar_pacientes(df):
    """Devuelve (df_normalizado, lista_de_errores). No modifica los datos de entrada."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    faltan = [c for c in COLUMNAS_REQUERIDAS if c not in df.columns]
    if faltan:
        return df, [f"Faltan estas columnas: {', '.join(faltan)}."]
    errores = []
    if df.empty:
        return df, ["El archivo no tiene filas."]
    for c in COLUMNAS_NUMERICAS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in COLUMNAS_REQUERIDAS:
        vacios = int(df[c].isna().sum())
        if vacios:
            tipo = "no numéricas o vacías" if c in COLUMNAS_NUMERICAS else "vacías"
            errores.append(f"La columna «{c}» tiene {vacios} celdas {tipo}.")
    return df, errores

PLANTILLA_CSV = ",".join(COLUMNAS_REQUERIDAS) + "\n"

st.sidebar.title("Chrisal-Lab S.A.C.")
st.sidebar.caption("Modelos de conversión y churn | UNDC 2026")
pagina = st.sidebar.radio("Sección", ["Contexto", "Modelo de Conversión", "Modelo de Churn"])

# ---------------- CONTEXTO ----------------
if pagina == "Contexto":
    titulo("Modelos de conversión y churn")
    st.subheader("Priorización de campañas y retención de pacientes a partir de datos")
    st.caption("Policlínico Chrisal-Lab S.A.C. — Mala, Cañete | UNDC 2026")
    seccion("Factura Meta Ads FBADS-064-106461265 (8 sep. 2026)")
    with st.container(border=True):
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Impresiones totales", f"{sum(f['impresiones'] for f in FACTURA.values() if f['impresiones']):,}".replace(",", " "))
        k2.metric("Total pagado (IVA incluido)", "S/ 22,57")
        k3.metric("CPM Urología (S/)", dec(FACTURA["Urología"]["cpm"], 2))
        k4.metric("CPM Podología (S/)", dec(FACTURA["Podología"]["cpm"], 2))
    fac = pd.DataFrame({"Campaña": ["Urología Especializada", "Cuida tus pies (podología)"],
                        "Impresiones": [2503, 1554], "Costo (S/)": [8.57, 10.56]})
    fac["Costo por 1000 impresiones (S/)"] = (fac["Costo (S/)"] / fac["Impresiones"] * 1000).round(2)
    fac["Impresiones"] = fac["Impresiones"].map(lambda x: f"{x:,}".replace(",", " "))
    for c in ["Costo (S/)", "Costo por 1000 impresiones (S/)"]:
        fac[c] = fac[c].map(lambda x: dec(x, 2))
    with st.container(border=True):
        st.dataframe(fac, hide_index=True, width='stretch')
        st.info("Hoy solo se mide «impresiones». Los modelos permiten medir conversión (citas) y retención.")

# ---------------- CONVERSIÓN ----------------
elif pagina == "Modelo de Conversión":
    titulo("Modelo de Conversión")
    st.write("¿Qué usuarios alcanzados por una campaña tienen mayor probabilidad de agendar cita?")
    t_pred, t_conf, t_var, t_eco = st.tabs(["Predecir", "Confiabilidad", "Qué variables pesan",
                                            "Economía por campaña"])
    with t_pred:
        with st.container(border=True):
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
                st.metric("Probabilidad de agendar cita", pct(p))
                st.progress(float(p))
    with t_conf:
        mostrar_confiabilidad(conv, "conversion")
    with t_var:
        mostrar_variables(conv, "conversion")
    with t_eco:
        seccion("Economía por campaña")
        pc = conv["metricas"]["por_campana"].set_index("campana")
        col = "Costo por mil impresiones ajustado por conversión (S/)"
        filas, valores = [], {}
        for camp, f in FACTURA.items():
            cpm = f["cpm"]
            pred = pc.loc[camp, "prob_predicha"]
            ajustado = cpm / pred if cpm else None
            valores[camp] = ajustado
            filas.append({"Campaña": camp,
                          "Inversión (S/)": dec(f["inversion"], 2) if cpm else "—",
                          "Impresiones": f"{f['impresiones']:,}".replace(",", " ") if cpm else "—",
                          "CPM (S/)": dec(cpm, 2) if cpm else "—",
                          "Tasa de conversión observada": pct(pc.loc[camp, "tasa_observada"]),
                          "Probabilidad media predicha": pct(pred),
                          col: dec(ajustado, 2) if ajustado else "—"})
        con_datos = {k: v for k, v in valores.items() if v}
        mejor_camp = min(con_datos, key=con_datos.get)
        with st.container(border=True):
            st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
            st.info(f"Según este indicador conviene priorizar **{mejor_camp}**: "
                    f"cada mil impresiones ajustadas por conversión cuestan S/ {dec(con_datos[mejor_camp], 2)}, "
                    f"el menor entre las campañas con datos de factura. "
                    f"Laboratorio no puede compararse porque no tiene factura.")

# ---------------- CHURN ----------------
else:
    titulo("Modelo de Churn")
    st.write("¿Qué pacientes tienen mayor riesgo de no regresar?")
    t_pred, t_conf, t_var = st.tabs(["Predecir", "Confiabilidad", "Qué variables pesan"])
    with t_pred:
        with st.container(border=True):
            subido = st.file_uploader("Cargar lista de pacientes del policlínico (opcional)",
                                      type=["csv", "xlsx"])
            st.download_button("Descargar plantilla CSV", PLANTILLA_CSV.encode("utf-8"),
                               file_name="plantilla_pacientes.csv", mime="text/csv")
            datos, origen = None, None
            if subido is None:
                datos, origen = pacientes.copy(), "demo"
                st.info("Está viendo datos de demostración (data/pacientes.csv). "
                        "Cargue su propio archivo para priorizar a sus pacientes.")
            else:
                try:
                    datos, errores = validar_pacientes(leer_archivo(subido))
                except Exception as e:
                    datos, errores = None, [f"No se pudo leer el archivo: {e}"]
                if errores:
                    st.error("No se procesó el archivo. " + " ".join(errores))
                    datos = None
                else:
                    origen = f"archivo:{subido.name}"
                    st.success(f"Archivo cargado: {len(datos)} pacientes.")
        if datos is not None:
            datos = datos.drop(columns=[c for c in ("churn", "riesgo") if c in datos.columns])
            datos["riesgo"] = churn["pipe"].predict_proba(datos[COLUMNAS_REQUERIDAS])[:, 1]
            with st.container(border=True):
                umbral = st.slider("Umbral de riesgo para campaña de retención", 0.1, 0.9, 0.6, 0.05,
                                   format="percent")
                elegibles = datos[datos.riesgo >= umbral].sort_values("riesgo", ascending=False)
                c1, c2 = st.columns(2)
                c1.metric("Pacientes en riesgo", len(elegibles))
                c2.metric("% de la base", pct(len(elegibles) / len(datos)))
            hist = px.histogram(datos, x="riesgo", nbins=30, title="Distribución del riesgo",
                                color_discrete_sequence=[VERDE_MEDIO], template=PLANTILLA,
                                labels={"riesgo": "Riesgo de no regresar", "count": "Pacientes"})
            hist.update_xaxes(tickformat=".0%")
            hist.update_yaxes(title_text="Pacientes")
            with st.container(border=True):
                st.plotly_chart(hist, width='stretch')
            seccion("Pacientes prioritarios para retención")
            with st.container(border=True):
                n = st.number_input("¿A cuántos pacientes puedo contactar con mi presupuesto?",
                                    min_value=1, max_value=len(datos), value=min(50, len(datos)), step=1,
                                    key=f"capacidad_{origen}_{len(datos)}")
                lista = elegibles.head(int(n))
                if len(elegibles) < n:
                    st.info(f"El umbral de {pct(umbral, 0)} deja solo {len(elegibles)} pacientes, menos que "
                            f"su capacidad de contacto ({int(n)}). Se muestran los {len(elegibles)}; "
                            "baje el umbral si desea contactar a más.")
                elif len(elegibles) > n:
                    st.caption(f"{len(elegibles)} pacientes superan el umbral; con su presupuesto se "
                               f"muestran los {int(n)} de mayor riesgo.")
                esperados = len(lista) * churn["metricas"]["precision"]
                st.metric("Pacientes que se espera que realmente abandonen entre los contactados",
                          f"{esperados:.0f} de {len(lista)}")
                st.caption(f"Estimado con la precisión del modelo ({pct(churn['metricas']['precision'])}). "
                           "Se contacta a los de mayor riesgo.")
                vista = lista.rename(columns=NOMBRES)
                vista["Riesgo"] = lista["riesgo"].map(pct)
                def color_riesgo(col):
                    estilos = []
                    for r in lista.loc[col.index, "riesgo"]:
                        r = round(r * 100, 1)   # mismo redondeo que se ve en pantalla
                        fondo, texto = (RIESGO_ALTO if r >= 80 else RIESGO_MEDIO if r >= 60 else RIESGO_BAJO)
                        estilos.append(f"background-color: {fondo}; color: {texto}")
                    return estilos
                st.dataframe(vista.style.apply(color_riesgo, subset=["Riesgo"]),
                             hide_index=True, width='stretch')
                st.download_button("Descargar lista de pacientes",
                                   vista.to_csv(index=False).encode("utf-8-sig"),
                                   file_name="pacientes_prioritarios.csv", mime="text/csv")
    with t_conf:
        mostrar_confiabilidad(churn, "churn")
    with t_var:
        mostrar_variables(churn, "churn")
