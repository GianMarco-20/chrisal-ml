import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
Path("data").mkdir(exist_ok=True)
sigmoid = lambda x: 1 / (1 + np.exp(-x))

# ---------------------------------------------------------------------------
# SUPUESTOS DE SIMULACIÓN: estos coeficientes NO provienen de datos reales de
# la clínica; son supuestos para que los datos sintéticos tengan efecto por
# campaña / especialidad. Se suman al logit (z) de cada dataset.
# ---------------------------------------------------------------------------
# Conversión: Urología convierte mejor que Podología; Laboratorio queda en medio.
EFECTO_CAMPANA_CONVERSION = {"Urología": 0.5, "Laboratorio": 0.0, "Podología": -0.5}
# Churn: Laboratorio abandona más (atención puntual, no un tratamiento);
# las especialidades clínicas quedan como referencia.
EFECTO_ESPECIALIDAD_CHURN = {"Laboratorio": 0.7, "Urología": 0.0,
                             "Podología": 0.0, "Medicina general": 0.0}

distritos = ["Mala", "Asia", "Chilca", "San Antonio", "Cañete", "Imperial", "Nuevo Imperial"]

# ---------- Dataset de CONVERSIÓN (usuarios alcanzados por campaña) ----------
n = 3000
conv = pd.DataFrame({
    "edad": rng.integers(18, 80, n),
    "sexo": rng.choice(["F", "M"], n),
    "distrito": rng.choice(distritos, n, p=[.35, .1, .1, .1, .15, .1, .1]),
    "campana": rng.choice(["Urología", "Podología", "Laboratorio"], n),
    "clics": rng.poisson(1.5, n),
    "mensajes": rng.poisson(0.5, n),
    "comentarios": rng.poisson(0.3, n),
    "visitas_previas": rng.poisson(1, n),
})
z = (-3 + 0.8 * conv.clics + 1.5 * conv.mensajes + 0.4 * conv.comentarios
     + 0.3 * conv.visitas_previas + 0.6 * (conv.distrito == "Mala")
     + conv.campana.map(EFECTO_CAMPANA_CONVERSION))
conv["agendo_cita"] = (rng.random(n) < sigmoid(z)).astype(int)
conv.to_csv("data/usuarios_campana.csv", index=False)

# ---------- Dataset de CHURN (pacientes captados) ----------
m = 2500
pac = pd.DataFrame({
    "edad": rng.integers(18, 85, m),
    "sexo": rng.choice(["F", "M"], m),
    "distrito": rng.choice(distritos, m, p=[.35, .1, .1, .1, .15, .1, .1]),
    "canal": rng.choice(["Facebook pago", "Facebook orgánico", "Referido", "WhatsApp"], m),
    "especialidad": rng.choice(["Urología", "Podología", "Laboratorio", "Medicina general"], m),
    "n_visitas": rng.integers(1, 10, m),
    "inasistencias": rng.poisson(0.6, m),
    "dias_ultima_visita": rng.integers(5, 400, m),
    "resultados_pendientes": rng.integers(0, 2, m),
})
z = (-2.8 + 0.012 * pac.dias_ultima_visita + 0.5 * pac.inasistencias
     - 0.35 * pac.n_visitas + 0.8 * pac.resultados_pendientes
     + 0.5 * (pac.canal == "Facebook pago")
     + pac.especialidad.map(EFECTO_ESPECIALIDAD_CHURN))
pac["churn"] = (rng.random(m) < sigmoid(z)).astype(int)
pac.to_csv("data/pacientes.csv", index=False)

print("Listo:", conv.agendo_cita.mean().round(2), "tasa conversión |", pac.churn.mean().round(2), "tasa churn")