"""
Dashboard EDA de virtualidad
Genera 1000 registros aleatorios (10 columnas) de estudiantes en cursos
virtuales y presenta un análisis exploratorio de datos interactivo.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="EDA de virtualidad", page_icon="📊", layout="wide")

N_MUESTRAS = 1000

NUMERICAS = [
    "semestre",
    "horas_semana",
    "pct_actividades",
    "mensajes_foro",
    "satisfaccion",
    "nota_final",
]
CATEGORICAS = ["programa", "modalidad", "dispositivo", "desercion"]

ETIQUETAS = {
    "programa": "Programa",
    "modalidad": "Modalidad",
    "dispositivo": "Dispositivo principal",
    "semestre": "Semestre",
    "horas_semana": "Horas en plataforma por semana",
    "pct_actividades": "Actividades entregadas (%)",
    "mensajes_foro": "Mensajes en foros",
    "satisfaccion": "Satisfacción (1–5)",
    "nota_final": "Nota final (0–5)",
    "desercion": "Deserción",
    "tasa": "Tasa de deserción (%)",
}


# ---------------------------------------------------------------------------
# Generación de datos
# ---------------------------------------------------------------------------
@st.cache_data
def generar_datos(semilla: int, con_faltantes: bool, n: int = N_MUESTRAS) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)

    programa = rng.choice(
        ["Ingeniería", "Administración", "Derecho", "Humanidades", "Ciencias"], n
    )
    modalidad = rng.choice(["Virtual", "Híbrida", "Presencial asistida"], n, p=[0.5, 0.3, 0.2])
    dispositivo = rng.choice(["Computador", "Celular", "Tableta"], n, p=[0.6, 0.3, 0.1])
    semestre = rng.integers(1, 11, n)

    # Más horas en plataforma cuanto más virtual es la modalidad
    base_horas = np.select(
        [modalidad == "Virtual", modalidad == "Híbrida"], [9, 6], default=4
    )
    horas = np.clip(rng.normal(base_horas, 2.5), 0.5, 25).round(1)

    # Las entregas y la participación dependen del tiempo en plataforma
    pct_actividades = np.clip(40 + horas * 4 + rng.normal(0, 12, n), 0, 100).round(1)
    mensajes_foro = rng.poisson(1 + horas * 0.6)

    # La nota depende de las entregas; el celular resta un poco
    ajuste_disp = np.where(dispositivo == "Celular", -0.15, 0)
    nota = np.clip(1.5 + pct_actividades * 0.03 + ajuste_disp + rng.normal(0, 0.45, n), 0, 5).round(2)

    satisfaccion = np.clip(np.round(1.5 + nota * 0.5 + rng.normal(0, 0.8, n)), 1, 5)

    # Probabilidad de deserción más alta con notas bajas
    prob_desercion = 1 / (1 + np.exp(-(-1.2 - 2.2 * (nota - 3.0))))
    desercion = np.where(rng.random(n) < prob_desercion, "Sí", "No")

    df = pd.DataFrame(
        {
            "programa": programa,
            "modalidad": modalidad,
            "dispositivo": dispositivo,
            "semestre": semestre,
            "horas_semana": horas,
            "pct_actividades": pct_actividades,
            "mensajes_foro": mensajes_foro,
            "satisfaccion": satisfaccion,
            "nota_final": nota,
            "desercion": desercion,
        }
    )

    if con_faltantes:
        # Cerca del 3 % de vacíos en dos columnas, como en una encuesta real
        for col in ["satisfaccion", "horas_semana"]:
            mascara = rng.random(n) < 0.03
            df.loc[mascara, col] = np.nan

    return df


# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------
st.sidebar.header("Datos")
semilla = st.sidebar.number_input("Semilla aleatoria", min_value=0, value=42, step=1)
con_faltantes = st.sidebar.checkbox("Incluir valores faltantes", value=True)
if st.sidebar.button("Generar datos nuevos"):
    st.session_state["semilla_extra"] = st.session_state.get("semilla_extra", 0) + 1

df = generar_datos(int(semilla) + st.session_state.get("semilla_extra", 0), con_faltantes)

st.sidebar.header("Filtros")
f_modalidad = st.sidebar.multiselect(
    "Modalidad", sorted(df["modalidad"].unique()), default=sorted(df["modalidad"].unique())
)
f_programa = st.sidebar.multiselect(
    "Programa", sorted(df["programa"].unique()), default=sorted(df["programa"].unique())
)

df_f = df[df["modalidad"].isin(f_modalidad) & df["programa"].isin(f_programa)]

st.sidebar.download_button(
    "Descargar CSV",
    df_f.to_csv(index=False).encode("utf-8"),
    file_name="datos_virtualidad.csv",
    mime="text/csv",
)

# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------
st.title("Análisis exploratorio de virtualidad")
st.caption(
    "Datos simulados de estudiantes en cursos virtuales: 1000 registros y 10 variables. "
    "Cambie la semilla o pulse «Generar datos nuevos» para obtener otra muestra."
)

if df_f.empty:
    st.warning("Ningún registro cumple los filtros. Seleccione al menos una modalidad y un programa.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Registros", f"{len(df_f):,}".replace(",", "."))
c2.metric("Nota promedio", f"{df_f['nota_final'].mean():.2f}")
c3.metric("Horas por semana", f"{df_f['horas_semana'].mean():.1f}")
c4.metric("Deserción", f"{(df_f['desercion'] == 'Sí').mean() * 100:.1f} %")

tab_resumen, tab_dist, tab_rel, tab_comp = st.tabs(
    ["Resumen", "Distribuciones", "Relaciones", "Comparaciones"]
)

# ---------------------------------------------------------------------------
# Resumen
# ---------------------------------------------------------------------------
with tab_resumen:
    st.subheader("Vista de los datos")
    st.dataframe(df_f.head(20), hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Estadísticos numéricos")
        st.dataframe(df_f[NUMERICAS].describe().T.round(2))
    with col_b:
        st.subheader("Variables categóricas")
        st.dataframe(df_f[CATEGORICAS].describe().T)

    st.subheader("Valores faltantes y tipos")
    info = pd.DataFrame(
        {
            "tipo": df_f.dtypes.astype(str),
            "faltantes": df_f.isna().sum(),
            "faltantes (%)": (df_f.isna().mean() * 100).round(2),
            "valores únicos": df_f.nunique(),
        }
    )
    st.dataframe(info)

# ---------------------------------------------------------------------------
# Distribuciones
# ---------------------------------------------------------------------------
with tab_dist:
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Variable numérica")
        var_num = st.selectbox("Variable", NUMERICAS, index=5, format_func=ETIQUETAS.get)
        color_hist = st.selectbox(
            "Colorear por", ["Ninguno"] + CATEGORICAS, format_func=lambda c: ETIQUETAS.get(c, c)
        )
        fig = px.histogram(
            df_f,
            x=var_num,
            color=None if color_hist == "Ninguno" else color_hist,
            marginal="box",
            nbins=30,
            barmode="overlay",
            opacity=0.75,
            labels=ETIQUETAS,
        )
        st.plotly_chart(fig)

        serie = df_f[var_num].dropna()
        st.caption(
            f"Asimetría: {serie.skew():.2f} · Curtosis: {serie.kurt():.2f} · "
            f"Mediana: {serie.median():.2f}"
        )

    with col_b:
        st.subheader("Variable categórica")
        var_cat = st.selectbox("Variable ", CATEGORICAS, format_func=ETIQUETAS.get)
        conteo = df_f[var_cat].value_counts().reset_index()
        conteo.columns = [var_cat, "registros"]
        fig = px.bar(conteo, x=var_cat, y="registros", text_auto=True, labels=ETIQUETAS)
        st.plotly_chart(fig)

# ---------------------------------------------------------------------------
# Relaciones
# ---------------------------------------------------------------------------
with tab_rel:
    st.subheader("Matriz de correlación")
    df_corr = df_f[NUMERICAS].copy()
    df_corr["desercion"] = (df_f["desercion"] == "Sí").astype(int)
    corr = df_corr.corr().round(2)
    corr = corr.rename(index=ETIQUETAS, columns=ETIQUETAS)
    fig = px.imshow(
        corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto"
    )
    fig.update_layout(height=550)
    st.plotly_chart(fig)
    st.caption("Deserción se codifica como 1 = Sí y 0 = No para incluirla en la matriz.")

    st.subheader("Dispersión entre dos variables")
    col_a, col_b, col_c = st.columns(3)
    eje_x = col_a.selectbox("Eje X", NUMERICAS, index=2, format_func=ETIQUETAS.get)
    eje_y = col_b.selectbox("Eje Y", NUMERICAS, index=5, format_func=ETIQUETAS.get)
    color_disp = col_c.selectbox("Color", CATEGORICAS, index=3, format_func=ETIQUETAS.get)
    fig = px.scatter(df_f, x=eje_x, y=eje_y, color=color_disp, opacity=0.6, labels=ETIQUETAS)
    st.plotly_chart(fig)

# ---------------------------------------------------------------------------
# Comparaciones
# ---------------------------------------------------------------------------
with tab_comp:
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Variable numérica por grupo")
        num_box = st.selectbox("Variable  ", NUMERICAS, index=5, format_func=ETIQUETAS.get)
        grupo_box = st.selectbox("Agrupar por", CATEGORICAS, index=1, format_func=ETIQUETAS.get)
        fig = px.box(df_f, x=grupo_box, y=num_box, color=grupo_box, labels=ETIQUETAS)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig)

    with col_b:
        st.subheader("Tasa de deserción por grupo")
        grupo_des = st.selectbox(
            "Agrupar por ", ["programa", "modalidad", "dispositivo", "semestre"],
            format_func=ETIQUETAS.get,
        )
        tasa = (
            df_f.groupby(grupo_des)["desercion"]
            .apply(lambda s: (s == "Sí").mean() * 100)
            .reset_index(name="tasa")
        )
        fig = px.bar(tasa, x=grupo_des, y="tasa", text_auto=".1f", labels=ETIQUETAS)
        st.plotly_chart(fig)

    st.subheader("Tabla cruzada")
    col_a, col_b = st.columns(2)
    fila = col_a.selectbox("Filas", CATEGORICAS, index=0, format_func=ETIQUETAS.get)
    columna = col_b.selectbox("Columnas", CATEGORICAS, index=3, format_func=ETIQUETAS.get)
    if fila == columna:
        st.info("Elija dos variables distintas para ver la tabla cruzada.")
    else:
        tabla = pd.crosstab(df_f[fila], df_f[columna], normalize="index").mul(100).round(1)
        st.dataframe(tabla.astype(str) + " %")
