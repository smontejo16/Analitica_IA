"""
Dashboard de virtualidad con datos sintéticos
Genera cursos aleatorios con la misma estructura de la base de virtualidad
(programa, modalidad, fechas, estudiantes, estado del curso, sede...) y con
proporciones parecidas a las reales, y presenta un análisis exploratorio.
Los datos son simulados: no contienen nombres de profesores ni datos reales.
"""

import unicodedata

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="EDA de virtualidad", page_icon="🎓", layout="wide")

# ---------------------------------------------------------------------------
# Parámetros de simulación (proporciones aproximadas de la base real)
# ---------------------------------------------------------------------------
PROGRAMAS = [
    # programa, tipo, escuela, peso
    ("Pregrado en Negocios Internacionales", "Pregrado", "Administración", 253),
    ("Especialización en Gerencia del Desarrollo Humano", "Especialización", "Administración", 124),
    ("Maestría en Sostenibilidad", "Maestría", "Ciencias aplicadas e ingeniería", 114),
    ("Maestría en Negocios Internacionales (MIB)", "Maestría", "Administración", 97),
    ("Maestría en Lectura y Escritura", "Maestría", "Artes y Humanidades", 91),
    ("Maestría en Gerencia de Empresas Sociales", "Maestría", "Administración", 82),
    ("Maestría en Administración (MBA)", "Maestría", "Administración", 76),
    ("Especialización en Mercadeo", "Especialización", "Administración", 72),
    ("Maestría en Administración Financiera (MAF)", "Maestría", "Finanzas, economía y gobierno", 71),
    ("Maestría en Desarrollo Humano Organizacional", "Maestría", "Administración", 59),
    ("Maestría en Gerencia de la Innovación y el Conocimiento", "Maestría", "Administración", 57),
    ("Maestría en Gerencia Integral por Procesos", "Maestría", "Ciencias aplicadas e ingeniería", 56),
    ("Maestría en Agronegocios", "Maestría", "Administración", 46),
    ("Especialización en Operaciones y Logística", "Especialización", "Ciencias aplicadas e ingeniería", 37),
    ("Maestría en Mercadeo", "Maestría", "Administración", 35),
    ("Maestría en Arquitectura Organizacional", "Maestría", "Administración", 32),
    ("Maestría en Administración de Riesgos", "Maestría", "Finanzas, economía y gobierno", 25),
    ("Especialización en Gobierno y Gestión Pública Territorial", "Especialización", "Finanzas, economía y gobierno", 24),
    ("Pregrado en Administración de Negocios", "Pregrado", "Administración", 16),
    ("Doctorado en Artes y Humanidades", "Doctorado", "Artes y Humanidades", 10),
]

PREFIJOS = ["Fundamentos de", "Gestión de", "Seminario de", "Taller de", "Análisis de",
            "Estrategia de", "Introducción a", "Electiva en", "Proyecto de"]
TEMAS_CURSO = ["finanzas corporativas", "mercadeo digital", "liderazgo", "innovación", "sostenibilidad",
               "procesos", "negociación", "logística", "economía", "investigación", "comunicación",
               "talento humano", "riesgos", "ética empresarial", "analítica de datos", "escritura académica",
               "gerencia de proyectos", "emprendimiento", "comercio exterior", "contabilidad gerencial",
               "políticas públicas", "cultura organizacional", "transformación digital", "agronegocios"]

PESO_ANIO = {2022: 117, 2023: 273, 2024: 390, 2025: 353, 2026: 336, 2027: 340}
PESO_MES = np.array([148, 108, 81, 49, 55, 34, 238, 139, 136, 71, 52, 5], dtype=float)
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]

NUMERICAS = ["estudiantes", "duracion_dias", "horas_diseno", "cohorte"]
CATEGORICAS = ["programa", "tipo_programa", "escuela", "modalidad_programa", "modalidad_curso",
               "tipo_distribucion", "estado_curso", "estado_ejecucion", "di_responsable", "sede", "semestre"]

ETIQUETAS = {
    "codigo": "Código", "asignatura": "Asignatura", "programa": "Programa",
    "tipo_programa": "Tipo de programa", "escuela": "Escuela",
    "modalidad_programa": "Modalidad del programa", "modalidad_curso": "Modalidad del curso",
    "tipo_distribucion": "Tipo de distribución", "cohorte": "Cohorte", "id_profesor": "Profesor",
    "fecha_inicio": "Fecha de inicio", "fecha_fin": "Fecha fin", "duracion_dias": "Duración (días)",
    "semestre": "Semestre", "estudiantes": "Estudiantes", "estado_curso": "Estado del curso",
    "estado_ejecucion": "Estado de ejecución", "horas_diseno": "Horas de diseño",
    "di_responsable": "DI responsable", "sede": "Sede", "cursos": "Cursos", "Ninguno": "Ninguno",
}

ORDENES = {
    "tipo_programa": ["Pregrado", "Especialización", "Maestría", "Doctorado"],
    "estado_ejecucion": ["Finalizado", "En curso", "Programado"],
    "estado_curso": ["Nuevo", "Actualización", "Sin cambios", "Cancelado"],
}


def et(col):
    return ETIQUETAS.get(col, col)


def elegir(label, opciones, default, key, multi=False, segmentado=False, fmt=et):
    """Selector de botones en lugar de desplegables."""
    control = st.segmented_control if segmentado else st.pills
    valor = control(label, opciones, selection_mode="multi" if multi else "single",
                    default=default, format_func=fmt, key=key)
    if not multi and valor is None:
        valor = default
    return valor


def sin_acentos(texto):
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")


# ---------------------------------------------------------------------------
# Generación de datos
# ---------------------------------------------------------------------------
@st.cache_data
def generar_datos(n, semilla, anio_ini, anio_fin, con_problemas):
    rng = np.random.default_rng(semilla)
    hoy = pd.Timestamp.today().normalize()

    progs = pd.DataFrame(PROGRAMAS, columns=["programa", "tipo_programa", "escuela", "peso"])
    progs["prob"] = progs["peso"] / progs["peso"].sum()
    progs["modalidad_programa"] = rng.choice(["Virtual", "Presencial", "Híbrido"], len(progs),
                                             p=[0.45, 0.38, 0.17])

    # Catálogo de cursos: cada programa tiene su propio conjunto de asignaturas
    n_cursos = (progs["prob"] * n / 3).round().clip(lower=3).astype(int)
    total_cursos = int(n_cursos.sum())
    codigos = rng.choice(np.arange(1000, 9999), total_cursos, replace=False)
    cursos = pd.DataFrame({
        "prog_idx": np.repeat(progs.index, n_cursos),
        "codigo": [f"OG{c}" for c in codigos],
        "asignatura": [f"{rng.choice(PREFIJOS)} {rng.choice(TEMAS_CURSO)}" for _ in range(total_cursos)],
    })
    mod_prog = progs.loc[cursos["prog_idx"], "modalidad_programa"].to_numpy()
    p_mod = {"Virtual": [0.88, 0.04, 0.08], "Presencial": [0.85, 0.08, 0.07], "Híbrido": [0.2, 0.78, 0.02]}
    cursos["modalidad_curso"] = [rng.choice(["Virtual", "Híbrido", "Autocontenido"], p=p_mod[m])
                                 for m in mod_prog]
    n_prof = max(10, n // 4)
    cursos["id_profesor"] = [f"P{i:03d}" for i in rng.integers(1, n_prof + 1, total_cursos)]

    # Ofertas (filas): se elige programa y luego un curso de ese programa
    prog_fila = rng.choice(progs.index, n, p=progs["prob"])
    curso_fila = np.empty(n, dtype=int)
    for p in progs.index:
        mascara = prog_fila == p
        pool = cursos.index[cursos["prog_idx"] == p].to_numpy()
        curso_fila[mascara] = rng.choice(pool, mascara.sum())

    df = cursos.loc[curso_fila, ["codigo", "asignatura", "modalidad_curso", "id_profesor"]].reset_index(drop=True)
    df = pd.concat([progs.loc[prog_fila, ["programa", "tipo_programa", "escuela", "modalidad_programa"]]
                    .reset_index(drop=True), df], axis=1)

    # Profesor: a veces cambia o el curso queda sin asignar
    cambia = rng.random(n) < 0.2
    df.loc[cambia, "id_profesor"] = [f"P{i:03d}" for i in rng.integers(1, n_prof + 1, cambia.sum())]
    df.loc[rng.random(n) < 0.05, "id_profesor"] = "Sin profesor"

    # Fechas con la estacionalidad real (picos en enero, julio y agosto)
    anios = [a for a in PESO_ANIO if anio_ini <= a <= anio_fin]
    pesos_anio = np.array([PESO_ANIO[a] for a in anios], dtype=float)
    anio = rng.choice(anios, n, p=pesos_anio / pesos_anio.sum())
    mes = rng.choice(np.arange(1, 13), n, p=PESO_MES / PESO_MES.sum())
    es_2022 = anio == 2022
    pm2 = PESO_MES[6:] / PESO_MES[6:].sum()
    mes[es_2022] = rng.choice(np.arange(7, 13), es_2022.sum(), p=pm2)
    dia = rng.integers(1, 29, n)
    df["fecha_inicio"] = pd.to_datetime(pd.DataFrame({"year": anio, "month": mes, "day": dia}))

    auto = df["modalidad_curso"] == "Autocontenido"
    duracion = rng.choice([14, 21, 28, 35, 42, 56], n, p=[0.1, 0.2, 0.35, 0.15, 0.1, 0.1]) + rng.integers(-3, 4, n)
    duracion = np.where(auto, rng.choice([56, 84, 112], n), duracion)
    df["duracion_dias"] = duracion
    df["fecha_fin"] = df["fecha_inicio"] + pd.to_timedelta(df["duracion_dias"], unit="D")
    df["semestre"] = anio.astype(str) + "-" + np.where(mes <= 6, "1", "2")

    df["tipo_distribucion"] = np.where(
        auto, "No aplica", rng.choice(["Grupo", "Beta", "Cohorte"], n, p=[0.94, 0.04, 0.02])
    )
    df["cohorte"] = np.where(df["tipo_distribucion"] == "Grupo", rng.integers(1, 21, n), np.nan)

    # Estudiantes según modalidad (los autocontenidos son masivos)
    mediana = np.select([auto, df["modalidad_curso"] == "Híbrido"], [100, 14], default=20)
    sigma = np.where(auto, 0.7, 0.45)
    factor_pre = np.where(df["tipo_programa"] == "Pregrado", 1.3, 1.0)
    df["estudiantes"] = np.clip(np.round(rng.lognormal(np.log(mediana * factor_pre), sigma)), 1, 650)

    df = df.sort_values("fecha_inicio").reset_index(drop=True)

    # Estado del curso: la primera vez que se ofrece un curso suele ser "Nuevo"
    estado = rng.choice(["Sin cambios", "Actualización", "Nuevo", "Cancelado"], n, p=[0.62, 0.33, 0.04, 0.01])
    primera = ~df["codigo"].duplicated()
    estado = np.where(primera & (rng.random(n) < 0.25), "Nuevo", estado)
    df["estado_curso"] = estado

    escala = {"Nuevo": (3, 4.0), "Actualización": (2, 2.5), "Sin cambios": (2, 0.8), "Cancelado": (1, 0.1)}
    horas = np.array([rng.gamma(*escala[e]) for e in df["estado_curso"]])
    df["horas_diseno"] = np.round(horas * np.where(df["modalidad_curso"] == "Autocontenido", 1.5, 1.0), 1)

    df["di_responsable"] = rng.choice([f"Diseñadora {i}" for i in range(1, 5)], n, p=[0.34, 0.26, 0.2, 0.2])
    df["sede"] = rng.choice(["Medellín", "Pereira", "Bogotá", "Llanogrande"], n, p=[0.945, 0.035, 0.015, 0.005])

    df["estado_ejecucion"] = np.select(
        [df["fecha_fin"] < hoy, df["fecha_inicio"] > hoy], ["Finalizado", "Programado"], default="En curso"
    )
    df.loc[df["estado_ejecucion"] == "Programado", "estudiantes"] = np.nan

    if con_problemas:
        df = agregar_problemas(df, rng)

    columnas = ["codigo", "asignatura", "programa", "tipo_programa", "escuela", "modalidad_programa",
                "modalidad_curso", "tipo_distribucion", "cohorte", "id_profesor", "fecha_inicio",
                "fecha_fin", "duracion_dias", "semestre", "estudiantes", "estado_curso",
                "estado_ejecucion", "horas_diseno", "di_responsable", "sede"]
    return df[columnas]


def agregar_problemas(df, rng):
    """Reproduce los problemas de calidad típicos de la base real."""
    d = df.copy()
    n = len(d)

    def variar(col, original, variantes, prob):
        mascara = (d[col] == original) & (rng.random(n) < prob)
        d.loc[mascara, col] = rng.choice(variantes, mascara.sum())

    variar("modalidad_curso", "Híbrido", ["Hibrido", "Híbrido ", "Híbrida"], 0.5)
    variar("modalidad_programa", "Híbrido", ["Híbrida", "Híbrido "], 0.05)
    variar("modalidad_programa", "Virtual", ["virtual", "Virtual "], 0.02)
    variar("estado_curso", "Sin cambios", ["Sin cambio", "Sin cmabios", "Sin cambios "], 0.03)
    variar("estado_curso", "Actualización", ["Actualiación", "Actualizada"], 0.04)
    variar("estado_curso", "Nuevo", ["Nueva"], 0.5)
    variar("sede", "Bogotá", ["Bogota"], 0.6)
    variar("sede", "Medellín", ["Medellin"], 0.01)
    variar("tipo_distribucion", "Grupo", ["grupo"], 0.01)

    d.loc[rng.random(n) < 0.35, "estudiantes"] = np.nan
    d.loc[rng.random(n) < 0.08, "estado_curso"] = np.nan
    d.loc[rng.random(n) < 0.04, "sede"] = np.nan
    d.loc[rng.random(n) < 0.5, "horas_diseno"] = np.nan

    duplicadas = d.sample(frac=0.01, random_state=int(rng.integers(1e6)))
    return pd.concat([d, duplicadas]).sort_values("fecha_inicio").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------
st.sidebar.header("Simulación")
n = st.sidebar.slider("Número de cursos", 200, 5000, 1000, 100)
semilla = st.sidebar.number_input("Semilla aleatoria", min_value=0, value=42, step=1)
anio_ini, anio_fin = st.sidebar.slider("Años de oferta", 2022, 2027, (2022, 2026))
con_problemas = st.sidebar.toggle(
    "Simular problemas de calidad", value=False, key="problemas",
    help="Agrega vacíos, etiquetas mal escritas y filas duplicadas como en la base real",
)
if st.sidebar.button("Generar otra muestra"):
    st.session_state["extra"] = st.session_state.get("extra", 0) + 1

df = generar_datos(n, int(semilla) + st.session_state.get("extra", 0), anio_ini, anio_fin, con_problemas)

st.sidebar.header("Filtros")
mods = sorted(df["modalidad_curso"].dropna().unique())
f_mod = st.sidebar.pills("Modalidad del curso", mods, selection_mode="multi", default=mods)
tipos = [t for t in ORDENES["tipo_programa"] if t in df["tipo_programa"].unique()]
f_tipo = st.sidebar.pills("Tipo de programa", tipos, selection_mode="multi", default=tipos)

df_f = df[df["modalidad_curso"].isin(f_mod) & df["tipo_programa"].isin(f_tipo)]

st.sidebar.download_button(
    "Descargar CSV", df_f.to_csv(index=False).encode("utf-8-sig"),
    file_name="virtualidad_sintetica.csv", mime="text/csv",
)

# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------
st.title("Análisis exploratorio de la oferta virtual")
st.caption(
    f"{len(df)} cursos simulados con la estructura de la base de virtualidad y proporciones "
    "parecidas a las reales. Los datos son aleatorios y no corresponden a cursos ni profesores reales."
)

if df_f.empty:
    st.warning("Ningún curso cumple los filtros. Seleccione al menos una modalidad y un tipo de programa.")
    st.stop()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Ofertas de curso", len(df_f))
c2.metric("Asignaturas distintas", df_f["codigo"].nunique())
c3.metric("Programas", df_f["programa"].nunique())
c4.metric("Estudiantes promedio", f"{df_f['estudiantes'].mean():.1f}")
c5.metric("Cursos nuevos", f"{df_f['estado_curso'].isin(['Nuevo', 'Nueva']).mean():.1%}")

tabs = st.tabs(["Resumen", "Distribuciones", "Tendencias", "Relaciones", "Calidad de datos"])

# ---------------------------------------------------------------------------
# Resumen
# ---------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Vista de los datos")
    st.dataframe(df_f.head(25), hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Estadísticos numéricos")
        st.dataframe(df_f[NUMERICAS].describe().T.round(2).rename(index=ETIQUETAS))
    with col_b:
        st.subheader("Variables categóricas")
        st.dataframe(df_f[CATEGORICAS].describe().T.rename(index=ETIQUETAS))

    st.subheader("Programas con más ofertas de curso")
    top = elegir("Mostrar", [10, 20], 10, "top_prog", segmentado=True, fmt=lambda v: f"Top {v}")
    ranking = df_f["programa"].value_counts().head(top).sort_values().reset_index()
    ranking.columns = ["programa", "cursos"]
    fig = px.bar(ranking, x="cursos", y="programa", orientation="h", text_auto=True, labels=ETIQUETAS)
    fig.update_layout(height=max(350, 28 * top))
    st.plotly_chart(fig)

# ---------------------------------------------------------------------------
# Distribuciones
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Variable numérica")
    var = elegir("Variable", NUMERICAS, "estudiantes", "dist_num")
    color = elegir("Colorear por", ["Ninguno", "modalidad_curso", "tipo_programa", "estado_curso", "escuela"],
                   "Ninguno", "dist_color", segmentado=True)
    escala_log = st.toggle("Escala logarítmica en el eje X", value=False,
                           help="Útil para estudiantes, porque los cursos autocontenidos son muy grandes")
    fig = px.histogram(df_f, x=var, color=None if color == "Ninguno" else color, marginal="box",
                       nbins=40, barmode="overlay", opacity=0.75, labels=ETIQUETAS,
                       category_orders=ORDENES, log_x=escala_log)
    st.plotly_chart(fig)
    s = df_f[var].dropna()
    st.caption(f"Mediana {s.median():.1f}. Asimetría {s.skew():.2f}. Curtosis {s.kurt():.2f}. "
               f"Vacíos {df_f[var].isna().mean():.1%}.")

    st.subheader("Variable categórica")
    var_cat = elegir("Variable categórica", [c for c in CATEGORICAS if c != "programa"],
                     "modalidad_curso", "dist_cat")
    conteo = df_f[var_cat].value_counts(dropna=False).reset_index()
    conteo.columns = [var_cat, "cursos"]
    conteo[var_cat] = conteo[var_cat].fillna("(vacío)")
    conteo["pct"] = (conteo["cursos"] / conteo["cursos"].sum() * 100).round(1)
    fig = px.bar(conteo, x=var_cat, y="cursos", text="pct", labels=ETIQUETAS, category_orders=ORDENES)
    fig.update_traces(texttemplate="%{text} %")
    st.plotly_chart(fig)

# ---------------------------------------------------------------------------
# Tendencias
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Oferta de cursos por semestre")
    desglose = elegir("Desglosar por", ["modalidad_curso", "tipo_programa", "escuela", "estado_curso", "sede"],
                      "modalidad_curso", "tend_desglose", segmentado=True)
    por_sem = df_f.groupby(["semestre", desglose], dropna=False).size().reset_index(name="cursos")
    por_sem[desglose] = por_sem[desglose].fillna("(vacío)")
    fig = px.bar(por_sem, x="semestre", y="cursos", color=desglose, labels=ETIQUETAS,
                 category_orders={"semestre": sorted(df_f["semestre"].unique()), **ORDENES})
    st.plotly_chart(fig)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Estudiantes por semestre")
        medida = elegir("Medida", ["Total", "Promedio por curso"], "Total", "tend_medida",
                        segmentado=True, fmt=str)
        agg = "sum" if medida == "Total" else "mean"
        est = df_f.groupby("semestre")["estudiantes"].agg(agg).reset_index()
        fig = px.line(est, x="semestre", y="estudiantes", markers=True, labels=ETIQUETAS)
        st.plotly_chart(fig)
    with col_b:
        st.subheader("Composición del estado del curso")
        comp = (df_f.groupby("semestre")["estado_curso"].value_counts(normalize=True)
                .mul(100).round(1).reset_index(name="pct"))
        fig = px.area(comp, x="semestre", y="pct", color="estado_curso", labels={**ETIQUETAS, "pct": "%"},
                      category_orders=ORDENES)
        st.plotly_chart(fig)

    st.subheader("Estacionalidad: inicios de curso por mes")
    cal = df_f.assign(anio=df_f["fecha_inicio"].dt.year, mes=df_f["fecha_inicio"].dt.month)
    tabla = cal.pivot_table(index="anio", columns="mes", values="codigo", aggfunc="count", fill_value=0)
    tabla = tabla.reindex(columns=range(1, 13), fill_value=0)
    tabla.columns = MESES
    fig = px.imshow(tabla, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                    labels={"x": "Mes", "y": "Año", "color": "Cursos"})
    st.plotly_chart(fig)

    st.subheader("Estado de ejecución hoy")
    ejec = df_f["estado_ejecucion"].value_counts().reindex(ORDENES["estado_ejecucion"]).fillna(0)
    a, b, c = st.columns(3)
    a.metric("Finalizados", int(ejec["Finalizado"]))
    b.metric("En curso", int(ejec["En curso"]))
    c.metric("Programados", int(ejec["Programado"]))

# ---------------------------------------------------------------------------
# Relaciones
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Matriz de correlación")
    corr = df_f[NUMERICAS].corr().round(2).rename(index=ETIQUETAS, columns=ETIQUETAS)
    fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    st.plotly_chart(fig)

    st.subheader("Variable numérica por grupo")
    num_box = elegir("Variable", NUMERICAS, "horas_diseno", "rel_num")
    grupo_box = elegir("Agrupar por", ["estado_curso", "modalidad_curso", "tipo_programa", "escuela",
                                       "di_responsable", "sede"], "estado_curso", "rel_grupo", segmentado=True)
    fig = px.box(df_f, x=grupo_box, y=num_box, color=grupo_box, labels=ETIQUETAS, category_orders=ORDENES)
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig)

    st.subheader("Tabla cruzada")
    opciones_cruce = ["modalidad_curso", "modalidad_programa", "tipo_programa", "escuela",
                      "estado_curso", "tipo_distribucion", "sede", "di_responsable"]
    fila = elegir("Filas", opciones_cruce, "tipo_programa", "cruce_fila")
    columna = elegir("Columnas", opciones_cruce, "modalidad_curso", "cruce_col")
    if fila == columna:
        st.info("Elija dos variables distintas para ver la tabla cruzada.")
    else:
        normal = elegir("Mostrar", ["Conteos", "% por fila"], "Conteos", "cruce_norm", segmentado=True, fmt=str)
        tabla = pd.crosstab(df_f[fila], df_f[columna], normalize="index" if normal == "% por fila" else False)
        if normal == "% por fila":
            tabla = (tabla * 100).round(1)
        fig = px.imshow(tabla, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                        labels={"x": et(columna), "y": et(fila), "color": "%" if normal != "Conteos" else "Cursos"})
        st.plotly_chart(fig)

# ---------------------------------------------------------------------------
# Calidad de datos
# ---------------------------------------------------------------------------
with tabs[4]:
    if not con_problemas:
        st.info("Active «Simular problemas de calidad» en la barra lateral para practicar la detección "
                "de vacíos, etiquetas mal escritas y duplicados.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Celdas vacías", int(df_f.isna().sum().sum()))
    c2.metric("Filas duplicadas", int(df_f.duplicated().sum()))
    c3.metric("Columnas con vacíos", int((df_f.isna().sum() > 0).sum()))

    st.subheader("Vacíos por columna")
    vacios = df_f.isna().mean().mul(100).round(1).reset_index()
    vacios.columns = ["columna", "pct"]
    vacios["columna"] = vacios["columna"].map(et)
    vacios = vacios[vacios["pct"] > 0].sort_values("pct")
    if vacios.empty:
        st.write("No hay vacíos.")
    else:
        fig = px.bar(vacios, x="pct", y="columna", orientation="h", text_auto=True,
                     labels={"pct": "% de vacíos", "columna": ""})
        st.plotly_chart(fig)

    st.subheader("Etiquetas escritas de varias formas")
    hallazgos = []
    for c in CATEGORICAS:
        s = df_f[c].dropna().astype(str)
        clave = s.map(lambda v: sin_acentos(v).strip().lower())
        grupos = pd.DataFrame({"valor": s, "clave": clave}).groupby("clave")["valor"].unique()
        for _, valores in grupos.items():
            if len(valores) > 1:
                hallazgos.append({"Columna": et(c),
                                  "Variantes encontradas": " | ".join(f"«{v}»" for v in valores)})
    if hallazgos:
        st.dataframe(pd.DataFrame(hallazgos), hide_index=True)
        st.caption("Se agrupan valores que solo difieren en tildes, mayúsculas o espacios. "
                   "Errores de digitación como «Sin cmabios» se ven en la pestaña Distribuciones.")
    else:
        st.write("No se encontraron etiquetas inconsistentes.")
