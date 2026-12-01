"""
Preprocesamiento y EDA de desempeño estudiantil
Carga un CSV con la estructura de experto.csv, lo diagnostica, limpia, imputa,
ajusta atípicos y muestra EDA y tendencias. Cada paso es configurable.
"""

import re
import unicodedata
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Preprocesamiento y EDA", page_icon="🧹", layout="wide")

# ---------------------------------------------------------------------------
# Estructura esperada del archivo
# ---------------------------------------------------------------------------
COL_ID = "id_estudiante"
CATEGORICAS = ["facultad", "horario_estudio", "participacion_clase", "uso_tutorias"]
NUMERICAS = [
    "asistencia_pct",
    "horas_biblioteca_virtual",
    "clics_material_extra",
    "nota_corte1",
    "nota_corte2",
    "nota_final",
]
NOTAS = ["nota_corte1", "nota_corte2", "nota_final"]
TEXTO = "comentario_retro"
ESPERADAS = [COL_ID] + CATEGORICAS + NUMERICAS + [TEXTO]

RANGOS = {
    "asistencia_pct": (0, 100),
    "horas_biblioteca_virtual": (0, None),
    "clics_material_extra": (0, None),
    "nota_corte1": (0, 5),
    "nota_corte2": (0, 5),
    "nota_final": (0, 5),
}

ORDENES = {
    "participacion_clase": ["Nula", "Baja", "Media", "Alta"],
    "horario_estudio": ["Mañana", "Tarde", "Noche"],
}

ETIQUETAS = {
    "id_estudiante": "ID estudiante",
    "facultad": "Facultad",
    "horario_estudio": "Horario de estudio",
    "participacion_clase": "Participación en clase",
    "asistencia_pct": "Asistencia (%)",
    "horas_biblioteca_virtual": "Horas en biblioteca virtual",
    "clics_material_extra": "Clics en material extra",
    "uso_tutorias": "Uso de tutorías",
    "nota_corte1": "Nota corte 1",
    "nota_corte2": "Nota corte 2",
    "nota_final": "Nota final",
    "comentario_retro": "Comentario",
    "progreso_cortes": "Cambio corte 1 → corte 2",
    "tema_comentario": "Tema del comentario",
    "Ninguno": "Ninguno",
}

UNIDADES = {
    "cero": 0, "uno": 1, "un": 1, "dos": 2, "tres": 3, "cuatro": 4,
    "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10,
}

TEMAS = [
    ("Conectividad y plataforma", r"internet|conexi|conectarme|señal|plataforma|\bapp\b"),
    ("Equipo de cómputo", r"computador"),
    ("Trabajo en grupo", r"compañeros|trabajos? en grupo|grupo de trabajo|trabajo grupal|resto del grupo"),
    ("Tiempo, trabajo o familia", r"\btrabajo\b|laborales|familiar|desplazamiento|tiempo para estudiar|horarios"),
]
SIN_DIFICULTAD = "Sin dificultad reportada"


def et(col):
    return ETIQUETAS.get(col, col)


def elegir(label, opciones, default, key, multi=False, segmentado=False, fmt=et):
    """Selector de botones (pills o segmentado) en lugar de desplegables."""
    control = st.segmented_control if segmentado else st.pills
    valor = control(
        label,
        opciones,
        selection_mode="multi" if multi else "single",
        default=default,
        format_func=fmt,
        key=key,
    )
    if not multi and valor is None:
        valor = default
    return valor


def sin_acentos(texto):
    return "".join(
        c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn"
    )


def texto_a_numero(valor):
    """Convierte '3,5', 'Tres' o 'Cuatro punto cinco' en número."""
    if pd.isna(valor):
        return np.nan
    s = str(valor).strip().lower().replace(",", ".")
    try:
        return float(s)
    except ValueError:
        pass
    s = sin_acentos(s)
    partes = re.split(r"\s+(?:punto|coma)\s+", s)
    if 1 <= len(partes) <= 2 and all(p in UNIDADES for p in partes):
        if len(partes) == 1:
            return float(UNIDADES[partes[0]])
        return float(f"{UNIDADES[partes[0]]}.{UNIDADES[partes[1]]}")
    return np.nan


def normalizar_categoria(valor):
    if pd.isna(valor) or str(valor).strip() == "":
        return np.nan
    s = re.sub(r"\s+", " ", str(valor).strip()).capitalize()
    return {"Si": "Sí"}.get(s, s)


def tema_de(comentario):
    if pd.isna(comentario):
        return np.nan
    texto = str(comentario).lower()
    for tema, patron in TEMAS:
        if re.search(patron, texto):
            return tema
    return SIN_DIFICULTAD


# ---------------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------------
@st.cache_data
def leer_csv(contenido: bytes) -> pd.DataFrame:
    for codificacion in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(BytesIO(contenido), sep=None, engine="python", encoding=codificacion)
            df.columns = df.columns.str.replace("\ufeff", "").str.strip()
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError("No se pudo leer el archivo con codificación UTF-8 ni Latin-1.")


# ---------------------------------------------------------------------------
# Pasos del preprocesamiento
# ---------------------------------------------------------------------------
def diagnostico(df):
    filas = []
    for c in df.columns:
        s = df[c]
        texto_en_num, fuera = 0, 0
        if c in NUMERICAS:
            num = pd.to_numeric(s, errors="coerce")
            texto_en_num = int((num.isna() & s.notna()).sum())
            lo, hi = RANGOS.get(c, (None, None))
            if lo is not None:
                fuera += int((num < lo).sum())
            if hi is not None:
                fuera += int((num > hi).sum())
        filas.append(
            {
                "Columna": et(c),
                "Tipo leído": str(s.dtype),
                "Vacíos": int(s.isna().sum()),
                "Texto en columna numérica": texto_en_num,
                "Fuera de rango": fuera,
                "Valores únicos": int(s.nunique()),
            }
        )
    return pd.DataFrame(filas)


def limpiar(df, quitar_dup, quitar_id_dup, normalizar, convertir_texto, validar_rango,
            clics_entero, crear_tema, crear_progreso):
    d = df.copy()
    log, conversiones = [], []

    if quitar_dup:
        n = len(d)
        d = d.drop_duplicates()
        if n - len(d):
            log.append(f"Se eliminaron {n - len(d)} filas duplicadas.")

    if quitar_id_dup:
        n = len(d)
        d = d.drop_duplicates(subset=COL_ID, keep="first")
        if n - len(d):
            log.append(f"Se eliminaron {n - len(d)} registros con ID repetido.")

    if normalizar:
        for c in CATEGORICAS:
            antes = d[c].astype(str)
            d[c] = d[c].map(normalizar_categoria)
            cambios = int((antes != d[c].astype(str)).sum())
            if cambios:
                log.append(f"{et(c)}: {cambios} valores normalizados (espacios y mayúsculas).")

    for c in NUMERICAS:
        original = d[c]
        num = pd.to_numeric(original, errors="coerce")
        pendientes = num.isna() & original.notna()
        if pendientes.any():
            if convertir_texto:
                convertidos = original[pendientes].map(texto_a_numero)
                for o, v in zip(original[pendientes], convertidos):
                    conversiones.append({"Columna": et(c), "Valor original": o, "Valor convertido": v})
                num[pendientes] = convertidos
                ok = int(convertidos.notna().sum())
                log.append(f"{et(c)}: {ok} valores escritos en texto convertidos a número.")
                if ok < pendientes.sum():
                    log.append(f"{et(c)}: {int(pendientes.sum()) - ok} valores no convertibles quedaron vacíos.")
            else:
                log.append(f"{et(c)}: {int(pendientes.sum())} valores no numéricos quedaron vacíos.")
        d[c] = num.astype(float)

    if validar_rango:
        for c, (lo, hi) in RANGOS.items():
            fuera = pd.Series(False, index=d.index)
            if lo is not None:
                fuera |= d[c] < lo
            if hi is not None:
                fuera |= d[c] > hi
            if fuera.any():
                d.loc[fuera, c] = np.nan
                log.append(f"{et(c)}: {int(fuera.sum())} valores fuera de rango pasaron a vacío.")

    if clics_entero:
        d["clics_material_extra"] = d["clics_material_extra"].round()

    if crear_tema:
        d["tema_comentario"] = d[TEXTO].map(tema_de)
        log.append("Se creó la columna Tema del comentario a partir del texto.")

    if crear_progreso:
        d["progreso_cortes"] = (d["nota_corte2"] - d["nota_corte1"]).round(2)
        log.append("Se creó la columna Cambio corte 1 → corte 2.")

    return d, log, pd.DataFrame(conversiones)


def imputar(df, metodos, grupo, valores_fijos):
    d = df.copy()
    log = []
    vacios_originales = d.isna()

    for c, metodo in metodos.items():
        n = int(d[c].isna().sum())
        if n == 0 or metodo == "Dejar vacío":
            continue
        if metodo == "Eliminar filas":
            d = d.dropna(subset=[c])
            log.append(f"{et(c)}: se eliminaron {n} filas con vacío.")
        elif metodo == "Media":
            valor = d[c].mean()
            d[c] = d[c].fillna(valor)
            log.append(f"{et(c)}: {n} vacíos imputados con la media ({valor:.2f}).")
        elif metodo == "Mediana":
            valor = d[c].median()
            d[c] = d[c].fillna(valor)
            log.append(f"{et(c)}: {n} vacíos imputados con la mediana ({valor:.2f}).")
        elif metodo == "Mediana por grupo":
            d[c] = d[c].fillna(d.groupby(grupo)[c].transform("median")).fillna(d[c].median())
            log.append(f"{et(c)}: {n} vacíos imputados con la mediana de cada grupo de {et(grupo).lower()}.")
        elif metodo == "Valor fijo":
            d[c] = d[c].fillna(valores_fijos[c])
            log.append(f"{et(c)}: {n} vacíos imputados con el valor {valores_fijos[c]}.")
        elif metodo == "Moda":
            valor = d[c].mode().iloc[0]
            d[c] = d[c].fillna(valor)
            log.append(f"{et(c)}: {n} vacíos imputados con la moda ({valor}).")
        elif metodo == "Categoría «Sin dato»":
            d[c] = d[c].fillna("Sin dato")
            log.append(f"{et(c)}: {n} vacíos marcados como «Sin dato».")

    imputados = vacios_originales.loc[d.index] & d.notna()
    return d, log, imputados


def limites(serie, metodo, factor):
    s = serie.dropna()
    if metodo == "IQR":
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        return q1 - factor * iqr, q3 + factor * iqr
    media, desv = s.mean(), s.std()
    return media - factor * desv, media + factor * desv


def tratar_atipicos(df, columnas, metodo, factor, tratamiento):
    d = df.copy()
    log = []
    marca = pd.Series(False, index=d.index)
    for c in columnas:
        lo, hi = limites(d[c], metodo, factor)
        es_atipico = (d[c] < lo) | (d[c] > hi)
        n = int(es_atipico.sum())
        if n == 0:
            continue
        marca |= es_atipico
        if tratamiento == "Recortar a los límites":
            d[c] = d[c].clip(lo, hi)
            if c in RANGOS:
                rlo, rhi = RANGOS[c]
                d[c] = d[c].clip(rlo, rhi)
            log.append(f"{et(c)}: {n} atípicos recortados al intervalo [{lo:.2f}, {hi:.2f}].")
        elif tratamiento == "Reemplazar con mediana":
            d.loc[es_atipico, c] = d.loc[~es_atipico, c].median()
            log.append(f"{et(c)}: {n} atípicos reemplazados con la mediana.")
        elif tratamiento == "Solo marcar":
            log.append(f"{et(c)}: {n} atípicos marcados en la columna es_atipico.")
    if tratamiento == "Eliminar filas":
        log.append(f"Se eliminaron {int(marca.sum())} filas con algún atípico.")
        d = d[~marca]
    elif tratamiento == "Solo marcar":
        d["es_atipico"] = marca
    return d, log


# ---------------------------------------------------------------------------
# Carga del archivo
# ---------------------------------------------------------------------------
st.title("Preprocesamiento y EDA de desempeño estudiantil")

archivo = st.file_uploader(
    "Arrastre aquí un CSV con la misma estructura de experto.csv o pulse el botón para buscarlo",
    type=["csv"],
)

EJEMPLO = Path(__file__).parent / "experto.csv"
if archivo is not None:
    contenido, nombre = archivo.getvalue(), archivo.name
elif EJEMPLO.exists():
    contenido, nombre = EJEMPLO.read_bytes(), "experto.csv (archivo de ejemplo)"
else:
    st.info("Cargue un archivo CSV para empezar.")
    st.stop()

try:
    crudo = leer_csv(contenido)
except Exception as error:
    st.error(f"No se pudo leer el archivo: {error}")
    st.stop()

faltan = [c for c in ESPERADAS if c not in crudo.columns]
if faltan:
    st.error(
        "Al archivo le faltan columnas de la estructura esperada: "
        + ", ".join(faltan)
        + ". Revise los encabezados y vuelva a cargarlo."
    )
    st.stop()

extras = [c for c in crudo.columns if c not in ESPERADAS]
st.caption(f"Archivo en uso: {nombre}. {len(crudo)} filas y {crudo.shape[1]} columnas.")
if extras:
    st.caption("Columnas adicionales conservadas sin procesar: " + ", ".join(extras))

tabs = st.tabs(
    ["1. Diagnóstico", "2. Limpieza", "3. Imputación", "4. Atípicos", "EDA", "Tendencias", "Descarga"]
)

# ---------------------------------------------------------------------------
# 1. Diagnóstico
# ---------------------------------------------------------------------------
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filas", len(crudo))
    c2.metric("Celdas vacías", int(crudo.isna().sum().sum()))
    c3.metric("Filas duplicadas", int(crudo.duplicated().sum()))
    c4.metric("IDs repetidos", int(crudo[COL_ID].duplicated().sum()))

    st.subheader("Estado de cada columna")
    st.dataframe(diagnostico(crudo), hide_index=True)

    textos = []
    for c in NUMERICAS:
        s = crudo[c]
        malos = s[pd.to_numeric(s, errors="coerce").isna() & s.notna()].unique()
        textos += [{"Columna": et(c), "Valor encontrado": v} for v in malos]
    if textos:
        st.subheader("Valores de texto en columnas numéricas")
        st.dataframe(pd.DataFrame(textos), hide_index=True)

    st.subheader("Primeras filas del archivo original")
    st.dataframe(crudo.head(15), hide_index=True)

# ---------------------------------------------------------------------------
# 2. Limpieza
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Reglas de limpieza")
    col_a, col_b = st.columns(2)
    with col_a:
        quitar_dup = st.toggle("Eliminar filas duplicadas", value=True)
        quitar_id_dup = st.toggle("Conservar solo el primer registro de cada ID", value=True)
        normalizar = st.toggle("Normalizar categorías (espacios y mayúsculas)", value=True)
        convertir_texto = st.toggle("Convertir números escritos en palabras", value=True,
                                    help="Ejemplo: «Cuatro punto cinco» pasa a 4.5")
    with col_b:
        validar_rango = st.toggle("Pasar a vacío los valores fuera de rango", value=True,
                                  help="Notas de 0 a 5, asistencia de 0 a 100, conteos y horas no negativos")
        clics_entero = st.toggle("Redondear clics a número entero", value=True)
        crear_tema = st.toggle("Clasificar comentarios por tema de dificultad", value=True)
        crear_progreso = st.toggle("Calcular cambio entre corte 1 y corte 2", value=True)

    limpio, log_limpieza, conversiones = limpiar(
        crudo, quitar_dup, quitar_id_dup, normalizar, convertir_texto, validar_rango,
        clics_entero, crear_tema, crear_progreso,
    )

    st.subheader("Cambios aplicados")
    if log_limpieza:
        for linea in log_limpieza:
            st.markdown(f"- {linea}")
    else:
        st.write("Ninguna regla produjo cambios.")

    if not conversiones.empty:
        st.subheader("Conversión de texto a número")
        st.dataframe(conversiones, hide_index=True)

    if crear_tema:
        st.subheader("Clasificación de comentarios")
        muestra = limpio[[TEXTO, "tema_comentario"]].drop_duplicates().sort_values("tema_comentario")
        st.dataframe(muestra.rename(columns=ETIQUETAS), hide_index=True, height=300)

# ---------------------------------------------------------------------------
# 3. Imputación
# ---------------------------------------------------------------------------
with tabs[2]:
    con_vacios = [c for c in limpio.columns if limpio[c].isna().any() and c not in (COL_ID, TEXTO)]
    metodos, valores_fijos = {}, {}
    grupo = "facultad"

    if not con_vacios:
        st.success("Después de la limpieza no quedan vacíos. No hace falta imputar.")
    else:
        st.subheader("Método por columna")
        grupo = elegir("Grupo para «Mediana por grupo»", CATEGORICAS, "facultad", "grupo_imp",
                       segmentado=True)
        for c in con_vacios:
            n = int(limpio[c].isna().sum())
            es_numerica = pd.api.types.is_numeric_dtype(limpio[c])
            opciones = (
                ["Mediana", "Media", "Mediana por grupo", "Valor fijo", "Eliminar filas", "Dejar vacío"]
                if es_numerica
                else ["Moda", "Categoría «Sin dato»", "Eliminar filas", "Dejar vacío"]
            )
            metodos[c] = elegir(f"{et(c)}: {n} vacíos ({n / len(limpio):.1%})", opciones,
                                "Mediana por grupo" if es_numerica else "Moda",
                                f"imp_{c}", fmt=str)
            if metodos[c] == "Valor fijo":
                valores_fijos[c] = st.number_input(f"Valor para {et(c)}", value=float(limpio[c].median()),
                                                   key=f"fijo_{c}")

    imputado, log_imputacion, mascara_imp = imputar(limpio, metodos, grupo, valores_fijos)

    if con_vacios:
        for linea in log_imputacion:
            st.markdown(f"- {linea}")

        numericas_imp = [c for c in con_vacios if pd.api.types.is_numeric_dtype(limpio[c])
                         and metodos[c] not in ("Eliminar filas", "Dejar vacío")]
        if numericas_imp:
            st.subheader("Valores imputados frente a originales")
            ver = numericas_imp[0] if len(numericas_imp) == 1 else elegir(
                "Columna", numericas_imp, numericas_imp[0], "ver_imp")
            vista = imputado[[ver]].copy()
            vista["Origen"] = np.where(mascara_imp[ver], "Imputado", "Original")
            fig = px.histogram(vista, x=ver, color="Origen", nbins=30, barmode="stack",
                               labels=ETIQUETAS,
                               color_discrete_map={"Original": "#4C78A8", "Imputado": "#F58518"})
            st.plotly_chart(fig)
            a, b = st.columns(2)
            a.metric("Media antes", f"{limpio[ver].mean():.2f}")
            b.metric("Media después", f"{imputado[ver].mean():.2f}",
                     delta=f"{imputado[ver].mean() - limpio[ver].mean():+.3f}")

# ---------------------------------------------------------------------------
# 4. Atípicos
# ---------------------------------------------------------------------------
with tabs[3]:
    numericas_disp = [c for c in NUMERICAS + ["progreso_cortes"] if c in imputado.columns]

    col_a, col_b = st.columns(2)
    with col_a:
        metodo = elegir("Método de detección", ["IQR", "Puntaje Z"], "IQR", "metodo_at",
                        segmentado=True, fmt=str)
    with col_b:
        if metodo == "IQR":
            factor = st.slider("Multiplicador del rango intercuartílico", 1.0, 3.0, 1.5, 0.1,
                               help="1.5 es el criterio usual; valores más altos detectan menos atípicos")
        else:
            factor = st.slider("Umbral de desviaciones estándar", 2.0, 4.0, 3.0, 0.1)

    resumen = []
    for c in numericas_disp:
        lo, hi = limites(imputado[c], metodo, factor)
        n = int(((imputado[c] < lo) | (imputado[c] > hi)).sum())
        resumen.append({"Columna": et(c), "Límite inferior": round(lo, 2),
                        "Límite superior": round(hi, 2), "Atípicos": n})
    resumen = pd.DataFrame(resumen)
    st.subheader("Atípicos detectados con el criterio actual")
    st.dataframe(resumen, hide_index=True)

    con_atipicos = [c for c, n in zip(numericas_disp, resumen["Atípicos"]) if n > 0]
    columnas_at = elegir("Columnas a tratar", numericas_disp, con_atipicos, "cols_at", multi=True)
    tratamiento = elegir(
        "Tratamiento",
        ["Recortar a los límites", "Reemplazar con mediana", "Eliminar filas", "Solo marcar", "No tratar"],
        "Recortar a los límites", "trat_at", segmentado=True, fmt=str,
    )

    if tratamiento == "No tratar" or not columnas_at:
        final, log_atipicos = imputado.copy(), []
    else:
        final, log_atipicos = tratar_atipicos(imputado, columnas_at, metodo, factor, tratamiento)

    for linea in log_atipicos:
        st.markdown(f"- {linea}")

    st.subheader("Antes y después del ajuste")
    ver_at = elegir("Columna", numericas_disp, con_atipicos[0] if con_atipicos else numericas_disp[0],
                    "ver_at")
    comparacion = pd.concat(
        [
            pd.DataFrame({"valor": imputado[ver_at], "Etapa": "Antes"}),
            pd.DataFrame({"valor": final[ver_at], "Etapa": "Después"}),
        ]
    )
    lo, hi = limites(imputado[ver_at], metodo, factor)
    fig = px.box(comparacion, x="Etapa", y="valor", color="Etapa", points="all",
                 labels={"valor": et(ver_at)})
    fig.add_hline(y=lo, line_dash="dot", annotation_text="Límite inferior")
    fig.add_hline(y=hi, line_dash="dot", annotation_text="Límite superior")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig)

if final.empty:
    for t in tabs[4:]:
        with t:
            st.warning("Los pasos anteriores eliminaron todas las filas. Ajuste la imputación o los atípicos.")
    st.stop()

num_final = [c for c in NUMERICAS + ["progreso_cortes"] if c in final.columns]
cat_final = CATEGORICAS + (["tema_comentario"] if "tema_comentario" in final.columns else [])

# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------
with tabs[4]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registros finales", len(final), delta=len(final) - len(crudo))
    c2.metric("Nota final promedio", f"{final['nota_final'].mean():.2f}")
    c3.metric("Aprobados (≥ 3.0)", f"{(final['nota_final'] >= 3).mean():.1%}")
    c4.metric("Asistencia promedio", f"{final['asistencia_pct'].mean():.1f} %")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Estadísticos numéricos")
        st.dataframe(final[num_final].describe().T.round(2).rename(index=ETIQUETAS))
    with col_b:
        st.subheader("Variables categóricas")
        st.dataframe(final[cat_final].describe().T.rename(index=ETIQUETAS))

    st.subheader("Distribución de una variable numérica")
    var = elegir("Variable", num_final, "nota_final", "eda_var")
    color = elegir("Colorear por", ["Ninguno"] + cat_final, "Ninguno", "eda_color", segmentado=True)
    fig = px.histogram(final, x=var, color=None if color == "Ninguno" else color, marginal="box",
                       nbins=25, barmode="overlay", opacity=0.75, labels=ETIQUETAS,
                       category_orders=ORDENES)
    if var in NOTAS:
        fig.add_vline(x=3.0, line_dash="dash", annotation_text="Aprobación")
    st.plotly_chart(fig)
    s = final[var].dropna()
    st.caption(f"Mediana {s.median():.2f}. Asimetría {s.skew():.2f}. Curtosis {s.kurt():.2f}.")

    st.subheader("Frecuencias de una variable categórica")
    var_cat = elegir("Variable categórica", cat_final, "facultad", "eda_cat")
    conteo = final[var_cat].value_counts().reset_index()
    conteo.columns = [var_cat, "Estudiantes"]
    conteo["Porcentaje"] = (conteo["Estudiantes"] / conteo["Estudiantes"].sum() * 100).round(1)
    fig = px.bar(conteo, x=var_cat, y="Estudiantes", text="Porcentaje", labels=ETIQUETAS,
                 category_orders=ORDENES)
    fig.update_traces(texttemplate="%{text} %")
    st.plotly_chart(fig)

    st.subheader("Matriz de correlación")
    corr_df = final[num_final].copy()
    corr_df["uso_tutorias"] = (final["uso_tutorias"] == "Sí").astype(int)
    corr = corr_df.corr().round(2).rename(index=ETIQUETAS, columns=ETIQUETAS)
    fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(height=560)
    st.plotly_chart(fig)
    st.caption("Uso de tutorías se codifica como 1 = Sí y 0 = No.")

# ---------------------------------------------------------------------------
# Tendencias
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Evolución de las notas por corte")
    grupo_ev = elegir("Comparar por", ["Ninguno"] + cat_final, "Ninguno", "ev_grupo", segmentado=True)
    largo = final.melt(id_vars=cat_final, value_vars=NOTAS, var_name="Corte", value_name="Nota")
    largo["Corte"] = largo["Corte"].map(ETIQUETAS)
    if grupo_ev == "Ninguno":
        evol = largo.groupby("Corte", sort=False)["Nota"].mean().reset_index()
        fig = px.line(evol, x="Corte", y="Nota", markers=True)
    else:
        evol = largo.groupby([grupo_ev, "Corte"], sort=False)["Nota"].mean().reset_index()
        fig = px.line(evol, x="Corte", y="Nota", color=grupo_ev, markers=True, labels=ETIQUETAS,
                      category_orders=ORDENES)
    fig.update_yaxes(title="Nota promedio")
    st.plotly_chart(fig)

    cambio = final["nota_corte2"] - final["nota_corte1"]
    a, b, c = st.columns(3)
    a.metric("Mejoraron del corte 1 al 2", f"{(cambio > 0).mean():.1%}")
    b.metric("Se mantuvieron", f"{(cambio == 0).mean():.1%}")
    c.metric("Bajaron", f"{(cambio < 0).mean():.1%}")

    st.subheader("Relación entre variables con línea de tendencia")
    x_opciones = [c for c in num_final if c != "nota_final"]
    eje_x = elegir("Variable explicativa", x_opciones, "asistencia_pct", "tend_x")
    eje_y = elegir("Variable de resultado", NOTAS, "nota_final", "tend_y", segmentado=True)
    color_t = elegir("Colorear por", ["Ninguno"] + cat_final, "Ninguno", "tend_color", segmentado=True)

    columnas_t = list(dict.fromkeys([eje_x, eje_y] + cat_final))
    datos = final[columnas_t].dropna(subset=[eje_x, eje_y])
    fig = px.scatter(datos, x=eje_x, y=eje_y, color=None if color_t == "Ninguno" else color_t,
                     opacity=0.7, labels=ETIQUETAS, category_orders=ORDENES)
    if eje_x != eje_y and len(datos) > 2 and datos[eje_x].nunique() > 1:
        pendiente, intercepto = np.polyfit(datos[eje_x], datos[eje_y], 1)
        xs = np.linspace(datos[eje_x].min(), datos[eje_x].max(), 50)
        fig.add_trace(go.Scatter(x=xs, y=pendiente * xs + intercepto, mode="lines",
                                 name="Tendencia", line=dict(color="black", dash="dash")))
        r = datos[eje_x].corr(datos[eje_y])
        st.plotly_chart(fig)
        st.caption(
            f"Correlación r = {r:.2f} (R² = {r ** 2:.2f}). Por cada unidad adicional de "
            f"{et(eje_x).lower()}, {et(eje_y).lower()} cambia en promedio {pendiente:+.3f}."
        )
    else:
        st.plotly_chart(fig)

    st.subheader("Nota final según cada categoría")
    cat_box = elegir("Categoría", cat_final, "participacion_clase", "box_cat")
    fig = px.box(final, x=cat_box, y="nota_final", color=cat_box, points="all", labels=ETIQUETAS,
                 category_orders=ORDENES)
    fig.add_hline(y=3.0, line_dash="dash", annotation_text="Aprobación")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig)

    tabla = final.groupby(cat_box)["nota_final"].agg(
        Estudiantes="count", Promedio="mean", Aprobados=lambda s: (s >= 3).mean() * 100
    ).round(2)
    tabla = tabla.rename(columns={"Aprobados": "Aprobados (%)"})
    st.dataframe(tabla.rename_axis(et(cat_box)))

# ---------------------------------------------------------------------------
# Descarga
# ---------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Datos procesados")
    st.dataframe(final, hide_index=True)

    registro = log_limpieza + log_imputacion + log_atipicos
    st.subheader("Registro de transformaciones")
    for linea in registro:
        st.markdown(f"- {linea}")

    a, b = st.columns(2)
    a.download_button(
        "Descargar datos procesados (CSV)",
        final.to_csv(index=False).encode("utf-8-sig"),
        file_name="experto_procesado.csv",
        mime="text/csv",
    )
    b.download_button(
        "Descargar registro de transformaciones",
        "\n".join(registro).encode("utf-8"),
        file_name="registro_transformaciones.txt",
        mime="text/plain",
    )
