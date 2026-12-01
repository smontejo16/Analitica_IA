"""
Dashboard de virtualidad con datos sintéticos
Genera cursos aleatorios con la misma estructura de la base de virtualidad
(programa, modalidad, fechas, estudiantes, estado del curso, sede...) y con
proporciones parecidas a las reales, y presenta un análisis exploratorio.
Los datos son simulados: no contienen nombres de profesores ni datos reales.
Incluye un asistente con modelos de Groq (por ejemplo GPT-OSS de OpenAI) que
redacta hallazgos, conversa sobre el EDA y permite exportar el resultado.
Con OCR (modelos de visión de Groq) se puede leer texto de imágenes o PDF
y sumarlo como contexto para los hallazgos y el chat.
"""

import base64
import hashlib
import re
import unicodedata
from datetime import datetime
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from docx import Document
from docx.shared import Pt
from groq import Groq
from PIL import Image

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


def variantes_etiquetas(d):
    """Valores que solo difieren en tildes, mayúsculas o espacios."""
    hallazgos = []
    for c in CATEGORICAS:
        s = d[c].dropna().astype(str)
        clave = s.map(lambda v: sin_acentos(v).strip().lower())
        grupos = pd.DataFrame({"valor": s, "clave": clave}).groupby("clave")["valor"].unique()
        for _, valores in grupos.items():
            if len(valores) > 1:
                hallazgos.append({"Columna": et(c),
                                  "Variantes encontradas": " | ".join(f"«{v}»" for v in valores)})
    return hallazgos


# ---------------------------------------------------------------------------
# Resumen del EDA para el modelo de lenguaje (solo datos agregados)
# ---------------------------------------------------------------------------
def resumen_eda(d):
    partes = [
        f"Datos simulados de oferta de cursos virtuales: {len(d)} ofertas, {d['codigo'].nunique()} "
        f"asignaturas, {d['programa'].nunique()} programas, semestres {d['semestre'].min()} a {d['semestre'].max()}.",
        "Estadísticos numéricos:\n" + d[NUMERICAS].describe().T.round(2).rename(index=ETIQUETAS).to_string(),
    ]
    for c in CATEGORICAS:
        if c == "semestre":
            continue
        vc = d[c].value_counts(normalize=True, dropna=False).head(12).mul(100).round(1)
        texto = "; ".join(f"{k if pd.notna(k) else 'vacío'}: {v} %" for k, v in vc.items())
        partes.append(f"Distribución de {et(c)}: {texto}")

    sem = d.groupby("semestre").agg(
        cursos=("codigo", "size"),
        estudiantes_total=("estudiantes", "sum"),
        estudiantes_promedio=("estudiantes", "mean"),
        horas_diseno_total=("horas_diseno", "sum"),
    ).round(1)
    partes.append("Evolución por semestre:\n" + sem.to_string())
    partes.append("Modalidad del curso por semestre (%):\n"
                  + pd.crosstab(d["semestre"], d["modalidad_curso"], normalize="index").mul(100).round(1).to_string())
    partes.append("Estado del curso por semestre (%):\n"
                  + pd.crosstab(d["semestre"], d["estado_curso"], normalize="index").mul(100).round(1).to_string())

    meses = d["fecha_inicio"].dt.month.value_counts().sort_index()
    partes.append("Inicios de curso por mes (todos los años): "
                  + "; ".join(f"{MESES[m - 1]}: {v}" for m, v in meses.items()))

    partes.append("Correlaciones entre variables numéricas:\n"
                  + d[NUMERICAS].corr().round(2).rename(index=ETIQUETAS, columns=ETIQUETAS).to_string())
    for grupo in ["modalidad_curso", "tipo_programa", "estado_curso", "escuela", "di_responsable"]:
        tabla = d.groupby(grupo)[["estudiantes", "duracion_dias", "horas_diseno"]].mean().round(1)
        tabla["cursos"] = d.groupby(grupo).size()
        partes.append(f"Promedios por {et(grupo)}:\n" + tabla.rename(columns=ETIQUETAS).to_string())

    ejec = d["estado_ejecucion"].value_counts()
    partes.append("Estado de ejecución hoy: " + "; ".join(f"{k}: {v}" for k, v in ejec.items()))

    vacios = d.isna().mean().mul(100).round(1)
    vacios = vacios[vacios > 0]
    calidad = [f"Filas duplicadas: {int(d.duplicated().sum())}",
               "Vacíos (%): " + ("; ".join(f"{et(k)}: {v}" for k, v in vacios.items()) or "ninguno")]
    variantes = variantes_etiquetas(d)
    if variantes:
        calidad.append("Etiquetas inconsistentes: " + "; ".join(
            f"{v['Columna']}: {v['Variantes encontradas']}" for v in variantes))
    partes.append("Calidad de datos:\n" + "\n".join(calidad))
    return "\n\n".join(partes)


# ---------------------------------------------------------------------------
# Modelo de lenguaje (Groq)
# ---------------------------------------------------------------------------
MODELOS_PREFERIDOS = {
    "openai/gpt-oss-120b": "GPT-OSS 120B (OpenAI)",
    "openai/gpt-oss-20b": "GPT-OSS 20B (OpenAI, más rápido)",
    "llama-3.3-70b-versatile": "Llama 3.3 70B (Meta)",
}
EXCLUIR_MODELOS = ("whisper", "guard", "tts", "orpheus", "safeguard", "compound", "playai")

SISTEMA = (
    "Eres analista de datos educativos en una unidad de educación virtual universitaria. "
    "Respondes siempre en español, con lenguaje claro para personas no técnicas. "
    "Te basas únicamente en el resumen del análisis exploratorio que se te entrega: no inventes cifras "
    "ni supongas datos que no aparecen. Si algo no se puede responder con el resumen, dilo. "
    "Recuerda que los datos son simulados. No uses tablas: escribe en párrafos y listas cortas."
)


MODELOS_VISION = {
    "qwen/qwen3.8-27b": "Qwen 3.8 27B",
    "qwen/qwen3.6-27b": "Qwen 3.6 27B",
    "meta-models/muse-spark-open": "Muse Spark (Meta)",
    "meta-llama/llama-4-maverick-17b-128e-instruct": "Llama 4 Maverick",
    "meta-llama/llama-4-scout-17b-16e-instruct": "Llama 4 Scout",
}
PISTAS_VISION = ("vision", "qwen3.6", "qwen3.8", "llama-4", "muse", "-vl")
MAX_PAGINAS_PDF = 5
MAX_CONTEXTO_OCR = 12000

PROMPTS_OCR = {
    "Solo texto": (
        "Transcribe todo el texto visible en la imagen respetando el orden de lectura. Conserva números, "
        "porcentajes, títulos, etiquetas de ejes y leyendas. Devuelve solo el texto, sin comentarios."
    ),
    "Texto y gráficos": (
        "La imagen puede ser una captura de un dashboard, un informe o un documento. Primero transcribe el "
        "texto visible (títulos, cifras, etiquetas, ejes y leyendas). Después describe en pocas líneas qué "
        "muestra cada gráfico o tabla y la tendencia principal que se observa. Responde en español y no "
        "inventes cifras que no se vean en la imagen."
    ),
}


def a_jpeg(contenido, lado_max=1600):
    """Reduce la imagen para no superar los límites de tamaño de la API."""
    img = Image.open(BytesIO(contenido)).convert("RGB")
    img.thumbnail((lado_max, lado_max))
    buffer = BytesIO()
    img.save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


def preparar_imagenes(archivo):
    """Convierte una imagen o las primeras páginas de un PDF en imágenes JPEG."""
    datos = archivo.getvalue()
    if archivo.name.lower().endswith(".pdf"):
        import pymupdf

        paginas = []
        with pymupdf.open(stream=datos, filetype="pdf") as doc:
            for i, pagina in enumerate(doc):
                if i >= MAX_PAGINAS_PDF:
                    break
                paginas.append((f"{archivo.name}, página {i + 1}", pagina.get_pixmap(dpi=150).tobytes("png")))
        return [(nombre, a_jpeg(img)) for nombre, img in paginas]
    return [(archivo.name, a_jpeg(datos))]


def ocr_imagen(api_key, modelo, imagen, modo):
    b64 = base64.b64encode(imagen).decode()
    respuesta = Groq(api_key=api_key).chat.completions.create(
        model=modelo,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": PROMPTS_OCR[modo]},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]}],
        temperature=0.1,
        max_completion_tokens=4096,
    )
    texto = respuesta.choices[0].message.content or ""
    return re.sub(r"<think>.*?</think>", "", texto, flags=re.S).strip()


def mensaje_error(error):
    texto = str(error)
    if "401" in texto or "invalid_api_key" in texto.lower() or "invalid api key" in texto.lower():
        return "La API key no es válida. Revísela en console.groq.com/keys."
    if "429" in texto or "rate limit" in texto.lower():
        return "Se alcanzó el límite de uso de Groq. Espere un momento o elija un modelo más liviano."
    return f"No se pudo obtener respuesta del modelo: {texto}"


def responder(api_key, modelo, mensajes, temperatura):
    """Devuelve la respuesta del modelo por partes para mostrarla mientras se escribe."""
    cliente = Groq(api_key=api_key)
    flujo = cliente.chat.completions.create(
        model=modelo, messages=mensajes, temperature=temperatura,
        max_completion_tokens=4096, stream=True,
    )
    for parte in flujo:
        if parte.choices and parte.choices[0].delta.content:
            yield parte.choices[0].delta.content


# ---------------------------------------------------------------------------
# Exportación
# ---------------------------------------------------------------------------
def construir_markdown(hallazgos, chat, resumen, incluir_chat, incluir_resumen, meta, ocr="", incluir_ocr=False):
    partes = ["# Hallazgos del análisis exploratorio de la oferta virtual", f"_{meta}_"]
    if hallazgos:
        partes += ["## Hallazgos", hallazgos["texto"], f"_Generado con {hallazgos['modelo']}._"]
    if incluir_ocr and ocr:
        partes += ["## Contexto extraído con OCR", ocr]
    if incluir_chat and chat:
        partes.append("## Conversación sobre el EDA")
        for m in chat:
            rol = "Pregunta" if m["role"] == "user" else "Respuesta"
            partes.append(f"**{rol}:** {m['content']}")
    if incluir_resumen:
        partes += ["## Resumen técnico del EDA", "```", resumen, "```"]
    return "\n\n".join(partes)


def agregar_texto(parrafo, texto):
    for i, trozo in enumerate(re.split(r"\*\*(.+?)\*\*", texto)):
        if trozo:
            run = parrafo.add_run(trozo.replace("`", "").replace("_", "") if i % 2 == 0 else trozo)
            run.bold = i % 2 == 1


def markdown_a_word(md):
    doc = Document()
    en_codigo = False
    for linea in md.splitlines():
        if linea.strip().startswith("```"):
            en_codigo = not en_codigo
            continue
        if en_codigo:
            if not linea.strip():
                continue
            run = doc.add_paragraph().add_run(linea)
            run.font.name = "Consolas"
            run.font.size = Pt(8)
            continue
        if not linea.strip():
            continue
        titulo = re.match(r"^(#{1,4})\s+(.*)", linea)
        if titulo:
            doc.add_heading(titulo.group(2).replace("**", ""), level=min(len(titulo.group(1)), 4))
        elif re.match(r"^\s*[-*•]\s+", linea):
            agregar_texto(doc.add_paragraph(style="List Bullet"), re.sub(r"^\s*[-*•]\s+", "", linea))
        elif re.match(r"^\s*\d+[.)]\s+", linea):
            agregar_texto(doc.add_paragraph(style="List Number"), re.sub(r"^\s*\d+[.)]\s+", "", linea))
        else:
            agregar_texto(doc.add_paragraph(), linea)
    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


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

st.sidebar.header("Asistente IA")
try:
    clave_guardada = st.secrets.get("GROQ_API_KEY", "")
except Exception:
    clave_guardada = ""
api_key = st.sidebar.text_input(
    "API key de Groq", value=clave_guardada, type="password",
    help="Se usa solo durante esta sesión y no se guarda en ningún lado.",
).strip()
st.sidebar.caption("Puede crear una clave gratuita en [console.groq.com/keys](https://console.groq.com/keys).")

modelo, temperatura = None, 0.3
if api_key:
    huella_clave = hashlib.sha256(api_key.encode()).hexdigest()
    if st.session_state.get("huella_clave") != huella_clave:
        try:
            ids = [m.id for m in Groq(api_key=api_key).models.list().data]
            st.session_state["modelos"] = ids
            st.session_state["huella_clave"] = huella_clave
        except Exception as error:
            st.session_state.pop("modelos", None)
            st.sidebar.error(mensaje_error(error))
    ids = st.session_state.get("modelos", [])
    disponibles = [m for m in MODELOS_PREFERIDOS if m in ids]
    disponibles += [m for m in sorted(ids) if m not in disponibles
                    and not any(x in m.lower() for x in EXCLUIR_MODELOS)][: max(0, 6 - len(disponibles))]
    if disponibles:
        modelo = st.sidebar.radio("Modelo", disponibles, format_func=lambda m: MODELOS_PREFERIDOS.get(m, m))
        temperatura = st.sidebar.slider("Creatividad de las respuestas", 0.0, 1.0, 0.3, 0.1,
                                        help="Valores bajos dan respuestas más precisas y constantes")
        st.sidebar.success("Asistente listo.")
    elif ids:
        st.sidebar.error("La cuenta no tiene modelos de texto disponibles.")
listo = bool(api_key and modelo)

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

tabs = st.tabs(["Resumen", "Distribuciones", "Tendencias", "Relaciones", "Calidad de datos",
                "Hallazgos con IA"])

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
    hallazgos = variantes_etiquetas(df_f)
    if hallazgos:
        st.dataframe(pd.DataFrame(hallazgos), hide_index=True)
        st.caption("Se agrupan valores que solo difieren en tildes, mayúsculas o espacios. "
                   "Errores de digitación como «Sin cmabios» se ven en la pestaña Distribuciones.")
    else:
        st.write("No se encontraron etiquetas inconsistentes.")

# ---------------------------------------------------------------------------
# Hallazgos con IA, chat y exportación
# ---------------------------------------------------------------------------
with tabs[5]:
    resumen = resumen_eda(df_f)

    st.caption("Al modelo solo se envía un resumen agregado del EDA (conteos, porcentajes, promedios y "
               "correlaciones). Las filas de datos nunca salen de la aplicación.")
    with st.expander("Ver el resumen que recibe el modelo"):
        st.code(resumen, language=None)

    if not listo:
        st.info("Escriba su API key de Groq en la barra lateral para generar hallazgos y chatear sobre el EDA.")

    # --- Contexto con OCR ----------------------------------------------------
    st.subheader("Contexto adicional con OCR")
    st.caption("Cargue capturas del dashboard, informes, guías o documentos escaneados. Un modelo de visión "
               "de Groq lee el texto y lo agrega como contexto para los hallazgos y el chat. "
               f"De los PDF se leen las primeras {MAX_PAGINAS_PDF} páginas.")

    ids_disponibles = st.session_state.get("modelos", []) if api_key else []
    vision = [m for m in MODELOS_VISION if m in ids_disponibles]
    vision += [m for m in ids_disponibles if m not in vision and any(x in m.lower() for x in PISTAS_VISION)]

    archivos_ocr = st.file_uploader("Imágenes o PDF para leer", type=["png", "jpg", "jpeg", "webp", "pdf"],
                                    accept_multiple_files=True, key="archivos_ocr")
    col_a, col_b = st.columns(2)
    with col_a:
        modo_ocr = elegir("Qué extraer", list(PROMPTS_OCR), "Texto y gráficos", "modo_ocr",
                          segmentado=True, fmt=str)
    modelo_vision = None
    with col_b:
        if vision:
            modelo_vision = elegir("Modelo de visión", vision, vision[0], "modelo_vision", segmentado=True,
                                   fmt=lambda m: MODELOS_VISION.get(m, m))
        elif api_key and ids_disponibles:
            st.warning("No se encontró un modelo de visión conocido en su cuenta.")
            modelo_vision = st.text_input(
                "ID del modelo de visión",
                help="Consulte los modelos con imágenes en console.groq.com/docs/vision",
            ).strip() or None

    if st.button("Extraer texto con OCR", disabled=not (api_key and modelo_vision and archivos_ocr)):
        resultados = []
        try:
            imagenes = [img for archivo in archivos_ocr for img in preparar_imagenes(archivo)]
        except Exception as error:
            imagenes = []
            st.error(f"No se pudo abrir uno de los archivos: {error}")
        progreso = st.progress(0.0, text="Leyendo archivos…")
        for i, (nombre, imagen) in enumerate(imagenes, start=1):
            progreso.progress(i / len(imagenes), text=f"Leyendo {nombre} ({i} de {len(imagenes)})")
            try:
                resultados.append(f"### {nombre}\n\n{ocr_imagen(api_key, modelo_vision, imagen, modo_ocr)}")
            except Exception as error:
                st.error(f"{nombre}: {mensaje_error(error)}")
        progreso.empty()
        if resultados:
            st.session_state["ocr_texto"] = "\n\n".join(resultados)
            st.success(f"Se leyeron {len(resultados)} imágenes o páginas. Puede corregir el texto abajo.")

    if st.session_state.get("ocr_texto"):
        st.text_area("Texto extraído (puede editarlo)", key="ocr_texto", height=220)
        col_a, col_b = st.columns([3, 1])
        usar_ocr = col_a.toggle("Usar este contexto en los hallazgos y el chat", value=True, key="usar_ocr")
        if col_b.button("Borrar texto extraído"):
            del st.session_state["ocr_texto"]
            st.rerun()
    else:
        usar_ocr = False

    contexto_ocr = st.session_state.get("ocr_texto", "").strip()[:MAX_CONTEXTO_OCR] if usar_ocr else ""
    huella_datos = hashlib.md5((resumen + contexto_ocr).encode()).hexdigest()
    bloque_ocr = (
        "\n\nContexto adicional extraído con OCR de documentos o capturas que aportó el usuario. "
        "Úsalo para complementar el análisis y aclara cuándo una afirmación viene de este contexto y no del EDA:"
        f"\n\n{contexto_ocr}" if contexto_ocr else ""
    )

    # --- Hallazgos -----------------------------------------------------------
    st.subheader("Hallazgos")
    col_a, col_b = st.columns(2)
    with col_a:
        extension = elegir("Extensión", ["Breve", "Detallado"], "Detallado", "ia_ext", segmentado=True, fmt=str)
    with col_b:
        publico = elegir("Dirigido a", ["Equipo de diseño instruccional", "Directivos"],
                         "Equipo de diseño instruccional", "ia_publico", segmentado=True, fmt=str)
    instrucciones = st.text_area("Instrucciones adicionales (opcional)", height=70,
                                 placeholder="Ejemplo: enfóquese en los cursos autocontenidos y en la carga de diseño")

    if st.button("Generar hallazgos", type="primary", disabled=not listo):
        largo = ("entre 150 y 250 palabras" if extension == "Breve"
                 else "entre 500 y 800 palabras")
        pedido = (
            f"Resumen del análisis exploratorio:\n\n{resumen}\n\n"
            f"Redacta los hallazgos principales para {publico.lower()}, {largo}. "
            "Usa estos subtítulos con ###: Panorama general, Tendencias en el tiempo, Diferencias entre grupos, "
            "Relaciones entre variables, Calidad de los datos y Recomendaciones. "
            "Cita cifras concretas del resumen en cada punto."
        ) + bloque_ocr
        if instrucciones.strip():
            pedido += f" Indicaciones adicionales del usuario: {instrucciones.strip()}"
        try:
            with st.container(border=True):
                texto = st.write_stream(responder(
                    api_key, modelo, [{"role": "system", "content": SISTEMA}, {"role": "user", "content": pedido}],
                    temperatura,
                ))
            st.session_state["hallazgos"] = {
                "texto": texto, "modelo": MODELOS_PREFERIDOS.get(modelo, modelo),
                "huella": huella_datos, "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
        except Exception as error:
            st.error(mensaje_error(error))
    elif "hallazgos" in st.session_state:
        h = st.session_state["hallazgos"]
        if h["huella"] != huella_datos:
            st.warning("Los datos o los filtros cambiaron después de generar estos hallazgos. "
                       "Pulse «Generar hallazgos» para actualizarlos.")
        with st.container(border=True):
            st.markdown(h["texto"])
        st.caption(f"Generado con {h['modelo']} el {h['fecha']}.")

    # --- Chat ----------------------------------------------------------------
    st.subheader("Chat sobre el EDA")
    chat = st.session_state.setdefault("chat", [])

    sugerencias = ["¿Qué tendencia es la más importante?",
                   "¿Qué problemas de calidad conviene corregir primero?",
                   "¿Qué recomendaría para planear el próximo semestre?"]
    pregunta = None
    for col, sugerencia in zip(st.columns(len(sugerencias)), sugerencias):
        if col.button(sugerencia, disabled=not listo):
            pregunta = sugerencia

    for m in chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    escrita = st.chat_input("Pregunte algo sobre el EDA", disabled=not listo)
    pregunta = escrita or pregunta

    if pregunta:
        chat.append({"role": "user", "content": pregunta})
        with st.chat_message("user"):
            st.markdown(pregunta)
        contexto = f"{SISTEMA}\n\nResumen del análisis exploratorio actual:\n\n{resumen}{bloque_ocr}"
        if "hallazgos" in st.session_state:
            contexto += f"\n\nHallazgos redactados previamente:\n\n{st.session_state['hallazgos']['texto']}"
        mensajes = [{"role": "system", "content": contexto}] + chat[-12:]
        with st.chat_message("assistant"):
            try:
                respuesta = st.write_stream(responder(api_key, modelo, mensajes, temperatura))
                chat.append({"role": "assistant", "content": respuesta})
            except Exception as error:
                chat.pop()
                st.error(mensaje_error(error))

    if chat and st.button("Borrar conversación"):
        st.session_state["chat"] = []
        st.rerun()

    # --- Exportación ---------------------------------------------------------
    st.subheader("Exportar")
    hallazgos_ia = st.session_state.get("hallazgos")
    texto_ocr = st.session_state.get("ocr_texto", "").strip()
    col_a, col_b, col_c = st.columns(3)
    incluir_chat = col_a.toggle("Incluir la conversación", value=True, disabled=not chat)
    incluir_ocr = col_b.toggle("Incluir el texto del OCR", value=True, disabled=not texto_ocr)
    incluir_resumen = col_c.toggle("Incluir el resumen técnico del EDA", value=not hallazgos_ia)

    if (not hallazgos_ia and not (incluir_chat and chat) and not (incluir_ocr and texto_ocr)
            and not incluir_resumen):
        st.info("Genere hallazgos, converse con el asistente o incluya el resumen técnico para exportar.")
    else:
        meta = (f"Datos simulados: {len(df_f)} cursos, semilla {semilla}, años {anio_ini} a {anio_fin}. "
                f"Exportado el {datetime.now().strftime('%Y-%m-%d %H:%M')}.")
        md = construir_markdown(hallazgos_ia, chat, resumen, incluir_chat, incluir_resumen, meta,
                                texto_ocr, incluir_ocr)
        col_a, col_b = st.columns(2)
        col_a.download_button("Descargar en Word", markdown_a_word(md), file_name="hallazgos_eda.docx",
                              mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        col_b.download_button("Descargar en Markdown", md.encode("utf-8"), file_name="hallazgos_eda.md",
                              mime="text/markdown")
