# Dashboard EDA de virtualidad con asistente de IA

Aplicación en Streamlit que genera datos simulados de la oferta de cursos virtuales, presenta un análisis exploratorio de datos (EDA) interactivo y usa modelos de lenguaje de Groq para redactar hallazgos, conversar sobre los resultados y leer documentos con OCR.

Los datos se generan al azar con la estructura y las proporciones aproximadas de una base real de virtualidad. No contienen nombres de profesores, estudiantes ni cursos reales, por lo que la aplicación se puede publicar en un repositorio público.

## Contenido

- [Funcionalidades](#funcionalidades)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Instalación local](#instalación-local)
- [Publicación en Streamlit Community Cloud](#publicación-en-streamlit-community-cloud)
- [Configuración de la API key de Groq](#configuración-de-la-api-key-de-groq)
- [Guía de uso](#guía-de-uso)
- [Datos simulados](#datos-simulados)
- [Privacidad](#privacidad)
- [Solución de problemas](#solución-de-problemas)

## Funcionalidades

- **Generador de datos sintéticos:** de 200 a 5000 ofertas de curso con 20 variables, semilla reproducible y rango de años configurable.
- **Simulación de problemas de calidad:** vacíos, etiquetas mal escritas y filas duplicadas, para practicar la limpieza de datos.
- **EDA interactivo:** estadísticos, distribuciones, tendencias por semestre, estacionalidad, correlaciones, tablas cruzadas y diagnóstico de calidad.
- **Hallazgos con IA:** un modelo de Groq (por defecto GPT-OSS 120B de OpenAI) redacta los hallazgos del EDA para el equipo de diseño instruccional o para directivos.
- **Chat sobre el EDA:** preguntas libres o sugeridas sobre los resultados, con memoria de la conversación.
- **OCR con modelos de visión:** lectura de imágenes y PDF (capturas del dashboard, informes, guías) para sumarlos como contexto.
- **Exportación:** hallazgos, conversación, texto del OCR y resumen técnico en Word (`.docx`) o Markdown (`.md`), y datos en CSV.
- **Controles sin desplegables:** botones de selección, interruptores y deslizadores.

## Estructura del repositorio

```
├── app.py             # Aplicación de Streamlit
├── requirements.txt   # Dependencias de Python
└── README.md          # Este archivo
```

## Instalación local

Requisitos: Python 3.10 o superior.

```bash
# 1. Clonar el repositorio
git clone https://github.com/<usuario>/<repositorio>.git
cd <repositorio>

# 2. Crear y activar un entorno virtual (opcional, recomendado)
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar la aplicación
streamlit run app.py
```

La aplicación se abre en el navegador en `http://localhost:8501`.

### Dependencias

| Paquete | Uso |
|---|---|
| `streamlit` | Interfaz web |
| `pandas`, `numpy` | Generación y análisis de datos |
| `plotly` | Gráficos interactivos |
| `groq` | Conexión con los modelos de lenguaje y de visión |
| `python-docx` | Exportación a Word |
| `pymupdf` | Lectura de PDF para el OCR |
| `pillow` | Procesamiento de imágenes para el OCR |

## Publicación en Streamlit Community Cloud

1. Suba `app.py`, `requirements.txt` y `README.md` a un repositorio de GitHub.
2. Entre a [share.streamlit.io](https://share.streamlit.io) e inicie sesión con su cuenta de GitHub.
3. Pulse **Create app** y seleccione el repositorio, la rama (`main`) y el archivo principal (`app.py`). Si la app está en una subcarpeta, indique la ruta, por ejemplo `virtualidad/app.py`.
4. Pulse **Deploy**. La primera instalación tarda uno o dos minutos.

Cada `commit` al repositorio actualiza la aplicación automáticamente.

## Configuración de la API key de Groq

Las funciones de IA (hallazgos, chat y OCR) necesitan una API key de Groq. Se puede crear una gratuita en [console.groq.com/keys](https://console.groq.com/keys). El EDA funciona sin clave.

Hay dos formas de usarla:

**Opción 1: escribirla en la aplicación.** Pegue la clave en el campo **API key de Groq** de la barra lateral. Se usa solo durante la sesión y no se guarda. Es la opción recomendada para una app pública, porque cada persona usa su propia clave y su propia cuota.

**Opción 2: guardarla como secreto.** La clave se carga sola al abrir la app.

- En Streamlit Cloud: **Settings → Secrets**, y agregue:

  ```toml
  GROQ_API_KEY = "gsk_su_clave"
  ```

- En local: cree el archivo `.streamlit/secrets.toml` con la misma línea.

> **Importante:** nunca suba `secrets.toml` ni la clave al repositorio. Agregue `.streamlit/secrets.toml` al archivo `.gitignore`. Si guarda la clave como secreto en una app pública, todos los visitantes consumirán su cuota.

### Modelos

La aplicación consulta qué modelos tiene disponibles la cuenta y muestra solo esos.

- **Texto (hallazgos y chat):** por defecto `openai/gpt-oss-120b`. También ofrece `openai/gpt-oss-20b` (más rápido) y `llama-3.3-70b-versatile` si están disponibles.
- **Visión (OCR):** detecta modelos como `qwen/qwen3.8-27b` o `qwen/qwen3.6-27b`. Groq cambia este catálogo con frecuencia; si ninguno de los conocidos está disponible, la app permite escribir el ID de un modelo nuevo. Consulte la lista vigente en [console.groq.com/docs/vision](https://console.groq.com/docs/vision).

## Guía de uso

### Barra lateral

| Control | Función |
|---|---|
| Número de cursos | Tamaño de la muestra simulada |
| Semilla aleatoria | Permite repetir exactamente la misma muestra |
| Años de oferta | Rango de fechas de inicio de los cursos |
| Simular problemas de calidad | Agrega vacíos, etiquetas inconsistentes y duplicados |
| Generar otra muestra | Crea datos nuevos con otra semilla |
| Filtros | Modalidad del curso y tipo de programa |
| Descargar CSV | Exporta los datos filtrados |
| Asistente IA | API key, modelo y creatividad de las respuestas |

### Pestañas

1. **Resumen:** vista de los datos, estadísticos descriptivos y ranking de programas.
2. **Distribuciones:** histogramas (con escala logarítmica opcional) y frecuencias de variables categóricas.
3. **Tendencias:** oferta y estudiantes por semestre, composición del estado del curso, mapa de calor de inicios por mes y estado de ejecución.
4. **Relaciones:** matriz de correlación, cajas por grupo y tablas cruzadas.
5. **Calidad de datos:** vacíos por columna y etiquetas escritas de varias formas.
6. **Hallazgos con IA:**
   - **Contexto adicional con OCR:** cargue imágenes o PDF, elija entre *Solo texto* o *Texto y gráficos* y pulse **Extraer texto con OCR**. El texto se puede editar antes de usarlo.
   - **Hallazgos:** elija extensión y público, agregue indicaciones si quiere y pulse **Generar hallazgos**.
   - **Chat:** escriba preguntas o use las sugeridas.
   - **Exportar:** elija qué incluir y descargue en Word o Markdown.

Si cambia los filtros, la muestra o el texto del OCR después de generar los hallazgos, la app avisa que quedaron desactualizados.

## Datos simulados

Cada fila es una oferta de curso. Las variables son:

| Variable | Descripción |
|---|---|
| `codigo`, `asignatura` | Código y nombre ficticio del curso |
| `programa`, `tipo_programa`, `escuela` | Programa académico, nivel y escuela |
| `modalidad_programa`, `modalidad_curso` | Virtual, Presencial, Híbrido o Autocontenido |
| `tipo_distribucion`, `cohorte` | Grupo, Beta, Cohorte o No aplica, y número de cohorte |
| `id_profesor` | Código ficticio del profesor |
| `fecha_inicio`, `fecha_fin`, `duracion_dias`, `semestre` | Calendario del curso |
| `estudiantes` | Número de estudiantes |
| `estado_curso` | Nuevo, Actualización, Sin cambios o Cancelado |
| `estado_ejecucion` | Finalizado, En curso o Programado, según la fecha actual |
| `horas_diseno` | Horas de diseño instruccional dedicadas |
| `di_responsable` | Diseñadora responsable (ficticia) |
| `sede` | Sede de la oferta |

Las proporciones imitan una base real: predominio de la modalidad virtual, picos de inicio en enero, julio y agosto, cursos autocontenidos con muchos más estudiantes y cursos nuevos con más horas de diseño. La asignación de escuelas a programas es aproximada.

## Privacidad

- **Hallazgos y chat:** al modelo solo se envía un resumen agregado del EDA (conteos, porcentajes, promedios y correlaciones). Las filas de datos no salen de la aplicación. El resumen enviado se puede revisar en la pestaña **Hallazgos con IA**.
- **OCR:** las imágenes y páginas de PDF sí se envían completas a Groq. No cargue documentos con datos personales de estudiantes, profesores o personal.
- **API key:** no se almacena. Solo vive en la sesión del navegador o en los secretos de Streamlit.

## Solución de problemas

| Problema | Solución |
|---|---|
| «La API key no es válida» | Verifique la clave en [console.groq.com/keys](https://console.groq.com/keys) y péguela sin espacios. |
| «Se alcanzó el límite de uso de Groq» | Espere un minuto o cambie a un modelo más liviano, como GPT-OSS 20B. |
| No aparece ningún modelo de visión | Groq retiró los modelos conocidos. Escriba el ID de un modelo vigente de [console.groq.com/docs/vision](https://console.groq.com/docs/vision). |
| El OCR omite páginas de un PDF | Solo se leen las primeras 5 páginas. Divida el PDF o cargue capturas de las páginas que necesita. |
| Error al instalar en Streamlit Cloud | Revise que `requirements.txt` esté en la misma carpeta que `app.py`. |
| Los controles de botones no aparecen | Actualice Streamlit a la versión 1.40 o superior. |
