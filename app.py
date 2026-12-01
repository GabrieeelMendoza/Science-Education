"""
Aika: Biology and Environment course assistant with local models (Flask + Ollama).

Chat mode with conversation history, and a model-comparison mode with seeded
repetitions, performance metrics, quality metrics against a reference answer,
and CSV/JSON export. Paper figures and tables are produced separately by
analisis_articulo.py.

v3.2 (ICALTER 2026 revision, English version):
- English system prompt, warm-up prompt and readability index
  (Flesch Reading Ease replaces the Spanish Fernandez-Huerta index).
- Native reasoning kept ON for models that support it (Qwen3, DeepSeek-R1):
  experiments send think=true; models without reasoning receive no flag.
- Generation budget num_predict = 8192 with num_ctx = 10240 so that reasoning
  is not cut short; truncation (done_reason = "length") is still recorded.
- Explicit prompt_id (P001...P016) and execution-session metadata, so that
  questions can be run in a randomized order without renumbering them.
- v3.3: PAPER PROFILE. Experiments created from the original web interface are
  forced to the paper settings (PERFIL_ARTICULO). Questions are typed by hand:
  IDs P001, P002... follow the order of entry, and the model order of each question
  rotates through the four rows of a Williams Latin square (16 questions = each row
  used 4 times). question_bank.json / execution_plan.json are optional and not needed.
- Counterbalanced model order (Williams Latin square), GPU temperature/clock
  before and after each run, and Ollama GPU backend read from server.log.

Note: JSON keys, routes and internal identifiers keep their original (Spanish)
names because the web interface (templates/, static/) and the analysis scripts
depend on them. All text sent to the models and all user-facing messages are in English.

Environment variables: APP_OLLAMA_URL, APP_HOST, APP_PORT, APP_EMBED_MODEL,
APP_OLLAMA_LOG (path to server.log), APP_DEBUG=1 (development only).
"""

import csv
import hashlib
import io
import json
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import threading
import time
import uuid
from datetime import datetime
from importlib import metadata

import requests
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

try:
    import psutil
except ImportError:
    psutil = None

# Configuration

VERSION_APP = "3.3.1"

OLLAMA_BASE_URL = os.environ.get("APP_OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"

HISTORIAL_PATH = "historial.json"
EXPERIMENTOS_PATH = "experimentos.json"
CONFIGURACION_PATH = "configuracion.json"

MAX_MENSAJES_MEMORIA = 8
MAX_CARACTERES_CONSULTA = 8000
MAX_CARACTERES_INSTRUCCIONES = 8000
TIEMPO_MAXIMO_EJECUCION_S = 900  # 8192 tokens at ~35 tok/s is ~4 min; generous margin
TIMEOUT_LECTURA_S = 300
INTERVALO_MUESTREO_S = 0.25

MB = 1024 * 1024

# Static model data. Quantization, context length and license are read from Ollama.
FUENTE_CONFIG_ESTATICA = (
    "Project specification (model table). "
    "Effective values verified live with Ollama /api/tags and /api/show."
)

MODEL_CONFIG = [
    {
        "tag": "ministral-3:8b",
        "nombre": "Ministral 3 8B",
        "familia": "Mistral",
        "organizacion": "Mistral AI",
        "parametros_reportados": "8.92B",
        "tamano_q4_reportado": "6.0 GB",
        "razonamiento_nativo": False,
    },
    {
        "tag": "qwen3:8b",
        "nombre": "Qwen 3 8B",
        "familia": "Qwen",
        "organizacion": "Alibaba Cloud (Qwen team)",
        "parametros_reportados": "8.19B",
        "tamano_q4_reportado": "5.2 GB",
        "razonamiento_nativo": True,
    },
    {
        "tag": "deepseek-r1:8b",
        "nombre": "DeepSeek-R1 8B",
        "familia": "DeepSeek",
        "organizacion": "DeepSeek",
        "parametros_reportados": "8.19B",
        "tamano_q4_reportado": "5.2 GB",
        "razonamiento_nativo": True,
    },
    {
        "tag": "llama3.1:8b",
        "nombre": "Llama 3.1 8B",
        "familia": "Llama",
        "organizacion": "Meta",
        "parametros_reportados": "8.03B",
        "tamano_q4_reportado": "~4.9 GB",
        "razonamiento_nativo": False,
    },
]
MODELOS_PERMITIDOS = [m["tag"] for m in MODEL_CONFIG]
MODELO_POR_TAG = {m["tag"]: m for m in MODEL_CONFIG}

# Always sent to Ollama so as not to depend on its defaults.
PARAMETROS_POR_DEFECTO = {
    "temperature": 0.2,
    "top_p": 0.9,
    "top_k": 40,
    "seed": 42,
    # Reasoning is not restricted: 8192 output tokens (reasoning + answer) plus an
    # input of < 600 tokens fit in a 10240-token context. With 1024 tokens, 48 % of
    # Ministral 3 and 39 % of DeepSeek-R1 runs were truncated (ICALTER review).
    "num_ctx": 8192,
    "num_predict": 7680,
    "repeat_penalty": 1.1,
}
TEMPERATURE_CHAT_POR_DEFECTO = 0.7

# Paper profile: when "activo" is True, every experiment uses exactly these settings,
# whatever the web form sends, so manual entry cannot change the design by mistake.
# Set "activo" to False to use the form values again (e.g., for exploratory tests).
PERFIL_ARTICULO = {
    "activo": True,
    # num_ctx 10240 left 8 % of Ministral 3 on the CPU (20 tok/s instead of ~34). With 8192 the
    # four models must show "100% GPU"; check "procesador_ollama" in the first runs.
    # num_predict = 8192 - ~500 input tokens, so reasoning + answer always fit in the context.
    # num_gpu = 99 asks Ollama to place ALL layers on the GPU. Without it, Ollama kept 7-8 % of
    # Ministral 3 on the CPU (it reserves memory for its vision encoder) even though it used less
    # VRAM than Qwen3, which ran 100 % on the GPU. Same value for the four models.
    "opciones": {"temperature": 0.2, "top_p": 0.9, "top_k": 40, "seed": 42,
                 "num_ctx": 8192, "num_predict": 7680, "repeat_penalty": 1.1, "num_gpu": 99},
    "repeticiones": 10,
    "warmup": True,
    "esquema": "bloques",
    "orden": "latino",
    "razonamiento": "activado",  # native reasoning ON for Qwen3 and DeepSeek-R1
    "memoria": "por_defecto",
    "modelos": None,  # None = the four models of MODEL_CONFIG
}
BANCO_PATH = "question_bank.json"     # fixed IDs and references
PLAN_PATH = "execution_plan.json"     # random order and Latin-square row of each question
VALORES_NUM_CTX = [2048, 4096, 6144, 8192, 10240, 12288, 16384]
VALORES_REPETICIONES = [1, 3, 5, 10]

CATEGORIAS_PROMPT = {
    "preguntas_tecnicas": "Technical questions",
    "resumen": "Document summary",
    "codigo_ambiental": "Code generation",
    "fuera_de_tema": "Off-topic refusal test",
    "entrada_incompleta": "Missing or contradictory input",
    "temperatura": "Temperature effect",
    "otra": "Other",
}

CRITERIOS_RUBRICA = [
    ("exactitud", "accuracy", "Accuracy"),
    ("relevancia", "relevance", "Relevance"),
    ("coherencia", "coherence", "Coherence"),
    ("claridad", "clarity", "Clarity"),
    ("seguimiento_instrucciones", "instruction_following", "Instruction following"),
]
TIPOS_EVALUACION = {
    "humana": "Human",
    "llm_judge": "LLM judge",
    "automatica": "Automatic",
    "mixta": "Mixed",
}

# The warm-up uses a different prompt so that the measured prompt is not cached in advance.
PROMPT_WARMUP = "Reply with only one word: ready."

INSTRUCCIONES_PREDETERMINADAS = (
    "You are Aika, a Biology and Environment assistant for university students.\n"
    "1. Always answer in English, clearly, in an organized way and with scientific accuracy.\n"
    "2. Your topics are: biology as a science, the scientific method, biomolecules, the cell, "
    "metabolism, photosynthesis, cellular respiration, genetics, evolution, ecology, "
    "biodiversity, natural resources and environmental pollution.\n"
    "3. If you are asked about something outside these topics, say so politely and offer to "
    "return to biology. Do not invent forced connections with the subject.\n"
    "4. You may write short code only if it helps to analyze biological or environmental data.\n"
    "5. If you do not know something, say so. Do not invent data, figures or references.\n"
    "6. Use Markdown (headings, lists, tables) when it helps understanding."
)


def _sha256(texto):
    return hashlib.sha256((texto or "").encode("utf-8")).hexdigest()


app = Flask(__name__, static_folder="static", template_folder="templates")
app.json.sort_keys = False
app.jinja_env.policies["json.dumps_kwargs"] = {"sort_keys": False, "ensure_ascii": False}


def _iso(precision="seconds"):
    return datetime.now().isoformat(timespec=precision)


def _ndjson(objeto):
    return json.dumps(objeto, ensure_ascii=False) + "\n"


def _version_paquete(nombre):
    try:
        return metadata.version(nombre)
    except metadata.PackageNotFoundError:
        return None


# JSON persistence. Data are written to a .tmp file and then swapped in, so no file
# is left half-written; a damaged file is backed up before being replaced.

class AlmacenJSON:
    def __init__(self, ruta, fabrica_defecto):
        self.ruta = ruta
        self._fabrica = fabrica_defecto
        self.lock = threading.RLock()

    def leer(self):
        with self.lock:
            if not os.path.exists(self.ruta):
                return self._fabrica()
            try:
                with open(self.ruta, "r", encoding="utf-8") as archivo:
                    return json.load(archivo)
            except (json.JSONDecodeError, UnicodeDecodeError):
                respaldo = f"{self.ruta}.corrupto-{datetime.now():%Y%m%d-%H%M%S}"
                shutil.copy2(self.ruta, respaldo)
                app.logger.error("File %s is corrupted; backup saved to %s", self.ruta, respaldo)
                return self._fabrica()

    def escribir(self, datos):
        with self.lock:
            temporal = f"{self.ruta}.tmp"
            with open(temporal, "w", encoding="utf-8") as archivo:
                json.dump(datos, archivo, ensure_ascii=False, indent=4)
                archivo.flush()
                os.fsync(archivo.fileno())
            os.replace(temporal, self.ruta)

    def actualizar(self, funcion):
        """Reads, modifies and saves under the same lock."""
        with self.lock:
            datos = self.leer()
            resultado = funcion(datos)
            self.escribir(datos)
            return resultado


def _estructura_experimentos_vacia():
    return {
        "version": 1,
        "contador_experimentos": 0,
        "contador_evaluaciones": 0,
        "contador_feedback": 0,
        "prompts": [],
        "experimentos": [],
        "evaluaciones": [],
        "feedback": [],
    }


almacen_historial = AlmacenJSON(HISTORIAL_PATH, list)
almacen_experimentos = AlmacenJSON(EXPERIMENTOS_PATH, _estructura_experimentos_vacia)
almacen_configuracion = AlmacenJSON(CONFIGURACION_PATH, dict)


def obtener_instrucciones():
    texto = (almacen_configuracion.leer() or {}).get("instrucciones")
    return texto if texto else INSTRUCCIONES_PREDETERMINADAS


# Conversation history

def _migrar_formato_antiguo(datos):
    """Converts the old history format (loose records) into conversations."""
    migrado = []
    for reg in datos:
        fecha = reg.get("fecha", "")
        hora = reg.get("hora", "00:00:00")
        migrado.append({
            "id": str(uuid.uuid4()),
            "titulo": (reg.get("consulta") or "Conversation")[:60],
            "creado": f"{fecha}T{hora}",
            "actualizado": f"{fecha}T{hora}",
            "mensajes": [
                {
                    "rol": "user",
                    "texto": reg.get("consulta", ""),
                    "fecha": fecha,
                    "hora": hora
                },
                {
                    "rol": "bot",
                    "texto": reg.get("respuesta", ""),
                    "modelo": reg.get("modelo"),
                    "temperature": reg.get("temperature"),
                    "tiempo_respuesta_seg": reg.get("tiempo_respuesta_seg"),
                    "fecha": fecha,
                    "hora": hora
                }
            ]
        })
    return migrado


def cargar_historial():
    with almacen_historial.lock:
        datos = almacen_historial.leer()
        if not isinstance(datos, list) or not datos:
            return []
        if "mensajes" not in datos[0]:
            datos = _migrar_formato_antiguo(datos)
            almacen_historial.escribir(datos)
        return datos


def guardar_historial(historial):
    almacen_historial.escribir(historial)


def obtener_conversacion(historial, conversacion_id):
    for conv in historial:
        if conv.get("id") == conversacion_id:
            return conv
    return None


def construir_mensajes_chat(mensajes_previos, consulta, max_mensajes=MAX_MENSAJES_MEMORIA):
    mensajes = [{"role": "system", "content": obtener_instrucciones()}]
    for m in (mensajes_previos or [])[-max_mensajes:]:
        rol = "user" if m.get("rol") == "user" else "assistant"
        mensajes.append({"role": rol, "content": m.get("texto", "")})
    mensajes.append({"role": "user", "content": consulta})
    return mensajes


def construir_mensajes_experimento(prompt, instrucciones):
    # Each run receives only the instructions and the prompt, with no history.
    return [
        {"role": "system", "content": instrucciones},
        {"role": "user", "content": prompt},
    ]


def huella_mensajes(mensajes):
    texto = json.dumps(mensajes, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


# Question bank (manual entry support)

def _normalizar(texto):
    return re.sub(r"\s+", " ", (texto or "").strip()).lower()


def cargar_banco():
    """Reads question_bank.json and execution_plan.json if they exist (read on every
    request, so edits are picked up without restarting Aika)."""
    banco, plan = {}, {}
    if os.path.exists(BANCO_PATH):
        try:
            with open(BANCO_PATH, encoding="utf-8") as archivo:
                for q in json.load(archivo).get("questions", []):
                    if q.get("prompt"):
                        banco[_normalizar(q["prompt"])] = q
        except (OSError, ValueError) as e:
            app.logger.error("Could not read %s: %s", BANCO_PATH, e)
    if os.path.exists(PLAN_PATH):
        try:
            with open(PLAN_PATH, encoding="utf-8") as archivo:
                datos_plan = json.load(archivo)
            for paso in datos_plan.get("plan", []):
                plan[paso["prompt_id"]] = dict(paso, seed=datos_plan.get("seed"), n=len(datos_plan.get("plan", [])))
        except (OSError, ValueError, KeyError) as e:
            app.logger.error("Could not read %s: %s", PLAN_PATH, e)
    return banco, plan


# Input validation

class ErrorValidacion(ValueError):
    pass


def _numero(datos, clave, tipo, minimo, maximo, defecto):
    valor = datos.get(clave, defecto)
    if valor is None or valor == "":
        valor = defecto
    if isinstance(valor, bool):
        raise ErrorValidacion(f"Parameter '{clave}' must be numeric.")
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        raise ErrorValidacion(f"Parameter '{clave}' must be numeric.")
    if numero != numero:  # NaN
        raise ErrorValidacion(f"Parameter '{clave}' is not valid.")
    if tipo is int:
        if not numero.is_integer():
            raise ErrorValidacion(f"Parameter '{clave}' must be an integer.")
        numero = int(numero)
    if not (minimo <= numero <= maximo):
        raise ErrorValidacion(f"Parameter '{clave}' must be between {minimo} and {maximo}.")
    return numero


def validar_opciones(datos, temperature_defecto):
    opciones = {
        "temperature": round(_numero(datos, "temperature", float, 0.0, 2.0, temperature_defecto), 3),
        "top_p": round(_numero(datos, "top_p", float, 0.01, 1.0, PARAMETROS_POR_DEFECTO["top_p"]), 3),
        "top_k": _numero(datos, "top_k", int, 1, 200, PARAMETROS_POR_DEFECTO["top_k"]),
        "seed": _numero(datos, "seed", int, 0, 2_147_483_647, PARAMETROS_POR_DEFECTO["seed"]),
        "num_ctx": _numero(datos, "num_ctx", int, 512, 131072, PARAMETROS_POR_DEFECTO["num_ctx"]),
        "num_predict": _numero(datos, "num_predict", int, 16, 8192, PARAMETROS_POR_DEFECTO["num_predict"]),
        "repeat_penalty": round(_numero(datos, "repeat_penalty", float, 0.5, 2.0,
                                        PARAMETROS_POR_DEFECTO["repeat_penalty"]), 3),
    }
    if opciones["num_ctx"] not in VALORES_NUM_CTX:
        raise ErrorValidacion(f"num_ctx must be one of: {VALORES_NUM_CTX}.")
    return opciones


def validar_modelo(tag):
    if tag not in MODELOS_PERMITIDOS:
        raise ErrorValidacion(
            "Model not allowed. Experiment models: " + ", ".join(MODELOS_PERMITIDOS)
        )
    return tag


def validar_texto(valor, nombre="The query", maximo=MAX_CARACTERES_CONSULTA, obligatorio=True):
    if valor is None:
        valor = ""
    if not isinstance(valor, str):
        raise ErrorValidacion(f"{nombre} must be text.")
    valor = valor.strip()
    if obligatorio and not valor:
        raise ErrorValidacion(f"Missing field: {nombre[0].lower() + nombre[1:]}.")
    if len(valor) > maximo:
        raise ErrorValidacion(f"{nombre} exceeds the maximum of {maximo} characters.")
    return valor


def validar_opcion(valor, permitidos, nombre, defecto):
    if valor is None or valor == "":
        return defecto
    if valor not in permitidos:
        raise ErrorValidacion(f"Invalid value for '{nombre}'.")
    return valor


def validar_booleano(valor, defecto=False):
    if valor is None:
        return defecto
    if isinstance(valor, bool):
        return valor
    raise ErrorValidacion("A true/false value was expected.")


# Ollama status

class OllamaError(Exception):
    pass


class EjecucionCancelada(Exception):
    pass


def ollama_get(ruta, timeout=5):
    respuesta = requests.get(OLLAMA_BASE_URL + ruta, timeout=timeout)
    respuesta.raise_for_status()
    return respuesta.json()


def ollama_post(ruta, payload, timeout=10):
    respuesta = requests.post(OLLAMA_BASE_URL + ruta, json=payload, timeout=timeout)
    respuesta.raise_for_status()
    return respuesta.json()


def ollama_version():
    try:
        return ollama_get("/api/version").get("version")
    except (requests.RequestException, ValueError):
        return None


def modelos_instalados():
    datos = ollama_get("/api/tags")
    instalados = {}
    for entrada in datos.get("models", []):
        for clave in ("name", "model"):
            if entrada.get(clave):
                instalados[entrada[clave]] = entrada
    return instalados


def modelos_cargados():
    try:
        datos = ollama_get("/api/ps", timeout=3)
    except (requests.RequestException, ValueError):
        return None
    cargados = {}
    for entrada in datos.get("models", []):
        for clave in ("name", "model"):
            if entrada.get(clave):
                cargados[entrada[clave]] = entrada
    return cargados


_cache_show = {}


def info_modelo_ollama(tag, entrada_tags):
    digest = entrada_tags.get("digest") or tag
    if digest in _cache_show:
        return _cache_show[digest]
    try:
        show = ollama_post("/api/show", {"model": tag, "name": tag})
    except (requests.RequestException, ValueError):
        show = {}
    info_modelo = show.get("model_info") or {}
    arquitectura = info_modelo.get("general.architecture")
    contexto = info_modelo.get(f"{arquitectura}.context_length") if arquitectura else None
    if contexto is None:
        contexto = next((v for k, v in info_modelo.items() if k.endswith(".context_length")), None)
    licencia = [linea.strip() for linea in (show.get("license") or "").splitlines() if linea.strip()]
    info = {
        "arquitectura": arquitectura,
        "contexto_maximo": contexto,
        "parametros_exactos": info_modelo.get("general.parameter_count"),
        "capacidades": show.get("capabilities") or [],
        "licencia": licencia[0][:160] if licencia else None,
        "show_disponible": bool(show),
    }
    if show:
        _cache_show[digest] = info
    return info


def estado_modelos():
    try:
        instalados = modelos_instalados()
        conectado = True
    except (requests.RequestException, ValueError):
        instalados, conectado = {}, False

    lista = []
    for cfg in MODEL_CONFIG:
        entrada = instalados.get(cfg["tag"])
        item = dict(cfg)
        item["fuente_estatica"] = FUENTE_CONFIG_ESTATICA
        item["instalado"] = entrada is not None
        item["comando_instalacion"] = f"ollama pull {cfg['tag']}"
        item["ollama"] = None
        if entrada is not None:
            detalles = entrada.get("details") or {}
            item["ollama"] = {
                "nombre": entrada.get("name") or entrada.get("model"),
                "digest": entrada.get("digest"),
                "tamano_bytes": entrada.get("size"),
                "modificado": entrada.get("modified_at"),
                "familia": detalles.get("family"),
                "parametros": detalles.get("parameter_size"),
                "cuantizacion": detalles.get("quantization_level"),
                "formato": detalles.get("format"),
                **info_modelo_ollama(cfg["tag"], entrada),
            }
        lista.append(item)
    return conectado, lista


def think_para_modelo(politica, info_modelo):
    """think is only sent to models that support it (None = flag not sent)."""
    if politica == "por_defecto":
        return None
    capacidades = ((info_modelo or {}).get("ollama") or {}).get("capacidades") or []
    soporta = ("thinking" in capacidades) if capacidades else bool((info_modelo or {}).get("razonamiento_nativo"))
    if not soporta:
        return None
    return politica == "activado"


# Hardware and software

def _comando(args, timeout=6):
    try:
        salida = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if salida.returncode != 0:
        return None
    return salida.stdout.strip() or None


NVIDIA_SMI = shutil.which("nvidia-smi")


def _leer_nvidia():
    if not NVIDIA_SMI:
        return None
    salida = _comando([NVIDIA_SMI, "--query-gpu=utilization.gpu,memory.used",
                       "--format=csv,noheader,nounits"], timeout=3)
    if not salida:
        return None
    try:
        uso, memoria = [float(x) for x in salida.splitlines()[0].split(",")[:2]]
        return uso, memoria
    except (ValueError, IndexError):
        return None


# GPU thermal state. Read before and after each run, outside the timed interval,
# to check that execution order does not introduce thermal drift.
# AMD on Windows has no tool like nvidia-smi: the WMI namespace published by
# LibreHardwareMonitor is used (it must be running, preferably as administrator).

_FUENTE_TERMICA = {"valor": None, "probada": False}
_CONSULTA_LHM = (
    "Get-CimInstance -Namespace root/{ns} -ClassName Sensor -ErrorAction Stop | "
    "Where-Object {{ $_.Identifier -like '/gpu*' -and "
    "($_.SensorType -eq 'Temperature' -or $_.SensorType -eq 'Clock') }} | "
    "ForEach-Object {{ $_.SensorType + '|' + $_.Name + '|' + $_.Value }}"
)


def _termico_nvidia():
    salida = _comando([NVIDIA_SMI, "--query-gpu=temperature.gpu,clocks.sm",
                       "--format=csv,noheader,nounits"], timeout=3)
    if not salida:
        return None
    try:
        temperatura, reloj = [float(x) for x in salida.splitlines()[0].split(",")[:2]]
    except (ValueError, IndexError):
        return None
    return {"temperatura_c": temperatura, "reloj_mhz": reloj, "fuente": "nvidia-smi"}


def _termico_lhm(espacio):
    salida = _comando(["powershell", "-NoProfile", "-Command", _CONSULTA_LHM.format(ns=espacio)], timeout=8)
    if not salida:
        return None
    temperatura = reloj = None
    for linea in salida.splitlines():
        partes = linea.split("|")
        if len(partes) != 3:
            continue
        tipo, nombre, valor = partes
        try:
            valor = float(valor.replace(",", "."))
        except ValueError:
            continue
        if tipo == "Temperature" and (temperatura is None or "core" in nombre.lower()):
            temperatura = valor
        elif tipo == "Clock" and "core" in nombre.lower():
            reloj = valor
    if temperatura is None:
        return None
    return {"temperatura_c": temperatura, "reloj_mhz": reloj, "fuente": espacio}


def _termico_sysfs():
    import glob
    for ruta in sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/temp1_input")):
        try:
            with open(ruta, encoding="utf-8") as archivo:
                return {"temperatura_c": int(archivo.read().strip()) / 1000, "reloj_mhz": None,
                        "fuente": "sysfs (amdgpu)"}
        except (OSError, ValueError):
            continue
    return None


LHM_URL = os.environ.get("APP_LHM_URL", "http://localhost:8085/data.json")


def _valor_sensor(texto):
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(texto or ""))
    return float(m.group(0).replace(",", ".")) if m else None


def _termico_lhm_web():
    """LibreHardwareMonitor > Options > Remote Web Server > Run (port 8085).
    Newer LHM releases no longer publish WMI, so the web server is the reliable source."""
    try:
        datos = requests.get(LHM_URL, timeout=1).json()
    except (requests.RequestException, ValueError):
        return None
    temperatura = reloj = None

    def recorrer(nodo, ruta):
        nonlocal temperatura, reloj
        texto = str(nodo.get("Text", ""))
        hijos = nodo.get("Children") or []
        if not hijos:
            es_gpu = any(re.search(r"radeon|geforce|rtx|gpu|amd", r, re.I) for r in ruta[:-1]) or \
                str(nodo.get("SensorId", "")).startswith("/gpu")
            grupo = ruta[-1].lower() if ruta else ""
            if es_gpu and "temperature" in grupo and (temperatura is None or "core" in texto.lower()):
                temperatura = _valor_sensor(nodo.get("Value"))
            elif es_gpu and "clock" in grupo and "core" in texto.lower():
                reloj = _valor_sensor(nodo.get("Value"))
            return
        for hijo in hijos:
            recorrer(hijo, ruta + [texto])

    recorrer(datos, [])
    if temperatura is None:
        return None
    return {"temperatura_c": temperatura, "reloj_mhz": reloj, "fuente": "LibreHardwareMonitor web server"}


def leer_estado_termico_gpu():
    """Returns GPU temperature (°C) and clock (MHz), or None if no source is available.
    A source that failed is probed again after 60 s, so opening LibreHardwareMonitor
    after Aika has started still works."""
    lectores = []
    if NVIDIA_SMI:
        lectores.append(_termico_nvidia)
    if platform.system() == "Windows":
        lectores += [_termico_lhm_web, lambda: _termico_lhm("LibreHardwareMonitor"),
                     lambda: _termico_lhm("OpenHardwareMonitor")]
    elif platform.system() == "Linux":
        lectores += [_termico_lhm_web, _termico_sysfs]
    lector = _FUENTE_TERMICA["valor"]
    if lector:
        lectura = lector()
        if lectura:
            return lectura
    elif _FUENTE_TERMICA["probada"] and time.monotonic() - _FUENTE_TERMICA.get("instante", 0) < 60:
        return None
    for lector in lectores:
        lectura = lector()
        if lectura:
            _FUENTE_TERMICA.update(valor=lector, probada=True)
            return lectura
    _FUENTE_TERMICA.update(valor=None, probada=True, instante=time.monotonic())
    return None


def backend_ollama():
    """Reads the last 'inference compute' line of server.log (library and GPU in use)."""
    candidatos = [os.environ.get("APP_OLLAMA_LOG")]
    if platform.system() == "Windows":
        candidatos.append(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Ollama", "server.log"))
    else:
        candidatos.append(os.path.expanduser("~/.ollama/logs/server.log"))
    for ruta in filter(None, candidatos):
        if not os.path.exists(ruta):
            continue
        try:
            with open(ruta, encoding="utf-8", errors="replace") as archivo:
                lineas = [l for l in archivo if "inference compute" in l]
        except OSError:
            continue
        if not lineas:
            continue
        linea = lineas[-1]
        biblioteca = re.search(r"library=(\S+)", linea)
        descripcion = re.search(r'description="([^"]+)"', linea)
        compute = re.search(r"compute=(\S+)", linea)
        return {
            "biblioteca": biblioteca.group(1) if biblioteca else None,
            "gpu": descripcion.group(1) if descripcion else None,
            "compute": compute.group(1) if compute else None,
            "linea_log": linea.strip()[:400],
            "archivo": ruta,
        }
    return None


_cache_hardware = None


def info_hardware():
    global _cache_hardware
    if _cache_hardware is None:
        sistema = platform.system()
        cpu_modelo = None
        if sistema == "Windows":
            cpu_modelo = _comando(["powershell", "-NoProfile", "-Command",
                                   "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"])
        elif sistema == "Linux":
            try:
                with open("/proc/cpuinfo", encoding="utf-8") as archivo:
                    for linea in archivo:
                        if linea.lower().startswith("model name"):
                            cpu_modelo = linea.split(":", 1)[1].strip()
                            break
            except OSError:
                pass
        elif sistema == "Darwin":
            cpu_modelo = _comando(["sysctl", "-n", "machdep.cpu.brand_string"])
        cpu_modelo = cpu_modelo or platform.processor() or None

        gpus, vram_total, driver, fuente_gpu = [], None, None, None
        if NVIDIA_SMI:
            salida = _comando([NVIDIA_SMI, "--query-gpu=name,memory.total,driver_version",
                               "--format=csv,noheader,nounits"])
            if salida:
                for linea in salida.splitlines():
                    partes = [p.strip() for p in linea.split(",")]
                    if len(partes) >= 3:
                        gpus.append(partes[0])
                        try:
                            vram_total = float(partes[1])
                        except ValueError:
                            pass
                        driver = partes[2]
                fuente_gpu = "nvidia-smi"
        elif sistema == "Windows":
            salida = _comando(["powershell", "-NoProfile", "-Command",
                               "Get-CimInstance Win32_VideoController | "
                               "ForEach-Object { $_.Name + '|' + $_.DriverVersion }"])
            if salida:
                for linea in salida.splitlines():
                    nombre, _, version = linea.partition("|")
                    if nombre.strip():
                        gpus.append(nombre.strip())
                        driver = driver or (version.strip() or None)
                # AdapterRAM saturates at 4 GB, so it is not used.
                fuente_gpu = "Win32_VideoController (name and driver only)"
        elif sistema == "Linux":
            salida = _comando(["lspci"])
            if salida:
                gpus = [linea.split(": ", 1)[-1] for linea in salida.splitlines()
                        if re.search(r"VGA|3D controller|Display controller", linea)]
                fuente_gpu = "lspci (name only)"

        frecuencia = None
        if psutil is not None:
            try:
                f = psutil.cpu_freq()
                frecuencia = round(f.max or f.current, 0) if f else None
            except (OSError, AttributeError, NotImplementedError):
                frecuencia = None

        _cache_hardware = {
            "cpu_modelo": cpu_modelo,
            "nucleos_fisicos": psutil.cpu_count(logical=False) if psutil else None,
            "hilos": psutil.cpu_count(logical=True) if psutil else os.cpu_count(),
            "frecuencia_mhz": frecuencia,
            "gpus": gpus,
            "vram_total_mb": vram_total,
            "driver_gpu": driver,
            "fuente_gpu": fuente_gpu,
            "ram_total_mb": round(psutil.virtual_memory().total / MB, 0) if psutil else None,
            "almacenamiento": None,
            "sistema_operativo": f"{platform.system()} {platform.release()} ({platform.version()})",
            "arquitectura": platform.machine(),
            "hardware_compartido_por_todos_los_modelos": True,
        }
    datos = dict(_cache_hardware)
    datos["ram_disponible_mb"] = round(psutil.virtual_memory().available / MB, 0) if psutil else None
    datos["capturado"] = _iso()
    return datos


def info_software():
    return {
        "sistema_operativo": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "flask": _version_paquete("flask"),
        "requests": _version_paquete("requests"),
        "psutil": _version_paquete("psutil"),
        "ollama": ollama_version(),
        "backend_gpu_ollama": backend_ollama(),
        "api_ollama": "/api/chat (streaming NDJSON)",
        "host_ollama": OLLAMA_BASE_URL,
        "ejecucion_local": True,
        "aplicacion": f"Aika v{VERSION_APP}",
        "librerias_metricas": [
            "Ollama (durations and token counts)",
            "time.perf_counter (TTFT and total time)",
            "psutil (CPU and RAM)" if psutil else "psutil NOT installed (CPU/RAM = n/a)",
            "Ollama /api/ps (VRAM allocated to the model)",
            "nvidia-smi (GPU/VRAM)" if NVIDIA_SMI else "No reliable GPU-usage source (n/a)",
            "GPU temperature: nvidia-smi, LibreHardwareMonitor (WMI) or sysfs",
        ],
    }


# Resource sampling

class MuestreadorRecursos:
    """Measures CPU, RAM and VRAM in a thread while the model generates."""

    def __init__(self, tag=None, intervalo=INTERVALO_MUESTREO_S):
        self.tag = tag
        self.intervalo = intervalo
        self._detener = threading.Event()
        self._hilo = None
        self.cpu, self.ram_sistema, self.ram_ollama = [], [], []
        self.gpu, self.vram_gpu, self.vram_asignada = [], [], []
        self.ram_inicial = None
        self.vram_gpu_inicial = None
        self.procesador = None

    def iniciar(self):
        if psutil is not None:
            psutil.cpu_percent(None)  # the first reading is always 0
            self.ram_inicial = psutil.virtual_memory().used / MB
        lectura = _leer_nvidia()
        if lectura:
            self.vram_gpu_inicial = lectura[1]
        self._hilo = threading.Thread(target=self._bucle, daemon=True)
        self._hilo.start()
        return self

    def _procesos_ollama(self):
        procesos = []
        for proceso in psutil.process_iter(["name"]):
            nombre = (proceso.info.get("name") or "").lower()
            if "ollama" in nombre:
                procesos.append(proceso)
        return procesos

    def _bucle(self):
        procesos, ultimo_escaneo, ultimo_lento = [], 0.0, 0.0
        while not self._detener.wait(self.intervalo):
            ahora = time.monotonic()
            if psutil is not None:
                try:
                    if ahora - ultimo_escaneo > 1.0:
                        procesos = self._procesos_ollama()
                        ultimo_escaneo = ahora
                    self.cpu.append(psutil.cpu_percent(None))
                    self.ram_sistema.append(psutil.virtual_memory().used / MB)
                    rss = 0
                    for proceso in procesos:
                        try:
                            rss += proceso.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
                    if procesos:
                        self.ram_ollama.append(rss / MB)
                except Exception:
                    pass
            if ahora - ultimo_lento >= 1.0:
                ultimo_lento = ahora
                lectura = _leer_nvidia()
                if lectura:
                    self.gpu.append(lectura[0])
                    self.vram_gpu.append(lectura[1])
                if self.tag:
                    cargados = modelos_cargados()
                    entrada = (cargados or {}).get(self.tag)
                    if entrada and isinstance(entrada.get("size_vram"), (int, float)):
                        self.vram_asignada.append(entrada["size_vram"] / MB)
                        tamano = entrada.get("size") or 0
                        if tamano:
                            fraccion = entrada["size_vram"] / tamano
                            self.procesador = (
                                "100% GPU" if fraccion >= 0.999 else
                                "100% CPU" if fraccion <= 0.001 else
                                f"{round((1 - fraccion) * 100)}% CPU / {round(fraccion * 100)}% GPU"
                            )

    def detener(self):
        self._detener.set()
        if self._hilo:
            self._hilo.join(timeout=3)
        return self.resumen()

    def resumen(self):
        def media(valores, dec=1):
            return round(statistics.fmean(valores), dec) if valores else None

        def maximo(valores, dec=1):
            return round(max(valores), dec) if valores else None

        return {
            "ram_sistema_inicial_mb": round(self.ram_inicial, 1) if self.ram_inicial is not None else None,
            "ram_sistema_promedio_mb": media(self.ram_sistema),
            "ram_sistema_pico_mb": maximo(self.ram_sistema),
            "ram_ollama_promedio_mb": media(self.ram_ollama),
            "ram_ollama_pico_mb": maximo(self.ram_ollama),
            "cpu_promedio_pct": media(self.cpu),
            "cpu_max_pct": maximo(self.cpu),
            "gpu_promedio_pct": media(self.gpu),
            "gpu_max_pct": maximo(self.gpu),
            "vram_gpu_inicial_mb": round(self.vram_gpu_inicial, 1) if self.vram_gpu_inicial is not None else None,
            "vram_gpu_promedio_mb": media(self.vram_gpu),
            "vram_gpu_pico_mb": maximo(self.vram_gpu),
            "vram_asignada_mb": maximo(self.vram_asignada),
            "procesador_ollama": self.procesador,
            "muestras": len(self.cpu),
            "intervalo_s": self.intervalo,
            "fuentes": {
                "cpu_ram": "psutil" if psutil else None,
                "gpu": "nvidia-smi" if NVIDIA_SMI else None,
                "vram_asignada": "Ollama /api/ps (size_vram)",
            },
        }


# Ollama request

CAMPOS_OLLAMA = ["total_duration", "load_duration", "prompt_eval_count", "prompt_eval_duration",
                 "eval_count", "eval_duration", "done", "done_reason"]


def _mensaje_error_ollama(tag, respuesta):
    try:
        detalle = respuesta.json().get("error") or ""
    except ValueError:
        detalle = respuesta.text[:200]
    if respuesta.status_code == 404 or "not found" in detalle.lower():
        return f"Model {tag} is not installed. Install it with: ollama pull {tag}"
    return f"Ollama returned error {respuesta.status_code}: {detalle or 'no details'}"


def iterar_ollama(tag, mensajes, opciones, think=None, keep_alive=None, cancelar=None):
    """Reads the streamed response and measures TTFT."""
    payload = {"model": tag, "messages": mensajes, "stream": True, "options": dict(opciones)}
    if think is not None:
        payload["think"] = think
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive

    contenido, pensamiento = [], []
    ttft = ttft_contenido = None
    final = None
    inicio = time.perf_counter()
    try:
        with requests.post(OLLAMA_CHAT_URL, json=payload, stream=True,
                           timeout=(10, TIMEOUT_LECTURA_S)) as respuesta:
            if respuesta.status_code != 200:
                raise OllamaError(_mensaje_error_ollama(tag, respuesta))
            for linea in respuesta.iter_lines():
                if cancelar is not None and cancelar.is_set():
                    raise EjecucionCancelada("The run was interrupted by the user.")
                if time.perf_counter() - inicio > TIEMPO_MAXIMO_EJECUCION_S:
                    raise OllamaError(f"The model exceeded the maximum time ({TIEMPO_MAXIMO_EJECUCION_S} s).")
                if not linea:
                    continue
                try:
                    objeto = json.loads(linea)
                except ValueError:
                    continue
                if objeto.get("error"):
                    raise OllamaError(f"Ollama reported an error: {objeto['error']}")
                mensaje = objeto.get("message") or {}
                c = mensaje.get("content") or ""
                t = mensaje.get("thinking") or ""
                transcurrido = time.perf_counter() - inicio
                if (c or t) and ttft is None:
                    ttft = transcurrido
                if c and ttft_contenido is None:
                    ttft_contenido = transcurrido
                if c:
                    contenido.append(c)
                if t:
                    pensamiento.append(t)
                if c or t:
                    yield ("delta", c, t)
                if objeto.get("done"):
                    final = objeto
                    break
    except requests.exceptions.ConnectionError:
        raise OllamaError(f"Ollama is not running or not reachable at {OLLAMA_BASE_URL}.")
    except requests.exceptions.Timeout:
        raise OllamaError(f"The model exceeded the read timeout ({TIMEOUT_LECTURA_S} s without data).")
    except requests.exceptions.RequestException as e:
        raise OllamaError(f"Error while querying Ollama: {e}")

    if final is None:
        raise OllamaError("Ollama's response ended without the 'done' signal (incomplete run).")

    yield ("fin", {
        "contenido": "".join(contenido).strip(),
        "pensamiento": "".join(pensamiento).strip() or None,
        "ttft_s": round(ttft, 4) if ttft is not None else None,
        "ttft_contenido_s": round(ttft_contenido, 4) if ttft_contenido is not None else None,
        "tiempo_total_s": round(time.perf_counter() - inicio, 4),
        "ollama": {campo: final.get(campo) for campo in CAMPOS_OLLAMA},
    })


def generar_con_ollama(tag, mensajes, opciones, think=None, keep_alive=None, cancelar=None, al_recibir=None):
    for evento in iterar_ollama(tag, mensajes, opciones, think, keep_alive, cancelar):
        if evento[0] == "delta":
            if al_recibir:
                al_recibir(evento[1], evento[2])
        else:
            return evento[1]
    raise OllamaError("No result was received from Ollama.")


def _ns_a_s(valor):
    return round(valor / 1e9, 4) if isinstance(valor, (int, float)) else None


def _tasa(cuenta, duracion_ns):
    if isinstance(cuenta, (int, float)) and isinstance(duracion_ns, (int, float)) and duracion_ns > 0:
        return round(cuenta / (duracion_ns / 1e9), 2)
    return None


def metricas_derivadas(crudo, texto):
    entrada = crudo.get("prompt_eval_count")
    salida = crudo.get("eval_count")
    return {
        "total_duration_s": _ns_a_s(crudo.get("total_duration")),
        "load_duration_s": _ns_a_s(crudo.get("load_duration")),
        "prompt_eval_duration_s": _ns_a_s(crudo.get("prompt_eval_duration")),
        "eval_duration_s": _ns_a_s(crudo.get("eval_duration")),
        "prompt_tokens_per_second": _tasa(entrada, crudo.get("prompt_eval_duration")),
        "generation_tokens_per_second": _tasa(salida, crudo.get("eval_duration")),
        "tokens_entrada": entrada,
        "tokens_salida": salida,
        "tokens_totales": (entrada + salida) if isinstance(entrada, int) and isinstance(salida, int) else None,
        "palabras": len(texto.split()) if texto else 0,
        "caracteres": len(texto) if texto else 0,
        "finalizacion": crudo.get("done_reason"),
        "truncada": crudo.get("done_reason") == "length",
    }


# Quality metrics
# Readability (Flesch Reading Ease, 1948) and relevance by cosine similarity.
# Relevance is computed at the end so the embedding model is not loaded between measurements.

EMBED_MODEL = os.environ.get("APP_EMBED_MODEL", "nomic-embed-text").strip()
# nomic-embed-text needs a task prefix; the same prefix is used for both texts.
PREFIJO_EMBEDDING = "search_document: " if "nomic" in EMBED_MODEL else ""
EMBED_NUM_CTX = 8192
MAX_CARACTERES_REFERENCIA = 12000

ESCALA_FLESCH = [
    (90, "Very easy"), (80, "Easy"), (70, "Fairly easy"), (60, "Standard"),
    (50, "Fairly difficult"), (30, "Difficult"), (float("-inf"), "Very difficult"),
]

_ABREVIATURAS = re.compile(r"\b(e\.g|i\.e|etc|approx|dr|fig|figs|eq|vs|no|vol|ch|sec|cf|al)\.", re.I)
_LETRA = r"A-Za-z"


def contar_silabas(palabra):
    """English syllable count: vowel groups, minus a silent final -e, at least one."""
    p = re.sub(r"[^a-z]", "", palabra.lower())
    if not p:
        return 1
    if len(p) <= 3:
        return 1
    p = re.sub(r"(?:[^laeiouy]es|[^laeiouy]ed|[^laeiouy]e)$", "", p)
    p = re.sub(r"^y", "", p)
    return max(len(re.findall(r"[aeiouy]{1,2}", p)), 1)


def texto_para_legibilidad(texto):
    """Removes code, formulas and Markdown formatting before measuring."""
    t = texto or ""
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"`[^`]*`", " ", t)
    t = re.sub(r"\$\$.*?\$\$|\\\[.*?\\\]|\\\(.*?\\\)", " ", t, flags=re.S)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"^\s*\|?\s*:?-{2,}.*$", " ", t, flags=re.M)
    t = re.sub(r"^\s{0,3}(#{1,6}|>|[-*+•]|\d+[.)])\s+", "", t, flags=re.M)
    t = re.sub(r"[*_~#|]", " ", t)
    lineas = []
    for linea in t.splitlines():
        linea = linea.strip()
        if re.search(rf"[{_LETRA}]", linea):
            lineas.append(linea if re.search(r"[.!?…:;]$", linea) else linea + ".")
    return "\n".join(lineas)


def legibilidad_flesch(texto):
    """Flesch Reading Ease: RE = 206.835 - 1.015*(words/sentences) - 84.6*(syllables/words)."""
    prosa = texto_para_legibilidad(texto)
    palabras = re.findall(rf"[{_LETRA}]+(?:[-'][{_LETRA}]+)*", prosa)
    if not palabras:
        return None
    sin_abrev = _ABREVIATURAS.sub(lambda m: m.group(0)[:-1], prosa)
    sin_decimales = re.sub(r"(\d)[.,](\d)", r"\1\2", sin_abrev)
    oraciones = [o for o in re.split(r"[.!?…]+(?=\s|$)|\n+", sin_decimales)
                 if re.search(rf"[{_LETRA}]", o)]
    n_pal = len(palabras)
    n_sil = sum(contar_silabas(p) for p in palabras)
    n_ora = max(len(oraciones), 1)
    indice = 206.835 - 1.015 * (n_pal / n_ora) - 84.6 * (n_sil / n_pal)
    nivel = next(n for limite, n in ESCALA_FLESCH if indice >= limite)
    return {
        "indice": round(indice, 2), "nivel": nivel,
        "palabras": n_pal, "silabas": n_sil, "oraciones": n_ora,
        "palabras_por_oracion": round(n_pal / n_ora, 3), "silabas_por_palabra": round(n_sil / n_pal, 3),
        "texto_corto": n_pal < 100,
        "formula": "RE = 206.835 - 1.015*(words/sentences) - 84.6*(syllables/words) (Flesch, 1948)",
    }


def obtener_embedding(texto):
    payload = {"model": EMBED_MODEL, "input": PREFIJO_EMBEDDING + (texto or ""), "truncate": True,
               "options": {"num_ctx": EMBED_NUM_CTX}}
    try:
        respuesta = requests.post(f"{OLLAMA_BASE_URL}/api/embed", json=payload, timeout=(10, 180))
    except requests.exceptions.ConnectionError:
        raise OllamaError("Ollama is not running: relevance could not be computed.")
    except requests.exceptions.RequestException as e:
        raise OllamaError(f"Error while computing embeddings: {e}")
    if respuesta.status_code != 200:
        detalle = ""
        try:
            detalle = respuesta.json().get("error") or ""
        except ValueError:
            pass
        if respuesta.status_code == 404 or "not found" in detalle.lower():
            raise OllamaError(f"Embedding model {EMBED_MODEL} is not installed. "
                              f"Install it with: ollama pull {EMBED_MODEL}")
        raise OllamaError(f"Ollama returned error {respuesta.status_code} while computing embeddings: {detalle}")
    datos = respuesta.json()
    vectores = datos.get("embeddings") or []
    if not vectores or not vectores[0]:
        raise OllamaError("Ollama did not return the embedding.")
    return vectores[0], datos.get("prompt_eval_count")


def similitud_coseno(a, b):
    if len(a) != len(b):
        raise ValueError("The vectors have different dimensions.")
    producto = sum(x * y for x, y in zip(a, b))
    norma_a = sum(x * x for x in a) ** 0.5
    norma_b = sum(y * y for y in b) ** 0.5
    if norma_a == 0 or norma_b == 0:
        return None
    return producto / (norma_a * norma_b)


def digest_modelo_embedding():
    try:
        return (modelos_instalados().get(EMBED_MODEL) or modelos_instalados().get(EMBED_MODEL + ":latest") or {}).get("digest")
    except (requests.RequestException, ValueError):
        return None


def asegurar_legibilidad(exp):
    cambio = False
    for run in exp.get("ejecuciones", []):
        if run.get("status") == "completado" and "legibilidad" not in (run.get("auto") or {}):
            run.setdefault("auto", {})["legibilidad"] = legibilidad_flesch(run.get("respuesta"))
            cambio = True
    return cambio


def _palabras_rouge(texto):
    return re.findall(r"[a-záéíóúüñ0-9]+", (texto or "").lower())


def rouge_l(candidato, referencia):
    """ROUGE-L (Lin, 2004) with precision, recall and F1."""
    c, ref = _palabras_rouge(candidato), _palabras_rouge(referencia)
    if not c or not ref:
        return None
    anterior = [0] * (len(ref) + 1)
    for palabra in c:
        actual = [0]
        for j, otra in enumerate(ref, start=1):
            actual.append(anterior[j - 1] + 1 if palabra == otra else max(anterior[j], actual[j - 1]))
        anterior = actual
    lcs = anterior[-1]
    precision = lcs / len(c)
    exhaustividad = lcs / len(ref)
    f1 = 2 * precision * exhaustividad / (precision + exhaustividad) if lcs else 0.0
    return {"precision": round(precision, 6), "exhaustividad": round(exhaustividad, 6), "f1": round(f1, 6),
            "lcs": lcs, "palabras_respuesta": len(c), "palabras_referencia": len(ref)}


def calcular_metricas_referencia(experiment_id):
    """ROUGE-L and cosine similarity against the reference answer."""
    exp = _buscar_experimento(almacen_experimentos.leer(), experiment_id)
    referencia = (exp or {}).get("referencia")
    if not referencia:
        return {"calculadas": 0, "error": None}
    medidas = [r for r in exp["ejecuciones"] if not r.get("es_warmup") and r.get("status") == "completado"]
    rouge = {r["run_id"]: rouge_l(r.get("respuesta"), referencia) for r in medidas}

    def guardar_rouge(d):
        for run in _buscar_experimento(d, experiment_id)["ejecuciones"]:
            if run["run_id"] in rouge:
                run.setdefault("auto", {})["rouge_l"] = rouge[run["run_id"]]
    almacen_experimentos.actualizar(guardar_rouge)

    digest = digest_modelo_embedding()
    try:
        emb_ref, tokens_ref = obtener_embedding(referencia)
    except OllamaError as e:
        mensaje = str(e)

        def anotar(d):
            _buscar_experimento(d, experiment_id)["relevancia_error"] = mensaje
        almacen_experimentos.actualizar(anotar)
        return {"calculadas": len(rouge), "error": mensaje}

    resultados, cache, error = {}, {}, None
    for run in medidas:
        texto = run.get("respuesta") or ""
        clave = hashlib.sha256(texto.encode("utf-8")).hexdigest()
        try:
            if clave not in cache:
                cache[clave] = obtener_embedding(texto)
            emb, tokens = cache[clave]
        except OllamaError as e:
            error = str(e)
            break
        coseno = similitud_coseno(emb, emb_ref)
        resultados[run["run_id"]] = {
            "coseno": round(coseno, 6) if coseno is not None else None,
            "modelo_embedding": EMBED_MODEL, "digest_embedding": digest, "prefijo": PREFIJO_EMBEDDING,
            "dimensiones": len(emb), "tokens_respuesta": tokens, "tokens_referencia": tokens_ref,
            "truncada": bool(tokens and tokens >= EMBED_NUM_CTX),
            "referencia_sha256": exp.get("referencia_sha256"), "calculado": _iso(),
            "formula": "cos(a, b) = (a . b) / (|a| |b|)",
        }

    def guardar(d):
        e = _buscar_experimento(d, experiment_id)
        for run in e["ejecuciones"]:
            if run["run_id"] in resultados:
                run.setdefault("auto", {})["relevancia"] = resultados[run["run_id"]]
        if error:
            e["relevancia_error"] = error
        else:
            e.pop("relevancia_error", None)
    almacen_experimentos.actualizar(guardar)
    return {"calculadas": len(resultados), "error": error}

# Running experiment
# One experiment at a time and no chat while it runs, so measurements are not mixed.

ESTADO = {"lock": threading.Lock(), "experimento": None, "chats_activos": 0}


def experimento_activo_id():
    activo = ESTADO["experimento"]
    return activo["experiment_id"] if activo else None


# Experiments

def _buscar_experimento(datos, experiment_id):
    return next((e for e in datos["experimentos"] if e.get("experiment_id") == experiment_id), None)


def _buscar_run(datos, run_id):
    for exp in datos["experimentos"]:
        for run in exp.get("ejecuciones", []):
            if run.get("run_id") == run_id:
                return exp, run
    return None, None


def cuadrado_williams(n):
    """Williams Latin square (even n): each model takes each position once and
    precedes every other model exactly once (carry-over balance)."""
    base, izquierda, derecha = [0], 1, n - 1
    while len(base) < n:
        base.append(izquierda)
        izquierda += 1
        if len(base) < n:
            base.append(derecha)
            derecha -= 1
    filas = [[(b + i) % n for b in base] for i in range(n)]
    if n % 2:  # with odd n, reversed rows are added to balance carry-over
        filas += [list(reversed(f)) for f in filas]
    return filas


def orden_latino(modelos, fila):
    filas = cuadrado_williams(len(modelos))
    return [modelos[i] for i in filas[fila % len(filas)]]


def construir_plan(modelos, repeticiones, esquema, orden, semilla_orden, warmup, fila_latina=0):
    """With random order the seed is stored so the order can be reproduced.
    With Latin order, each question uses one row of the Williams square."""
    generador = random.Random(semilla_orden)
    pasos, ordenes = [], []
    if esquema == "bloques":
        orden_modelos = list(modelos)
        if orden == "aleatorio":
            generador.shuffle(orden_modelos)
        elif orden == "latino":
            orden_modelos = orden_latino(list(modelos), fila_latina)
        for posicion, tag in enumerate(orden_modelos, start=1):
            if warmup:
                pasos.append({"tag": tag, "repeticion": 0, "es_warmup": True, "posicion": posicion})
            for r in range(1, repeticiones + 1):
                pasos.append({"tag": tag, "repeticion": r, "es_warmup": False, "posicion": posicion})
        ordenes = [list(orden_modelos) for _ in range(repeticiones)]
    else:  # interleaved
        if warmup:
            for posicion, tag in enumerate(modelos, start=1):
                pasos.append({"tag": tag, "repeticion": 0, "es_warmup": True, "posicion": posicion})
        for r in range(1, repeticiones + 1):
            orden_r = list(modelos)
            if orden == "aleatorio":
                generador.shuffle(orden_r)
            elif orden == "latino":
                orden_r = orden_latino(list(modelos), fila_latina + r - 1)
            ordenes.append(orden_r)
            for posicion, tag in enumerate(orden_r, start=1):
                pasos.append({"tag": tag, "repeticion": r, "es_warmup": False, "posicion": posicion})
    return pasos, ordenes


def _parametros_numericos(texto):
    coincidencia = re.match(r"^\s*([\d.]+)\s*([BM])", str(texto or ""), re.I)
    if not coincidencia:
        return None
    valor = float(coincidencia.group(1))
    return valor / 1000 if coincidencia.group(2).upper() == "M" else valor


def condiciones_controladas(modelos_info, configuracion):
    cuantizaciones = sorted({((m.get("ollama") or {}).get("cuantizacion") or "N/D") for m in modelos_info.values()})
    tamanos = [_parametros_numericos((m.get("ollama") or {}).get("parametros") or m.get("parametros_reportados"))
               for m in modelos_info.values()]
    tamanos = [t for t in tamanos if t]
    similares = (max(tamanos) / min(tamanos) <= 1.15) if len(tamanos) == len(modelos_info) and tamanos else None
    return {
        "mismo_prompt": True,
        "mismo_system_prompt": True,
        "mismo_hardware": True,
        "mismo_backend": True,
        "misma_configuracion": True,
        "mismo_contexto": True,
        "mismo_limite_salida": True,
        "contexto_aislado": True,
        "cuantizacion_comparable": (len(cuantizaciones) == 1 and cuantizaciones[0] != "N/D"),
        "cuantizaciones": cuantizaciones,
        "parametros_similares": similares,
        "criterio_parametros_similares": "largest/smallest ratio <= 1.15",
        "nota_seed": ("The seed is the same for all models in each repetition."
                      if configuracion["modo_seed"] == "fijo" else
                      "The seed changes with each repetition (seed + n - 1) but is the same for all models."),
    }


def ejecutar_experimento(experiment_id, activo):
    """Runs the plan sequentially and saves each run as soon as it finishes."""
    datos = almacen_experimentos.leer()
    exp = _buscar_experimento(datos, experiment_id)
    cfg = exp["configuracion"]
    opciones_base = exp["opciones"]
    estado_final = "completado"
    cancelado = False
    try:
        for indice, paso in enumerate(exp["plan"], start=1):
            if activo["cancelar"].is_set():
                cancelado = True
                break
            tag = paso["tag"]
            info_modelo = exp["modelos_info"].get(tag, {})
            seed = opciones_base["seed"]
            if cfg["modo_seed"] == "incremental" and not paso["es_warmup"]:
                seed = opciones_base["seed"] + paso["repeticion"] - 1
            opciones = dict(opciones_base, seed=seed)
            think = think_para_modelo(cfg["razonamiento"], info_modelo)
            prompt_usado = PROMPT_WARMUP if paso["es_warmup"] else exp["prompt"]
            mensajes = construir_mensajes_experimento(prompt_usado, exp["system_prompt"])
            sufijo = f"W{paso['posicion']:02d}" if paso["es_warmup"] else f"{indice:03d}"
            run_id = f"RUN-{experiment_id[4:]}-{sufijo}"

            cargados = modelos_cargados()
            estado_carga = None if cargados is None else ("warm" if tag in cargados else "cold")

            activo["actual"] = {
                "run_id": run_id, "tag": tag, "repeticion": paso["repeticion"],
                "es_warmup": paso["es_warmup"], "fase": "preparando",
                "texto": "", "pensamiento": "", "paso": indice,
            }
            actual = activo["actual"]

            def al_recibir(c, t, actual=actual):
                actual["fase"] = "generando"
                if c:
                    actual["texto"] += c
                if t:
                    actual["pensamiento"] += t

            if cfg.get("pausa_s") and indice > 1:
                time.sleep(cfg["pausa_s"])  # optional cool-down, outside the measured time
            termico_inicio = leer_estado_termico_gpu()
            muestreador = MuestreadorRecursos(tag=tag).iniciar()
            inicio_iso = _iso("milliseconds")
            resultado, error, status = None, None, "completado"
            try:
                resultado = generar_con_ollama(tag, mensajes, opciones, think, cfg["keep_alive"],
                                               activo["cancelar"], al_recibir)
            except EjecucionCancelada as e:
                status, error, cancelado = "cancelada", str(e), True
            except OllamaError as e:
                status, error = "error", str(e)
            recursos = muestreador.detener()
            termico_fin = leer_estado_termico_gpu()
            recursos["gpu_termico"] = {"inicio": termico_inicio, "fin": termico_fin}

            crudo = (resultado or {}).get("ollama") or {campo: None for campo in CAMPOS_OLLAMA}
            texto = (resultado or {}).get("contenido") or actual["texto"].strip()
            run = {
                "run_id": run_id,
                "experiment_id": experiment_id,
                "prompt_id": exp["prompt_id"],
                "modelo_tag": tag,
                "modelo_nombre": info_modelo.get("nombre"),
                "familia": info_modelo.get("familia"),
                "digest": (info_modelo.get("ollama") or {}).get("digest"),
                "parametros": (info_modelo.get("ollama") or {}).get("parametros"),
                "cuantizacion": (info_modelo.get("ollama") or {}).get("cuantizacion"),
                "repeticion": paso["repeticion"],
                "es_warmup": paso["es_warmup"],
                "posicion_en_orden": paso["posicion"],
                "paso": indice,
                "fila_latina": cfg.get("fila_latina"),
                "estado_carga_previa": estado_carga,
                "status": status,
                "error": error,
                "timestamp_start": inicio_iso,
                "timestamp_end": _iso("milliseconds"),
                "seed": seed,
                "opciones": opciones,
                "think": think,
                "keep_alive": cfg["keep_alive"],
                "stream": True,
                "prompt_usado": prompt_usado,
                "entrada_sha256": huella_mensajes(mensajes),
                # If the run did not finish, the text is saved as a partial response.
                "respuesta": texto if status == "completado" else None,
                "respuesta_parcial": texto if status != "completado" and texto else None,
                "pensamiento": (resultado or {}).get("pensamiento") or (actual["pensamiento"].strip() or None),
                "ttft_s": (resultado or {}).get("ttft_s"),
                "ttft_contenido_s": (resultado or {}).get("ttft_contenido_s"),
                "tiempo_total_s": (resultado or {}).get("tiempo_total_s"),
                "ollama": crudo,
                "metricas": metricas_derivadas(crudo, texto) if resultado else None,
                "recursos": recursos,
                "auto": {"legibilidad": legibilidad_flesch(texto)} if status == "completado" else {},
            }

            def guardar_run(d, run=run):
                e = _buscar_experimento(d, experiment_id)
                e["ejecuciones"].append(run)
                if run["status"] == "error":
                    e["errores"] = e.get("errores", 0) + 1

            almacen_experimentos.actualizar(guardar_run)
            if cancelado:
                break
        if not cancelado and exp.get("referencia"):
            activo["actual"] = None
            activo["post"] = f"Computing ROUGE-L and relevance with {EMBED_MODEL}..."
            calcular_metricas_referencia(experiment_id)
            activo["post"] = None
    except Exception as e:
        app.logger.exception("Unexpected error in experiment %s", experiment_id)
        estado_final = "error"
        motivo = f"Internal error: {e}"
    else:
        motivo = None
    finally:
        def cerrar(d):
            e = _buscar_experimento(d, experiment_id)
            nonlocal estado_final
            if cancelado:
                estado_final = "cancelado"
            elif estado_final == "completado" and any(r["status"] == "error" for r in e["ejecuciones"]):
                estado_final = "completado_con_errores"
            e["estado"] = estado_final
            e["fin"] = _iso()
            if motivo:
                e["motivo"] = motivo
        almacen_experimentos.actualizar(cerrar)
        with ESTADO["lock"]:
            ESTADO["experimento"] = None


def marcar_experimentos_interrumpidos():
    def marcar(d):
        for e in d.get("experimentos", []):
            if e.get("estado") == "en_curso":
                e["estado"] = "interrumpido"
                e["fin"] = e.get("fin") or _iso()
                e["motivo"] = "The application stopped before the experiment finished."
    if os.path.exists(EXPERIMENTOS_PATH):
        almacen_experimentos.actualizar(marcar)


# Statistics

# The 5 main metrics are the ones shown in the interface.
METRICAS = [
    {"clave": "tiempo_total_s", "etiqueta": "Response time", "unidad": "s", "mejor": "menor", "dec": 2,
     "principal": True, "fuente": "Sarcevic et al. (2024); Awan et al. (2026)"},
    {"clave": "generation_tokens_per_second", "etiqueta": "Generation speed", "unidad": "tok/s",
     "mejor": "mayor", "dec": 2, "principal": True, "fuente": "Awan et al. (2026)"},
    {"clave": "vram_asignada_mb", "etiqueta": "Model memory (VRAM)", "unidad": "MB", "mejor": "menor",
     "dec": 0, "principal": True, "fuente": "Ollama /api/ps"},
    {"clave": "rouge_l_f1", "etiqueta": "Lexical overlap (ROUGE-L F1)", "unidad": "0-1", "mejor": "mayor", "dec": 3,
     "principal": True, "fuente": "Lin (2004); Sarcevic et al. (2024)"},
    {"clave": "similitud_semantica", "etiqueta": "Semantic similarity (cosine)", "unidad": "0-1", "mejor": "mayor",
     "dec": 3, "principal": True, "fuente": "Reimers and Gurevych (2019)"},
    {"clave": "ttft_s", "etiqueta": "TTFT", "unidad": "s", "mejor": "menor", "dec": 3},
    {"clave": "load_duration_s", "etiqueta": "Model load", "unidad": "s", "mejor": None, "dec": 3},
    {"clave": "prompt_tokens_per_second", "etiqueta": "Prompt processing", "unidad": "tok/s", "mejor": "mayor", "dec": 1},
    {"clave": "tokens_entrada", "etiqueta": "Input tokens", "unidad": "", "mejor": None, "dec": 0},
    {"clave": "tokens_salida", "etiqueta": "Output tokens", "unidad": "", "mejor": None, "dec": 0},
    {"clave": "rouge_l_precision", "etiqueta": "ROUGE-L precision", "unidad": "0-1", "mejor": "mayor", "dec": 3},
    {"clave": "rouge_l_exhaustividad", "etiqueta": "ROUGE-L recall", "unidad": "0-1", "mejor": "mayor", "dec": 3},
    {"clave": "legibilidad_fh", "etiqueta": "Readability (Flesch Reading Ease)", "unidad": "0-100", "mejor": "mayor", "dec": 1},
    {"clave": "ram_ollama_pico_mb", "etiqueta": "Peak RAM (Ollama process)", "unidad": "MB", "mejor": "menor", "dec": 0},
    {"clave": "ram_sistema_pico_mb", "etiqueta": "Peak RAM (system)", "unidad": "MB", "mejor": None, "dec": 0},
    {"clave": "vram_gpu_pico_mb", "etiqueta": "Peak GPU VRAM (nvidia-smi)", "unidad": "MB", "mejor": None, "dec": 0},
    {"clave": "cpu_promedio_pct", "etiqueta": "Mean CPU", "unidad": "%", "mejor": None, "dec": 1},
    {"clave": "gpu_promedio_pct", "etiqueta": "Mean GPU", "unidad": "%", "mejor": None, "dec": 1},
] + [
    {"clave": clave, "etiqueta": etiqueta, "unidad": "/5", "mejor": "mayor", "dec": 2}
    for clave, _, etiqueta in CRITERIOS_RUBRICA
] + [
    {"clave": "quality_percent", "etiqueta": "Quality (rubric)", "unidad": "%", "mejor": "mayor", "dec": 1},
]

NOMBRES_DESTACADOS = {
    "tiempo_total_s": "Lowest response time",
    "generation_tokens_per_second": "Highest generation speed",
    "vram_asignada_mb": "Lowest memory",
    "rouge_l_f1": "Highest ROUGE-L F1",
    "similitud_semantica": "Highest cosine similarity",
}


def evaluaciones_vigentes(datos, run_ids=None):
    return [ev for ev in datos.get("evaluaciones", [])
            if ev.get("vigente", True) and (run_ids is None or ev["run_id"] in run_ids)]


def calidad_por_run(evaluaciones):
    agrupado = {}
    for ev in evaluaciones:
        agrupado.setdefault(ev["run_id"], []).append(ev)
    resultado = {}
    for run_id, lista in agrupado.items():
        fila = {"n_evaluaciones": len(lista)}
        for clave, _, _ in CRITERIOS_RUBRICA:
            fila[clave] = round(statistics.fmean(e["puntajes"][clave] for e in lista), 3)
        fila["puntaje_25"] = round(statistics.fmean(e["puntaje_total"] for e in lista), 3)
        fila["quality_percent"] = round(statistics.fmean(e["calidad_global_pct"] for e in lista), 2)
        resultado[run_id] = fila
    return resultado


def valor_metrica(run, clave, calidad):
    if clave in ("tiempo_total_s", "ttft_s"):
        return run.get(clave)
    if clave in ("load_duration_s", "generation_tokens_per_second", "prompt_tokens_per_second",
                 "tokens_entrada", "tokens_salida"):
        return (run.get("metricas") or {}).get(clave)
    if clave in ("ram_ollama_pico_mb", "ram_sistema_pico_mb", "vram_asignada_mb", "vram_gpu_pico_mb",
                 "cpu_promedio_pct", "gpu_promedio_pct"):
        return (run.get("recursos") or {}).get(clave)
    if clave == "similitud_semantica":
        return ((run.get("auto") or {}).get("relevancia") or {}).get("coseno")
    if clave.startswith("rouge_l_"):
        return ((run.get("auto") or {}).get("rouge_l") or {}).get(clave[len("rouge_l_"):])
    if clave == "legibilidad_fh":
        return ((run.get("auto") or {}).get("legibilidad") or {}).get("indice")
    return (calidad.get(run["run_id"]) or {}).get(clave)


def resumen_estadistico(valores):
    valores = [v for v in valores if isinstance(v, (int, float))]
    n = len(valores)
    if n == 0:
        return {"n": 0, "media": None, "mediana": None, "desv": None, "min": None, "max": None}
    return {
        "n": n,
        "media": round(statistics.fmean(valores), 4),
        "mediana": round(statistics.median(valores), 4),
        "desv": round(statistics.stdev(valores), 4) if n >= 2 else None,
        "min": round(min(valores), 4),
        "max": round(max(valores), 4),
    }


def calcular_estadisticas(exp, calidad):
    """Per-model statistics, excluding warm-up runs."""
    por_modelo = {}
    for tag in exp["modelos"]:
        medidas = [r for r in exp["ejecuciones"] if r["modelo_tag"] == tag and not r["es_warmup"]]
        validas = [r for r in medidas if r["status"] == "completado"]
        por_modelo[tag] = {
            "n_validas": len(validas),
            "n_fallidas": sum(1 for r in medidas if r["status"] == "error"),
            "n_canceladas": sum(1 for r in medidas if r["status"] == "cancelada"),
            "metricas": {m["clave"]: resumen_estadistico([valor_metrica(r, m["clave"], calidad) for r in validas])
                         for m in METRICAS},
        }

    destacados = []
    for metrica in METRICAS:
        if metrica["mejor"] is None or metrica["clave"] not in NOMBRES_DESTACADOS:
            continue
        candidatos = [(tag, d["metricas"][metrica["clave"]]["media"]) for tag, d in por_modelo.items()
                      if d["metricas"][metrica["clave"]]["media"] is not None]
        if len(candidatos) < 2:
            continue
        mejor = (min if metrica["mejor"] == "menor" else max)(v for _, v in candidatos)
        ganadores = [tag for tag, v in candidatos if round(v, 6) == round(mejor, 6)]
        if len(ganadores) == len(candidatos):
            continue
        destacados.append({
            "clave": metrica["clave"], "titulo": NOMBRES_DESTACADOS[metrica["clave"]],
            "modelos": ganadores, "valor": mejor, "unidad": metrica["unidad"],
            "n": min(por_modelo[t]["metricas"][metrica["clave"]]["n"] for t in ganadores),
        })
    return {"por_modelo": por_modelo, "destacados": destacados, "metricas": METRICAS}


def feedback_vigente(datos, objetivo_ids=None):
    resultado = {}
    for f in datos.get("feedback", []):
        if f.get("vigente", True) and (objetivo_ids is None or f["objetivo_id"] in objetivo_ids):
            resultado[f["objetivo_id"]] = f["valor"]
    return resultado


# Export

COLUMNAS_CSV = [
    "experiment_id", "prompt_id", "category", "run_id", "model", "model_digest", "parameter_size",
    "quantization", "repetition", "is_warmup", "execution_position", "load_state", "status", "error",
    "timestamp_start", "timestamp_end", "temperature", "top_p", "top_k", "seed", "num_ctx", "num_predict",
    "repeat_penalty", "think", "keep_alive", "input_sha256",
    "total_time_s", "ttft_s", "ttft_content_s",
    "ollama_total_duration_ns", "ollama_load_duration_ns", "ollama_prompt_eval_count",
    "ollama_prompt_eval_duration_ns", "ollama_eval_count", "ollama_eval_duration_ns", "done_reason",
    "input_tokens", "output_tokens", "total_tokens", "prompt_tokens_per_second", "tokens_per_second",
    "words", "characters", "truncated",
    "ram_system_initial_mb", "ram_system_avg_mb", "ram_system_peak_mb", "ram_ollama_avg_mb",
    "ram_ollama_peak_mb", "cpu_avg_percent", "cpu_max_percent", "gpu_avg_percent", "gpu_max_percent",
    "vram_allocated_mb", "vram_gpu_peak_mb", "ollama_processor",
    "gpu_temp_start_c", "gpu_temp_end_c", "gpu_clock_start_mhz", "gpu_clock_end_mhz", "latin_square_row",
    "n_evaluations", "accuracy", "relevance", "coherence", "clarity", "instruction_following",
    "score_25", "quality_percent", "quick_feedback",
    "rouge_l_precision", "rouge_l_recall", "rouge_l_f1",
    "semantic_similarity", "embedding_model", "embedding_digest", "embedding_prefix", "reference_sha256",
    "flesch_index", "flesch_level", "flesch_words", "flesch_syllables", "flesch_sentences",
    "flesch_words_per_sentence", "flesch_syllables_per_word",
]


def fila_exportacion(exp, run, calidad, feedback):
    o = run.get("opciones") or {}
    cr = run.get("ollama") or {}
    m = run.get("metricas") or {}
    rc = run.get("recursos") or {}
    q = calidad.get(run["run_id"]) or {}

    def b(v):
        return None if v is None else int(bool(v))

    fila = {
        "experiment_id": exp["experiment_id"], "prompt_id": exp["prompt_id"], "category": exp["categoria"],
        "run_id": run["run_id"], "model": run["modelo_tag"], "model_digest": run.get("digest"),
        "parameter_size": run.get("parametros"), "quantization": run.get("cuantizacion"),
        "repetition": run["repeticion"], "is_warmup": b(run["es_warmup"]),
        "execution_position": run.get("posicion_en_orden"), "load_state": run.get("estado_carga_previa"),
        "status": run["status"], "error": run.get("error"),
        "timestamp_start": run.get("timestamp_start"), "timestamp_end": run.get("timestamp_end"),
        "temperature": o.get("temperature"), "top_p": o.get("top_p"), "top_k": o.get("top_k"),
        "seed": run.get("seed"), "num_ctx": o.get("num_ctx"), "num_predict": o.get("num_predict"),
        "repeat_penalty": o.get("repeat_penalty"), "think": b(run.get("think")),
        "keep_alive": run.get("keep_alive"), "input_sha256": run.get("entrada_sha256"),
        "total_time_s": run.get("tiempo_total_s"), "ttft_s": run.get("ttft_s"),
        "ttft_content_s": run.get("ttft_contenido_s"),
        "ollama_total_duration_ns": cr.get("total_duration"), "ollama_load_duration_ns": cr.get("load_duration"),
        "ollama_prompt_eval_count": cr.get("prompt_eval_count"),
        "ollama_prompt_eval_duration_ns": cr.get("prompt_eval_duration"),
        "ollama_eval_count": cr.get("eval_count"), "ollama_eval_duration_ns": cr.get("eval_duration"),
        "done_reason": cr.get("done_reason"),
        "input_tokens": m.get("tokens_entrada"), "output_tokens": m.get("tokens_salida"),
        "total_tokens": m.get("tokens_totales"), "prompt_tokens_per_second": m.get("prompt_tokens_per_second"),
        "tokens_per_second": m.get("generation_tokens_per_second"), "words": m.get("palabras"),
        "characters": m.get("caracteres"), "truncated": b(m.get("truncada")) if m else None,
        "ram_system_initial_mb": rc.get("ram_sistema_inicial_mb"), "ram_system_avg_mb": rc.get("ram_sistema_promedio_mb"),
        "ram_system_peak_mb": rc.get("ram_sistema_pico_mb"), "ram_ollama_avg_mb": rc.get("ram_ollama_promedio_mb"),
        "ram_ollama_peak_mb": rc.get("ram_ollama_pico_mb"), "cpu_avg_percent": rc.get("cpu_promedio_pct"),
        "cpu_max_percent": rc.get("cpu_max_pct"), "gpu_avg_percent": rc.get("gpu_promedio_pct"),
        "gpu_max_percent": rc.get("gpu_max_pct"), "vram_allocated_mb": rc.get("vram_asignada_mb"),
        "vram_gpu_peak_mb": rc.get("vram_gpu_pico_mb"), "ollama_processor": rc.get("procesador_ollama"),
        "gpu_temp_start_c": ((rc.get("gpu_termico") or {}).get("inicio") or {}).get("temperatura_c"),
        "gpu_temp_end_c": ((rc.get("gpu_termico") or {}).get("fin") or {}).get("temperatura_c"),
        "gpu_clock_start_mhz": ((rc.get("gpu_termico") or {}).get("inicio") or {}).get("reloj_mhz"),
        "gpu_clock_end_mhz": ((rc.get("gpu_termico") or {}).get("fin") or {}).get("reloj_mhz"),
        "latin_square_row": run.get("fila_latina"),
        "n_evaluations": q.get("n_evaluaciones", 0), "score_25": q.get("puntaje_25"),
        "quality_percent": q.get("quality_percent"), "quick_feedback": feedback.get(run["run_id"]),
    }
    for clave, columna, _ in CRITERIOS_RUBRICA:
        fila[columna] = q.get(clave)
    rel = (run.get("auto") or {}).get("relevancia") or {}
    rouge = (run.get("auto") or {}).get("rouge_l") or {}
    fila.update({"rouge_l_precision": rouge.get("precision"), "rouge_l_recall": rouge.get("exhaustividad"),
                 "rouge_l_f1": rouge.get("f1")})
    leg = (run.get("auto") or {}).get("legibilidad") or {}
    fila.update({
        "semantic_similarity": rel.get("coseno"), "embedding_model": rel.get("modelo_embedding"),
        "embedding_digest": rel.get("digest_embedding"), "embedding_prefix": rel.get("prefijo"),
        "reference_sha256": rel.get("referencia_sha256"),
        "fh_index": leg.get("indice"), "fh_level": leg.get("nivel"), "fh_words": leg.get("palabras"),
        "fh_syllables": leg.get("silabas"), "fh_sentences": leg.get("oraciones"),
        "fh_syllables_per_100_words": leg.get("silabas_por_100_palabras"),
        "fh_sentences_per_100_words": leg.get("oraciones_por_100_palabras"),
    })
    return fila


# Routes

@app.after_request
def cabeceras_seguridad(respuesta):
    respuesta.headers.setdefault("X-Content-Type-Options", "nosniff")
    respuesta.headers.setdefault("X-Frame-Options", "DENY")
    respuesta.headers.setdefault("Referrer-Policy", "no-referrer")
    return respuesta


@app.errorhandler(ErrorValidacion)
def manejar_validacion(error):
    return jsonify({"error": str(error)}), 400


def _json_entrada():
    datos = request.get_json(silent=True)
    if not isinstance(datos, dict):
        raise ErrorValidacion("The request body must be a JSON object.")
    return datos


@app.route("/")
def index():
    datos = {
        "version": VERSION_APP,
        "modelos_config": MODEL_CONFIG,
        "fuente_config": FUENTE_CONFIG_ESTATICA,
        "parametros_por_defecto": PARAMETROS_POR_DEFECTO,
        "temperature_chat": TEMPERATURE_CHAT_POR_DEFECTO,
        "valores_num_ctx": VALORES_NUM_CTX,
        "valores_repeticiones": VALORES_REPETICIONES,
        "categorias": CATEGORIAS_PROMPT,
        "criterios": [{"clave": c, "columna": col, "etiqueta": e} for c, col, e in CRITERIOS_RUBRICA],
        "tipos_evaluacion": TIPOS_EVALUACION,
        "max_caracteres": MAX_CARACTERES_CONSULTA,
        "max_instrucciones": MAX_CARACTERES_INSTRUCCIONES,
        "memoria_mensajes": MAX_MENSAJES_MEMORIA,
        "embed_model": EMBED_MODEL,
        "max_referencia": MAX_CARACTERES_REFERENCIA,
    }
    return render_template("index.html", datos=datos)


@app.route("/api/instrucciones", methods=["GET", "POST"])
def api_instrucciones():
    if request.method == "POST":
        datos = _json_entrada()
        if datos.get("restablecer") is True:
            almacen_configuracion.actualizar(lambda d: d.pop("instrucciones", None))
        else:
            texto = validar_texto(datos.get("texto"), "The instructions", MAX_CARACTERES_INSTRUCCIONES)

            def guardar(d):
                d["instrucciones"] = texto
                d["actualizado"] = _iso()
            almacen_configuracion.actualizar(guardar)
    texto = obtener_instrucciones()
    return jsonify({"texto": texto, "predeterminado": texto == INSTRUCCIONES_PREDETERMINADAS,
                    "sha256": _sha256(texto), "predeterminado_texto": INSTRUCCIONES_PREDETERMINADAS})


@app.route("/health")
def health():
    version = ollama_version()
    return jsonify({
        "flask": True,
        "ollama": version is not None,
        "ollama_version": version,
        "experimento_en_curso": experimento_activo_id(),
    })


@app.route("/api/modelos")
def api_modelos():
    conectado, lista = estado_modelos()
    return jsonify({"ollama": conectado, "modelos": lista})


@app.route("/api/sistema")
def api_sistema():
    return jsonify({
        "hardware": info_hardware(),
        "software": info_software(),
        "system_prompt": obtener_instrucciones(),
        "system_prompt_sha256": _sha256(obtener_instrucciones()),
        "metricas": METRICAS,
        "embedding": {"modelo": EMBED_MODEL, "prefijo": PREFIJO_EMBEDDING, "num_ctx": EMBED_NUM_CTX},
    })


# Chat

def _preparar_chat(datos):
    modelo = validar_modelo(datos.get("modelo"))
    consulta = validar_texto(datos.get("consulta"))
    opciones = validar_opciones(datos, TEMPERATURE_CHAT_POR_DEFECTO)
    razonamiento = validar_opcion(datos.get("razonamiento"), ("desactivado", "activado", "por_defecto"),
                                  "razonamiento", "activado")
    conversacion_id = datos.get("conversacion_id")
    if conversacion_id is not None and (not isinstance(conversacion_id, str) or len(conversacion_id) > 64):
        raise ErrorValidacion("Invalid conversation identifier.")
    return modelo, consulta, opciones, razonamiento, conversacion_id


def _info_modelo_actual(tag):
    _, lista = estado_modelos()
    return next((m for m in lista if m["tag"] == tag), MODELO_POR_TAG.get(tag, {}))


def _guardar_intercambio(conversacion_id, consulta, mensaje_bot):
    ahora = datetime.now()
    fecha_str, hora_str = ahora.strftime("%Y-%m-%d"), ahora.strftime("%H:%M:%S")
    with almacen_historial.lock:
        historial = cargar_historial()
        conversacion = obtener_conversacion(historial, conversacion_id) if conversacion_id else None
        if conversacion is None:
            conversacion = {
                "id": conversacion_id or str(uuid.uuid4()),
                "titulo": consulta[:60] + ("..." if len(consulta) > 60 else ""),
                "creado": ahora.isoformat(timespec="seconds"),
                "actualizado": ahora.isoformat(timespec="seconds"),
                "mensajes": [],
            }
            historial.append(conversacion)
        conversacion["mensajes"].append({"rol": "user", "texto": consulta, "fecha": fecha_str, "hora": hora_str})
        mensaje_bot.update({"fecha": fecha_str, "hora": hora_str})
        conversacion["mensajes"].append(mensaje_bot)
        conversacion["actualizado"] = ahora.isoformat(timespec="seconds")
        guardar_historial(historial)
        return conversacion


def _mensaje_bot(modelo, opciones, think, resultado, recursos):
    texto = resultado["contenido"]
    return {
        "id": "MSG-" + uuid.uuid4().hex[:12],
        "rol": "bot",
        "texto": texto,
        "pensamiento": resultado.get("pensamiento"),
        "modelo": modelo,
        "temperature": opciones["temperature"],
        "opciones": opciones,
        "think": think,
        "stream": True,
        "tiempo_respuesta_seg": round(resultado["tiempo_total_s"], 2),
        "ttft_s": resultado.get("ttft_s"),
        "ttft_contenido_s": resultado.get("ttft_contenido_s"),
        "ollama": resultado["ollama"],
        "metricas": metricas_derivadas(resultado["ollama"], texto),
        "recursos": recursos,
        "auto": {"legibilidad": legibilidad_flesch(texto)},
    }


def _registrar_chat(delta):
    with ESTADO["lock"]:
        if delta > 0 and ESTADO["experimento"]:
            return False
        ESTADO["chats_activos"] = max(0, ESTADO["chats_activos"] + delta)
        return True


MENSAJE_EXPERIMENTO_EN_CURSO = (
    "An experiment is running. Chat mode is paused so measurements are not "
    "affected; wait until it finishes or cancel it."
)


@app.route("/api/chat", methods=["POST"])
def api_chat():
    modelo, consulta, opciones, razonamiento, conversacion_id = _preparar_chat(_json_entrada())

    historial = cargar_historial()
    conversacion = obtener_conversacion(historial, conversacion_id) if conversacion_id else None
    previos = conversacion["mensajes"] if conversacion else []
    conversacion_id = conversacion["id"] if conversacion else str(uuid.uuid4())
    mensajes = construir_mensajes_chat(previos, consulta)
    think = think_para_modelo(razonamiento, _info_modelo_actual(modelo))

    if not _registrar_chat(+1):
        return jsonify({"error": MENSAJE_EXPERIMENTO_EN_CURSO}), 409

    def flujo():
        muestreador = MuestreadorRecursos(tag=modelo).iniciar()
        try:
            yield _ndjson({"tipo": "inicio", "conversacion_id": conversacion_id, "modelo": modelo})
            resultado = None
            for evento in iterar_ollama(modelo, mensajes, opciones, think):
                if evento[0] == "delta":
                    yield _ndjson({"tipo": "delta", "contenido": evento[1], "pensamiento": evento[2]})
                else:
                    resultado = evento[1]
            recursos = muestreador.detener()
            mensaje = _mensaje_bot(modelo, opciones, think, resultado, recursos)
            conv = _guardar_intercambio(conversacion_id, consulta, mensaje)
            yield _ndjson({"tipo": "fin", "conversacion_id": conv["id"], "titulo": conv["titulo"], "mensaje": mensaje})
        except OllamaError as e:
            muestreador.detener()
            yield _ndjson({"tipo": "error", "error": str(e)})
        finally:
            muestreador.detener()
            _registrar_chat(-1)

    return Response(stream_with_context(flujo()), mimetype="application/x-ndjson",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/api/consultar", methods=["POST"])
def api_consultar():
    """Non-streaming route, kept for backward compatibility."""
    datos = _json_entrada()
    datos.setdefault("modelo", "llama3.1:8b")
    modelo, consulta, opciones, razonamiento, conversacion_id = _preparar_chat(datos)
    historial = cargar_historial()
    conversacion = obtener_conversacion(historial, conversacion_id) if conversacion_id else None
    mensajes = construir_mensajes_chat(conversacion["mensajes"] if conversacion else [], consulta)
    think = think_para_modelo(razonamiento, _info_modelo_actual(modelo))
    if not _registrar_chat(+1):
        return jsonify({"error": MENSAJE_EXPERIMENTO_EN_CURSO}), 409
    try:
        muestreador = MuestreadorRecursos(tag=modelo).iniciar()
        try:
            resultado = generar_con_ollama(modelo, mensajes, opciones, think)
        finally:
            recursos = muestreador.detener()
    except OllamaError as e:
        return jsonify({"error": str(e)}), 502
    finally:
        _registrar_chat(-1)
    mensaje = _mensaje_bot(modelo, opciones, think, resultado, recursos)
    conv = _guardar_intercambio(conversacion["id"] if conversacion else None, consulta, mensaje)
    return jsonify({
        "conversacion_id": conv["id"], "titulo": conv["titulo"], "respuesta": mensaje["texto"],
        "modelo": modelo, "temperature": opciones["temperature"],
        "tiempo_respuesta_seg": mensaje["tiempo_respuesta_seg"],
        "fecha": mensaje["fecha"], "hora": mensaje["hora"], "mensaje": mensaje,
    })


@app.route("/api/conversaciones")
def api_conversaciones():
    historial = cargar_historial()
    resumen = []
    for conv in historial:
        ultimo_bot = next((m for m in reversed(conv.get("mensajes", [])) if m.get("rol") == "bot"), None)
        resumen.append({
            "id": conv.get("id"),
            "titulo": conv.get("titulo", "Conversation"),
            "actualizado": conv.get("actualizado", conv.get("creado", "")),
            "mensajes_count": len(conv.get("mensajes", [])),
            "modelo": ultimo_bot.get("modelo") if ultimo_bot else None,
        })
    resumen.sort(key=lambda x: x["actualizado"] or "", reverse=True)
    return jsonify(resumen)


@app.route("/api/conversaciones/<conversacion_id>")
def api_conversacion_detalle(conversacion_id):
    conversacion = obtener_conversacion(cargar_historial(), conversacion_id)
    if conversacion is None:
        return jsonify({"error": "Conversation not found."}), 404
    ids = {m.get("id") for m in conversacion.get("mensajes", []) if m.get("id")}
    respuesta = dict(conversacion)
    respuesta["feedback"] = feedback_vigente(almacen_experimentos.leer(), ids)
    return jsonify(respuesta)


# Legacy route: returns the whole history.
@app.route("/api/historial")
def api_historial():
    return jsonify(cargar_historial())


# Model comparison

@app.route("/api/experimentos", methods=["POST"])
def api_crear_experimento():
    datos = _json_entrada()
    prompt = validar_texto(datos.get("prompt"), "The experimental prompt")
    numero_pegado = re.match(r"^\s*(?:P?\d{1,2})\s*[.)\-:]?\s+(?=[A-Z\"'¿(])", prompt)
    if numero_pegado:
        # The question number copied from Excel must not reach the models.
        app.logger.warning("Question number %r removed from the prompt.", numero_pegado.group(0).strip())
        prompt = prompt[numero_pegado.end():]
    opciones = validar_opciones(datos, PARAMETROS_POR_DEFECTO["temperature"])
    categoria = validar_opcion(datos.get("categoria"), CATEGORIAS_PROMPT, "categoria", "preguntas_tecnicas")
    subcategoria = validar_texto(datos.get("subcategoria"), "The subcategory", 80, obligatorio=False) or None
    referencia = validar_texto(datos.get("referencia"), "The reference answer",
                               MAX_CARACTERES_REFERENCIA, obligatorio=False) or None
    prompt_id_solicitado = datos.get("prompt_id")
    if prompt_id_solicitado is not None and not re.fullmatch(r"P\d{3}", str(prompt_id_solicitado)):
        raise ErrorValidacion("prompt_id must look like P001.")
    sesion = datos.get("sesion") or {}
    if not isinstance(sesion, dict) or len(json.dumps(sesion)) > 2000:
        raise ErrorValidacion("Invalid session metadata.")
    repeticiones = _numero(datos, "repeticiones", int, 1, 10, 3)
    if repeticiones not in VALORES_REPETICIONES:
        raise ErrorValidacion(f"Allowed repetitions: {VALORES_REPETICIONES}.")
    configuracion = {
        "repeticiones": repeticiones,
        "warmup": validar_booleano(datos.get("warmup"), True),
        # "latino" = Williams Latin square: recommended for the paper (counterbalances order).
        "orden": validar_opcion(datos.get("orden"), ("fijo", "aleatorio", "latino"), "orden", "latino"),
        "pausa_s": _numero(datos, "pausa_s", float, 0, 120, 0),
        "esquema": validar_opcion(datos.get("esquema"), ("bloques", "intercalado"), "esquema", "bloques"),
        # Always a different seed per repetition (seed + n - 1), regardless of the form.
        "modo_seed": "incremental",
        "razonamiento": validar_opcion(datos.get("razonamiento"), ("desactivado", "activado", "por_defecto"),
                                       "razonamiento", "activado"),
        "memoria": validar_opcion(datos.get("memoria"), ("por_defecto", "descargar"), "memoria", "por_defecto"),
        "stream": True,
        "stop": [],
        "aislamiento_contexto": True,
    }
    configuracion["keep_alive"] = 0 if configuracion["memoria"] == "descargar" else None
    modelos = datos.get("modelos") or MODELOS_PERMITIDOS
    if not isinstance(modelos, list) or not modelos:
        raise ErrorValidacion("Select at least one model.")
    for tag in modelos:
        validar_modelo(tag)
    modelos = [tag for tag in MODELOS_PERMITIDOS if tag in modelos]

    avisos = []
    prefijo_auto = "P"
    if PERFIL_ARTICULO["activo"]:
        opciones = dict(PERFIL_ARTICULO["opciones"])
        repeticiones = PERFIL_ARTICULO["repeticiones"]
        configuracion.update(repeticiones=repeticiones, warmup=PERFIL_ARTICULO["warmup"],
                             esquema=PERFIL_ARTICULO["esquema"], orden=PERFIL_ARTICULO["orden"],
                             razonamiento=PERFIL_ARTICULO["razonamiento"], memoria=PERFIL_ARTICULO["memoria"],
                             keep_alive=None, perfil_articulo=True)
        modelos = list(PERFIL_ARTICULO["modelos"] or MODELOS_PERMITIDOS)
        banco, plan_banco = cargar_banco()
        pregunta = banco.get(_normalizar(prompt))
        if pregunta is None and banco:
            prefijo_auto = "X"  # outside the bank: X001, X002... never collides with P001-P016
            avisos.append("This prompt is not in question_bank.json: it gets an automatic ID and Latin row. "
                          "Check that it was copied exactly.")
        elif pregunta is None:
            pass  # no bank file: IDs P001, P002... follow the order of entry (manual mode)
        else:
            prompt_id_solicitado = prompt_id_solicitado or pregunta["prompt_id"]
            categoria = pregunta.get("category") if pregunta.get("category") in CATEGORIAS_PROMPT else categoria
            subcategoria = subcategoria or pregunta.get("subcategory")
            ref_banco = (pregunta.get("reference") or "").strip() or None
            if not referencia:
                referencia = ref_banco
            elif ref_banco and _normalizar(referencia) != _normalizar(ref_banco):
                avisos.append(f"The reference typed for {pregunta['prompt_id']} differs from question_bank.json; "
                              "the typed one was used.")
            paso = plan_banco.get(pregunta["prompt_id"])
            if paso:
                datos["fila_latina"] = paso["latin_row"]
                sesion = dict(sesion, seed=paso.get("seed"), position=paso.get("position"), n_questions=paso.get("n"))
            else:
                avisos.append(f"{pregunta['prompt_id']} is not in execution_plan.json; Latin row assigned automatically.")
        if not referencia:
            avisos.append("No reference answer: ROUGE-L and cosine similarity will not be computed.")
        for aviso in avisos:
            app.logger.warning(aviso)

    conectado, lista = estado_modelos()
    if not conectado:
        return jsonify({"error": "Ollama is not running. Start it with: ollama serve"}), 503
    estado_por_tag = {m["tag"]: m for m in lista}
    faltantes = [tag for tag in modelos if not estado_por_tag[tag]["instalado"]]
    if faltantes:
        comandos = "; ".join(f"ollama pull {t}" for t in faltantes)
        return jsonify({"error": f"Models not installed: {', '.join(faltantes)}. Install them with: {comandos}"}), 400

    instrucciones = obtener_instrucciones()
    semilla_orden = random.randint(1, 999_999) if configuracion["orden"] == "aleatorio" else None
    configuracion["semilla_orden"] = semilla_orden
    fila_latina = None
    if configuracion["orden"] == "latino":
        if datos.get("fila_latina") not in (None, ""):
            fila_latina = _numero(datos, "fila_latina", int, 0, 99, 0)
        else:
            # Without an explicit row, rotate by the number of experiments already created.
            fila_latina = almacen_experimentos.leer().get("contador_experimentos", 0)
        fila_latina %= len(cuadrado_williams(len(modelos)))
    configuracion["fila_latina"] = fila_latina
    plan, ordenes = construir_plan(modelos, repeticiones, configuracion["esquema"], configuracion["orden"],
                                   semilla_orden, configuracion["warmup"], fila_latina or 0)
    modelos_info = {tag: estado_por_tag[tag] for tag in modelos}

    with ESTADO["lock"]:
        if ESTADO["experimento"]:
            return jsonify({"error": f"An experiment is already running ({ESTADO['experimento']['experiment_id']})."}), 409
        if ESTADO["chats_activos"]:
            return jsonify({"error": "A chat request is in progress; wait until it finishes."}), 409

        def crear(d):
            d["contador_experimentos"] += 1
            experiment_id = f"EXP-{datetime.now().year}-{d['contador_experimentos']:06d}"
            prompt_registro = next((p for p in d["prompts"] if p["texto"] == prompt), None)
            if prompt_id_solicitado:
                # The ID comes from the question bank, so a randomized execution order
                # does not renumber the questions.
                por_id = next((p for p in d["prompts"] if p["prompt_id"] == prompt_id_solicitado), None)
                if por_id and por_id["texto"] != prompt:
                    raise ErrorValidacion(f"{prompt_id_solicitado} is already registered with a different text.")
                if prompt_registro and prompt_registro["prompt_id"] != prompt_id_solicitado:
                    raise ErrorValidacion(f"This prompt is already registered as {prompt_registro['prompt_id']}.")
                prompt_registro = por_id
            if prompt_registro is None:
                n_prefijo = sum(1 for p in d["prompts"] if p["prompt_id"].startswith(prefijo_auto))
                nuevo_id = prompt_id_solicitado or f"{prefijo_auto}{n_prefijo + 1:03d}"
                prompt_registro = {"prompt_id": nuevo_id, "texto": prompt,
                                   "categoria": categoria, "subcategoria": subcategoria, "creado": _iso()}
                d["prompts"].append(prompt_registro)
            d["experimentos"].append({
                "experiment_id": experiment_id,
                "prompt_id": prompt_registro["prompt_id"],
                "prompt": prompt,
                "prompt_caracteres": len(prompt),
                "categoria": categoria,
                "categoria_etiqueta": CATEGORIAS_PROMPT[categoria],
                "subcategoria": subcategoria,
                "referencia": referencia,
                "referencia_sha256": hashlib.sha256(referencia.encode("utf-8")).hexdigest() if referencia else None,
                "idioma": "en",
                "sesion": sesion,
                "estado": "en_curso",
                "creado": _iso(),
                "inicio": _iso(),
                "fin": None,
                "modelos": modelos,
                "modelos_info": modelos_info,
                "opciones": opciones,
                "configuracion": configuracion,
                "system_prompt": instrucciones,
                "system_prompt_sha256": _sha256(instrucciones),
                "entrada_sha256": huella_mensajes(construir_mensajes_experimento(prompt, instrucciones)),
                "plan": plan,
                "orden_por_repeticion": ordenes,
                "condiciones": condiciones_controladas(modelos_info, configuracion),
                "hardware": info_hardware(),
                "software": info_software(),
                "errores": 0,
                "ejecuciones": [],
            })
            return experiment_id

        experiment_id = almacen_experimentos.actualizar(crear)
        activo = {"experiment_id": experiment_id, "cancelar": threading.Event(), "actual": None,
                  "total_pasos": len(plan)}
        ESTADO["experimento"] = activo
    threading.Thread(target=ejecutar_experimento, args=(experiment_id, activo), daemon=True).start()
    return jsonify({"experiment_id": experiment_id, "avisos": avisos}), 201


@app.route("/api/experimentos")
def api_experimentos():
    datos = almacen_experimentos.leer()
    resumen = []
    for e in datos.get("experimentos", []):
        medidas = [r for r in e.get("ejecuciones", []) if not r.get("es_warmup")]
        resumen.append({
            "experiment_id": e["experiment_id"], "creado": e.get("creado"), "prompt_id": e.get("prompt_id"),
            "prompt": e.get("prompt", "")[:140], "categoria": e.get("categoria_etiqueta"),
            "n_modelos": len(e.get("modelos", [])), "repeticiones": e["configuracion"]["repeticiones"],
            "temperature": e["opciones"]["temperature"], "estado": e.get("estado"),
            "n_ejecuciones": len(medidas), "n_errores": sum(1 for r in medidas if r["status"] == "error"),
        })
    resumen.sort(key=lambda x: x["creado"] or "", reverse=True)
    return jsonify(resumen)


@app.route("/api/experimentos/<experiment_id>")
def api_experimento_detalle(experiment_id):
    datos = almacen_experimentos.leer()
    exp = _buscar_experimento(datos, experiment_id)
    if exp is None:
        return jsonify({"error": "Experiment not found."}), 404
    if exp.get("estado") != "en_curso" and asegurar_legibilidad(dict(exp, ejecuciones=[dict(r) for r in exp["ejecuciones"]])):
        almacen_experimentos.actualizar(lambda d: asegurar_legibilidad(_buscar_experimento(d, experiment_id)))
        datos = almacen_experimentos.leer()
        exp = _buscar_experimento(datos, experiment_id)
    run_ids = {r["run_id"] for r in exp["ejecuciones"]}
    evaluaciones = evaluaciones_vigentes(datos, run_ids)
    calidad = calidad_por_run(evaluaciones)
    respuesta = dict(exp)
    respuesta["evaluaciones"] = evaluaciones
    respuesta["calidad_por_run"] = calidad
    respuesta["feedback"] = feedback_vigente(datos, run_ids)
    respuesta["estadisticas"] = calcular_estadisticas(exp, calidad)
    activo = ESTADO["experimento"]
    if activo and activo["experiment_id"] == experiment_id and activo["actual"]:
        actual = dict(activo["actual"])
        respuesta["en_vivo"] = actual
        respuesta["cancelando"] = activo["cancelar"].is_set()
    if activo and activo["experiment_id"] == experiment_id and activo.get("post"):
        respuesta["post"] = activo["post"]
    respuesta["embed_model"] = EMBED_MODEL
    return jsonify(respuesta)


@app.route("/api/experimentos/<experiment_id>/referencia", methods=["POST"])
def api_referencia(experiment_id):
    """Saves the reference and recomputes the metrics without re-running the models."""
    referencia = validar_texto(_json_entrada().get("referencia"), "The reference answer",
                               MAX_CARACTERES_REFERENCIA)
    if ESTADO["experimento"]:
        return jsonify({"error": "Wait until the running experiment finishes."}), 409

    def guardar(d):
        e = _buscar_experimento(d, experiment_id)
        if e is None:
            raise ErrorValidacion("Experiment not found.")
        if e.get("referencia") and e["referencia"] != referencia:
            e.setdefault("referencias_anteriores", []).append(
                {"sha256": e.get("referencia_sha256"), "texto": e["referencia"], "reemplazada": _iso()})
        e["referencia"] = referencia
        e["referencia_sha256"] = hashlib.sha256(referencia.encode("utf-8")).hexdigest()
    almacen_experimentos.actualizar(guardar)
    resultado = calcular_metricas_referencia(experiment_id)
    if resultado["error"]:
        return jsonify({"error": resultado["error"]}), 502
    return jsonify({"ok": True, "calculadas": resultado["calculadas"]})


@app.route("/api/experimentos/<experiment_id>/cancelar", methods=["POST"])
def api_cancelar_experimento(experiment_id):
    activo = ESTADO["experimento"]
    if not activo or activo["experiment_id"] != experiment_id:
        return jsonify({"error": "That experiment is not running."}), 409
    activo["cancelar"].set()
    return jsonify({"ok": True, "mensaje": "Cancellation requested; it will apply when the next chunk is received."})


# Human evaluation

@app.route("/api/evaluaciones", methods=["POST"])
def api_evaluar():
    datos = _json_entrada()
    run_id = validar_texto(datos.get("run_id"), "The run identifier", 64)
    evaluador = validar_texto(datos.get("evaluador") or "E01", "The rater identifier", 16)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,16}", evaluador):
        raise ErrorValidacion("The rater must be an anonymous identifier (for example E01).")
    tipo = validar_opcion(datos.get("tipo"), TIPOS_EVALUACION, "tipo", "humana")
    observaciones = validar_texto(datos.get("observaciones"), "The comments", 2000, obligatorio=False)
    puntajes_entrada = datos.get("puntajes") or {}
    if not isinstance(puntajes_entrada, dict):
        raise ErrorValidacion("Scores must be sent as an object.")
    puntajes = {clave: _numero(puntajes_entrada, clave, int, 1, 5, None) if puntajes_entrada.get(clave) is not None
                else None for clave, _, _ in CRITERIOS_RUBRICA}
    faltan = [etiqueta for clave, _, etiqueta in CRITERIOS_RUBRICA if puntajes[clave] is None]
    if faltan:
        raise ErrorValidacion("Missing scores: " + ", ".join(faltan) + ".")
    total = sum(puntajes.values())

    def guardar(d):
        exp, run = _buscar_run(d, run_id)
        if run is None:
            raise ErrorValidacion("The run does not exist.")
        if run["status"] != "completado":
            raise ErrorValidacion("Only completed runs can be evaluated.")
        for ev in d["evaluaciones"]:
            if ev["run_id"] == run_id and ev["evaluador"] == evaluador and ev.get("vigente", True):
                ev["vigente"] = False
        d["contador_evaluaciones"] += 1
        evaluacion = {
            "evaluation_id": f"EVAL-{d['contador_evaluaciones']:06d}",
            "run_id": run_id, "experiment_id": exp["experiment_id"], "modelo_tag": run["modelo_tag"],
            "tipo": tipo, "evaluador": evaluador, "puntajes": puntajes, "puntaje_total": total,
            "calidad_global_pct": round(total / 25 * 100, 1), "observaciones": observaciones,
            "fecha": _iso(), "vigente": True,
        }
        d["evaluaciones"].append(evaluacion)
        return evaluacion

    return jsonify(almacen_experimentos.actualizar(guardar)), 201


@app.route("/api/feedback", methods=["POST"])
def api_feedback():
    datos = _json_entrada()
    objetivo_tipo = validar_opcion(datos.get("objetivo_tipo"), ("ejecucion", "mensaje"), "objetivo_tipo", None)
    if objetivo_tipo is None:
        raise ErrorValidacion("Specify the target type.")
    objetivo_id = validar_texto(datos.get("objetivo_id"), "The identifier", 64)
    valor = validar_opcion(datos.get("valor"), ("positivo", "negativo", "retirado"), "valor", None)
    if valor is None:
        raise ErrorValidacion("Invalid feedback value.")

    def guardar(d):
        for f in d["feedback"]:
            if f["objetivo_id"] == objetivo_id and f.get("vigente", True):
                f["vigente"] = False
        d["contador_feedback"] += 1
        registro = {"feedback_id": f"FB-{d['contador_feedback']:06d}", "objetivo_tipo": objetivo_tipo,
                    "objetivo_id": objetivo_id, "valor": valor, "fecha": _iso(), "vigente": True}
        d["feedback"].append(registro)
        return registro

    return jsonify(almacen_experimentos.actualizar(guardar)), 201


# Downloads

@app.route("/api/exportar")
def api_exportar():
    formato = validar_opcion(request.args.get("formato"), ("csv", "json"), "formato", "csv")
    objetivo = request.args.get("experimento", "todos")
    datos = almacen_experimentos.leer()
    if objetivo == "todos":
        experimentos = datos["experimentos"]
    else:
        exp = _buscar_experimento(datos, objetivo)
        if exp is None:
            return jsonify({"error": "Experiment not found."}), 404
        experimentos = [exp]
    run_ids = {r["run_id"] for e in experimentos for r in e["ejecuciones"]}
    evaluaciones = evaluaciones_vigentes(datos, run_ids)
    calidad = calidad_por_run(evaluaciones)
    feedback = feedback_vigente(datos, run_ids)
    sello = datetime.now().strftime("%Y%m%d-%H%M%S")
    nombre = f"resultados_{'todos' if objetivo == 'todos' else objetivo}_{sello}"

    if formato == "json":
        contenido = json.dumps({
            "exportado": _iso(), "aplicacion": f"Aika v{VERSION_APP}",
            "nota": "Ollama durations in nanoseconds (raw values). null = metric not available.",
            "prompts": [p for p in datos["prompts"] if p["prompt_id"] in {e["prompt_id"] for e in experimentos}],
            "experimentos": experimentos,
            "evaluaciones": [e for e in datos["evaluaciones"] if e["run_id"] in run_ids],
            "feedback": [f for f in datos["feedback"] if f["objetivo_id"] in run_ids],
            "estadisticas": {e["experiment_id"]: calcular_estadisticas(e, calidad) for e in experimentos},
        }, ensure_ascii=False, indent=2)
        return Response(contenido, mimetype="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{nombre}.json"'})

    salida = io.StringIO()
    escritor = csv.DictWriter(salida, fieldnames=COLUMNAS_CSV, extrasaction="ignore")
    escritor.writeheader()
    for exp in experimentos:
        for run in exp["ejecuciones"]:
            escritor.writerow({k: ("" if v is None else v)
                               for k, v in fila_exportacion(exp, run, calidad, feedback).items()})
    # BOM so that Excel reads accented characters correctly.
    return Response("﻿" + salida.getvalue(), mimetype="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{nombre}.csv"'})


# Start

if __name__ == "__main__":
    marcar_experimentos_interrumpidos()
    host = os.environ.get("APP_HOST", "127.0.0.1")
    puerto = int(os.environ.get("APP_PORT", "8000"))
    # Never enable debug if the app is exposed through a tunnel.
    depuracion = os.environ.get("APP_DEBUG") == "1"
    if psutil is None:
        print("[warning] psutil is not installed: CPU and RAM will be recorded as n/a.")
    print(f"[info] Ollama: {OLLAMA_BASE_URL} | Open http://{host}:{puerto}")
    app.run(host=host, port=puerto, debug=depuracion, threaded=True, use_reloader=False)
