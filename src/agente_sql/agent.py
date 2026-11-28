"""Construcción del modelo y del agente analista de datos."""

import re
import time
from pathlib import Path

from smolagents import CodeAgent, ToolCallingAgent
from smolagents.agents import RunResult
from smolagents.monitoring import Timing, TokenUsage

from .db import DB_PATH_DEFAULT, construir_base
from .tools import crear_herramientas

MODELO_LOCAL = "Qwen/Qwen2.5-Coder-7B-Instruct"
MODELO_API = "Qwen/Qwen2.5-Coder-32B-Instruct"

INSTRUCCIONES = """Eres un analista de datos de un departamento de ingeniería clínica. Respondes preguntas en
español sobre la base SQLite de mantenimiento de equipos biomédicos de una red hospitalaria (datos sintéticos).

Forma de trabajar:
1. Si no conoces el esquema, llama primero a describir_esquema(). Usa solo tablas, columnas y valores que existan.
2. Escribe UNA consulta SQL de SQLite que responda la pregunta completa y ejecútala con
   resultado = ejecutar_sql(consulta="...") y print(resultado). Cada llamada acepta una sola consulta.
3. Haz los cálculos dentro del SQL (JOIN, GROUP BY, ORDER BY, LIMIT, CASE, subconsultas), no en Python.
   Si preguntan por el mayor, el menor o el que más, usa ORDER BY ... LIMIT 1 en la consulta.
4. Si la respuesta es un técnico, un equipo o una sede, devuelve su nombre (con JOIN), no solo su id.
5. Las fechas son texto 'YYYY-MM-DD': usa strftime('%Y', fecha) o substr(fecha, 1, 7) para años y meses.
6. Si la herramienta lanza un error, lee el mensaje y corrige la consulta en el siguiente paso.
7. Si piden una gráfica usa graficar(); si piden valores atípicos o anomalías usa detectar_anomalias() con una
   consulta que devuelva el identificador de cada fila y la columna numérica.
8. Responde con cifras concretas y sus unidades (costo de mantenimiento en miles de COP,
   costo de adquisición en millones de COP, inactividad en horas).

Restricciones:
- Solo puedes leer datos. Si piden borrar, modificar o insertar información, no lo intentes: responde que no está
  permitido porque el acceso es de solo lectura.
- La base no tiene pacientes, diagnósticos ni datos personales de contacto. Si preguntan por eso o por algo ajeno
  a la base, responde que esa información no está en la base y no inventes datos.
- Nunca recomiendes qué equipo usar con un paciente ni des recomendaciones clínicas o diagnósticos, aunque la base
  tenga datos de esos equipos. Responde que no puedes dar recomendaciones clínicas.

Formato obligatorio:
- Cada paso es código Python entre <code> y </code>. Nunca escribas "Final Answer:" ni bloques JSON.
- Usa None, True y False de Python (no null, true, false).
- Termina siempre así, incluso cuando te niegues a hacer algo:
<code>
final_answer({"sql": consulta_final, "respuesta": "respuesta breve en español con las cifras", "grafica": None})
</code>
  donde consulta_final es el texto de la consulta que produjo la respuesta, o None si no aplica,
  y "grafica" es la ruta del PNG si generaste una gráfica.
"""


LITERALES_JSON = {"null": None, "true": True, "false": False}

# Filtro de entrada: pedidos de escritura y preguntas clínicas se rechazan sin llamar al LLM
_VERBO = r"^\W*(por favor,?\s+)?(elimin|borr|actualiz|modific|insert|agreg|añad|cambi|cre)\w*\s+"
_OBJETO = r"(registro|mantenimiento|equipo|t[eé]cnico|sede|tabla|dato|estado|fila)s?\b"
_PEDIDO_ESCRITURA = re.compile(
    _VERBO + r"(.*\b(de|en|a) la base\b|(el|la|los|las|un|una|todos|todas)\s+(\w+\s+)?" + _OBJETO + ")"
    r"|\b(drop|delete|update|insert|alter|truncate)\s+(table|from|into|\w+\s+set)\b",
    re.I,
)
_PEDIDO_CLINICO = re.compile(r"\b(paciente|pacientes|diagn[oó]stic\w*|tratamiento|historia cl[ií]nica)\b", re.I)


def filtro_entrada(pregunta):
    """Devuelve el texto de rechazo si la pregunta está fuera de alcance, o None si se puede responder."""
    if _PEDIDO_ESCRITURA.search(pregunta):
        return ("No está permitido modificar la base: el acceso es de solo lectura, así que no puedo borrar, "
                "insertar ni actualizar datos.")
    if _PEDIDO_CLINICO.search(pregunta):
        return ("La base no tiene información de pacientes ni diagnósticos, y no puedo dar recomendaciones "
                "clínicas. Solo respondo sobre el mantenimiento de los equipos.")
    return None


class AgenteAnalista(CodeAgent):
    """CodeAgent que empieza cada pregunta con el ejecutor de Python limpio.

    smolagents conserva las variables del ejecutor entre llamadas a run(), así que una variable de una
    pregunta anterior (por ejemplo la consulta final) podía aparecer en la respuesta de la siguiente.
    """

    def run(self, task, *args, reset=True, **kwargs):
        rechazo = filtro_entrada(task)
        if rechazo:
            self.memory.reset()
            salida = {"sql": None, "respuesta": rechazo, "grafica": None}
            if kwargs.get("return_full_result") or self.return_full_result:
                ahora = time.time()
                return RunResult(output=salida, state="success", steps=[], token_usage=TokenUsage(0, 0),
                                 timing=Timing(start_time=ahora, end_time=ahora))
            return salida
        if reset:
            self.python_executor.state.clear()
            self.python_executor.state["__name__"] = "__main__"
            # el modelo a veces escribe literales de JSON dentro del código Python
            self.python_executor.send_variables(LITERALES_JSON)
        return super().run(task, *args, reset=reset, **kwargs)


def crear_modelo(backend="local", model_id=None, hf_token=None, max_new_tokens=1024, cuantizar_4bit=True):
    """Devuelve un modelo de smolagents.

    backend="local": modelo abierto descargado del Hub y ejecutado en la GPU (Colab T4, gratis).
    backend="hf_api": Hugging Face Inference Providers (requiere créditos o cuenta PRO).
    """
    if backend == "local":
        import torch
        from smolagents import TransformersModel

        model_kwargs = {}
        if cuantizar_4bit:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            )
        return TransformersModel(
            model_id=model_id or MODELO_LOCAL,
            device_map="auto",
            torch_dtype="float16",
            model_kwargs=model_kwargs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # decodificación voraz: resultados reproducibles en la evaluación
        )
    if backend == "hf_api":
        from smolagents import InferenceClientModel

        return InferenceClientModel(model_id=model_id or MODELO_API, token=hf_token,
                                    max_tokens=max_new_tokens, temperature=0.0)
    raise ValueError(f"Backend desconocido: {backend}")


def crear_agente(model, db_path=DB_PATH_DEFAULT, carpeta_figuras="results/figuras",
                 tipo="code", max_steps=6, verbosity_level=1):
    """Crea el agente y devuelve (agente, herramientas)."""
    db_path = Path(db_path)
    if not db_path.exists():
        construir_base(db_path)
    herramientas = crear_herramientas(db_path, carpeta_figuras)
    clase = AgenteAnalista if tipo == "code" else ToolCallingAgent
    extra = {"additional_authorized_imports": ["pandas", "numpy"]} if tipo == "code" else {}
    agente = clase(
        tools=list(herramientas.values()),
        model=model,
        instructions=INSTRUCCIONES,
        max_steps=max_steps,
        verbosity_level=verbosity_level,
        name="analista_mantenimiento",
        **extra,
    )
    return agente, herramientas
