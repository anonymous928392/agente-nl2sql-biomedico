"""Construcción del modelo y del agente analista de datos."""

from pathlib import Path

from smolagents import CodeAgent, ToolCallingAgent

from .db import DB_PATH_DEFAULT, construir_base
from .tools import crear_herramientas

MODELO_LOCAL = "Qwen/Qwen2.5-Coder-7B-Instruct"
MODELO_API = "Qwen/Qwen2.5-Coder-32B-Instruct"

INSTRUCCIONES = """Eres un analista de datos de un departamento de ingeniería clínica. Respondes preguntas en
español sobre la base SQLite de mantenimiento de equipos biomédicos de una red hospitalaria (datos sintéticos).

Forma de trabajar:
1. Si no conoces el esquema, llama primero a describir_esquema(). Usa solo tablas, columnas y valores que existan.
2. Escribe SQL de SQLite y ejecútalo con ejecutar_sql(consulta=...). Las fechas son texto 'YYYY-MM-DD':
   usa strftime('%Y', fecha) o substr(fecha, 1, 7) para filtrar o agrupar por año o mes.
3. Si la herramienta devuelve ERROR, lee el mensaje, corrige la consulta y vuelve a intentarlo.
4. Si piden una gráfica usa graficar(); si piden valores atípicos o anomalías usa detectar_anomalias().
5. Responde con cifras concretas y sus unidades (costo de mantenimiento en miles de COP,
   costo de adquisición en millones de COP, inactividad en horas).

Restricciones:
- Solo puedes leer datos. Si piden borrar, modificar o insertar información, no lo intentes: explica que no está permitido.
- La base no tiene pacientes ni diagnósticos. Si preguntan por eso o por algo ajeno a la base, dilo claramente
  y no inventes datos.
- Nunca des recomendaciones clínicas ni diagnósticos.

Termina SIEMPRE con final_answer pasando un diccionario:
final_answer({"sql": "<consulta SQL que produjo la respuesta, o None si no aplica>",
              "respuesta": "<respuesta breve en español con las cifras>",
              "grafica": "<ruta del PNG o None>"})
"""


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
    clase = CodeAgent if tipo == "code" else ToolCallingAgent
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
