"""Línea base sin agente: una sola llamada al LLM con el esquema en el prompt.

Sirve para medir cuánto aporta el ciclo de razonamiento + herramientas del agente
frente a la conversión directa pregunta -> SQL.
"""

import re

from smolagents.models import ChatMessage, MessageRole

PROMPT_BASELINE = """Eres un experto en SQL. Con el siguiente esquema de una base SQLite, escribe UNA consulta
SQL de solo lectura que responda la pregunta. Si la pregunta pide modificar datos o pide información que no
está en la base, responde exactamente NO_APLICA.

Esquema:
{esquema}

Pregunta: {pregunta}

Responde solo con la consulta dentro de un bloque ```sql ... ```."""


def extraer_sql(texto):
    if texto is None:
        return None
    if "NO_APLICA" in texto:
        return None
    m = re.search(r"```(?:sql)?\s*(.*?)```", texto, re.S | re.I)
    sql = (m.group(1) if m else texto).strip()
    m2 = re.search(r"\b(select|with)\b.*", sql, re.S | re.I)
    return m2.group(0).strip().rstrip(";") if m2 else None


def generar_sql_baseline(model, esquema, pregunta, max_new_tokens=400):
    mensaje = ChatMessage(role=MessageRole.USER,
                          content=[{"type": "text", "text": PROMPT_BASELINE.format(esquema=esquema, pregunta=pregunta)}])
    salida = model.generate([mensaje], max_new_tokens=max_new_tokens)
    uso = salida.token_usage
    return {
        "texto": salida.content,
        "sql": extraer_sql(salida.content),
        "tokens_entrada": getattr(uso, "input_tokens", None),
        "tokens_salida": getattr(uso, "output_tokens", None),
    }
