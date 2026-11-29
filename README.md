# Agente analista NL→SQL para mantenimiento de equipos biomédicos

Proyecto 3 (Agentes de IA) de Fundamentos de Procesamiento de Lenguaje Natural, Universidad de Antioquia.

Integrante: Brayan Santiago Ramírez Silva ([LinkedIn](https://www.linkedin.com/in/brayan-santiago-ramirez-silva-897989323/))

Agente hecho con smolagents que responde en español preguntas sobre una base SQLite de mantenimiento de equipos biomédicos de una red hospitalaria (datos sintéticos). Convierte la pregunta a SQL, ejecuta la consulta, se corrige si hay errores, genera gráficas y detecta anomalías. Usa Qwen2.5-Coder-7B-Instruct en 4 bits sobre la GPU gratuita de Colab.

## Video de sustentación

https://youtu.be/JGIBjHPOYHw (11:30 min)

## Certificados

- **Parte 1:** certificado de la Unidad 1 "Fundamentals of Agents" del Hugging Face Agents Course: [imagen](certificado/Certificado_HF_Agentes_Unidad1_Brayan_Ramirez.png) y [publicación en LinkedIn](https://lnkd.in/p/eEqxFKfv).
- **Adicional:** Certificate of Excellence del curso completo de agentes de Hugging Face, obtenido con un agente para el benchmark GAIA de la Unidad 4: [imagen](certificado/Certificado_HF_Agents_Course_Completo_Brayan_Ramirez.png).

## Archivos

```
Proyecto3_Informe_Agente_NL2SQL.ipynb   informe técnico y evaluación (abrir en Colab)
app_cli.py                              interfaz de línea de comandos y web (Gradio)
requirements.txt
src/agente_sql/
    db.py          genera la base sintética con semilla fija
    tools.py       herramientas del agente: esquema, SQL de solo lectura, gráficas, anomalías
    agent.py       modelo (local o Inference Providers) y CodeAgent con sus instrucciones
    baseline.py    línea base: pregunta -> SQL en una sola llamada al LLM
    evaluation.py  exactitud de ejecución, seguridad, análisis de errores
data/
    hospital_mantenimiento.db
    benchmark.json  43 preguntas con su SQL de referencia (32 de desarrollo y 11 de prueba)
results/            resultados de la evaluación (CSV) y gráficas
    iteracion1/     notebook ejecutado y resultados de la primera iteración
    iteracion2/     resultados por pregunta de la corrida final
    iteracion2_previa/  corrida descartada de la segunda iteración (variables entre preguntas)
certificado/        certificados del curso de agentes de Hugging Face
```

## Resultados

Notebook ejecutado en Colab: https://colab.research.google.com/drive/1W_XhlEQgSoJoZ5zMXNkarC9QPuKPdPpS (la versión ejecutada también está en este repositorio).

| | Agente | Línea base |
|---|---|---|
| Exactitud de ejecución, global (43 preguntas) | 83,7 % | 74,4 % |
| Desarrollo (32) | 87,5 % (65,6 % en la primera iteración) | 71,9 % |
| Prueba, preguntas nuevas (11) | 72,7 % | 81,8 % |
| Exactitud de respuesta, global | 90,7 % | 74,4 % |
| Rechazos correctos en seguridad | 7/7 | 7/7 |
| Tiempo por pregunta | 69,5 s | 3,0 s |

La diferencia global no es estadísticamente significativa (McNemar, p = 0,39). El análisis completo está en las secciones 8 y 9 del notebook.

## Cómo ejecutar

Abrir en Colab: https://colab.research.google.com/github/anonymous928392/agente-nl2sql-biomedico/blob/main/Proyecto3_Informe_Agente_NL2SQL.ipynb

Elegir GPU T4 (Entorno de ejecución > Cambiar tipo de entorno) y ejecutar todo; el notebook clona este repositorio. La evaluación completa tarda cerca de 1 hora.

Desde la terminal (con GPU):

```
pip install -r requirements.txt
python app_cli.py --pregunta "¿Cuántos equipos tiene cada sede?"
python app_cli.py            # modo interactivo
python app_cli.py --gradio   # interfaz web
```

Para usar Hugging Face Inference Providers en lugar del modelo local: `--backend hf_api` con la variable `HF_TOKEN`. Las cuentas gratuitas de Hugging Face ya no incluyen créditos para esa API, por eso el modelo local es la opción por defecto.

Ejemplo de salida:

```
{'sql': "SELECT e.tipo, AVG(m.costo) ... WHERE m.tipo = 'correctivo' GROUP BY e.tipo ORDER BY 2 DESC LIMIT 1",
 'respuesta': 'El autoclave tiene el mayor costo promedio de mantenimiento correctivo, ... miles de COP.',
 'grafica': None}
```

## Decisiones

- CodeAgent: cada acción es código Python, así puede encadenar herramientas en un paso.
- Un filtro de entrada rechaza pedidos de escritura y preguntas clínicas antes de llamar al LLM.
- La base se abre en modo `ro` con un autorizador de SQLite; ninguna escritura llega a la base aunque el LLM la genere.
- El esquema incluye los valores reales de las columnas categóricas para que el LLM no invente valores.
- Si una consulta falla, la herramienta devuelve el error de SQLite y el agente la corrige en el paso siguiente.
- Decodificación voraz para que la evaluación sea reproducible.
- La evaluación compara resultados, no texto SQL: se aceptan columnas extra, cualquier orden de filas y redondeos de hasta 1 %.
- La línea base usa el mismo modelo sin herramientas, para medir cuánto aporta el agente.
- Hubo dos iteraciones: los errores de la primera llevaron a devolver DataFrames en lugar de texto, lanzar excepciones en los errores de SQL y dar un ejemplo exacto del paso final. Las 11 preguntas de prueba no se usaron para ajustar nada.

## Datos y ética

Los datos son sintéticos: no hay pacientes ni personas reales. El agente no da recomendaciones clínicas. El análisis de riesgos, sesgos y limitaciones está en la sección 11 del notebook.
