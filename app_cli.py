"""Proyecto 3 (Agentes de IA), Fundamentos de PLN UdeA. Brayan Santiago Ramírez Silva.
Interfaz de línea de comandos del agente analista.

Uso:
    python app_cli.py                          # modo interactivo, modelo local
    python app_cli.py --pregunta "¿Cuántos equipos hay por sede?"
    python app_cli.py --backend hf_api         # requiere HF_TOKEN con créditos
    python app_cli.py --gradio                 # interfaz web con Gradio
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from agente_sql.agent import crear_agente, crear_modelo  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Agente analista NL→SQL de mantenimiento biomédico")
    p.add_argument("--backend", default="local", choices=["local", "hf_api"])
    p.add_argument("--modelo", default=None, help="model_id del Hub (opcional)")
    p.add_argument("--pregunta", default=None)
    p.add_argument("--gradio", action="store_true")
    args = p.parse_args()

    modelo = crear_modelo(args.backend, model_id=args.modelo, hf_token=os.getenv("HF_TOKEN"))
    agente, _ = crear_agente(modelo, carpeta_figuras="results/figuras")

    if args.gradio:
        from smolagents import GradioUI
        GradioUI(agente).launch(share=True)
        return
    if args.pregunta:
        print(agente.run(args.pregunta))
        return
    print("Escribe tu pregunta (o 'salir').")
    while True:
        pregunta = input("\n> ").strip()
        if pregunta.lower() in {"salir", "exit", "q"}:
            break
        if pregunta:
            print(agente.run(pregunta))


if __name__ == "__main__":
    main()
