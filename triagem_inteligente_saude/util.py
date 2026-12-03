"""Caminhos absolutos centralizados: independentes da pasta do terminal."""
from pathlib import Path
import json
import random
import numpy as np
RAIZ = Path(__file__).resolve().parent
DADOS = RAIZ / 'dados'
SAIDAS = RAIZ / 'experimentos'
GRAFICOS = SAIDAS / 'graficos'
SALVOS = RAIZ / 'modelos_salvos'
def preparar():
    for pasta in (DADOS, SAIDAS, GRAFICOS, SALVOS):
        pasta.mkdir(parents=True, exist_ok=True)
def semente(valor=42):
    random.seed(valor); np.random.seed(valor)
def guardar_json(nome, dados):
    preparar()
    (SAIDAS / nome).write_text(json.dumps(dados, ensure_ascii=False, indent=2, default=lambda x:x.tolist() if hasattr(x,'tolist') else float(x)), encoding='utf-8')
