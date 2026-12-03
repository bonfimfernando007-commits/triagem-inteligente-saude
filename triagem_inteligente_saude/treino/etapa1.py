"""Experimentos da Etapa 1; o teste é usado só após a escolha por validação."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dominio.sinais_vitais import gerar_sinais_ficticios, separar_estratificado, padronizar_somente_treino
from fundamentos.perceptron_numpy import PerceptronBinario
from fundamentos.mlp_numpy import MLPNumPy
from avaliacao.metricas import metricas_classificacao

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experimentos"
GRAFICOS = OUT / "graficos"


def experimento_xor():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([0, 1, 1, 0], dtype=int)
    p = PerceptronBinario(entradas=2, taxa=.1, semente=42)
    p.ajustar(x, y, epocas=100)
    rede = MLPNumPy(entradas=2, ocultos=8, classes=2, ativacao="tanh", semente=8)
    rede.treinar(x, y, epocas=3000, taxa=.45, lote=4, semente=42)
    return {"entradas": x.astype(int).tolist(), "rotulos": y.tolist(),
            "previsao_perceptron": p.predizer(x).tolist(),
            "acuracia_perceptron": float(np.mean(p.predizer(x) == y)),
            "previsao_mlp": rede.predizer(x).tolist(),
            "acuracia_mlp": float(np.mean(rede.predizer(x) == y))}


def experimento_sinais():
    OUT.mkdir(exist_ok=True)
    GRAFICOS.mkdir(exist_ok=True)
    x, y = gerar_sinais_ficticios(n=2400, semente=42)
    xt, yt, xv, yv, xte, yte = separar_estratificado(x, y, semente=42)
    xt, xv, xte, media, desvio = padronizar_somente_treino(xt, xv, xte)
    resultados = []
    modelos = {}
    historicos = {}
    for ativacao in ("sigmoide", "tanh", "relu"):
        modelo = MLPNumPy(4, 24, 3, ativacao=ativacao, semente=42)
        h = modelo.treinar(xt, yt, xv, yv, epocas=140, taxa=.065, lote=64, semente=42)
        modelos[ativacao], historicos[ativacao] = modelo, h
        resultados.append({"ativacao": ativacao, "parametros": 4*24+24+24*3+3,
                           "acuracia_treino": h["acuracia_treino"][-1],
                           "acuracia_validacao": h["acuracia_validacao"][-1],
                           "perda_validacao": h["perda_validacao"][-1]})
    escolhido = max(resultados, key=lambda r: (r["acuracia_validacao"], -r["perda_validacao"]))
    modelo_final = modelos[escolhido["ativacao"]]
    metricas_teste = metricas_classificacao(yte, modelo_final.predizer(xte), classes=3)

    with open(OUT / "resultados_etapa1.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(resultados[0]))
        writer.writeheader()
        writer.writerows(resultados)

    for campo, titulo in (("perda", "Perda (entropia cruzada)"), ("acuracia", "Acurácia")):
        fig, ax = plt.subplots(figsize=(9, 5))
        for ativacao, h in historicos.items():
            ax.plot(h[f"{campo}_treino"], label=f"{ativacao} — treino")
            ax.plot(h[f"{campo}_validacao"], linestyle="--", label=f"{ativacao} — validação")
        ax.set(title=f"Etapa 1 — {titulo} por época", xlabel="Época", ylabel=titulo)
        ax.grid(alpha=.15)
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(GRAFICOS / f"{campo}_ativacoes.png", dpi=160)
        plt.close(fig)

    np.savez(OUT / "parametros_normalizacao.npz", media=media, desvio=desvio)
    np.savez(ROOT / "modelos_salvos" / "mlp_sinais_sinteticos.npz",
             W1=modelo_final.W1, b1=modelo_final.b1, W2=modelo_final.W2, b2=modelo_final.b2,
             ativacao=escolhido["ativacao"])
    resumo = {"dataset": "2400 exemplos 100% sintéticos; rótulos matemáticos não clínicos",
              "tamanho_treino": len(yt), "tamanho_validacao": len(yv), "tamanho_teste": len(yte),
              "experimentos": resultados, "ativacao_escolhida": escolhido["ativacao"],
              "teste_final": {k: v.tolist() if isinstance(v, np.ndarray) else v
                              for k, v in metricas_teste.items()},
              "aviso": "Não usar com pacientes ou como protocolo clínico."}
    (OUT / "resumo_etapa1.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    return resumo
