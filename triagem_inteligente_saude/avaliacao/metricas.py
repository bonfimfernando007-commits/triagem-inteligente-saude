"""Métricas elementares implementadas em NumPy para validação didática."""
import numpy as np


def matriz_confusao(y_real, y_previsto, classes: int = 3):
    real = np.asarray(y_real, dtype=int)
    previsto = np.asarray(y_previsto, dtype=int)
    if real.shape != previsto.shape or real.ndim != 1 or len(real) == 0:
        raise ValueError("Rótulos devem ter mesmo tamanho não vazio.")
    if not np.all((0 <= real) & (real < classes) & (0 <= previsto) & (previsto < classes)):
        raise ValueError("Classe fora do domínio.")
    m = np.zeros((classes, classes), dtype=int)
    np.add.at(m, (real, previsto), 1)
    return m


def metricas_classificacao(y_real, y_previsto, classes=3):
    m = matriz_confusao(y_real, y_previsto, classes)
    tp = np.diag(m)
    precisao = np.divide(tp, m.sum(axis=0), out=np.zeros(classes, dtype=float), where=m.sum(axis=0) != 0)
    recall = np.divide(tp, m.sum(axis=1), out=np.zeros(classes, dtype=float), where=m.sum(axis=1) != 0)
    f1 = np.divide(2 * precisao * recall, precisao + recall,
                   out=np.zeros(classes, dtype=float), where=(precisao + recall) != 0)
    return {"acuracia": float(tp.sum() / m.sum()), "precisao_por_classe": precisao,
            "recall_por_classe": recall, "f1_por_classe": f1,
            "f1_macro": float(f1.mean()), "matriz_confusao": m}
