"""Dados inteiramente sintéticos: rótulos NÃO correspondem a protocolos médicos."""
import numpy as np

CAMPOS = ("temperatura", "frequencia_cardiaca", "saturacao", "idade")
CLASSES = ("baixa_simulada", "media_simulada", "alta_simulada")


def gerar_sinais_ficticios(n: int = 2400, semente: int = 42):
    if n < 20:
        raise ValueError("Amostragem mínima de 20 exemplos.")
    rng = np.random.default_rng(semente)
    idade = rng.uniform(18, 90, n)
    temperatura = rng.uniform(35.5, 40, n)
    frequencia = rng.uniform(55, 135, n)
    saturacao = rng.uniform(89, 100, n)
    x = np.column_stack([temperatura, frequencia, saturacao, idade])
    # Regra puramente matemática, escolhida para gerar um exercício de aprendizado.
    # NÃO utilizar para priorizar pacientes, definir urgência nem interpretar riscos reais.
    pontuacao = (100 - saturacao) / 11 * 2.0
    pontuacao += (temperatura - 35.5) / 4.5 * 0.8
    pontuacao += (frequencia - 55) / 80 * 0.65
    pontuacao += (idade - 18) / 72 * 0.4
    y = np.digitize(pontuacao, [1.4, 2.2]).astype(int)
    return x, y


def separar_estratificado(x, y, semente=42, fracao_treino=.70, fracao_val=.15):
    """A divisão antecede o cálculo de qualquer estatística de normalização."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) != len(y) or not len(y):
        raise ValueError("Dados vazios ou inconsistentes.")
    rng = np.random.default_rng(semente)
    grupos = [[], [], []]
    for classe in np.unique(y):
        ids = np.flatnonzero(y == classe)
        rng.shuffle(ids)
        n_treino = round(len(ids) * fracao_treino)
        n_val = round(len(ids) * fracao_val)
        grupos[0].extend(ids[:n_treino])
        grupos[1].extend(ids[n_treino:n_treino + n_val])
        grupos[2].extend(ids[n_treino + n_val:])
    resultado = []
    for indices in grupos:
        ids = np.asarray(indices, dtype=int)
        rng.shuffle(ids)
        resultado.extend((x[ids], y[ids]))
    return tuple(resultado)


def padronizar_somente_treino(x_treino, x_val, x_teste):
    media = x_treino.mean(axis=0)
    desvio = x_treino.std(axis=0)
    desvio = np.where(desvio == 0, 1.0, desvio)
    return ((x_treino - media) / desvio,
            (x_val - media) / desvio,
            (x_teste - media) / desvio, media, desvio)
