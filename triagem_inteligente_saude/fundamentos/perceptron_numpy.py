"""Perceptron binário linear, do zero, sem frameworks de ML."""
import numpy as np

class PerceptronBinario:
    def __init__(self, entradas: int, taxa: float = 0.1, semente: int = 42):
        if entradas < 1 or taxa <= 0:
            raise ValueError("Dimensão e taxa devem ser positivas.")
        rng = np.random.default_rng(semente)
        self.pesos = rng.normal(0.0, 0.01, entradas)
        self.vies = 0.0
        self.taxa = taxa

    def predizer(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.pesos.size:
            raise ValueError("Entrada deve ter formato (amostras, atributos).")
        return (x @ self.pesos + self.vies >= 0.0).astype(int)

    def ajustar(self, x: np.ndarray, y: np.ndarray, epocas: int = 100) -> list[float]:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=int)
        if x.ndim != 2 or x.shape[1] != self.pesos.size or y.shape != (len(x),):
            raise ValueError("Dimensões de treino incorretas.")
        if len(x) == 0 or not np.isin(y, [0, 1]).all() or epocas < 1:
            raise ValueError("São necessários rótulos binários não vazios e épocas válidas.")
        historico = []
        melhor = -1.0
        melhores_pesos, melhor_vies = self.pesos.copy(), self.vies
        for _ in range(epocas):
            for linha, alvo in zip(x, y):
                pred = int(linha @ self.pesos + self.vies >= 0.0)
                erro = alvo - pred
                self.pesos += self.taxa * erro * linha
                self.vies += self.taxa * erro
                acuracia_atual = float(np.mean(self.predizer(x) == y))
                if acuracia_atual > melhor:
                    melhor = acuracia_atual
                    melhores_pesos, melhor_vies = self.pesos.copy(), self.vies
            acuracia = float(np.mean(self.predizer(x) == y))
            historico.append(acuracia)
            if acuracia > melhor:
                melhor = acuracia
                melhores_pesos, melhor_vies = self.pesos.copy(), self.vies
        # Retém a melhor época do conjunto de treino; no XOR não há split.
        self.pesos, self.vies = melhores_pesos, melhor_vies
        return historico
