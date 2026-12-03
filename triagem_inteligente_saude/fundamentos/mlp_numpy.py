"""MLP (uma camada oculta) com forward, backprop e gradiente descendente NumPy."""
from __future__ import annotations
import numpy as np
from fundamentos.ativacoes import aplicar, derivada

class MLPNumPy:
    def __init__(self, entradas: int, ocultos: int, classes: int,
                 ativacao: str = "relu", semente: int = 42):
        if min(entradas, ocultos) < 1 or classes < 2:
            raise ValueError("Arquitetura inválida.")
        if ativacao not in {"sigmoide", "tanh", "relu"}:
            raise ValueError("Ativação inválida.")
        self.entradas = entradas
        self.classes = classes
        self.ativacao = ativacao
        rng = np.random.default_rng(semente)
        escala = (2.0 / entradas) ** .5 if ativacao == "relu" else (1.0 / entradas) ** .5
        self.W1 = rng.normal(0, escala, (entradas, ocultos))
        self.b1 = np.zeros((1, ocultos), dtype=float)
        self.W2 = rng.normal(0, (1.0 / ocultos) ** .5, (ocultos, classes))
        self.b2 = np.zeros((1, classes), dtype=float)

    def _validar_x(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.entradas or not len(x):
            raise ValueError(f"X deve ter dimensão (n>0, {self.entradas}).")
        if not np.isfinite(x).all():
            raise ValueError("X contém valores inválidos.")
        return x

    def _validar_y(self, y, n):
        y = np.asarray(y, dtype=int)
        if y.shape != (n,) or not np.all((y >= 0) & (y < self.classes)):
            raise ValueError(f"y deve ter {n} rótulos em [0, {self.classes - 1}].")
        return y

    def forward(self, x: np.ndarray):
        x = self._validar_x(x)
        z1 = x @ self.W1 + self.b1
        a1 = aplicar(z1, self.ativacao)
        logits = a1 @ self.W2 + self.b2
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(shifted)
        prob = exp / np.sum(exp, axis=1, keepdims=True)
        return {"x": x, "z1": z1, "a1": a1, "prob": prob}

    def predizer_proba(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)["prob"]

    def predizer(self, x: np.ndarray) -> np.ndarray:
        return self.predizer_proba(x).argmax(axis=1)

    def perda(self, x: np.ndarray, y: np.ndarray) -> float:
        dados = self.forward(x)
        y = self._validar_y(y, len(dados["x"]))
        return float(-np.log(np.clip(dados["prob"][np.arange(len(y)), y], 1e-12, 1)).mean())

    def gradientes(self, x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
        """Gradientes analíticos da entropia cruzada + softmax pelo backprop."""
        cache = self.forward(x)
        x = cache["x"]
        y = self._validar_y(y, len(x))
        dlogits = cache["prob"].copy()
        dlogits[np.arange(len(y)), y] -= 1.0
        dlogits /= len(y)
        dW2 = cache["a1"].T @ dlogits
        db2 = dlogits.sum(axis=0, keepdims=True)
        dz1 = (dlogits @ self.W2.T) * derivada(cache["z1"], self.ativacao)
        dW1 = x.T @ dz1
        db1 = dz1.sum(axis=0, keepdims=True)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def treinar(self, x: np.ndarray, y: np.ndarray, x_val: np.ndarray | None = None,
                y_val: np.ndarray | None = None, epocas: int = 150,
                taxa: float = 0.05, lote: int = 64, semente: int = 42):
        x = self._validar_x(x)
        y = self._validar_y(y, len(x))
        if (x_val is None) != (y_val is None):
            raise ValueError("Informe X_val e y_val juntos.")
        if x_val is not None:
            x_val = self._validar_x(x_val)
            y_val = self._validar_y(y_val, len(x_val))
        if epocas < 1 or taxa <= 0 or lote < 1:
            raise ValueError("Hiperparâmetros inválidos.")
        rng = np.random.default_rng(semente)
        hist = {"perda_treino": [], "acuracia_treino": [],
                "perda_validacao": [], "acuracia_validacao": []}
        for _ in range(epocas):
            for ids in np.array_split(rng.permutation(len(x)),
                                      max(1, int(np.ceil(len(x) / lote)))):
                grads = self.gradientes(x[ids], y[ids])
                for parametro, grad in grads.items():
                    setattr(self, parametro, getattr(self, parametro) - taxa * grad)
            hist["perda_treino"].append(self.perda(x, y))
            hist["acuracia_treino"].append(float(np.mean(self.predizer(x) == y)))
            if x_val is not None:
                hist["perda_validacao"].append(self.perda(x_val, y_val))
                hist["acuracia_validacao"].append(float(np.mean(self.predizer(x_val) == y_val)))
        return hist
