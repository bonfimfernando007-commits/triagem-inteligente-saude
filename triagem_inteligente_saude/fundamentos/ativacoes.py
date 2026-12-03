"""Funções de ativação e derivadas implementadas somente com NumPy."""
import numpy as np


def aplicar(z: np.ndarray, nome: str) -> np.ndarray:
    if nome == "sigmoide":
        z = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z))
    if nome == "tanh":
        return np.tanh(z)
    if nome == "relu":
        return np.maximum(z, 0.0)
    raise ValueError(f"Ativação inválida: {nome}")


def derivada(z: np.ndarray, nome: str) -> np.ndarray:
    if nome == "sigmoide":
        a = aplicar(z, nome)
        return a * (1.0 - a)
    if nome == "tanh":
        a = np.tanh(z)
        return 1.0 - a**2
    if nome == "relu":
        return (z > 0.0).astype(float)
    raise ValueError(f"Ativação inválida: {nome}")
