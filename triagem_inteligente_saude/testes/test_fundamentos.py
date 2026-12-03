import numpy as np
import pytest
from fundamentos.ativacoes import aplicar, derivada
from fundamentos.mlp_numpy import MLPNumPy
from fundamentos.perceptron_numpy import PerceptronBinario


def test_ativacoes_e_derivadas():
    x = np.array([[-2.0, -0.3, 0.4, 3.0]])
    for tipo in ("sigmoide", "tanh", "relu"):
        y = aplicar(x, tipo)
        assert y.shape == x.shape
        assert np.isfinite(y).all()
        assert np.isfinite(derivada(x, tipo)).all()


def test_forward_mlp_probabilidades():
    rede = MLPNumPy(4, 5, 3)
    p = rede.predizer_proba(np.ones((7, 4)))
    assert p.shape == (7, 3)
    np.testing.assert_allclose(p.sum(axis=1), np.ones(7), atol=1e-12)


def test_dimensao_errada_e_vazio():
    rede = MLPNumPy(4, 5, 3)
    with pytest.raises(ValueError):
        rede.predizer(np.zeros((0, 4)))
    with pytest.raises(ValueError):
        rede.predizer(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        PerceptronBinario(2).predizer(np.ones((3, 5)))


@pytest.mark.parametrize("parametro,indice", [
    ("W1", (0, 1)), ("b1", (0, 0)), ("W2", (1, 1)), ("b2", (0, 1))])
def test_gradiente_numerico(parametro, indice):
    rede = MLPNumPy(3, 4, 2, ativacao="tanh", semente=12)
    x = np.array([[.2, -.4, .5], [-.1, 1., -.2], [1.1, .3, .8]])
    y = np.array([1, 0, 1])
    analitico = rede.gradientes(x, y)[parametro][indice]
    matriz = getattr(rede, parametro)
    valor = matriz[indice]
    epsilon = 1e-5
    matriz[indice] = valor + epsilon
    cima = rede.perda(x, y)
    matriz[indice] = valor - epsilon
    baixo = rede.perda(x, y)
    matriz[indice] = valor
    numerico = (cima - baixo) / (2 * epsilon)
    assert abs(analitico - numerico) < 1e-6
