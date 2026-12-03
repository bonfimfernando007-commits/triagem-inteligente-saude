import numpy as np
import pytest
from dominio.sinais_vitais import gerar_sinais_ficticios, separar_estratificado, padronizar_somente_treino
from avaliacao.metricas import matriz_confusao, metricas_classificacao


def test_dados_reprodutiveis_e_disjuntos():
    x, y = gerar_sinais_ficticios(100, semente=42)
    x2, y2 = gerar_sinais_ficticios(100, semente=42)
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_array_equal(y, y2)
    xt, yt, xv, yv, xe, ye = separar_estratificado(x, y)
    assert len(yt) + len(yv) + len(ye) == len(y)
    a, b, c = (set(map(tuple, ar)) for ar in (xt, xv, xe))
    assert not (a & b or b & c or a & c)


def test_normalizacao_usando_apenas_treino():
    xt = np.array([[0., 10.], [2., 20.]])
    xv = np.array([[100., 100.]])
    out = padronizar_somente_treino(xt, xv, xv)
    np.testing.assert_allclose(out[3], [1., 15.])
    np.testing.assert_allclose(out[0].mean(axis=0), [0., 0.], atol=1e-10)


def test_metrica_classe_ausente():
    m = matriz_confusao([0, 0, 1], [0, 1, 1], classes=3)
    assert m.shape == (3, 3)
    r = metricas_classificacao([0, 0, 1], [0, 1, 1], classes=3)
    assert r["f1_por_classe"][2] == 0
    assert np.isfinite(r["f1_macro"])


def test_metrica_entrada_vazia():
    with pytest.raises(ValueError):
        matriz_confusao([], [], classes=3)
