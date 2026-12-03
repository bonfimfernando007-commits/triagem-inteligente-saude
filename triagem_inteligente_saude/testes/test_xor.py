from treino.etapa1 import experimento_xor


def test_perceptron_nao_resolve_xor_e_mlp_resolve():
    resultado = experimento_xor()
    assert resultado["acuracia_perceptron"] < 1.0
    assert resultado["acuracia_mlp"] == 1.0
