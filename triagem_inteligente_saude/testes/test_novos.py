"""Testes dos componentes adicionais, sem precisar baixar imagens ou instalar TensorFlow."""
import numpy as np
import pytest
from dados.textos import gerar,normalizar
from dominio.complementares import revisao_humana,painel
from avaliacao.avancada import binario
from modelos.embeddings import Buscador

def test_textos_1500():
    d=gerar();assert len(d)==1500 and set(x['classe'] for x in d)=={'baixa','moderada','alta'}
def test_normalizar_vazio():assert normalizar('  ') == ''
def test_alerta_baixa_confianca():assert revisao_humana([.4,.35,.25])['revisao_humana']
def test_alerta_invalido():
    with pytest.raises(ValueError):revisao_humana([.9,.9])
def test_painel():assert painel(gerar())['total']==1500
def test_busca_cosseno():
    b=Buscador().ajustar(['dor de cabeça','dor no braço','tosse seca','febre e tosse'])
    assert len(b.consultar('tosse',2))==2
def test_metricas_classe_ausente():
    r=binario(np.array([0,0,0]),np.array([.1,.2,.3]));assert r['auc'] is None
def test_cnn_torch_formato():
    torch=pytest.importorskip('torch')
    from modelos.cnn_torch import CNNTorch
    assert CNNTorch()(torch.zeros(2,1,28,28)).shape==(2,)
def test_cnn_torch_erro_dimensao():
    torch=pytest.importorskip('torch')
    from modelos.cnn_torch import CNNTorch
    with pytest.raises(ValueError):CNNTorch()(torch.zeros(2,28,28))
