"""Leitura local do PneumoniaMNIST: sem URLs de download sujeitas a erro 403."""
import numpy as np
from util import DADOS

def carregar():
    caminho = DADOS / 'pneumoniamnist.npz'
    if not caminho.exists():
        raise FileNotFoundError(f'Arquivo ausente: {caminho}. Baixe PneumoniaMNIST no MedMNIST/Zenodo e copie esse arquivo para dados/.')
    with np.load(caminho, allow_pickle=False) as arq:
        conjuntos=[]
        for nome in ('train','val','test'):
            x=np.asarray(arq[f'{nome}_images'],dtype=np.float32)/255.0
            y=np.asarray(arq[f'{nome}_labels'],dtype=np.int64).reshape(-1)
            if x.ndim != 3 or x.shape[1:] != (28,28):
                raise ValueError('Esperadas radiografias em escala cinza 28x28.')
            if not set(np.unique(y)).issubset({0,1}):
                raise ValueError('Rótulos esperados: 0 normal, 1 pneumonia.')
            conjuntos.append((x[...,None],y))
    return tuple(conjuntos)
