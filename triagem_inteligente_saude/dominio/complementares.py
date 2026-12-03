"""Duas funcionalidades do tema: revisão humana e painel fictício."""
from collections import Counter

def revisao_humana(probabilidades,limiar=.65):
    """Encaminhar previsão incerta; não equivale a decisão médica."""
    p=list(probabilidades)
    if not p or any(float(x)<0 for x in p) or abs(sum(p)-1)>.02:
        raise ValueError('Probabilidades inválidas')
    return {'confianca':max(p),'revisao_humana':max(p)<limiar}

def painel(dados):
    """Estatísticas apenas de rótulos fictícios disponíveis."""
    c=Counter(d['classe'] for d in dados)
    return {'total':len(dados),'por_prioridade':dict(c)}
