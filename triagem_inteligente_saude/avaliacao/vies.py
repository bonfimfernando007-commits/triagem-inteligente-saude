"""Avaliação didática por subgrupos; sem afirmar equidade clínica."""
import numpy as np

def por_subgrupo(y,p,grupos):
    y=np.asarray(y);p=np.asarray(p);grupos=np.asarray(grupos)
    if not(len(y)==len(p)==len(grupos)):raise ValueError('Dimensões incompatíveis')
    return {str(g):{'amostras':int(sum(grupos==g)),'acuracia':float(np.mean(y[grupos==g]==p[grupos==g]))} for g in np.unique(grupos)}
