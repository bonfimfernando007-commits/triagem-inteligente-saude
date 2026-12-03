"""Busca por similaridade e PCA 2D; não utiliza dados de pacientes reais."""
from dados.textos import gerar
from modelos.embeddings import Buscador
from util import guardar_json,GRAFICOS,preparar

def executar():
    import numpy as np
    from sklearn.decomposition import PCA
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    preparar();dados=gerar(1500)
    textos=[d['texto'] for d in dados]
    b=Buscador().ajustar(textos)
    busca=b.consultar('Tenho tosse e febre há dias',k=5)
    pts=PCA(n_components=2,random_state=42).fit_transform(b.emb)
    fig,ax=plt.subplots(figsize=(7,5))
    labels=np.array([['baixa','moderada','alta'].index(d['classe']) for d in dados])
    for i,nome in enumerate(['baixa','moderada','alta']):ax.scatter(pts[labels==i,0],pts[labels==i,1],s=7,alpha=.5,label=nome)
    ax.legend();ax.set(title='Embeddings de relatos (PCA 2D)',xlabel='Componente 1',ylabel='Componente 2')
    fig.tight_layout();fig.savefig(GRAFICOS/'embeddings_pca.png',dpi=140);plt.close(fig)
    guardar_json('resultados_embeddings.json',{'metodo':'TF-IDF bigramas + SVD = embedding denso; cosseno','exemplo':busca,'amostras':len(dados)})
    print('Embeddings concluídos. Exemplos similares:',busca)
    return busca
if __name__=='__main__':executar()
