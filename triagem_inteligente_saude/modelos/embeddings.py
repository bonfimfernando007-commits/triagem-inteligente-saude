"""Embeddings de sentenças (TF-IDF + SVD) e busca por cosseno."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD,PCA
from sklearn.metrics.pairwise import cosine_similarity
from dados.textos import normalizar
class Buscador:
    def __init__(self,dim=24):
        self.dim=dim;self.vector= TfidfVectorizer(ngram_range=(1,2),min_df=1)
        self.svd=None;self.emb=None;self.frases=None
    def ajustar(self,frases):
        if len(frases)<3:raise ValueError('Mínimo 3 relatos')
        self.frases=list(frases)
        matriz=self.vector.fit_transform([normalizar(f) for f in frases])
        componentes=min(self.dim,matriz.shape[0]-1,matriz.shape[1]-1)
        if componentes<1:raise ValueError('Vocabulário insuficiente')
        self.svd=TruncatedSVD(n_components=componentes,random_state=42)
        self.emb=self.svd.fit_transform(matriz)
        return self
    def consultar(self,frase,k=3):
        if self.emb is None:raise RuntimeError('Chame ajustar primeiro')
        if not normalizar(frase):raise ValueError('Digite um relato')
        v=self.svd.transform(self.vector.transform([normalizar(frase)]))
        sim=cosine_similarity(v,self.emb)[0]
        ids=np.argsort(sim)[::-1][:k]
        return [{'texto':self.frases[i],'similaridade':float(sim[i])} for i in ids]
