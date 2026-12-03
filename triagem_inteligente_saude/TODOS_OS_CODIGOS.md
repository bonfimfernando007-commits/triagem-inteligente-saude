# CÓDIGO COMPLETO — TRIAGEM INTELIGENTE EM SAÚDE

Todos os blocos abaixo correspondem a arquivos reais no ZIP. Não cole tudo em um único arquivo Python.


## avaliacao/__init__.py

```python

```


## avaliacao/avancada.py

```python
"""Métricas e figuras de treino e avaliação."""
import numpy as np
from util import preparar,GRAFICOS

def binario(y,p,limiar=.5):
    from sklearn.metrics import confusion_matrix, roc_auc_score, precision_recall_fscore_support, accuracy_score, roc_curve
    pred=(np.asarray(p).reshape(-1)>=limiar).astype(int)
    y=np.asarray(y).reshape(-1)
    m=confusion_matrix(y,pred,labels=[0,1]); pr,re,f,_=precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0)
    auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None
    return {'acuracia':float(accuracy_score(y,pred)),'recall_pneumonia':float(re[1]),'precisao_classes':pr.tolist(),'recall_classes':re.tolist(),'f1_classes':f.tolist(),'f1_macro':float(np.mean(f)),'auc':auc,'matriz_confusao':m.tolist(),'limiar':limiar}

def plot_hist(h,nome):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    preparar()
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for eixo,ch in zip(axs,('loss','accuracy')):
        for campo in (ch,'val_'+ch):
            if campo in h: eixo.plot(h[campo],label=campo)
        eixo.set(xlabel='Época',title=ch);eixo.legend();eixo.grid(alpha=.2)
    fig.tight_layout();fig.savefig(GRAFICOS/f'{nome}_curvas.png',dpi=140);plt.close(fig)

def plot_roc(y,p,nome):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve,roc_auc_score
    if len(np.unique(y))<2:return
    fpr,tpr,_=roc_curve(y,p)
    fig,ax=plt.subplots();ax.plot(fpr,tpr,label=f'AUC={roc_auc_score(y,p):.3f}');ax.plot([0,1],[0,1],'--');ax.legend();ax.set(xlabel='1 - especificidade',ylabel='Recall',title='Curva ROC');fig.savefig(GRAFICOS/f'{nome}_roc.png',dpi=140);plt.close(fig)
```


## avaliacao/interpretacao.py

```python
"""Grad-CAM simplificado da última convolução e mapas da primeira camada."""
def mapa_gradcam(modelo,imagem,arquivo='cnn_gradcam.png'):
    import tensorflow as tf
    import numpy as np
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from util import GRAFICOS,preparar
    preparar()
    conv=modelo.get_layer('conv2')
    grad_model=tf.keras.Model(modelo.inputs,[conv.output,modelo.output])
    entrada=tf.convert_to_tensor(imagem[None],dtype=tf.float32)
    with tf.GradientTape() as fita:
        feat,p=grad_model(entrada); alvo=p[:,0]
    grads=fita.gradient(alvo,feat)
    pesos=tf.reduce_mean(grads,axis=(0,1,2))
    mapa=tf.reduce_sum(feat[0]*pesos,axis=-1)
    mapa=tf.maximum(mapa,0); mapa=mapa/(tf.reduce_max(mapa)+1e-8)
    mapa=tf.image.resize(mapa[None,...,None],(28,28))[0,:,:,0].numpy()
    fig,ax=plt.subplots(1,2,figsize=(7,3))
    ax[0].imshow(imagem[:,:,0],cmap='gray');ax[0].set_title('Radiografia')
    ax[1].imshow(imagem[:,:,0],cmap='gray');ax[1].imshow(mapa,cmap='jet',alpha=.45);ax[1].set_title('Grad-CAM exploratório')
    for a in ax:a.axis('off')
    fig.tight_layout();fig.savefig(GRAFICOS/arquivo,dpi=140);plt.close(fig)

def filtros_cnn(modelo,imagem):
    import tensorflow as tf
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from util import GRAFICOS,preparar
    preparar()
    sub=tf.keras.Model(modelo.inputs,modelo.get_layer('conv1').output)
    mapas=sub(imagem[None],training=False).numpy()[0]
    fig,axs=plt.subplots(2,4,figsize=(8,4))
    for i,ax in enumerate(axs.flat):ax.imshow(mapas[:,:,i],cmap='gray');ax.set_title(f'Filtro {i+1}',fontsize=9);ax.axis('off')
    fig.tight_layout();fig.savefig(GRAFICOS/'cnn_mapas.png',dpi=140);plt.close(fig)
```


## avaliacao/metricas.py

```python
"""Métricas elementares implementadas em NumPy para validação didática."""
import numpy as np


def matriz_confusao(y_real, y_previsto, classes: int = 3):
    real = np.asarray(y_real, dtype=int)
    previsto = np.asarray(y_previsto, dtype=int)
    if real.shape != previsto.shape or real.ndim != 1 or len(real) == 0:
        raise ValueError("Rótulos devem ter mesmo tamanho não vazio.")
    if not np.all((0 <= real) & (real < classes) & (0 <= previsto) & (previsto < classes)):
        raise ValueError("Classe fora do domínio.")
    m = np.zeros((classes, classes), dtype=int)
    np.add.at(m, (real, previsto), 1)
    return m


def metricas_classificacao(y_real, y_previsto, classes=3):
    m = matriz_confusao(y_real, y_previsto, classes)
    tp = np.diag(m)
    precisao = np.divide(tp, m.sum(axis=0), out=np.zeros(classes, dtype=float), where=m.sum(axis=0) != 0)
    recall = np.divide(tp, m.sum(axis=1), out=np.zeros(classes, dtype=float), where=m.sum(axis=1) != 0)
    f1 = np.divide(2 * precisao * recall, precisao + recall,
                   out=np.zeros(classes, dtype=float), where=(precisao + recall) != 0)
    return {"acuracia": float(tp.sum() / m.sum()), "precisao_por_classe": precisao,
            "recall_por_classe": recall, "f1_por_classe": f1,
            "f1_macro": float(f1.mean()), "matriz_confusao": m}
```


## avaliacao/vies.py

```python
"""Avaliação didática por subgrupos; sem afirmar equidade clínica."""
import numpy as np

def por_subgrupo(y,p,grupos):
    y=np.asarray(y);p=np.asarray(p);grupos=np.asarray(grupos)
    if not(len(y)==len(p)==len(grupos)):raise ValueError('Dimensões incompatíveis')
    return {str(g):{'amostras':int(sum(grupos==g)),'acuracia':float(np.mean(y[grupos==g]==p[grupos==g]))} for g in np.unique(grupos)}
```


## dados/imagens.py

```python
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
```


## dados/textos.py

```python
"""Relatos sintéticos didáticos. Não correspondem a protocolos de triagem médica."""
import csv
import random
import re
from util import DADOS, preparar
CLASSES=['baixa','moderada','alta']
FRASES={
 'baixa':['Estou com coceira leve no braço','Tenho um pequeno desconforto na pele','Sinto um incômodo passageiro no joelho','Relato espirros ocasionais','Minha garganta está levemente irritada','Tenho dor leve no punho','Estou com nariz escorrendo há pouco tempo','Sinto uma dorzinha muscular leve','Tenho uma mancha pequena que não dói','Estou com tosse leve sem falta de ar'],
 'moderada':['Estou com febre persistente e cansaço','Tenho dores fortes nas costas','Estou com vômitos repetidos','Tenho dor de cabeça intensa','Estou com tosse e febre há dias','Sinto dor abdominal frequente','Estou tonto e com enjoo','Tenho diarreia e fraqueza','Relato dor ao engolir com febre','Tenho calafrios e dor no corpo'],
 'alta':['Tenho falta de ar intensa','Estou com dor forte no peito','Apresentei desmaio e confusão','Estou sangrando muito','Tenho dificuldade extrema para respirar','Perdi força súbita em um braço','Estou com convulsões','Tenho dor no peito e suor frio','Estou com a fala alterada de repente','Não consigo recuperar a consciência normalmente']}
INICIOS=['','Hoje ','Desde ontem ','Neste momento ','Agora ','Há algumas horas ']
FINS=['',' e estou preocupado',' e quero orientação',' desde cedo',' de forma recorrente',' e preciso de avaliação']
def normalizar(texto):
    if not isinstance(texto,str): raise TypeError('Texto deve ser string')
    return re.sub(r'\s+',' ',texto.casefold().strip())
def gerar(n=1500, semente=42):
    if n<3: raise ValueError('É preciso ter pelo menos três relatos')
    r=random.Random(semente); dados=[]
    for i in range(n):
        classe=CLASSES[i%3]; base=r.choice(FRASES[classe]); frase=(r.choice(INICIOS)+base+r.choice(FINS)).strip()
        dados.append({'texto':frase,'classe':classe,'origem':'sintetica'})
    r.shuffle(dados); return dados

def gravar(dados):
    preparar()
    with (DADOS/'relatos_sinteticos.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['texto','classe','origem']);w.writeheader();w.writerows(dados)
```


## dominio/__init__.py

```python

```


## dominio/complementares.py

```python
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
```


## dominio/inferencia.py

```python
"""Inferência acadêmica em exemplos do conjunto de teste e relatos novos."""
from util import SALVOS
from dados.imagens import carregar

def inferir_imagem_indice(indice=0):
    import tensorflow as tf
    modelo_arquivo=SALVOS/'cnn_pneumoniamnist.keras'
    if not modelo_arquivo.exists():
        raise FileNotFoundError('Treine imagens primeiro: python main.py --acao imagens')
    (_, _),(_, _),(x,y)=carregar()
    if indice<0 or indice>=len(x):raise IndexError('Índice fora do conjunto de teste')
    modelo=tf.keras.models.load_model(modelo_arquivo)
    p=float(modelo.predict(x[indice:indice+1],verbose=0)[0][0])
    return {'indice_teste':indice,'rotulo_real':int(y[indice]),'probabilidade_classe_pneumonia':p,'classe_sugerida':int(p>=.5),'aviso':'Não é diagnóstico.'}

def inferir_texto(frase,modelo_nome='lstm'):
    import tensorflow as tf
    from tensorflow.keras.layers import TextVectorization
    from dados.textos import CLASSES
    if not frase or not frase.strip():raise ValueError('Relato vazio')
    arquivo=SALVOS/f'{modelo_nome}_sintomas.keras';vocab=SALVOS/'vocabulario_textos.txt'
    if not arquivo.is_file() or not vocab.is_file():
        raise FileNotFoundError('Treine textos primeiro: python main.py --acao textos')
    lista=vocab.read_text(encoding='utf-8').splitlines()
    vet=TextVectorization(max_tokens=1200,output_mode='int',output_sequence_length=24,standardize='lower_and_strip_punctuation')
    # get_vocabulary() inclui tokens reservados, que set_vocabulary() aceita.
    vet.set_vocabulary(lista)
    m=tf.keras.models.load_model(arquivo)
    p=m.predict(vet([frase]),verbose=0)[0].tolist()
    return {'relato':frase,'classe_didatica':CLASSES[int(max(range(3),key=p.__getitem__))],'probabilidades':{nome:float(prob) for nome,prob in zip(CLASSES,p)},'aviso':'Rótulos sintéticos sem interpretação clínica.'}

def palavras_influentes(frase,modelo_nome='lstm',limite=8):
    """Ablation: impacto de retirar uma palavra da probabilidade vencedora."""
    base=inferir_texto(frase,modelo_nome)
    classe=base['classe_didatica'];p0=base['probabilidades'][classe]
    palavras=frase.split();resultado=[]
    for i,palavra in enumerate(palavras[:limite]):
        alternativo=' '.join(palavras[:i]+palavras[i+1:])
        if not alternativo:continue
        p=inferir_texto(alternativo,modelo_nome)['probabilidades'][classe]
        resultado.append({'palavra':palavra,'delta_probabilidade':float(p0-p)})
    return sorted(resultado,key=lambda a:abs(a['delta_probabilidade']),reverse=True)
```


## dominio/sinais_vitais.py

```python
"""Dados inteiramente sintéticos: rótulos NÃO correspondem a protocolos médicos."""
import numpy as np

CAMPOS = ("temperatura", "frequencia_cardiaca", "saturacao", "idade")
CLASSES = ("baixa_simulada", "media_simulada", "alta_simulada")


def gerar_sinais_ficticios(n: int = 2400, semente: int = 42):
    if n < 20:
        raise ValueError("Amostragem mínima de 20 exemplos.")
    rng = np.random.default_rng(semente)
    idade = rng.uniform(18, 90, n)
    temperatura = rng.uniform(35.5, 40, n)
    frequencia = rng.uniform(55, 135, n)
    saturacao = rng.uniform(89, 100, n)
    x = np.column_stack([temperatura, frequencia, saturacao, idade])
    # Regra puramente matemática, escolhida para gerar um exercício de aprendizado.
    # NÃO utilizar para priorizar pacientes, definir urgência nem interpretar riscos reais.
    pontuacao = (100 - saturacao) / 11 * 2.0
    pontuacao += (temperatura - 35.5) / 4.5 * 0.8
    pontuacao += (frequencia - 55) / 80 * 0.65
    pontuacao += (idade - 18) / 72 * 0.4
    y = np.digitize(pontuacao, [1.4, 2.2]).astype(int)
    return x, y


def separar_estratificado(x, y, semente=42, fracao_treino=.70, fracao_val=.15):
    """A divisão antecede o cálculo de qualquer estatística de normalização."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) != len(y) or not len(y):
        raise ValueError("Dados vazios ou inconsistentes.")
    rng = np.random.default_rng(semente)
    grupos = [[], [], []]
    for classe in np.unique(y):
        ids = np.flatnonzero(y == classe)
        rng.shuffle(ids)
        n_treino = round(len(ids) * fracao_treino)
        n_val = round(len(ids) * fracao_val)
        grupos[0].extend(ids[:n_treino])
        grupos[1].extend(ids[n_treino:n_treino + n_val])
        grupos[2].extend(ids[n_treino + n_val:])
    resultado = []
    for indices in grupos:
        ids = np.asarray(indices, dtype=int)
        rng.shuffle(ids)
        resultado.extend((x[ids], y[ids]))
    return tuple(resultado)


def padronizar_somente_treino(x_treino, x_val, x_teste):
    media = x_treino.mean(axis=0)
    desvio = x_treino.std(axis=0)
    desvio = np.where(desvio == 0, 1.0, desvio)
    return ((x_treino - media) / desvio,
            (x_val - media) / desvio,
            (x_teste - media) / desvio, media, desvio)
```


## fundamentos/__init__.py

```python

```


## fundamentos/ativacoes.py

```python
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
```


## fundamentos/mlp_numpy.py

```python
"""MLP (uma camada oculta) com forward, backprop e gradiente descendente NumPy."""
from __future__ import annotations
import numpy as np
from fundamentos.ativacoes import aplicar, derivada

class MLPNumPy:
    def __init__(self, entradas: int, ocultos: int, classes: int,
                 ativacao: str = "relu", semente: int = 42):
        if min(entradas, ocultos) < 1 or classes < 2:
            raise ValueError("Arquitetura inválida.")
        if ativacao not in {"sigmoide", "tanh", "relu"}:
            raise ValueError("Ativação inválida.")
        self.entradas = entradas
        self.classes = classes
        self.ativacao = ativacao
        rng = np.random.default_rng(semente)
        escala = (2.0 / entradas) ** .5 if ativacao == "relu" else (1.0 / entradas) ** .5
        self.W1 = rng.normal(0, escala, (entradas, ocultos))
        self.b1 = np.zeros((1, ocultos), dtype=float)
        self.W2 = rng.normal(0, (1.0 / ocultos) ** .5, (ocultos, classes))
        self.b2 = np.zeros((1, classes), dtype=float)

    def _validar_x(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.entradas or not len(x):
            raise ValueError(f"X deve ter dimensão (n>0, {self.entradas}).")
        if not np.isfinite(x).all():
            raise ValueError("X contém valores inválidos.")
        return x

    def _validar_y(self, y, n):
        y = np.asarray(y, dtype=int)
        if y.shape != (n,) or not np.all((y >= 0) & (y < self.classes)):
            raise ValueError(f"y deve ter {n} rótulos em [0, {self.classes - 1}].")
        return y

    def forward(self, x: np.ndarray):
        x = self._validar_x(x)
        z1 = x @ self.W1 + self.b1
        a1 = aplicar(z1, self.ativacao)
        logits = a1 @ self.W2 + self.b2
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(shifted)
        prob = exp / np.sum(exp, axis=1, keepdims=True)
        return {"x": x, "z1": z1, "a1": a1, "prob": prob}

    def predizer_proba(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)["prob"]

    def predizer(self, x: np.ndarray) -> np.ndarray:
        return self.predizer_proba(x).argmax(axis=1)

    def perda(self, x: np.ndarray, y: np.ndarray) -> float:
        dados = self.forward(x)
        y = self._validar_y(y, len(dados["x"]))
        return float(-np.log(np.clip(dados["prob"][np.arange(len(y)), y], 1e-12, 1)).mean())

    def gradientes(self, x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
        """Gradientes analíticos da entropia cruzada + softmax pelo backprop."""
        cache = self.forward(x)
        x = cache["x"]
        y = self._validar_y(y, len(x))
        dlogits = cache["prob"].copy()
        dlogits[np.arange(len(y)), y] -= 1.0
        dlogits /= len(y)
        dW2 = cache["a1"].T @ dlogits
        db2 = dlogits.sum(axis=0, keepdims=True)
        dz1 = (dlogits @ self.W2.T) * derivada(cache["z1"], self.ativacao)
        dW1 = x.T @ dz1
        db1 = dz1.sum(axis=0, keepdims=True)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def treinar(self, x: np.ndarray, y: np.ndarray, x_val: np.ndarray | None = None,
                y_val: np.ndarray | None = None, epocas: int = 150,
                taxa: float = 0.05, lote: int = 64, semente: int = 42):
        x = self._validar_x(x)
        y = self._validar_y(y, len(x))
        if (x_val is None) != (y_val is None):
            raise ValueError("Informe X_val e y_val juntos.")
        if x_val is not None:
            x_val = self._validar_x(x_val)
            y_val = self._validar_y(y_val, len(x_val))
        if epocas < 1 or taxa <= 0 or lote < 1:
            raise ValueError("Hiperparâmetros inválidos.")
        rng = np.random.default_rng(semente)
        hist = {"perda_treino": [], "acuracia_treino": [],
                "perda_validacao": [], "acuracia_validacao": []}
        for _ in range(epocas):
            for ids in np.array_split(rng.permutation(len(x)),
                                      max(1, int(np.ceil(len(x) / lote)))):
                grads = self.gradientes(x[ids], y[ids])
                for parametro, grad in grads.items():
                    setattr(self, parametro, getattr(self, parametro) - taxa * grad)
            hist["perda_treino"].append(self.perda(x, y))
            hist["acuracia_treino"].append(float(np.mean(self.predizer(x) == y)))
            if x_val is not None:
                hist["perda_validacao"].append(self.perda(x_val, y_val))
                hist["acuracia_validacao"].append(float(np.mean(self.predizer(x_val) == y_val)))
        return hist
```


## fundamentos/perceptron_numpy.py

```python
"""Perceptron binário linear, do zero, sem frameworks de ML."""
import numpy as np

class PerceptronBinario:
    def __init__(self, entradas: int, taxa: float = 0.1, semente: int = 42):
        if entradas < 1 or taxa <= 0:
            raise ValueError("Dimensão e taxa devem ser positivas.")
        rng = np.random.default_rng(semente)
        self.pesos = rng.normal(0.0, 0.01, entradas)
        self.vies = 0.0
        self.taxa = taxa

    def predizer(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.pesos.size:
            raise ValueError("Entrada deve ter formato (amostras, atributos).")
        return (x @ self.pesos + self.vies >= 0.0).astype(int)

    def ajustar(self, x: np.ndarray, y: np.ndarray, epocas: int = 100) -> list[float]:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=int)
        if x.ndim != 2 or x.shape[1] != self.pesos.size or y.shape != (len(x),):
            raise ValueError("Dimensões de treino incorretas.")
        if len(x) == 0 or not np.isin(y, [0, 1]).all() or epocas < 1:
            raise ValueError("São necessários rótulos binários não vazios e épocas válidas.")
        historico = []
        melhor = -1.0
        melhores_pesos, melhor_vies = self.pesos.copy(), self.vies
        for _ in range(epocas):
            for linha, alvo in zip(x, y):
                pred = int(linha @ self.pesos + self.vies >= 0.0)
                erro = alvo - pred
                self.pesos += self.taxa * erro * linha
                self.vies += self.taxa * erro
                acuracia_atual = float(np.mean(self.predizer(x) == y))
                if acuracia_atual > melhor:
                    melhor = acuracia_atual
                    melhores_pesos, melhor_vies = self.pesos.copy(), self.vies
            acuracia = float(np.mean(self.predizer(x) == y))
            historico.append(acuracia)
            if acuracia > melhor:
                melhor = acuracia
                melhores_pesos, melhor_vies = self.pesos.copy(), self.vies
        # Retém a melhor época do conjunto de treino; no XOR não há split.
        self.pesos, self.vies = melhores_pesos, melhor_vies
        return historico
```


## main.py

```python
"""Menu único do trabalho: comandos sem tocar no código-fonte."""
import argparse
import json

def main():
    a=argparse.ArgumentParser(description='Triagem Inteligente em Saúde — experimental')
    a.add_argument('--acao',required=True,choices=['xor','etapa1','imagens','textos','finetuning','pytorch','embeddings','demonstracao','inferencia','testes'])
    a.add_argument('--texto',default='Estou com febre persistente e cansaço')
    a.add_argument('--indice',type=int,default=0,help='Índice da radiografia de teste')
    args=a.parse_args();op=args.acao
    if op=='testes':
        import pytest
        raise SystemExit(pytest.main(['-q','testes']))
    if op in ('xor','etapa1'):
        from treino.etapa1 import experimento_xor,experimento_sinais
        resultado=experimento_xor() if op=='xor' else experimento_sinais()
    elif op=='imagens':
        from treino.etapa2_imagens import executar
        resultado=executar()
    elif op=='textos':
        from treino.etapa2_textos import executar
        resultado=executar()
    elif op=='finetuning':
        from treino.etapa3_finetuning import executar
        resultado=executar()
    elif op=='pytorch':
        from treino.etapa3_pytorch import executar
        resultado=executar()
    elif op=='embeddings':
        from treino.etapa3_embeddings import executar
        resultado=executar()
    elif op=='inferencia':
        from dominio.inferencia import inferir_texto,inferir_imagem_indice,palavras_influentes
        resultado={'imagem':inferir_imagem_indice(args.indice),'texto':inferir_texto(args.texto),'palavras_influentes':palavras_influentes(args.texto)}
    else:
        from dados.textos import gerar
        from dominio.complementares import painel,revisao_humana
        from modelos.embeddings import Buscador
        dados=gerar();busca=Buscador().ajustar([d['texto'] for d in dados])
        resultado={'painel':painel(dados),'alerta_exemplo':revisao_humana([.34,.33,.33]),'relatos_semelhantes':busca.consultar('Tenho febre e tosse há dias')}
    print(json.dumps(resultado,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else float(x)))
if __name__=='__main__':main()
```


## modelos/__init__.py

```python

```


## modelos/cnn_tf.py

```python
"""CNN TensorFlow (mesma estrutura macro da versão PyTorch)."""
def criar_cnn():
    import tensorflow as tf
    from tensorflow.keras import layers
    entradas=layers.Input((28,28,1),name='imagem')
    x=layers.Conv2D(16,3,padding='same',activation='relu',name='conv1')(entradas)
    x=layers.MaxPool2D()(x)
    x=layers.Conv2D(32,3,padding='same',activation='relu',name='conv2')(x)
    x=layers.MaxPool2D()(x)
    x=layers.Flatten()(x)
    x=layers.Dense(32,activation='relu')(x)
    x=layers.Dropout(0.2)(x)
    saida=layers.Dense(1,activation='sigmoid')(x)
    modelo=tf.keras.Model(entradas,saida,name='CNN_Pneumonia_TF')
    modelo.compile(optimizer=tf.keras.optimizers.Adam(0.001),loss='binary_crossentropy',metrics=['accuracy'])
    return modelo

def criar_mlp_imagem():
    import tensorflow as tf
    from tensorflow.keras import layers
    return tf.keras.Sequential([layers.Input((28,28,1)),layers.Flatten(),layers.Dense(64,activation='relu'),layers.Dropout(.2),layers.Dense(1,activation='sigmoid')],name='MLP_imagem')
```


## modelos/cnn_torch.py

```python
"""CNN PyTorch: conv16 → pool → conv32 → pool → flatten → dense32 → dropout → 1."""
import torch
from torch import nn
class CNNTorch(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(1,16,3,padding=1)
        self.pool=nn.MaxPool2d(2)
        self.conv2=nn.Conv2d(16,32,3,padding=1)
        self.dense=nn.Linear(32*7*7,32)
        self.dropout=nn.Dropout(0.2)
        self.saida=nn.Linear(32,1)
    def forward(self,x):
        if x.ndim!=4 or x.shape[1:]!=(1,28,28):
            raise ValueError('Entrada esperada (N,1,28,28)')
        x=self.pool(torch.relu(self.conv1(x)))
        x=self.pool(torch.relu(self.conv2(x)))
        x=x.reshape(x.size(0),-1)
        x=self.dropout(torch.relu(self.dense(x)))
        return self.saida(x).squeeze(1)
```


## modelos/embeddings.py

```python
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
```


## modelos/texto_tf.py

```python
"""LSTM e encoder Transformer de tamanho didático."""
def construir_lstm(vocab=1200, tamanho=24, classes=3):
    import tensorflow as tf
    from tensorflow.keras import layers
    inp=layers.Input((tamanho,),dtype='int32')
    x=layers.Embedding(vocab,32,mask_zero=True)(inp)
    x=layers.LSTM(24)(x)
    return tf.keras.Model(inp,layers.Dense(classes,activation='softmax')(x),name='LSTM')

def construir_transformer(vocab=1200,tamanho=24,classes=3):
    import tensorflow as tf
    from tensorflow.keras import layers
    inp=layers.Input((tamanho,),dtype='int32')
    tokens=layers.Embedding(vocab,32)(inp)
    # Embedding posicional treinável; atenção multi-cabeças em sequência curta.
    pos=tf.keras.ops.arange(0,tamanho)
    pos_emb=layers.Embedding(tamanho,32)(pos)
    x=tokens+pos_emb
    att=layers.MultiHeadAttention(num_heads=2,key_dim=16,name='atencao')(x,x)
    x=layers.LayerNormalization()(x+att)
    ff=layers.Dense(48,activation='relu')(x)
    ff=layers.Dense(32)(ff)
    x=layers.LayerNormalization()(x+ff)
    # Média global. Não utiliza layers.Divide (inexistente).
    x=layers.GlobalAveragePooling1D()(x)
    saida=layers.Dense(classes,activation='softmax')(x)
    return tf.keras.Model(inp,saida,name='Transformer_pequeno')
```


## testes/__init__.py

```python

```


## testes/test_dados_metricas.py

```python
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
```


## testes/test_fundamentos.py

```python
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
```


## testes/test_novos.py

```python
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
```


## testes/test_xor.py

```python
from treino.etapa1 import experimento_xor


def test_perceptron_nao_resolve_xor_e_mlp_resolve():
    resultado = experimento_xor()
    assert resultado["acuracia_perceptron"] < 1.0
    assert resultado["acuracia_mlp"] == 1.0
```


## treino/__init__.py

```python

```


## treino/etapa1.py

```python
"""Experimentos da Etapa 1; o teste é usado só após a escolha por validação."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dominio.sinais_vitais import gerar_sinais_ficticios, separar_estratificado, padronizar_somente_treino
from fundamentos.perceptron_numpy import PerceptronBinario
from fundamentos.mlp_numpy import MLPNumPy
from avaliacao.metricas import metricas_classificacao

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experimentos"
GRAFICOS = OUT / "graficos"


def experimento_xor():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([0, 1, 1, 0], dtype=int)
    p = PerceptronBinario(entradas=2, taxa=.1, semente=42)
    p.ajustar(x, y, epocas=100)
    rede = MLPNumPy(entradas=2, ocultos=8, classes=2, ativacao="tanh", semente=8)
    rede.treinar(x, y, epocas=3000, taxa=.45, lote=4, semente=42)
    return {"entradas": x.astype(int).tolist(), "rotulos": y.tolist(),
            "previsao_perceptron": p.predizer(x).tolist(),
            "acuracia_perceptron": float(np.mean(p.predizer(x) == y)),
            "previsao_mlp": rede.predizer(x).tolist(),
            "acuracia_mlp": float(np.mean(rede.predizer(x) == y))}


def experimento_sinais():
    OUT.mkdir(exist_ok=True)
    GRAFICOS.mkdir(exist_ok=True)
    x, y = gerar_sinais_ficticios(n=2400, semente=42)
    xt, yt, xv, yv, xte, yte = separar_estratificado(x, y, semente=42)
    xt, xv, xte, media, desvio = padronizar_somente_treino(xt, xv, xte)
    resultados = []
    modelos = {}
    historicos = {}
    for ativacao in ("sigmoide", "tanh", "relu"):
        modelo = MLPNumPy(4, 24, 3, ativacao=ativacao, semente=42)
        h = modelo.treinar(xt, yt, xv, yv, epocas=140, taxa=.065, lote=64, semente=42)
        modelos[ativacao], historicos[ativacao] = modelo, h
        resultados.append({"ativacao": ativacao, "parametros": 4*24+24+24*3+3,
                           "acuracia_treino": h["acuracia_treino"][-1],
                           "acuracia_validacao": h["acuracia_validacao"][-1],
                           "perda_validacao": h["perda_validacao"][-1]})
    escolhido = max(resultados, key=lambda r: (r["acuracia_validacao"], -r["perda_validacao"]))
    modelo_final = modelos[escolhido["ativacao"]]
    metricas_teste = metricas_classificacao(yte, modelo_final.predizer(xte), classes=3)

    with open(OUT / "resultados_etapa1.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(resultados[0]))
        writer.writeheader()
        writer.writerows(resultados)

    for campo, titulo in (("perda", "Perda (entropia cruzada)"), ("acuracia", "Acurácia")):
        fig, ax = plt.subplots(figsize=(9, 5))
        for ativacao, h in historicos.items():
            ax.plot(h[f"{campo}_treino"], label=f"{ativacao} — treino")
            ax.plot(h[f"{campo}_validacao"], linestyle="--", label=f"{ativacao} — validação")
        ax.set(title=f"Etapa 1 — {titulo} por época", xlabel="Época", ylabel=titulo)
        ax.grid(alpha=.15)
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(GRAFICOS / f"{campo}_ativacoes.png", dpi=160)
        plt.close(fig)

    np.savez(OUT / "parametros_normalizacao.npz", media=media, desvio=desvio)
    np.savez(ROOT / "modelos_salvos" / "mlp_sinais_sinteticos.npz",
             W1=modelo_final.W1, b1=modelo_final.b1, W2=modelo_final.W2, b2=modelo_final.b2,
             ativacao=escolhido["ativacao"])
    resumo = {"dataset": "2400 exemplos 100% sintéticos; rótulos matemáticos não clínicos",
              "tamanho_treino": len(yt), "tamanho_validacao": len(yv), "tamanho_teste": len(yte),
              "experimentos": resultados, "ativacao_escolhida": escolhido["ativacao"],
              "teste_final": {k: v.tolist() if isinstance(v, np.ndarray) else v
                              for k, v in metricas_teste.items()},
              "aviso": "Não usar com pacientes ou como protocolo clínico."}
    (OUT / "resumo_etapa1.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    return resumo
```


## treino/etapa2_imagens.py

```python
"""Treina MLP e CNN com radiografias locais; mede conjunto de teste só depois da validação."""
import time
import numpy as np
from util import preparar,SALVOS,guardar_json,semente
from dados.imagens import carregar
from modelos.cnn_tf import criar_cnn,criar_mlp_imagem
from avaliacao.avancada import binario,plot_hist,plot_roc

def executar(epocas=5):
    import tensorflow as tf
    from tensorflow.keras import layers
    preparar();semente();tf.keras.utils.set_random_seed(42)
    (xt,yt),(xv,yv),(xe,ye)=carregar()
    resultados={}
    for nome,construtor in [('mlp',criar_mlp_imagem),('cnn',criar_cnn)]:
        m=construtor()
        if nome=='mlp':m.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
        inicio=time.perf_counter()
        # Aumento de dados apenas no treino da CNN, não nas bases de validação/teste.
        if nome=='cnn':
            aug=tf.keras.Sequential([layers.RandomRotation(.04),layers.RandomZoom(.05),layers.RandomContrast(.08)])
            dataset=tf.data.Dataset.from_tensor_slices((xt,yt)).shuffle(len(yt),seed=42).batch(64).map(lambda a,b:(aug(a,training=True),b))
            hist=m.fit(dataset,validation_data=(xv,yv),epochs=epocas,verbose=2)
        else: hist=m.fit(xt,yt,validation_data=(xv,yv),epochs=epocas,batch_size=64,verbose=2)
        tempo=time.perf_counter()-inicio
        pred=m.predict(xe,verbose=0).reshape(-1)
        res=binario(ye,pred)
        res.update({'parametros':m.count_params(),'segundos':round(tempo,2),'acuracia_validacao':float(max(hist.history['val_accuracy']))})
        resultados[nome]=res
        plot_hist(hist.history,nome);plot_roc(ye,pred,nome)
        m.save(SALVOS/f'{nome}_pneumoniamnist.keras')
        if nome=='cnn':
            from avaliacao.interpretacao import mapa_gradcam
            mapa_gradcam(m,xe[0],arquivo='cnn_gradcam.png')
            from avaliacao.interpretacao import filtros_cnn
            filtros_cnn(m,xe[0])
    guardar_json('resultados_etapa2_imagens.json',{'base':'PneumoniaMNIST','modelos':resultados,'nota':'Pesquisa acadêmica, sem validação clínica'})
    print('Etapa imagens concluída:',resultados)
    return resultados
if __name__=='__main__':executar()
```


## treino/etapa2_textos.py

```python
"""LSTM versus Transformer; divisão estratificada com semente fixa."""
import time
import numpy as np
from util import preparar,SALVOS,guardar_json,semente
from dados.textos import gerar,gravar,CLASSES
from modelos.texto_tf import construir_lstm,construir_transformer

def preparar_textos():
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.layers import TextVectorization
    import tensorflow as tf
    dados=gerar(1500);gravar(dados)
    frases=np.array([d['texto'] for d in dados]);y=np.array([CLASSES.index(d['classe']) for d in dados])
    ids=np.arange(len(y))
    it,ie=train_test_split(ids,test_size=.15,stratify=y,random_state=42)
    it,iv=train_test_split(it,test_size=225/1275,stratify=y[it],random_state=42)
    vector=TextVectorization(max_tokens=1200,output_mode='int',output_sequence_length=24,standardize='lower_and_strip_punctuation')
    vector.adapt(frases[it]) # vocabulário sem acesso à validação/teste
    xx=vector(frases).numpy()
    return [(xx[part],y[part]) for part in (it,iv,ie)],vector,frases, y

def executar(epocas=5):
    import tensorflow as tf
    from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,f1_score
    from avaliacao.avancada import plot_hist
    preparar();semente();tf.keras.utils.set_random_seed(42)
    ((xt,yt),(xv,yv),(xe,ye)),vector,frases,y=preparar_textos()
    resultado={}
    for nome,fn in [('lstm',construir_lstm),('transformer',construir_transformer)]:
        modelo=fn();modelo.compile(optimizer=tf.keras.optimizers.Adam(.002),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
        inicio=time.perf_counter();h=modelo.fit(xt,yt,validation_data=(xv,yv),epochs=epocas,batch_size=32,verbose=2)
        pred=np.argmax(modelo.predict(xe,verbose=0),axis=1)
        resultado[nome]={'parametros':modelo.count_params(),'segundos':round(time.perf_counter()-inicio,2),'acuracia_teste':float(accuracy_score(ye,pred)),'f1_macro':float(f1_score(ye,pred,average='macro',zero_division=0)),'matriz_confusao':confusion_matrix(ye,pred,labels=[0,1,2]).tolist(),'por_classe':classification_report(ye,pred,labels=[0,1,2],target_names=CLASSES,output_dict=True,zero_division=0)}
        modelo.save(SALVOS/f'{nome}_sintomas.keras');plot_hist(h.history,nome)
    # guardar vocabulário para mesma inferência, sem repeti-lo a partir do teste
    (SALVOS/'vocabulario_textos.txt').write_text('\n'.join(vector.get_vocabulary()),encoding='utf-8')
    guardar_json('resultados_etapa2_textos.json',{'dados':'1500 relatos sintéticos, rótulos didáticos','divisao':{'treino':1050,'validacao':225,'teste':225},'modelos':resultado,'aviso':'Resultados sintéticos podem ser artificialmente altos: padrões de frases semelhantes.'})
    print('Etapa textos concluída:', {k:v['acuracia_teste'] for k,v in resultado.items()})
    return resultado
if __name__=='__main__':executar()
```


## treino/etapa3_embeddings.py

```python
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
```


## treino/etapa3_finetuning.py

```python
"""Transferência de aprendizado: zero, congelado e desbloqueio parcial.
Reduz amostra por padrão para facilitar notebook de CPU; registra tamanho e origem.
"""
import time
import numpy as np
from util import SALVOS,preparar,guardar_json,semente
from dados.imagens import carregar
from avaliacao.avancada import binario

def executar(epocas=2,amostra_treino=600,amostra_validacao=150):
    import tensorflow as tf
    from tensorflow.keras import layers
    preparar();semente();tf.keras.utils.set_random_seed(42)
    (xt,yt),(xv,yv),(xe,ye)=carregar()
    r=np.random.default_rng(42)
    ids=r.permutation(len(yt))[:amostra_treino];iv=r.permutation(len(yv))[:amostra_validacao]
    xt,yt=xt[ids],yt[ids];xv,yv=xv[iv],yv[iv]
    def preparar_img(x):
        x=tf.image.resize(x,(96,96));x=tf.image.grayscale_to_rgb(x);return tf.keras.applications.mobilenet_v2.preprocess_input(x*255.0)
    xt=preparar_img(xt).numpy();xv=preparar_img(xv).numpy()
    xe=preparar_img(xe).numpy()
    modelos={};resultados={}
    for estrategia in ('zero','congelado','finetuning'):
        # weights='imagenet' baixa uma vez quando necessário; um erro de conexão deve ser informado.
        pretrained=(estrategia!='zero')
        try:
            base=tf.keras.applications.MobileNetV2(input_shape=(96,96,3),include_top=False,weights='imagenet' if pretrained else None,alpha=.35)
        except Exception as exc:
            raise RuntimeError('Não foi possível obter pesos MobileNetV2 pré-treinados. Verifique conexão e cache do Keras.') from exc
        if estrategia=='congelado':base.trainable=False
        elif estrategia=='finetuning':
            base.trainable=True
            for camada in base.layers[:-15]:camada.trainable=False
            for camada in base.layers:
                if isinstance(camada,layers.BatchNormalization):camada.trainable=False
        entrada=layers.Input((96,96,3));x=base(entrada,training=False);x=layers.GlobalAveragePooling2D()(x)
        saida=layers.Dense(1,activation='sigmoid')(x)
        modelo=tf.keras.Model(entrada,saida)
        modelo.compile(optimizer=tf.keras.optimizers.Adam(0.001 if estrategia!='finetuning' else .0001),loss='binary_crossentropy',metrics=['accuracy'])
        inicio=time.perf_counter();hist=modelo.fit(xt,yt,validation_data=(xv,yv),epochs=epocas,batch_size=32,verbose=2)
        resultados[estrategia]={'acuracia_validacao':float(max(hist.history['val_accuracy'])),'perda_validacao':float(min(hist.history['val_loss'])),'tempo_segundos':round(time.perf_counter()-inicio,2),'parametros_totais':modelo.count_params(),'parametros_treinaveis':int(sum(np.prod(w.shape) for w in modelo.trainable_weights))}
        modelos[estrategia]=modelo
    escolhido=max(resultados,key=lambda k:(resultados[k]['acuracia_validacao'],-resultados[k]['perda_validacao']))
    modelo=modelos[escolhido];probs=modelo.predict(xe,verbose=0).reshape(-1)
    final=binario(ye,probs)
    modelo.save(SALVOS/'finetuning_escolhido.keras')
    guardar_json('resultados_etapa3_finetuning.json',{'base':'PneumoniaMNIST','amostra_treino':len(yt),'amostra_validacao':len(yv),'estrategias':resultados,'escolhido_por_validacao':escolhido,'teste_final':final,'aviso':'Sem validação clínica.'})
    print('Fine-tuning concluído; escolhido:',escolhido,'teste:',final['acuracia'])
    return final
if __name__=='__main__':executar()
```


## treino/etapa3_pytorch.py

```python
"""PyTorch: CNN comparável à de TensorFlow; salvamento confiável por caminho absoluto."""
import time
import numpy as np
from util import SALVOS,preparar,guardar_json,semente
from dados.imagens import carregar
from modelos.cnn_torch import CNNTorch
from avaliacao.avancada import binario

def executar(epocas=5):
    import torch
    from torch import nn
    from torch.utils.data import TensorDataset,DataLoader
    preparar();semente();torch.manual_seed(42)
    (xt,yt),(xv,yv),(xe,ye)=carregar()
    def loader(x,y,embaralhar=False):
        tens=torch.from_numpy(np.transpose(x,(0,3,1,2)).copy())
        labels=torch.from_numpy(y.astype('float32').copy())
        return DataLoader(TensorDataset(tens,labels),batch_size=64,shuffle=embaralhar,num_workers=0)
    treino=loader(xt,yt,True);valid=loader(xv,yv);teste=loader(xe,ye)
    modelo=CNNTorch();otim=torch.optim.Adam(modelo.parameters(),lr=.001);crit=nn.BCEWithLogitsLoss()
    inicio=time.perf_counter();historico={'accuracy':[],'val_accuracy':[],'loss':[],'val_loss':[]}
    for epoca in range(epocas):
        modelo.train();corretos=0;total=0;perda=0
        for x,y in treino:
            otim.zero_grad();logits=modelo(x);l=crit(logits,y);l.backward();otim.step()
            corretos+=int(((logits.detach()>0).int()==y.int()).sum());total+=len(y);perda+=float(l.detach())*len(y)
        modelo.eval();ac_val=0;tot_val=0;loss_val=0
        with torch.no_grad():
            for x,y in valid:
                logits=modelo(x);ac_val+=int(((logits>0).int()==y.int()).sum());tot_val+=len(y);loss_val+=float(crit(logits,y))*len(y)
        historico['accuracy'].append(corretos/total);historico['val_accuracy'].append(ac_val/tot_val)
        historico['loss'].append(perda/total);historico['val_loss'].append(loss_val/tot_val)
        print(f'Época {epoca+1}/{epocas}: treino {corretos/total:.2%}, validação {ac_val/tot_val:.2%}')
    pred=[]
    with torch.no_grad():
        for x,_ in teste:pred.extend(torch.sigmoid(modelo(x)).numpy().tolist())
    res=binario(ye,np.array(pred));res.update({'segundos':round(time.perf_counter()-inicio,2),'parametros':sum(p.numel() for p in modelo.parameters())})
    # .pt com pesos é a exportação principal; evita o torch.jit.trace problemático em Python 3.14.
    arquivo=SALVOS/'cnn_pneumoniamnist_torch.pt'
    SALVOS.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':modelo.state_dict(),'arquitetura':'CNNTorch','entrada':[1,28,28],'semente':42},arquivo)
    if not arquivo.is_file():raise RuntimeError(f'Exportação não encontrada: {arquivo}')
    from avaliacao.avancada import plot_hist,plot_roc
    plot_hist(historico,'pytorch');plot_roc(ye,pred,'pytorch')
    guardar_json('resultados_etapa3_pytorch.json',{'framework':'PyTorch','metricas':res,'arquivo_modelo':str(arquivo),'aviso':'Uso acadêmico; não é diagnóstico.'})
    print('PyTorch concluído. Pesos salvos:',arquivo)
    return res
if __name__=='__main__':executar()
```


## util.py

```python
"""Caminhos absolutos centralizados: independentes da pasta do terminal."""
from pathlib import Path
import json
import random
import numpy as np
RAIZ = Path(__file__).resolve().parent
DADOS = RAIZ / 'dados'
SAIDAS = RAIZ / 'experimentos'
GRAFICOS = SAIDAS / 'graficos'
SALVOS = RAIZ / 'modelos_salvos'
def preparar():
    for pasta in (DADOS, SAIDAS, GRAFICOS, SALVOS):
        pasta.mkdir(parents=True, exist_ok=True)
def semente(valor=42):
    random.seed(valor); np.random.seed(valor)
def guardar_json(nome, dados):
    preparar()
    (SAIDAS / nome).write_text(json.dumps(dados, ensure_ascii=False, indent=2, default=lambda x:x.tolist() if hasattr(x,'tolist') else float(x)), encoding='utf-8')
```
