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
