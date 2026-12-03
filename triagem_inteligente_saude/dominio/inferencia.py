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
