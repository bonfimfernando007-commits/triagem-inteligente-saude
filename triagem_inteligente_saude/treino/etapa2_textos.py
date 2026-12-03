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
