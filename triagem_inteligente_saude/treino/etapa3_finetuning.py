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
