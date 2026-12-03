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
