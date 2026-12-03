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
