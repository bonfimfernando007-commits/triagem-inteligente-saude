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
