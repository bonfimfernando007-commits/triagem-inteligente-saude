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
