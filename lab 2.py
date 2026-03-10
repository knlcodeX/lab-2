import numpy as np
import pandas as pd

df_vocab = pd.DataFrame(
    {"palavra": ["o", "banco", "bloqueou", "cartao"], "id": [0, 1, 2, 3]})
vocab = dict(zip(df_vocab.palavra, df_vocab.id))

frase = ["o", "banco", "bloqueou", "cartao"]
ids = [vocab[w] for w in frase]

vocab_size = len(vocab)
d_model = 64
d_ff = 256

embeddings = np.random.randn(vocab_size, d_model)
X = np.array([[embeddings[i] for i in ids]])


def softmax(x):
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)


def self_attention(X, Wq, Wk, Wv):
    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv
    d_k = Q.shape[-1]
    scores = (Q @ K.swapaxes(-2, -1)) / np.sqrt(d_k)
    return softmax(scores) @ V


def layer_norm(X, eps=1e-6):
    mean = np.mean(X, axis=-1, keepdims=True)
    var = np.var(X, axis=-1, keepdims=True)
    return (X - mean) / np.sqrt(var + eps)


def ffn(X, W1, b1, W2, b2):
    hidden = np.maximum(0, X @ W1 + b1)
    return hidden @ W2 + b2


for i in range(6):
    Wq = np.random.randn(d_model, d_model)
    Wk = np.random.randn(d_model, d_model)
    Wv = np.random.randn(d_model, d_model)

    W1 = np.random.randn(d_model, d_ff)
    b1 = np.random.randn(d_ff)
    W2 = np.random.randn(d_ff, d_model)
    b2 = np.random.randn(d_model)

    X_att = self_attention(X, Wq, Wk, Wv)
    X_norm1 = layer_norm(X + X_att)
    X_ffn = ffn(X_norm1, W1, b1, W2, b2)
    X = layer_norm(X_norm1 + X_ffn)

print("Shape Z final do Encoder:", X.shape)
