import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import pandas as pd
from rdkit import Chem

# -----------------------------
# CUSTOM LAYERS — COPY YOUR EXACT CLASS DEFINITIONS HERE
# -----------------------------

class DenseGCNLayer(tf.keras.layers.Layer):
    def __init__(self, out_dim, activation='relu', use_bias=True, kernel_initializer='glorot_uniform', **kwargs):
        super().__init__(**kwargs)
        self.out_dim = out_dim
        self.activation = tf.keras.activations.get(activation)
        self.use_bias = use_bias
        self.kernel_initializer = tf.keras.initializers.get(kernel_initializer)

    def build(self, input_shape):
        # input_shape[0] corresponds to X shape: (batch, N, F)
        f_in = int(input_shape[0][-1])
        # correct add_weight usage: provide shape=... first, name=... as kwarg
        self.w = self.add_weight(shape=(f_in, self.out_dim),
                                 name='w',
                                 initializer=self.kernel_initializer,
                                 trainable=True)
        if self.use_bias:
            self.b = self.add_weight(shape=(self.out_dim,),
                                     name='b',
                                     initializer='zeros',
                                     trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        X, A = inputs  # X: [B, N, F], A: [B, N, N]
        # linear transform
        h = tf.matmul(X, self.w)  # [B, N, out_dim]
        # degree
        deg = tf.reduce_sum(A, axis=-1)  # [B, N]
        # avoid div-by-zero
        deg_inv_sqrt = tf.math.rsqrt(tf.where(deg > 0.0, deg, tf.ones_like(deg)))
        D_left = tf.expand_dims(deg_inv_sqrt, axis=-1)  # [B, N, 1]
        D_right = tf.expand_dims(deg_inv_sqrt, axis=1)  # [B, 1, N]
        A_norm = A * (D_left * D_right)                 # [B, N, N]
        h = tf.matmul(A_norm, h)                        # aggregate
        if self.use_bias:
            h = h + self.b
        if self.activation is not None:
            h = self.activation(h)
        return h
    pass

class KerasGCNRegressor(tf.keras.Model):
    def __init__(self, in_channels=1, hidden=64, n_targets=12, dropout=0.0, use_batchnorm=True, **kwargs):
        super().__init__(**kwargs)
        self.gconv1 = DenseGCNLayer(hidden, activation='relu', name='gconv1')
        self.gconv2 = DenseGCNLayer(hidden, activation='relu', name='gconv2')

        self.lin1 = layers.Dense(hidden // 2, activation='relu', kernel_initializer='glorot_uniform', name='lin1')
        self.bn = layers.BatchNormalization(name='bn') if use_batchnorm else None
        self.dropout_layer = layers.Dropout(dropout) if (dropout and dropout > 0.0) else None
        self.lin2 = layers.Dense(n_targets, name='lin2')

        # store config for get_config if needed
        self._in_channels = in_channels
        self._hidden = hidden
        self._n_targets = n_targets

    def call(self, inputs, training=False):
        X, A = inputs
        h = self.gconv1((X, A))
        h = self.gconv2((h, A))

        # masked global mean pooling (use adjacency to detect real nodes)
        node_mask = tf.reduce_sum(tf.abs(A), axis=-1) > 0.0   # [B, N]
        node_mask_f = tf.cast(node_mask, tf.float32)
        masked_sum = tf.reduce_sum(h * tf.expand_dims(node_mask_f, axis=-1), axis=1) # [B, hidden]
        node_counts = tf.reduce_sum(node_mask_f, axis=1, keepdims=True)             # [B, 1]
        node_counts = tf.maximum(node_counts, 1.0)
        g = masked_sum / node_counts

        g = self.lin1(g)
        if self.bn is not None:
            g = self.bn(g, training=training)
        if self.dropout_layer is not None:
            g = self.dropout_layer(g, training=training)
        out = self.lin2(g)
        return out

    pass


# -----------------------------
# MODEL & CSV RELATIVE PATHS
# -----------------------------
import os

# Folder where this file (model_utils.py) lives: /website
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Project root (one level above /website)
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, os.pardir))

# Correct relative paths:
MODEL_PATH = os.path.join(PROJECT_ROOT, "best_model_multi_target", "best_model.keras")
QM9_CSV_PATH = os.path.join(PROJECT_ROOT, "qm9.csv")

def load_model_with_custom_layers():
    custom_objects = {
        "DenseGCNLayer": DenseGCNLayer,
        "KerasGCNRegressor": KerasGCNRegressor,
    }
    model = tf.keras.models.load_model(MODEL_PATH, custom_objects=custom_objects)
    return model

# Must match your column order exactly:
QM9_TARGET_COLS = ["mu","alpha","homo","lumo","gap","r2","zpve","u0","u298","h298","g298","cv"]

df_qm9 = pd.read_csv(QM9_CSV_PATH)

# Expect a "canonical_smiles" column
qm9_lookup_dict = {}
for _, row in df_qm9.iterrows():
    cs = row["smiles"]
    values = row[QM9_TARGET_COLS].to_numpy(dtype=float)
    qm9_lookup_dict[cs] = values


# -----------------------------
# CANONICAL SMILES
# -----------------------------
def canonical_smiles(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, canonical=True)
    except:
        return None


# -----------------------------
# FEATURIZER: SMILES -> X, A
# Must match your training pipeline exactly
# -----------------------------
def smiles_to_XA(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None

    X = np.array([[atom.GetAtomicNum()] for atom in mol.GetAtoms()], dtype=np.float32)

    n = X.shape[0]
    A = np.zeros((n, n), dtype=np.float32)

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx(); j = bond.GetEndAtomIdx()
        b = float(bond.GetBondTypeAsDouble())
        A[i, j] = b; A[j, i] = b

    for i in range(n):
        A[i, i] = 1.0

    return X, A
