import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, LSTM, Input, Conv1D, SpatialDropout1D, Add, Activation, Dropout
import keras
import SWAT

from model_graph import *

class LSTM_RNN:
    def __init__(self, xtrain, ytrain, xval, yval, xtest, ytest):
        self.xtrain = xtrain
        self.ytrain = ytrain
        self.xval = xval
        self.yval = yval
        self.xtest = xtest
        self.ytest = ytest
        self.model = None
        self.history = None

    def load_module(self):
        self.model = keras.saving.load_model("./output/models/LSTM-RNN/lstm-rnn.keras")
        
    def train(self, optimizer: str = "Adam", epochs: int = 25, batch_size: int = 32, 
              units: int = 50, layers: int = 1, dropout: float = 0.0, lr: float = 0.001,
              model_type: str = "LSTM"):
        
        input_shape = (self.xtrain.shape[1], self.xtrain.shape[2])
        
        if model_type == "TCN-LSTM":
            inputs = Input(shape=input_shape)
            x = residual_block(inputs, dilation_rate=1, nb_filters=units, kernel_size=3, dropout_rate=dropout)
            x = residual_block(x, dilation_rate=2, nb_filters=units, kernel_size=3, dropout_rate=dropout)
            lstm_out = LSTM(units=units, activation='relu', return_sequences=False)(x)
            if dropout > 0.0:
                lstm_out = Dropout(dropout)(lstm_out)
            outputs = Dense(1)(lstm_out)
            self.model = Model(inputs=inputs, outputs=outputs)
        else:
            model_layers = [Input(shape=input_shape)]
            if layers == 1:
                model_layers.append(LSTM(units=units, activation='relu', return_sequences=False))
                if dropout > 0.0:
                    model_layers.append(Dropout(dropout))
            else:
                for l in range(layers - 1):
                    model_layers.append(LSTM(units=units, activation='relu', return_sequences=True))
                    if dropout > 0.0:
                        model_layers.append(Dropout(dropout))
                model_layers.append(LSTM(units=units, activation='relu', return_sequences=False))
                if dropout > 0.0:
                    model_layers.append(Dropout(dropout))
            model_layers.append(Dense(1))
            self.model = Sequential(model_layers)

        if optimizer == "Adam":
            opt = tf.keras.optimizers.Adam(learning_rate=lr)
        elif optimizer == "SWATS":
            opt = SWAT.SWATS(learning_rate=lr, beta_1=0.9, beta_2=0.999)
        else:
            opt = tf.keras.optimizers.get(optimizer)

        self.model.compile(
            optimizer=opt,
            loss='mse',
            metrics=['mae']
        )

        self.history = self.model.fit(
            self.xtrain, self.ytrain,
            validation_data=(self.xval, self.yval),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )
        return self.history

    def evaluate(self):
        test_loss, test_mae = self.model.evaluate(self.xtest, self.ytest, verbose=0)
        print(f"Model Evaluation:\n\tTest Loss (MSE): {test_loss:.6f}\n\tTest MAE: {test_mae:.6f}")
        return test_loss, test_mae

    def predict(self, time, path, filename: str = "soc-actual-vs-pred.png", title_suffix: str = ""):
        self.y_pred = self.model.predict(self.xtest)
        self.y_pred_clipped = np.clip(self.y_pred, 0.0, 1.0)

        ytest = [sample[-1] for sample in self.ytest]
        
        soc_pred_vs_actual(time, ytest, self.y_pred_clipped, path, filename, title_suffix)
        return self.y_pred_clipped

    def save(self, save_path: str = "output/models/LSTM-RNN/lstm-rnn.keras"):
        self.model.save(save_path)

def residual_block(x, dilation_rate, nb_filters, kernel_size, dropout_rate=0.1):
    prev_x = x
    conv1 = Conv1D(filters=nb_filters, kernel_size=kernel_size, dilation_rate=dilation_rate, padding='causal', activation='relu')(x)
    drop1 = SpatialDropout1D(dropout_rate)(conv1) if dropout_rate > 0 else conv1
    conv2 = Conv1D(filters=nb_filters, kernel_size=kernel_size, dilation_rate=dilation_rate, padding='causal', activation='relu')(drop1)
    drop2 = SpatialDropout1D(dropout_rate)(conv2) if dropout_rate > 0 else conv2
    if prev_x.shape[-1] != nb_filters:
        prev_x = Conv1D(nb_filters, 1, padding='same')(prev_x)
    res = Add()([prev_x, drop2])
    return Activation('relu')(res)

def create_seq(x, y, history):
    xs = []
    ys = []

    for i in range(len(x)-history):
        xs.append(x[i:i+history])
        ys.append(y[i:i+history])

    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)
