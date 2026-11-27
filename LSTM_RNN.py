import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Input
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

    def load_module(self):
        self.model = keras.saving.load_model("./output/models/LSTM-RNN/lstm-rnn.keras")
        
    def train(self, optimizer: str):
        self.model = Sequential([
            Input(shape=(50, 2)),
            LSTM(units=50, activation='relu', return_sequences=False),
            Dense(1)
        ])

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001) if optimizer=='Adam' else SWAT.SWATS(learning_rate=0.001, beta_1=0.9, beta_2=0.999),
            loss='mse',
            metrics=['mae']
        )

        self.history = self.model.fit(
            self.xtrain, self.ytrain,
            validation_data=(self.xval, self.yval),
            epochs=25,
            batch_size = 32
        )

    def evaluate(self):
        test_loss, test_mae = self.model.evaluate(self.xtest, self.ytest, verbose=0)

        print(f"LSTM_RNN:\n\tTest Loss: {test_loss}\n\tTest MAE: {test_mae}")

    def predict(self, time, path):
        self.y_pred = self.model.predict(self.xtest)
        self.y_pred_clipped = np.clip(self.y_pred, 0.0, 1.0)

        ytest = [sample[-1] for sample in self.ytest]
        
        soc_pred_vs_actual(time, ytest, self.y_pred_clipped, path)

    def save(self):
        self.model.save("output/models/LSTM-RNN/lstm-rnn.keras")

def create_seq(x, y, history):
    xs = []
    ys = []

    for i in range(len(x)-history):
        xs.append(x[i:i+history])
        ys.append(y[i:i+history])

    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)
 