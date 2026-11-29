import pandas as pd
import numpy as np
from battery_graphs import *
from battery import A123_Battery
from LSTM_RNN import LSTM_RNN, create_seq
from pathlib import Path
import math

# 1. Load OCV Dynamic Profile for accurate initial SoC calibration
ocv = A123_Battery("./data/LC-OCV/OCV0-20120618/A1-007-OCV0-20120618.xlsx", '0', '007', 'LC-OCV', 'LC-OCV-007-0')
RANGE = 101
soc_grid = [0.0]*RANGE
soc_idx = [0]*RANGE
for i, soc in enumerate(ocv.soc_charge):
    s = soc[0] * 100.0
    idx = min(100, max(0, math.floor(s)))
    soc_grid[idx] += ocv.voltage[i][0]
    soc_idx[idx] += 1

for i in range(RANGE):
    if soc_idx[i] != 0:
        soc_grid[i] /= soc_idx[i]

# 2. Load Dynamic Profile Files (DST-US06-FUDS at 0°C)
dpf_007 = A123_Battery("./data/DPF/DST-US06-FUDS-0/A1-007-DST-US06-FUDS-0-20120813.xlsx", '0', '007', 'DPF', 'DPF-007-0')
dpf_008 = A123_Battery("./data/DPF/DST-US06-FUDS-0/A1-008-DST-US06-FUDS-0-20120813.xlsx", '0', '008', 'DPF', 'DPF-008-0')

data = [dpf_007.create_data(dpf_007.current, dpf_007.voltage), dpf_008.create_data(dpf_008.current, dpf_008.voltage)]
xtrain, ytrain = create_seq(data[0], dpf_007.soc_charge, 50)
x2, y2 = create_seq(data[1], dpf_008.soc_charge, 50)
split_at = int(len(data[1])*0.85)
xval = x2[split_at:]
yval = y2[split_at:]
xtest = x2[:split_at]
ytest = y2[:split_at]

time = dpf_008.time[:split_at]

# 3. Model Configuration (Trained with Adam optimizer, 25 epochs, 50 units)
lstm = LSTM_RNN(xtrain, ytrain, xval, yval, xtest, ytest)
lstm.train(optimizer="Adam", epochs=25, batch_size=32, units=50)
lstm.evaluate()
lstm.predict(time, "aaryan/", filename="soc-actual-vs-pred.png", title_suffix="Adam 25 Epochs")
