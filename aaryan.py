import pandas as pd
import numpy as np
import openpyxl
from battery_graphs import *
from battery import A123_Battery
from LSTM_RNN import LSTM_RNN, create_seq
from pathlib import Path
import math

ocv = A123_Battery("./data/LC-OCV/OCV0-20120618/A1-007-OCV0-20120618.xlsx", '0', '007', 'LC-OCV', 'LC-OCV-007-0')
dpf_007 = A123_Battery("./data/DPF/DST-US06-FUDS-0/A1-007-DST-US06-FUDS-0-20120813.xlsx", '0', '007', 'DPF', 'DPF-007-0')
dpf_008 = A123_Battery("./data/DPF/DST-US06-FUDS-0/A1-008-DST-US06-FUDS-0-20120813.xlsx", '0', '008', 'DPF', 'DPF-008-0')

RANGE = 101
soc_grid = [0]*RANGE
soc_idx = [0]*RANGE
for i, soc in enumerate(ocv.soc_charge):
    soc *= 100
    soc_grid[math.floor(soc[0])] += ocv.voltage[i][0]
    soc_idx[math.floor(soc[0])] += 1

for i in range(RANGE):
    if soc_idx[i] != 0:
        soc_grid[i] /= soc_idx[i]

data = [dpf_007.create_data(dpf_007.current, dpf_007.voltage), dpf_008.create_data(dpf_008.current, dpf_008.voltage)]
xtrain, ytrain = create_seq(data[0], dpf_007.soc_charge, 50)
x2, y2 = create_seq(data[1], dpf_008.soc_charge, 50)
split_at = int(len(data[1])*0.85)
xval = x2[split_at:]
yval = y2[split_at:]
xtest = x2[:split_at]
ytest = y2[:split_at]

time = dpf_008.time[:split_at]

lstm = LSTM_RNN(xtrain, ytrain, xval, yval, xtest, ytest)
lstm.train("Adam")
lstm.evaluate()
lstm.predict(time, "aaryan/")