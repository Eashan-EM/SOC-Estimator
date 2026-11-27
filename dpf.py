import pandas as pd
import numpy as np
import openpyxl
from battery_graphs import *
from battery import A123_Battery
from FNN import FNN
from pathlib import Path

batteries = []
def get_all_files(folder_path):
    for item in folder_path.iterdir():
        
        if item.is_file():
            if "~" in item.name or ".xlsx" not in item.name:
                continue
            path = str(item.absolute())
            name = item.name.split("-")
            batteries.append(A123_Battery(path, name[5], name[1], name[2], f"{name[2]}-{name[2][3:]}-{name[1]}"))
        else:
            get_all_files(item.absolute())
get_all_files(Path("./data/DPF/"))

min_time = min(len(battery.time) for battery in batteries)

socs = [battery.soc_charge[0:min_time] for battery in batteries]
legends = [f"{battery.temp}-{battery.cell_no}" for battery in batteries]
soc_temp_map(batteries[0].time[0:min_time], socs, legends,"temp_map_dpf")
