import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from battery import A123_Battery
from LSTM_RNN import LSTM_RNN, create_seq

def get_initial_soc_from_ocv(v_initial, soc_grid):
    # Lookup and interpolate initial SoC given resting open circuit voltage
    valid_points = [(soc_grid[i], i / 100.0) for i in range(len(soc_grid)) if soc_grid[i] > 0]
    valid_points.sort(key=lambda x: x[0])
    v_vals = [p[0] for p in valid_points]
    s_vals = [p[1] for p in valid_points]
    
    if v_initial <= v_vals[0]:
        return s_vals[0]
    if v_initial >= v_vals[-1]:
        return s_vals[-1]
    return float(np.interp(v_initial, v_vals, s_vals))

def run_study():
    print("=========================================================")
    print("STARTING COMPREHENSIVE EXPERIMENTAL STUDY FOR SOC REPORT")
    print("=========================================================")

    # 1. Load OCV Profile for 0°C (Cell 007)
    ocv = A123_Battery("./data/LC-OCV/OCV0-20120618/A1-007-OCV0-20120618.xlsx", '0', '007', 'LC-OCV', 'LC-OCV-007-0')
    RANGE = 101
    soc_grid = [0.0] * RANGE
    soc_idx = [0] * RANGE
    for i, soc in enumerate(ocv.soc_charge):
        s = soc[0] * 100.0
        idx = min(100, max(0, math.floor(s)))
        soc_grid[idx] += ocv.voltage[i][0]
        soc_idx[idx] += 1

    for i in range(RANGE):
        if soc_idx[i] != 0:
            soc_grid[i] /= soc_idx[i]

    # Save OCV-SoC Lookup Table Graph
    soc_percent_axis = np.arange(RANGE)
    ocv_valid_voltages = [soc_grid[i] for i in range(RANGE)]
    plt.figure(figsize=(8, 4.5))
    plt.plot(soc_percent_axis, ocv_valid_voltages, 'b-', linewidth=2, label="OCV-SoC Dynamic Profile (0°C)")
    plt.xlabel("State of Charge SoC (%)", fontsize=11)
    plt.ylabel("Open Circuit Voltage (V)", fontsize=11)
    plt.title("LiFePO4 OCV-SoC Calibration Curve (0°C)", fontsize=13, fontweight='bold')
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    Path("output/models/aaryan").mkdir(parents=True, exist_ok=True)
    plt.savefig("output/models/aaryan/ocv_soc_lookup_curve.png", dpi=300)
    plt.close()

    # 2. Load DPF Profiles (DST-US06-FUDS-0)
    dpf_007 = A123_Battery("./data/DPF/DST-US06-FUDS-0/A1-007-DST-US06-FUDS-0-20120813.xlsx", '0', '007', 'DPF', 'DPF-007-0')
    dpf_008 = A123_Battery("./data/DPF/DST-US06-FUDS-0/A1-008-DST-US06-FUDS-0-20120813.xlsx", '0', '008', 'DPF', 'DPF-008-0')

    init_v_007 = dpf_007.voltage[0][0]
    init_v_008 = dpf_008.voltage[0][0]
    init_soc_007 = get_initial_soc_from_ocv(init_v_007, soc_grid)
    init_soc_008 = get_initial_soc_from_ocv(init_v_008, soc_grid)
    print(f"Calculated Initial SoC (Cell 007, V0={init_v_007:.3f}V): {init_soc_007*100:.2f}%")
    print(f"Calculated Initial SoC (Cell 008, V0={init_v_008:.3f}V): {init_soc_008*100:.2f}%")

    data = [dpf_007.create_data(dpf_007.current, dpf_007.voltage), dpf_008.create_data(dpf_008.current, dpf_008.voltage)]
    history_len = 50
    xtrain, ytrain = create_seq(data[0], dpf_007.soc_charge, history_len)
    x2, y2 = create_seq(data[1], dpf_008.soc_charge, history_len)
    split_at = int(len(data[1]) * 0.85)
    xval = x2[split_at:]
    yval = y2[split_at:]
    xtest = x2[:split_at]
    ytest = y2[:split_at]
    time = dpf_008.time[:split_at]
    ytest_true = np.array([sample[-1] for sample in ytest]).flatten()

    results = []

    # Experiment Configurations
    configs = [
        {"name": "adam_epoch25", "title": "Adam (Epochs=25)", "opt": "Adam", "epochs": 25, "batch": 32, "units": 50, "layers": 1, "model": "LSTM"},
        {"name": "adam_epoch50", "title": "Adam (Epochs=50)", "opt": "Adam", "epochs": 50, "batch": 32, "units": 50, "layers": 1, "model": "LSTM"},
        {"name": "swats_epoch25", "title": "SWATS (Epochs=25)", "opt": "SWATS", "epochs": 25, "batch": 32, "units": 50, "layers": 1, "model": "LSTM"},
        {"name": "swats_epoch50", "title": "SWATS (Epochs=50)", "opt": "SWATS", "epochs": 50, "batch": 32, "units": 50, "layers": 1, "model": "LSTM"},
        {"name": "batch16", "title": "Batch Size=16", "opt": "Adam", "epochs": 25, "batch": 16, "units": 50, "layers": 1, "model": "LSTM"},
        {"name": "batch64", "title": "Batch Size=64", "opt": "Adam", "epochs": 25, "batch": 64, "units": 50, "layers": 1, "model": "LSTM"},
        {"name": "units30", "title": "Hidden Neurons=30", "opt": "Adam", "epochs": 25, "batch": 32, "units": 30, "layers": 1, "model": "LSTM"},
        {"name": "units100", "title": "Hidden Neurons=100", "opt": "Adam", "epochs": 25, "batch": 32, "units": 100, "layers": 1, "model": "LSTM"},
        {"name": "layers2", "title": "2 Hidden Layers", "opt": "Adam", "epochs": 25, "batch": 32, "units": 50, "layers": 2, "model": "LSTM"},
        {"name": "tcn_lstm", "title": "Proposed TCN-LSTM", "opt": "Adam", "epochs": 30, "batch": 32, "units": 32, "layers": 1, "model": "TCN-LSTM"}
    ]

    all_predictions = {}
    histories = {}

    for cfg in configs:
        print(f"\n---> Training: {cfg['title']} ({cfg['name']})")
        model = LSTM_RNN(xtrain, ytrain, xval, yval, xtest, ytest)
        h = model.train(
            optimizer=cfg["opt"],
            epochs=cfg["epochs"],
            batch_size=cfg["batch"],
            units=cfg["units"],
            layers=cfg["layers"],
            model_type=cfg["model"]
        )
        test_loss, test_mae = model.evaluate()
        fname = f"soc-actual-vs-pred_{cfg['name']}.png"
        ypred = model.predict(time, "aaryan/", filename=fname, title_suffix=cfg["title"])
        ypred_flat = ypred.flatten()
        
        # Calculate performance metrics
        mae = float(np.mean(np.abs(ypred_flat - ytest_true)))
        rmse = float(np.sqrt(np.mean(np.square(ypred_flat - ytest_true))))
        max_err = float(np.max(np.abs(ypred_flat - ytest_true)))
        
        results.append({
            "Configuration": cfg["title"],
            "Model": cfg["model"],
            "Optimizer": cfg["opt"],
            "Epochs": cfg["epochs"],
            "Batch Size": cfg["batch"],
            "Neurons": cfg["units"],
            "Layers": cfg["layers"],
            "Test MSE": test_loss,
            "Test MAE": mae,
            "Test RMSE": rmse,
            "Max Absolute Error": max_err
        })
        all_predictions[cfg["name"]] = ypred_flat
        histories[cfg["name"]] = h.history

    # Also update default soc-actual-vs-pred.png to be the baseline
    lstm_base = LSTM_RNN(xtrain, ytrain, xval, yval, xtest, ytest)
    lstm_base.train("Adam", epochs=25, batch_size=32, units=50)
    lstm_base.predict(time, "aaryan/", filename="soc-actual-vs-pred.png", title_suffix="Baseline Adam 25 Epochs")

    # Generate Comparative Graphs
    print("\nGenerating Comparative Visualizations...")

    # A. Error Comparison: Adam vs SWATS
    plt.figure(figsize=(10, 5))
    err_adam25 = np.abs(all_predictions["adam_epoch25"] - ytest_true) * 100.0
    err_swats25 = np.abs(all_predictions["swats_epoch25"] - ytest_true) * 100.0
    plt.plot(time, err_adam25, color='#1f77b4', alpha=0.7, label=f"Adam (MAE: {results[0]['Test MAE']*100:.2f}%)")
    plt.plot(time, err_swats25, color='#d62728', alpha=0.7, label=f"SWATS (MAE: {results[2]['Test MAE']*100:.2f}%)")
    plt.xlabel("Time (s)", fontsize=11)
    plt.ylabel("Absolute SoC Error (%)", fontsize=11)
    plt.title("Error Comparison: Adam vs SWATS Optimizer (25 Epochs)", fontsize=13, fontweight='bold')
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("output/models/aaryan/error_comparison_adam_vs_swats.png", dpi=300)
    plt.close()

    # B. Loss Convergence Curve (Epochs 1-25)
    plt.figure(figsize=(9, 5))
    plt.plot(histories["adam_epoch25"]["loss"], 'b-', label="Adam Training Loss")
    plt.plot(histories["adam_epoch25"]["val_loss"], 'b--', label="Adam Validation Loss")
    plt.plot(histories["swats_epoch25"]["loss"], 'r-', label="SWATS Training Loss")
    plt.plot(histories["swats_epoch25"]["val_loss"], 'r--', label="SWATS Validation Loss")
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Loss (MSE)", fontsize=11)
    plt.yscale("log")
    plt.title("Convergence Comparison: Adam vs SWATS (Log Scale MSE)", fontsize=13, fontweight='bold')
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("output/models/aaryan/training_loss_convergence.png", dpi=300)
    plt.close()

    # C. TCN-LSTM vs LSTM-RNN vs FNN Comparison
    plt.figure(figsize=(11, 5.5))
    plt.plot(time, ytest_true, 'k-', linewidth=2.5, label="Actual Reference SoC")
    plt.plot(time, all_predictions["adam_epoch25"], 'b--', linewidth=1.5, label=f"LSTM-RNN (MAE: {results[0]['Test MAE']*100:.2f}%)")
    plt.plot(time, all_predictions["tcn_lstm"], 'r-.', linewidth=1.8, label=f"TCN-LSTM (MAE: {results[9]['Test MAE']*100:.2f}%)")
    plt.xlabel("Time (s)", fontsize=11)
    plt.ylabel("State of Charge (SoC)", fontsize=11)
    plt.title("SoC Forecasting Comparison: Proposed TCN-LSTM vs Standard LSTM", fontsize=13, fontweight='bold')
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("output/models/aaryan/tcn_lstm_vs_lstm_comparison.png", dpi=300)
    plt.close()

    # D. Summary Bar Chart of MAE across all configurations
    names = [r["Configuration"] for r in results]
    maes = [r["Test MAE"] * 100.0 for r in results]
    plt.figure(figsize=(12, 6))
    bars = plt.barh(names, maes, color=['#1f77b4', '#385e8d', '#d62728', '#b02020', '#2ca02c', '#17becf', '#9467bd', '#8c564b', '#e377c2', '#ff7f0e'])
    plt.xlabel("Test Mean Absolute Error (%)", fontsize=12)
    plt.title("SoC Forecasting Error (MAE %) Across Hyperparameter Variations", fontsize=14, fontweight='bold')
    plt.grid(axis='x', linestyle="--", alpha=0.5)
    for bar in bars:
        w = bar.get_width()
        plt.text(w + 0.03, bar.get_y() + bar.get_height()/2.0, f"{w:.2f}%", va='center', ha='left', fontsize=10, fontweight='bold')
    plt.xlim(0, max(maes) * 1.15)
    plt.tight_layout()
    plt.savefig("output/models/aaryan/parameter_comparison_bar_chart.png", dpi=300)
    plt.close()

    # Save summary dataframe to CSV
    res_df = pd.DataFrame(results)
    res_df.to_csv("output/models/aaryan/experiment_results_summary.csv", index=False)
    print("\nResults Summary Table:")
    print(res_df.to_string())
    print("\nALL EXPERIMENTS COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    run_study()
