import os
import random
import logging
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import src.simulator.simulator as sim_module

# Bypass utilities.py logger bug
def dummy_setup_logger(stream=False, keep=10):
    logger = logging.getLogger("sim_logger")
    if not logger.handlers:
        handler = logging.StreamHandler()
        logger.addHandler(handler)
    logger.setLevel(logging.ERROR)  # Keep terminal clean for benchmark table
    return logger

sim_module.setup_logger = dummy_setup_logger
from src.simulator.simulator import Shopfloor
from src.scheduler.sequencing_rule import SequencingMethod

seeds = [42, 100, 2024, 7, 13, 21, 55, 88, 99, 123, 256, 314, 500, 777, 888, 999, 1024, 1337, 2025, 4096]
loads = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
modes = ["random", "nearest", "dqn"]

# Load pre-trained weights once before the loop
WEIGHTS_PATH = "agv_dqn_weights.pth"
weights = torch.load(WEIGHTS_PATH, map_location="cpu") if os.path.exists(WEIGHTS_PATH) else None
if weights is None:
    raise FileNotFoundError(f"Missing {WEIGHTS_PATH}! Cannot evaluate DQN policy.")

results = []  # <--- MUST BE OUTSIDE ALL LOOPS
total_runs = len(loads) * len(modes) * len(seeds)
run_idx = 0

for load in loads:
    for mode in modes:
        for seed in seeds:
            run_idx += 1
            if run_idx % 60 == 0 or run_idx == total_runs:
                print(f"[{run_idx:>3}/{total_runs}] Load={int(round(load*100)):>3}% | Policy={mode.upper():<7} | Seed={seed}")

            # 1. Reset seed
            np.random.seed(seed)
            random.seed(seed)
            torch.manual_seed(seed)

            # 2. Setup config & shopfloor
            config = {
                'seed': seed,
                'span': 200,
                'm_no': 4,
                'pt_range': [3, 8],
                'E_utliz': load,
                'machine_breakdown': False,
                'processing_time_variability': False,
                'pt_cv': 0,
                'due_tightness': 1.5,
                'stream': False,
                'show': False,
                'sqc_method': SequencingMethod.FIFO,
            }

            spf = Shopfloor(**config)

            # 3. Inject dispatch_mode & load weights cleanly in strict evaluation mode
            tm = getattr(spf, 'transport_manager', None)
            if tm is None and len(spf.m_list) > 0:
                tm = getattr(spf.m_list[0], 'transport_manager', None)

            if tm is not None:
                tm.dispatch_mode = mode
                tm.eval_mode = True
                for m in spf.m_list:
                    if hasattr(m, 'transport_manager') and m.transport_manager is not None:
                        m.transport_manager.dispatch_mode = mode
                        m.transport_manager.eval_mode = True

                if mode == "dqn":
                    if hasattr(tm.agent, 'q_net'):
                        tm.agent.q_net.load_state_dict(weights)
                    elif hasattr(tm.agent, 'model'):
                        tm.agent.model.load_state_dict(weights)
                    if hasattr(tm.agent, 'target_model'):
                        tm.agent.target_model.load_state_dict(weights)
                    if hasattr(tm.agent, 'epsilon'):
                        tm.agent.epsilon = 0.0
                    # Freeze learning during evaluation so weights do not drift mid-benchmark
                    tm.agent.train = lambda: None
                    tm.agent.store = lambda *args, **kwargs: None

            # 4. Run simulation
            spf.env.run(until=config['span'])

            # 5. Extract metrics
            rec = spf.recorder
            n_jobs = len(rec.j_flowtime_dict)
            makespan = rec.last_job_comp_T if n_jobs > 0 else 0
            mean_flow = sum(rec.j_flowtime_dict.values()) / n_jobs if n_jobs > 0 else 0
            mean_tard = sum(rec.j_tardiness_dict.values()) / n_jobs if n_jobs > 0 else 0

            total_steps = getattr(tm.agv_env, 'total_travel_steps', 0) if tm else 0
            wait_steps = getattr(tm.agv_env, 'wait_steps', 0) if tm else 0
            busy_ticks = getattr(tm.agv_env, 'agv_busy_ticks', np.zeros(1)) if tm else np.zeros(1)
            agv_util = float(np.mean(np.minimum(busy_ticks, config['span'])) / config['span']) * 100

            util_frac = agv_util / 100.0
            jobs_per_util = (n_jobs / util_frac) if util_frac > 0 else 0.0

            results.append({
                "Load_Pct": int(round(load * 100)),
                "Load": f"{int(round(load*100))}%",
                "Policy": mode.upper(),
                "Seed": seed,
                "Completed": n_jobs,
                "Makespan": round(makespan, 1),
                "Mean_Flowtime": round(mean_flow, 2),
                "Mean_Tardiness": round(mean_tard, 2),
                "AGV_Steps": int(total_steps),
                "Wait_Steps": int(wait_steps),
                "AGV_Util(%)": round(agv_util, 2),
                "Jobs_Per_Util": round(jobs_per_util, 2)
            })

# 6. Export Raw Results CSV
df = pd.DataFrame(results)
df.to_csv("benchmark_raw_results.csv", index=False)

# 7. Grouped Summary (Mean & Std across 20 seeds)
summary_df = df.groupby(["Load_Pct", "Load", "Policy"]).agg({
    "Completed": ["mean", "std"],
    "Makespan": ["mean", "std"],
    "Mean_Flowtime": ["mean", "std"],
    "Mean_Tardiness": ["mean", "std"],
    "AGV_Steps": ["mean", "std"],
    "Wait_Steps": ["mean", "std"],
    "AGV_Util(%)": ["mean", "std"],
    "Jobs_Per_Util": ["mean", "std"]
}).round(2).reset_index()

summary_df.columns = ['_'.join(c).strip('_') for c in summary_df.columns]
summary_df.to_csv("benchmark_summary_stats.csv", index=False)

print("\n==================== AGGREGATED BENCHMARK SUMMARY (MEAN ± STD) ====================")
print(summary_df.to_string(index=False))

# 8. Generate Plots WITH DIRECT VALUE LABELS ON EVERY POINT & BAR
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
colors = {"DQN": "#1f77b4", "NEAREST": "#ff7f0e", "RANDOM": "#2ca02c"}
markers = {"DQN": "o", "NEAREST": "s", "RANDOM": "^"}

# Vertical pixel offsets (dx, dy) per policy so overlapping line labels stay readable
line_offsets = {
    "DQN": (0, 7),
    "NEAREST": (0, -13),
    "RANDOM": (0, 15)
}

# --- FIGURE 1: Dual Line Plot (Mean Flowtime & Fleet Utilization) with Point Labels ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), dpi=300)

for pol in ["DQN", "NEAREST", "RANDOM"]:
    sub = summary_df[summary_df["Policy"] == pol].sort_values("Load_Pct")
    x_vals = sub["Load_Pct"].values
    y_flow = sub["Mean_Flowtime_mean"].values
    y_util = sub["AGV_Util(%)_mean"].values

    ax1.plot(x_vals, y_flow, marker=markers[pol], linewidth=2.2, label=pol, color=colors[pol])
    ax1.fill_between(x_vals, y_flow - sub["Mean_Flowtime_std"], y_flow + sub["Mean_Flowtime_std"], alpha=0.12, color=colors[pol])
    for x, y in zip(x_vals, y_flow):
        ax1.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=line_offsets[pol],
                     ha="center", fontsize=7.5, fontweight="bold", color=colors[pol])

    ax2.plot(x_vals, y_util, marker=markers[pol], linewidth=2.2, label=pol, color=colors[pol])
    ax2.fill_between(x_vals, y_util - sub["AGV_Util(%)_std"], y_util + sub["AGV_Util(%)_std"], alpha=0.12, color=colors[pol])
    for x, y in zip(x_vals, y_util):
        ax2.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=line_offsets[pol],
                     ha="center", fontsize=7.2, fontweight="bold", color=colors[pol])

ax1.set_title("Mean Job Flowtime vs. System Workload", fontsize=12, fontweight="bold")
ax1.set_xlabel("System Workload (%)", fontsize=11)
ax1.set_ylabel("Mean Flowtime (Time Units)", fontsize=11)
ax1.set_xticks(range(10, 101, 10))
ax1.set_ylim(bottom=15, top=85)
ax1.legend(frameon=True, loc="upper left")

ax2.set_title("AGV Fleet Utilization vs. System Workload", fontsize=12, fontweight="bold")
ax2.set_xlabel("System Workload (%)", fontsize=11)
ax2.set_ylabel("Fleet Utilization (%)", fontsize=11)
ax2.set_xticks(range(10, 101, 10))
ax2.set_ylim(bottom=5, top=112)
ax2.legend(frameon=True, loc="upper left")

plt.tight_layout()
plt.savefig("fig_workload_sweep_stress_test.png")
plt.close()

# --- FIGURE 2: Grouped Bar Chart (Completed Jobs) with Exact Value on Every Bar ---
fig, ax = plt.subplots(figsize=(15, 6), dpi=300)
x = np.arange(len(loads))
width = 0.27

for idx, pol in enumerate(["DQN", "NEAREST", "RANDOM"]):
    sub = summary_df[summary_df["Policy"] == pol].sort_values("Load_Pct")
    means = sub["Completed_mean"].values
    stds = sub["Completed_std"].values
    offset = (idx - 1) * width

    bars = ax.bar(x + offset, means, width, yerr=stds, capsize=3, label=pol, color=colors[pol], alpha=0.92,
                  error_kw={"elinewidth": 1.1, "ecolor": "#333333"})

    # Place exact mean value cleanly above each bar's error cap
    for bar, mean_val, std_val in zip(bars, means, stds):
        y_pos = mean_val + std_val + 0.35
        ax.text(bar.get_x() + bar.get_width() / 2.0, y_pos, f"{mean_val:.2f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=colors[pol], rotation=0)

ax.set_title("Completed Jobs Across System Workloads (Mean ± Std)", fontsize=13, fontweight="bold")
ax.set_xlabel("System Workload (%)", fontsize=11)
ax.set_ylabel("Completed Jobs", fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels([f"{int(round(l*100))}%" for l in loads])
ax.set_ylim(0, 25.5)
ax.legend(frameon=True, loc="upper left")

plt.tight_layout()
plt.savefig("fig_bar_completed_jobs.png")
plt.close()

# --- FIGURE 3: Efficiency Ratio Line Plot with Point Labels ---
fig, ax = plt.subplots(figsize=(14, 5.5), dpi=300)
for pol in ["DQN", "NEAREST", "RANDOM"]:
    sub = summary_df[summary_df["Policy"] == pol].sort_values("Load_Pct")
    x_vals = sub["Load_Pct"].values
    y_eff = sub["Jobs_Per_Util_mean"].values

    ax.plot(x_vals, y_eff, marker=markers[pol], linewidth=2.2, label=pol, color=colors[pol])
    ax.fill_between(x_vals, y_eff - sub["Jobs_Per_Util_std"], y_eff + sub["Jobs_Per_Util_std"], alpha=0.12, color=colors[pol])
    for x, y in zip(x_vals, y_eff):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=line_offsets[pol],
                    ha="center", fontsize=7.5, fontweight="bold", color=colors[pol])

ax.set_title("Throughput-to-Utilization Efficiency Ratio (η)", fontsize=13, fontweight="bold")
ax.set_xlabel("System Workload (%)", fontsize=11)
ax.set_ylabel("Efficiency (Completed Jobs / Fleet Util)", fontsize=11)
ax.set_xticks(range(10, 101, 10))
ax.set_ylim(10, 26.5)
ax.legend(frameon=True, loc="upper right")

plt.tight_layout()
plt.savefig("fig_line_job_fleet_ratio.png")
plt.close()

print("\n[SUCCESS] Saved CSVs and labeled figures ('fig_workload_sweep_stress_test.png', 'fig_bar_completed_jobs.png', 'fig_line_job_fleet_ratio.png')!")