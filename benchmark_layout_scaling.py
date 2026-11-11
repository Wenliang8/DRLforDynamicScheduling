import os
import random
import logging
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 1. Logger bypass for simulator stability
# ----------------------------------------------------------------------
import src.simulator.simulator as sim_module

def dummy_setup_logger(stream=False, keep=10):
    logger = logging.getLogger("sim_logger")
    if not logger.handlers:
        handler = logging.StreamHandler()
        logger.addHandler(handler)
    logger.setLevel(logging.ERROR)
    return logger

sim_module.setup_logger = dummy_setup_logger

from src.simulator.simulator import Shopfloor
from src.scheduler.sequencing_rule import SequencingMethod

# ----------------------------------------------------------------------
# 2. Benchmark Configuration
# ----------------------------------------------------------------------
FLEET_SIZES = [2, 3, 4]
TEST_LOADS = [0.50, 0.90]  # Moderate vs. Peak Saturation
SEEDS = [42, 100, 2024, 7, 13, 21, 55, 88, 99, 123, 256, 314, 500, 777, 888, 999, 1024, 1337, 2025, 4096]
SPAN = 200

# Central corridor transit home positions for varying fleet sizes
AGV_POSITIONS = {
    2: [(3, 4), (6, 4)],
    3: [(3, 4), (5, 4), (7, 4)],
    4: [(2, 4), (4, 4), (6, 4), (8, 4)]
}

WEIGHTS_PATH = "agv_dqn_weights.pth"
weights = torch.load(WEIGHTS_PATH, map_location="cpu") if os.path.exists(WEIGHTS_PATH) else None

results = []
total_runs = (len(FLEET_SIZES) * 2 + 1) * len(TEST_LOADS) * len(SEEDS)
counter = 0

print("=" * 85)
print(f"STARTING LAYOUT & FLEET DENSITY BENCHMARK: Fleet Sizes {FLEET_SIZES} across {len(SEEDS)} seeds")
print("=" * 85)

# ----------------------------------------------------------------------
# 3. Execution Loop
# ----------------------------------------------------------------------
for n_agvs in FLEET_SIZES:
    active_modes = ["random", "nearest"]
    if n_agvs == 2 and weights is not None:
        active_modes.append("dqn")

    for load in TEST_LOADS:
        for mode in active_modes:
            for seed in SEEDS:
                counter += 1
                if counter % 25 == 0 or counter == total_runs:
                    print(f"[{counter:>3}/{total_runs}] Fleet={n_agvs} AGVs | Load={int(round(load*100))}% | Policy={mode.upper():<7} | Seed={seed}")

                np.random.seed(seed)
                random.seed(seed)
                torch.manual_seed(seed)

                config = {
                    'seed': seed,
                    'span': SPAN,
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
                tm = spf.m_list[0].transport_manager

                # Configure fleet size, coordinate positions, and state vectors
                tm.num_agvs = n_agvs
                tm.agv_env.num_agvs = n_agvs
                tm.agv_env.positions = np.array(AGV_POSITIONS[n_agvs])
                tm.agv_env.busy = np.zeros(n_agvs, dtype=int)
                tm.agv_env.agv_busy_ticks = np.zeros(n_agvs)
                tm.agv_env.total_travel_steps = 0
                tm.agv_env.wait_steps = 0
                if hasattr(tm.agv_env, 'state'):
                    tm.agv_env.state = ["idle"] * n_agvs
                if hasattr(tm.agv_env, 'carrying_job'):
                    tm.agv_env.carrying_job = [None] * n_agvs
                if hasattr(tm.agv_env, 'paths'):
                    tm.agv_env.paths = [None] * n_agvs

                for m in spf.m_list:
                    m.transport_manager.dispatch_mode = mode
                    m.transport_manager.eval_mode = True
                    m.transport_manager.num_agvs = n_agvs

                if mode == "dqn" and weights is not None:
                    tm.agent.model.load_state_dict(weights)
                    if hasattr(tm.agent, 'target_model'):
                        tm.agent.target_model.load_state_dict(weights)
                    tm.agent.epsilon = 0.0
                    tm.agent.train = lambda: None
                    tm.agent.store = lambda *args, **kwargs: None

                spf.env.run(until=config['span'])

                rec = spf.recorder
                n_jobs = len(rec.j_flowtime_dict)
                total_steps = getattr(tm.agv_env, 'total_travel_steps', 0)
                wait_steps = getattr(tm.agv_env, 'wait_steps', 0)
                busy_ticks = getattr(tm.agv_env, 'agv_busy_ticks', np.zeros(n_agvs))
                agv_util = float(np.mean(np.minimum(busy_ticks, SPAN)) / SPAN) * 100

                util_frac = agv_util / 100.0
                ratio = (n_jobs / util_frac) if util_frac > 0 else 0.0

                results.append({
                    "Fleet_Size": n_agvs,
                    "Density_per_100cells": round((n_agvs / 100.0) * 100, 1),
                    "Load": f"{int(round(load*100))}%",
                    "Policy": mode.upper(),
                    "Seed": seed,
                    "Completed": n_jobs,
                    "Wait_Steps": wait_steps,
                    "AGV_Steps": total_steps,
                    "AGV_Util": agv_util,
                    "Jobs_Per_Util": ratio
                })

df = pd.DataFrame(results)
df.to_csv("layout_scaling_raw_results.csv", index=False)

# ----------------------------------------------------------------------
# 4. Statistical Summary (Mean ± Std Dev)
# ----------------------------------------------------------------------
summary = df.groupby(["Fleet_Size", "Density_per_100cells", "Load", "Policy"]).agg({
    "Completed": ["mean", "std"],
    "Wait_Steps": ["mean", "std"],
    "AGV_Steps": ["mean", "std"],
    "AGV_Util": ["mean", "std"],
    "Jobs_Per_Util": ["mean", "std"]
}).round(2).reset_index()

summary.columns = ['_'.join(c).strip('_') for c in summary.columns]
summary.to_csv("layout_scaling_summary.csv", index=False)

print("\n" + "=" * 100)
print("LAYOUT & FLEET DENSITY BENCHMARK SUMMARY (Mean ± Std across 20 Seeds)")
print("=" * 100)
display_df = pd.DataFrame({
    "Fleet": summary["Fleet_Size"],
    "Density (ρ)": summary["Density_per_100cells"],
    "Load": summary["Load"],
    "Policy": summary["Policy"],
    "Completed Jobs": summary.apply(lambda r: f"{r['Completed_mean']:.2f} ± {r['Completed_std']:.2f}", axis=1),
    "Wait Steps": summary.apply(lambda r: f"{r['Wait_Steps_mean']:.1f} ± {r['Wait_Steps_std']:.1f}", axis=1),
    "Travel Steps": summary.apply(lambda r: f"{r['AGV_Steps_mean']:.1f} ± {r['AGV_Steps_std']:.1f}", axis=1),
    "Fleet Util (%)": summary.apply(lambda r: f"{r['AGV_Util_mean']:.1f}% ± {r['AGV_Util_std']:.1f}%", axis=1),
    "Efficiency (Jobs/Util)": summary.apply(lambda r: f"{r['Jobs_Per_Util_mean']:.2f} ± {r['Jobs_Per_Util_std']:.2f}", axis=1)
})
print(display_df.to_string(index=False))

# ----------------------------------------------------------------------
# 5. Publication-Ready Plotting
# ----------------------------------------------------------------------
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

for pol, color in [("NEAREST", "#ff7f0e"), ("RANDOM", "#2ca02c")]:
    sub = summary[(summary["Policy"] == pol) & (summary["Load"] == "90%")]
    ax1.plot(sub["Fleet_Size"], sub["Wait_Steps_mean"], marker="o", linewidth=2.2, label=f"{pol} (90% Load)", color=color)
    ax1.fill_between(sub["Fleet_Size"], sub["Wait_Steps_mean"] - sub["Wait_Steps_std"], sub["Wait_Steps_mean"] + sub["Wait_Steps_std"], alpha=0.15, color=color)

    ax2.plot(sub["Fleet_Size"], sub["Completed_mean"], marker="s", linewidth=2.2, label=f"{pol} (90% Load)", color=color)
    ax2.fill_between(sub["Fleet_Size"], sub["Completed_mean"] - sub["Completed_std"], sub["Completed_mean"] + sub["Completed_std"], alpha=0.15, color=color)

# Add baseline DQN (N=2, ρ=2.0) markers
dqn_sub = summary[(summary["Policy"] == "DQN") & (summary["Load"] == "90%")]
if not dqn_sub.empty:
    ax1.scatter([2], dqn_sub["Wait_Steps_mean"], color="#1f77b4", s=110, zorder=5, label="DQN Baseline (N=2)")
    ax2.scatter([2], dqn_sub["Completed_mean"], color="#1f77b4", s=110, zorder=5, label="DQN Baseline (N=2)")

ax1.set_title("Traffic Congestion (Wait Steps) vs. Fleet Density", fontsize=12, fontweight="bold")
ax1.set_xlabel("Fleet Size ($N_{AGV}$ in 100 cells)", fontsize=11)
ax1.set_ylabel("Congestion Wait Steps", fontsize=11)
ax1.set_xticks(FLEET_SIZES)
ax1.legend(frameon=True)

ax2.set_title("Factory Throughput vs. Fleet Density", fontsize=12, fontweight="bold")
ax2.set_xlabel("Fleet Size ($N_{AGV}$ in 100 cells)", fontsize=11)
ax2.set_ylabel("Completed Jobs", fontsize=11)
ax2.set_xticks(FLEET_SIZES)
ax2.legend(frameon=True)

plt.tight_layout()
plt.savefig("fig_layout_scaling_stress_test.png")
plt.close()
print("\n[SUCCESS] Generated 'fig_layout_scaling_stress_test.png' and 'layout_scaling_summary.csv'!")