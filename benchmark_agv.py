import os
import random
import logging
import torch
torch.set_num_threads(1)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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
from src.drl.ppo_agent import PPOAgent

seeds = [42, 100, 2024, 7, 13, 21, 55, 88, 99, 123, 256, 314, 500, 777, 888, 999, 1024, 1337, 2025, 4096]
loads = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
modes = ["random", "nearest", "dqn", "ppo"]

DQN_WEIGHTS_PATH = "agv_dqn_weights.pth"
PPO_WEIGHTS_PATH = "agv_ppo_weights.pth"

if not os.path.exists(DQN_WEIGHTS_PATH):
    raise FileNotFoundError(f"Missing {DQN_WEIGHTS_PATH}! Run train_multi_agv_dqn.py first.")
if not os.path.exists(PPO_WEIGHTS_PATH):
    raise FileNotFoundError(f"Missing {PPO_WEIGHTS_PATH}! Run train_multi_agv_ppo.py first.")

dqn_weights = torch.load(DQN_WEIGHTS_PATH, map_location="cpu")
ppo_weights = torch.load(PPO_WEIGHTS_PATH, map_location="cpu")

results = []
total_runs = len(loads) * len(modes) * len(seeds)
run_idx = 0

for load in loads:
    for mode in modes:
        for seed in seeds:
            run_idx += 1
            if run_idx % 80 == 0 or run_idx == total_runs:
                print(f"[{run_idx:>3}/{total_runs}] Load={int(round(load*100)):>3}% | Policy={mode.upper():<7} | Seed={seed}", flush=True)

            np.random.seed(seed)
            random.seed(seed)
            torch.manual_seed(seed)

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
                'num_agvs': 2,
            }

            spf = Shopfloor(**config)

            tm = getattr(spf, 'transport_manager', None)
            if tm is None and len(spf.m_list) > 0:
                tm = getattr(spf.m_list[0], 'transport_manager', None)

            if tm is not None:
                if mode == "dqn":
                    if hasattr(tm.agent, 'q_net'):
                        tm.agent.q_net.load_state_dict(dqn_weights)
                    elif hasattr(tm.agent, 'model'):
                        tm.agent.model.load_state_dict(dqn_weights)
                    if hasattr(tm.agent, 'target_model'):
                        tm.agent.target_model.load_state_dict(dqn_weights)
                    if hasattr(tm.agent, 'epsilon'):
                        tm.agent.epsilon = 0.0
                    tm.agent.train = lambda: None
                    tm.agent.store = lambda *args, **kwargs: None

                elif mode == "ppo":
                    tm.agent = PPOAgent(state_dim=13, action_dim=2)
                    tm.agent.model.load_state_dict(ppo_weights)
                    tm.agent.train = lambda: None
                    tm.agent.store = lambda *args, **kwargs: None

                tm.dispatch_mode = mode
                tm.eval_mode = True
                for m in spf.m_list:
                    if hasattr(m, 'transport_manager') and m.transport_manager is not None:
                        m.transport_manager.dispatch_mode = mode
                        m.transport_manager.eval_mode = True
                        if mode in ("dqn", "ppo"):
                            m.transport_manager.agent = tm.agent

            spf.env.run(until=config['span'])

            rec = spf.recorder
            n_jobs = len(rec.j_flowtime_dict)
            makespan = rec.last_job_comp_T if n_jobs > 0 else 0
            mean_flow = sum(rec.j_flowtime_dict.values()) / n_jobs if n_jobs > 0 else 0
            mean_tard = sum(rec.j_tardiness_dict.values()) / n_jobs if n_jobs > 0 else 0

            total_steps = getattr(tm.agv_env, 'total_travel_steps', 0) if tm else 0
            wait_steps = getattr(tm.agv_env, 'wait_steps', 0) if tm else 0
            busy_ticks = getattr(tm.agv_env, 'agv_busy_ticks', np.zeros(2)) if tm else np.zeros(2)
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

df = pd.DataFrame(results)
df.to_csv("benchmark_raw_results.csv", index=False)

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

print("\n==================== AGGREGATED BENCHMARK SUMMARY (MEAN ± STD) ====================", flush=True)
print(summary_df.to_string(index=False), flush=True)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
PLOT_POLICIES = ["DQN", "PPO", "NEAREST", "RANDOM"]
colors = {"DQN": "#1f77b4", "PPO": "#d62728", "NEAREST": "#ff7f0e", "RANDOM": "#2ca02c"}
markers = {"DQN": "o", "PPO": "D", "NEAREST": "s", "RANDOM": "^"}
line_offsets = {
    "DQN": (0, 7),
    "PPO": (0, -14),
    "NEAREST": (0, 15),
    "RANDOM": (0, -22),
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), dpi=300)
for pol in PLOT_POLICIES:
    sub = summary_df[summary_df["Policy"] == pol].sort_values("Load_Pct")
    x_vals = sub["Load_Pct"].values
    y_flow = sub["Mean_Flowtime_mean"].values
    y_util = sub["AGV_Util(%)_mean"].values

    ax1.plot(x_vals, y_flow, marker=markers[pol], linewidth=2.2, label=pol, color=colors[pol])
    ax1.fill_between(x_vals, y_flow - sub["Mean_Flowtime_std"], y_flow + sub["Mean_Flowtime_std"], alpha=0.10, color=colors[pol])
    for x, y in zip(x_vals, y_flow):
        ax1.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=line_offsets[pol],
                     ha="center", fontsize=7.0, fontweight="bold", color=colors[pol])

    ax2.plot(x_vals, y_util, marker=markers[pol], linewidth=2.2, label=pol, color=colors[pol])
    ax2.fill_between(x_vals, y_util - sub["AGV_Util(%)_std"], y_util + sub["AGV_Util(%)_std"], alpha=0.10, color=colors[pol])
    for x, y in zip(x_vals, y_util):
        ax2.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=line_offsets[pol],
                     ha="center", fontsize=6.8, fontweight="bold", color=colors[pol])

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
ax2.set_ylim(bottom=5, top=115)
ax2.legend(frameon=True, loc="upper left")

plt.tight_layout()
plt.savefig("fig_workload_sweep_stress_test.png")
plt.close()

fig, ax = plt.subplots(figsize=(16, 6), dpi=300)
x = np.arange(len(loads))
width = 0.20
for idx, pol in enumerate(PLOT_POLICIES):
    sub = summary_df[summary_df["Policy"] == pol].sort_values("Load_Pct")
    means = sub["Completed_mean"].values
    stds = sub["Completed_std"].values
    offset = (idx - 1.5) * width
    bars = ax.bar(x + offset, means, width, yerr=stds, capsize=2.5, label=pol, color=colors[pol], alpha=0.92,
                  error_kw={"elinewidth": 1.0, "ecolor": "#333333"})
    for bar, mean_val, std_val in zip(bars, means, stds):
        y_pos = mean_val + std_val + 0.35
        ax.text(bar.get_x() + bar.get_width() / 2.0, y_pos, f"{mean_val:.2f}",
                ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=colors[pol], rotation=90)

ax.set_title("Completed Jobs Across System Workloads (Mean ± Std)", fontsize=13, fontweight="bold")
ax.set_xlabel("System Workload (%)", fontsize=11)
ax.set_ylabel("Completed Jobs", fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels([f"{int(round(l*100))}%" for l in loads])
ax.set_ylim(0, 27.5)
ax.legend(frameon=True, loc="upper left", ncol=4)

plt.tight_layout()
plt.savefig("fig_bar_completed_jobs.png")
plt.close()

fig, ax = plt.subplots(figsize=(14, 6.0), dpi=300)
eff_offsets = {"DQN": (0, 8), "PPO": (0, -14), "NEAREST": (0, 8), "RANDOM": (0, -14)}

for pol in PLOT_POLICIES:
    sub = summary_df[summary_df["Policy"] == pol].sort_values("Load_Pct")
    x_vals = sub["Load_Pct"].values
    y_eff = sub["Jobs_Per_Util_mean"].values
    ax.plot(x_vals, y_eff, marker=markers[pol], linewidth=2.2, label=pol, color=colors[pol])
    ax.fill_between(x_vals, y_eff - sub["Jobs_Per_Util_std"], y_eff + sub["Jobs_Per_Util_std"], alpha=0.10, color=colors[pol])
    for x, y in zip(x_vals, y_eff):
        if x <= 30 and pol in ["DQN", "PPO"]:
            continue
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=eff_offsets[pol],
                    ha="center", fontsize=7.5, fontweight="bold", color=colors[pol])

ax.set_title("Throughput-to-Utilization Efficiency Ratio (η)", fontsize=13, fontweight="bold")
ax.set_xlabel("System Workload (%)", fontsize=11)
ax.set_ylabel("Efficiency (Completed Jobs / Fleet Util)", fontsize=11)
ax.set_xticks(range(10, 101, 10))
ax.set_ylim(10, 44)
ax.legend(frameon=True, loc="upper left", ncol=4)

plt.tight_layout()
plt.savefig("fig_line_job_fleet_ratio.png")
plt.close()

print("\n[SUCCESS] Saved Benchmark 1 CSVs and 4-policy labeled figures!", flush=True)