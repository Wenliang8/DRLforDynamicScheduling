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

SEEDS = [42, 100, 2024, 7, 13, 21, 55, 88, 99, 123, 256, 314, 500, 777, 888, 999, 1024, 1337, 2025, 4096]
LOADS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
SPAN = 200
FLEET_SIZES = [2, 3, 4]

AGV_POSITIONS = {
    2: [(3, 4), (6, 4)],
    3: [(3, 4), (5, 4), (7, 4)],
    4: [(2, 4), (4, 4), (6, 4), (8, 4)]
}

DQN_WEIGHT_FILES = {
    2: "agv_dqn_weights.pth",
    3: "agv_dqn_weights_n3.pth",
    4: "agv_dqn_weights_n4.pth",
}
PPO_WEIGHT_FILES = {
    2: "agv_ppo_weights.pth",
    3: "agv_ppo_weights_n3.pth",
    4: "agv_ppo_weights_n4.pth",
}

dqn_weights_map = {}
for n, path in DQN_WEIGHT_FILES.items():
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}! Run train_multi_agv_dqn.py first.")
    dqn_weights_map[n] = torch.load(path, map_location="cpu")

ppo_weights_map = {}
for n, path in PPO_WEIGHT_FILES.items():
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}! Run train_multi_agv_ppo.py first.")
    ppo_weights_map[n] = torch.load(path, map_location="cpu")

CONFIGS = [
    ("random", 2), ("nearest", 2), ("dqn", 2), ("ppo", 2),
    ("random", 3), ("nearest", 3), ("dqn", 3), ("ppo", 3),
    ("random", 4), ("nearest", 4), ("dqn", 4), ("ppo", 4),
]

results = []
total_runs = len(LOADS) * len(CONFIGS) * len(SEEDS)
run_idx = 0

print("=" * 85, flush=True)
print(f"STARTING BENCHMARK 2 (FLEET SCALING - ALL 12 CONFIGS): Loads 10%-100% | {len(SEEDS)} Seeds", flush=True)
print("=" * 85, flush=True)

for load in LOADS:
    for mode, n_agvs in CONFIGS:
        label = f"{mode.upper()}_N{n_agvs}"
        for seed in SEEDS:
            run_idx += 1
            if run_idx % 80 == 0 or run_idx == total_runs:
                print(f"[{run_idx:>4}/{total_runs}] Load={int(round(load*100)):>3}% | Config={label:<10} | Seed={seed}", flush=True)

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
                'num_agvs': n_agvs,
            }

            spf = Shopfloor(**config)
            tm = getattr(spf, 'transport_manager', None) or getattr(spf.m_list[0], 'transport_manager', None)

            if tm is not None:
                tm.num_agvs = n_agvs
                env = tm.agv_env
                if hasattr(env, 'set_num_agvs'):
                    env.set_num_agvs(n_agvs)
                else:
                    env.num_agvs = n_agvs
                    env.positions = np.array(AGV_POSITIONS[n_agvs])
                    env.busy = np.zeros(n_agvs, dtype=int)
                    env.agv_busy_ticks = np.zeros(n_agvs)
                    env.total_travel_steps = 0
                    env.wait_steps = 0
                    if hasattr(env, 'state'):
                        env.state = ["idle"] * n_agvs
                    if hasattr(env, 'carrying_job'):
                        env.carrying_job = [None] * n_agvs
                    if hasattr(env, 'paths'):
                        env.paths = [None] * n_agvs

                if mode == "dqn":
                    w = dqn_weights_map[n_agvs]
                    if hasattr(tm.agent, 'q_net'):
                        tm.agent.q_net.load_state_dict(w)
                    elif hasattr(tm.agent, 'model'):
                        tm.agent.model.load_state_dict(w)
                    if hasattr(tm.agent, 'target_model'):
                        tm.agent.target_model.load_state_dict(w)
                    if hasattr(tm.agent, 'epsilon'):
                        tm.agent.epsilon = 0.0
                    tm.agent.train = lambda: None
                    tm.agent.store = lambda *args, **kwargs: None

                elif mode == "ppo":
                    state_dim = 4 * n_agvs + 5
                    action_dim = n_agvs
                    tm.agent = PPOAgent(state_dim=state_dim, action_dim=action_dim)
                    tm.agent.model.load_state_dict(ppo_weights_map[n_agvs])
                    tm.agent.train = lambda: None
                    tm.agent.store = lambda *args, **kwargs: None

                tm.dispatch_mode = mode
                tm.eval_mode = True
                for m in spf.m_list:
                    if hasattr(m, 'transport_manager') and m.transport_manager is not None:
                        m.transport_manager.dispatch_mode = mode
                        m.transport_manager.eval_mode = True
                        m.transport_manager.num_agvs = n_agvs
                        if mode in ("dqn", "ppo"):
                            m.transport_manager.agent = tm.agent

            spf.env.run(until=SPAN)

            rec = spf.recorder
            n_jobs = len(rec.j_flowtime_dict)
            makespan = rec.last_job_comp_T if n_jobs > 0 else 0
            mean_flow = sum(rec.j_flowtime_dict.values()) / n_jobs if n_jobs > 0 else 0
            mean_tard = sum(rec.j_tardiness_dict.values()) / n_jobs if n_jobs > 0 else 0

            total_steps = getattr(tm.agv_env, 'total_travel_steps', 0) if tm else 0
            wait_steps = getattr(tm.agv_env, 'wait_steps', 0) if tm else 0
            busy_ticks = getattr(tm.agv_env, 'agv_busy_ticks', np.zeros(n_agvs)) if tm else np.zeros(n_agvs)
            agv_util = float(np.mean(np.minimum(busy_ticks[:n_agvs], SPAN)) / SPAN) * 100

            util_frac = agv_util / 100.0
            jobs_per_util = (n_jobs / util_frac) if util_frac > 0 else 0.0

            results.append({
                "Load_Pct": int(round(load * 100)),
                "Load": f"{int(round(load*100))}%",
                "Policy": mode.upper(),
                "N_AGVs": n_agvs,
                "Config": label,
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
df.to_csv("fleet_scaling_raw_results.csv", index=False)

summary_df = df.groupby(["Load_Pct", "Load", "Policy", "N_AGVs", "Config"]).agg({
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
summary_df.to_csv("fleet_scaling_summary.csv", index=False)

print("\n==================== BENCHMARK 2: FLEET SCALING SUMMARY (MEAN ± STD) ====================", flush=True)
print(summary_df.to_string(index=False), flush=True)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

pol_styles = {
    "DQN":     {"color": "#1f77b4", "ls": "-",  "marker": "o", "offset": (0, 8)},
    "PPO":     {"color": "#d62728", "ls": "-.", "marker": "D", "offset": (0, -14)},
    "NEAREST": {"color": "#ff7f0e", "ls": "--", "marker": "s", "offset": (0, 15)},
    "RANDOM":  {"color": "#2ca02c", "ls": ":",  "marker": "^", "offset": (0, -22)},
}

for metric, ylabel, ylim, fmt, fname in [
    ("AGV_Util(%)_mean", "AGV Fleet Utilization (%)", (0, 118), "{:.1f}%", "fig_fleet_util_separated_n2_n3_n4.png"),
    ("Wait_Steps_mean",  "Mean Congestion Wait Steps", (-8, 165), "{:.1f}",  "fig_fleet_wait_separated_n2_n3_n4.png"),
]:
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), dpi=300, sharey=True)

    for ax, n_agvs in zip(axes, FLEET_SIZES):
        for pol, st in pol_styles.items():
            sub = summary_df[(summary_df["N_AGVs"] == n_agvs) & (summary_df["Policy"] == pol)].sort_values("Load_Pct")
            x_vals = sub["Load_Pct"].values
            y_vals = sub[metric].values

            ax.plot(x_vals, y_vals, linestyle=st["ls"], marker=st["marker"], linewidth=2.2, label=pol, color=st["color"])
            for x, y in zip(x_vals, y_vals):
                ax.annotate(fmt.format(y), (x, y), textcoords="offset points", xytext=st["offset"],
                            ha="center", fontsize=6.8, fontweight="bold", color=st["color"])

        ax.set_title(f"Fleet Size N = {n_agvs} AGVs", fontsize=12.5, fontweight="bold")
        ax.set_xlabel("System Workload (%)", fontsize=11)
        ax.set_xticks(range(10, 101, 10))
        ax.set_ylim(*ylim)
        ax.legend(frameon=True, loc="upper left", fontsize=9.0, ncol=2)

    axes[0].set_ylabel(ylabel, fontsize=11.5, fontweight="bold")
    fig.suptitle(f"{ylabel} by Fleet Size (N = 2 vs. N = 3 vs. N = 4)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(fname, bbox_inches="tight")
    plt.close()

fig, axes = plt.subplots(3, 1, figsize=(16, 15), dpi=300, sharex=True)
x = np.arange(len(LOADS))
bar_w = 0.20

for ax, n_agvs in zip(axes, FLEET_SIZES):
    for idx, (pol, st) in enumerate(pol_styles.items()):
        sub = summary_df[(summary_df["N_AGVs"] == n_agvs) & (summary_df["Policy"] == pol)].sort_values("Load_Pct")
        means = sub["Wait_Steps_mean"].values
        stds = sub["Wait_Steps_std"].values
        offset = (idx - 1.5) * bar_w

        bars = ax.bar(x + offset, means, bar_w, yerr=stds, capsize=2.5, label=pol, color=st["color"], alpha=0.92,
                      error_kw={"elinewidth": 1.0, "ecolor": "#333333"})
        for bar, m_val, s_val in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2.0, m_val + s_val + 1.5, f"{m_val:.1f}",
                    ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=st["color"], rotation=90)

    ax.set_title(f"Aisle Congestion (Mean Wait Steps ± Std) — Fleet Size N = {n_agvs} AGVs", fontsize=12.5, fontweight="bold")
    ax.set_ylabel("Mean Wait Steps", fontsize=11)
    ax.set_ylim(0, 185)
    ax.legend(frameon=True, loc="upper left", ncol=4, fontsize=10)

axes[-1].set_xticks(x)
axes[-1].set_xticklabels([f"{int(round(l*100))}%" for l in LOADS], fontsize=10.5)
axes[-1].set_xlabel("System Workload (%)", fontsize=11.5, fontweight="bold")

plt.tight_layout()
plt.savefig("fig_fleet_bars_separated_n2_n3_n4.png", bbox_inches="tight")
plt.close()

for n_agvs in FLEET_SIZES:
    fig, ax = plt.subplots(figsize=(15, 5.5), dpi=300)
    for idx, (pol, st) in enumerate(pol_styles.items()):
        sub = summary_df[(summary_df["N_AGVs"] == n_agvs) & (summary_df["Policy"] == pol)].sort_values("Load_Pct")
        means = sub["Wait_Steps_mean"].values
        stds = sub["Wait_Steps_std"].values
        offset = (idx - 1.5) * bar_w

        bars = ax.bar(x + offset, means, bar_w, yerr=stds, capsize=2.5, label=pol, color=st["color"], alpha=0.92,
                      error_kw={"elinewidth": 1.0, "ecolor": "#333333"})
        for bar, m_val, s_val in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2.0, m_val + s_val + 1.5, f"{m_val:.1f}",
                    ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=st["color"], rotation=90)

    ax.set_title(f"Aisle Congestion (Mean Wait Steps ± Std) — Fleet Size N = {n_agvs} AGVs", fontsize=13, fontweight="bold")
    ax.set_xlabel("System Workload (%)", fontsize=11)
    ax.set_ylabel("Mean Wait Steps", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(round(l*100))}%" for l in LOADS])
    ax.set_ylim(0, 185)
    ax.legend(frameon=True, loc="upper left", ncol=4, fontsize=10)

    plt.tight_layout()
    plt.savefig(f"fig_fleet_wait_bars_N{n_agvs}.png", bbox_inches="tight")
    plt.close()

print("\n[SUCCESS] Saved Benchmark 2 CSVs and all 4-policy separated N=2, N=3, N=4 plots!", flush=True)