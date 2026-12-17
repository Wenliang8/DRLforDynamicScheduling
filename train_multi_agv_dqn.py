import logging
import time
import numpy as np
import torch

# Prevent PyTorch OpenMP thread contention on WSL2/Linux CPUs
torch.set_num_threads(1)

import src.simulator.simulator as sim_module


def dummy_setup_logger(stream=False, keep=10):
    logger = logging.getLogger("sim_logger")
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    logger.setLevel(logging.CRITICAL)
    return logger


sim_module.setup_logger = dummy_setup_logger

from src.simulator.simulator import Shopfloor
from src.scheduler.sequencing_rule import SequencingMethod
from src.drl.dqn_agent import DQNAgent

AGV_POSITIONS = {
    2: [(3, 4), (6, 4)],
    3: [(3, 4), (5, 4), (7, 4)],
    4: [(2, 4), (4, 4), (6, 4), (8, 4)],
}

OUTPUT_FILES = {
    2: "agv_dqn_weights.pth",
    3: "agv_dqn_weights_n3.pth",
    4: "agv_dqn_weights_n4.pth",
}

NUM_EPISODES = 600
SPAN = 200
WORKLOAD_CURRICULUM = [0.30, 0.50, 0.70, 0.90, 1.00]

for n_agvs in [2, 3, 4]:
    t0 = time.time()
    state_dim = 4 * n_agvs + 5
    action_dim = n_agvs
    saved_agent = DQNAgent(state_dim=state_dim, action_dim=action_dim)

    print(
        f"\n=== Training Semi-MDP DQN for N={n_agvs} (state_dim={state_dim}, action_dim={action_dim}) ===",
        flush=True,
    )

    for ep in range(1, NUM_EPISODES + 1):
        seed = 1000 + ep
        np.random.seed(seed)
        load = WORKLOAD_CURRICULUM[(ep - 1) % len(WORKLOAD_CURRICULUM)]

        config = {
            "seed": seed,
            "span": SPAN,
            "m_no": 4,
            "pt_range": [3, 8],
            "E_utliz": load,
            "machine_breakdown": False,
            "processing_time_variability": False,
            "pt_cv": 0,
            "due_tightness": 1.5,
            "stream": False,
            "show": False,
            "sqc_method": SequencingMethod.FIFO,
            "num_agvs": n_agvs,
        }

        spf = Shopfloor(**config)
        tm = getattr(spf, "transport_manager", None) or getattr(spf.narrator, "transport_manager", None)

        if tm is not None:
            tm.num_agvs = n_agvs
            tm.dispatch_mode = "dqn"
            tm.eval_mode = False
            tm.agent = saved_agent
            tm.agent.epsilon = max(0.05, 1.0 - (ep / (NUM_EPISODES * 0.75)))

            env = tm.agv_env
            env.num_agvs = n_agvs
            env.positions = np.array(AGV_POSITIONS[n_agvs])
            env.busy = np.zeros(n_agvs, dtype=int)
            env.agv_busy_ticks = np.zeros(n_agvs)
            env.total_travel_steps = 0
            env.wait_steps = 0

            for m in spf.m_list:
                if hasattr(m, "transport_manager") and m.transport_manager is not None:
                    m.transport_manager = tm

        spf.env.run(until=SPAN)

        if ep % 50 == 0 or ep == NUM_EPISODES:
            completed = len(spf.recorder.j_flowtime_dict)
            wait_steps = getattr(tm.agv_env, "wait_steps", 0) if tm else 0
            elapsed = time.time() - t0
            print(
                f"[N={n_agvs}] Ep {ep:03d}/{NUM_EPISODES} | Load={int(load*100)}% | "
                f"Eps={saved_agent.epsilon:.2f} | Completed={completed} | Wait={wait_steps} | {elapsed:.1f}s",
                flush=True,
            )

    net = getattr(saved_agent, "q_net", None) or getattr(saved_agent, "model", None)
    torch.save(net.state_dict(), OUTPUT_FILES[n_agvs])
    print(f"[SUCCESS] Saved '{OUTPUT_FILES[n_agvs]}' in {time.time() - t0:.1f}s!", flush=True)