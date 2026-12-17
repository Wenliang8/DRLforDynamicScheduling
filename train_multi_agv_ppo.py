import time
import random
import logging
import torch
torch.set_num_threads(1)
import numpy as np
import src.simulator.simulator as sim_module
from src.drl.ppo_agent import PPOAgent


def dummy_setup_logger(stream=False, keep=10):
    logger = logging.getLogger("sim_logger")
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    logger.setLevel(logging.CRITICAL)
    return logger


sim_module.setup_logger = dummy_setup_logger
from src.simulator.simulator import Shopfloor
from src.scheduler.sequencing_rule import SequencingMethod

FLEET_CONFIGS = [
    (2, "agv_ppo_weights.pth"),
    (3, "agv_ppo_weights_n3.pth"),
    (4, "agv_ppo_weights_n4.pth"),
]

LOAD_CURRICULUM = [0.30, 0.50, 0.70, 0.90, 1.00]
EPISODES = 600
SPAN = 200
INITIAL_LR = 3e-4

for n_agvs, save_path in FLEET_CONFIGS:
    state_dim = 4 * n_agvs + 5
    action_dim = n_agvs
    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=INITIAL_LR,
        rollout_len=64,
        ent_coef=0.02,
        epochs=4,
    )

    print(f"\n=== Training Semi-MDP PPO (Option B: 600 Eps) for N={n_agvs} (state_dim={state_dim}, action_dim={action_dim}) ===", flush=True)
    t0 = time.time()

    for ep in range(1, EPISODES + 1):
        seed = 1000 + ep
        load = LOAD_CURRICULUM[(ep - 1) % len(LOAD_CURRICULUM)]
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)

        # Linear learning rate & entropy annealing for late-stage convergence
        frac = 1.0 - (ep - 1) / float(EPISODES)
        for pg in agent.optimizer.param_groups:
            pg["lr"] = max(5e-5, INITIAL_LR * frac)
        agent.ent_coef = max(0.005, 0.02 * frac)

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
        tm.agent = agent
        tm.dispatch_mode = "ppo"
        tm.eval_mode = False
        for m in spf.m_list:
            if hasattr(m, 'transport_manager') and m.transport_manager is not None:
                m.transport_manager.agent = agent
                m.transport_manager.dispatch_mode = "ppo"
                m.transport_manager.eval_mode = False

        spf.env.run(until=SPAN)

        if ep % 100 == 0:
            completed = len(spf.recorder.j_flowtime_dict)
            wait_steps = getattr(tm.agv_env, 'wait_steps', 0)
            print(f"[N={n_agvs}] Ep {ep:03d}/{EPISODES} | Load={int(load*100)}% | Completed={completed} | Wait={wait_steps} | {time.time()-t0:.1f}s", flush=True)

    torch.save(agent.model.state_dict(), save_path)
    print(f"[SUCCESS] Saved '{save_path}' in {time.time()-t0:.1f}s!", flush=True)