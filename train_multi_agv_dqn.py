import logging
import torch
import numpy as np
import src.simulator.simulator as sim_module

def dummy_setup_logger(stream=False, keep=10):
    logger = logging.getLogger("sim_logger")
    if not logger.handlers:
        handler = logging.StreamHandler()
        logger.addHandler(handler)
    logger.setLevel(logging.CRITICAL)
    return logger

sim_module.setup_logger = dummy_setup_logger

from src.simulator.simulator import Shopfloor
from src.scheduler.sequencing_rule import SequencingMethod

AGV_POSITIONS = {
    2: [(3, 4), (6, 4)],
    3: [(3, 4), (5, 4), (7, 4)],
    4: [(2, 4), (4, 4), (6, 4), (8, 4)]
}

NUM_EPISODES = 60
SPAN = 200

for n_agvs in [3, 4]:
    print(f"\n=== Training DQN for N={n_agvs} AGVs ({NUM_EPISODES} Episodes) ===")
    saved_agent = None

    for ep in range(1, NUM_EPISODES + 1):
        seed = 1000 + ep
        np.random.seed(seed)

        config = {
            'seed': seed,
            'span': SPAN,
            'm_no': 4,
            'pt_range': [3, 8],
            'E_utliz': 0.85,
            'machine_breakdown': False,
            'processing_time_variability': False,
            'pt_cv': 0,
            'due_tightness': 1.5,
            'stream': False,
            'show': False,
            'sqc_method': SequencingMethod.FIFO,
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
                env.state = ["idle"] * n_agvs
                env.carrying_job = [None] * n_agvs
                env.paths = [None] * n_agvs

            if saved_agent is not None:
                tm.agent = saved_agent
            else:
                state_dim = 3 * n_agvs + 1
                action_dim = n_agvs + 1
                tm.agent = type(tm.agent)(state_dim=state_dim, action_dim=action_dim)

            tm.dispatch_mode = "dqn"
            tm.eval_mode = False
            tm.agent.epsilon = max(0.05, 1.0 - (ep / (NUM_EPISODES * 0.8)))

            for m in spf.m_list:
                if hasattr(m, 'transport_manager') and m.transport_manager is not None:
                    m.transport_manager.dispatch_mode = "dqn"
                    m.transport_manager.num_agvs = n_agvs
                    m.transport_manager.agent = tm.agent

        spf.env.run(until=SPAN)

        if tm is not None:
            saved_agent = tm.agent
            if ep % 20 == 0 or ep == NUM_EPISODES:
                print(f"[N={n_agvs}] Ep {ep:02d}/{NUM_EPISODES} | Eps={tm.agent.epsilon:.2f} | Completed={len(spf.recorder.j_flowtime_dict)}")

    out_file = f"agv_dqn_weights_n{n_agvs}.pth"
    net = getattr(saved_agent, 'q_net', None) or getattr(saved_agent, 'model', None)
    torch.save(net.state_dict(), out_file)
    print(f"[SUCCESS] Saved '{out_file}'!")