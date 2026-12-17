import numpy as np
import torch


class TransportManager:
    def __init__(self, agv_env, agent, decode_action, num_agvs, env=None):
        self.agv_env = agv_env
        self.agent = agent
        self.decode_action = decode_action
        self.num_agvs = num_agvs
        self.env = env
        self.dispatch_mode = "dqn"
        self.eval_mode = False

    def get_enriched_state(self, current_machine, next_machine):
        """
        Builds a full-observability state vector (4*N + 5 dims, normalized to [0, 1]):
        - Per AGV i: [x_i/10, y_i/10, busy_i, manhattan_dist_to_pickup_i/20]
        - Task context: [pickup_x/10, pickup_y/10, dropoff_x/10, dropoff_y/10, sim_time/span]
        """
        grid_w, grid_h = getattr(self.agv_env, "grid_size", (10, 10))
        pickup_pos = np.array(self.agv_env.machine_positions[current_machine], dtype=np.float32)
        dropoff_pos = np.array(self.agv_env.machine_positions[next_machine], dtype=np.float32)

        agv_features = []
        for i in range(self.num_agvs):
            pos = np.array(self.agv_env.positions[i], dtype=np.float32)
            busy = float(self.agv_env.busy[i])
            dist_pickup = np.linalg.norm(pos - pickup_pos, ord=1) / float(grid_w + grid_h)
            agv_features.extend([pos[0] / grid_w, pos[1] / grid_h, busy, dist_pickup])

        now = self.env.now if (self.env is not None and hasattr(self.env, "now")) else self.agv_env.time
        max_t = float(getattr(self.agv_env, "max_time", 200))
        task_features = [
            pickup_pos[0] / grid_w,
            pickup_pos[1] / grid_h,
            dropoff_pos[0] / grid_w,
            dropoff_pos[1] / grid_h,
            min(now / max_t, 1.0),
        ]
        return np.array(agv_features + task_features, dtype=np.float32)

    def select_agv(self, current_machine, next_machine=None):
        mode = getattr(self, "dispatch_mode", "dqn")
        pickup_pos = np.array(self.agv_env.machine_positions[current_machine])

        idle_agvs = [i for i in range(self.num_agvs) if self.agv_env.busy[i] == 0]
        candidate_agvs = idle_agvs if len(idle_agvs) > 0 else list(range(self.num_agvs))

        if mode == "random":
            chosen_agv = int(np.random.choice(candidate_agvs))
            return chosen_agv, chosen_agv

        elif mode == "nearest":
            dists = [np.linalg.norm(self.agv_env.positions[i] - pickup_pos, ord=1) for i in candidate_agvs]
            chosen_agv = int(candidate_agvs[int(np.argmin(dists))])
            return chosen_agv, chosen_agv

        elif mode == "ppo":
            target_m = next_machine if next_machine is not None else current_machine
            state = self.get_enriched_state(current_machine, target_m)
            deterministic = getattr(self, "eval_mode", False)
            chosen_agv = self.agent.select_action(
                state, candidate_indices=candidate_agvs, deterministic=deterministic
            )
            return chosen_agv, chosen_agv

        else:  # "dqn" with enriched state & candidate masking
            target_m = next_machine if next_machine is not None else current_machine
            state = self.get_enriched_state(current_machine, target_m)
            net = getattr(self.agent, "q_net", None) or getattr(self.agent, "model", None)
            eps = 0.0 if getattr(self, "eval_mode", False) else getattr(self.agent, "epsilon", 0.0)

            if net is not None and np.random.rand() >= eps:
                with torch.no_grad():
                    s_tensor = torch.FloatTensor(state).unsqueeze(0)
                    q_vals = net(s_tensor).squeeze(0).cpu().numpy()
                masked_q = np.full(self.num_agvs, -1e9, dtype=np.float32)
                for idx in candidate_agvs:
                    masked_q[idx] = q_vals[idx]
                chosen_agv = int(np.argmax(masked_q))
            else:
                chosen_agv = int(np.random.choice(candidate_agvs))

            return chosen_agv, chosen_agv

    def request_transport(self, job, current_machine, next_machine, env=None):
        sim_env = env if env is not None else self.env
        if sim_env is not None:
            self.env = sim_env

        job.pickup = self.agv_env.machine_positions[current_machine]
        job.dropoff = self.agv_env.machine_positions[next_machine]

        # Capture pre-dispatch metrics for Semi-MDP reward shaping
        state = self.get_enriched_state(current_machine, next_machine)
        agv_id, action_int = self.select_agv(current_machine, next_machine)
        was_busy = int(self.agv_env.busy[agv_id])
        pickup_dist = float(np.linalg.norm(
            np.array(self.agv_env.positions[agv_id]) - np.array(job.pickup), ord=1
        ))
        wait_before = getattr(self.agv_env, "wait_steps", 0)

        job_id = job.j_idx
        travel_time = self.agv_env.assign_transport(
            agv_id, job, pickup=current_machine, dropoff=next_machine
        )
        if travel_time is None or travel_time <= 0:
            travel_time = 2

        # Advance simulation ticks for physical AGV movement
        if sim_env is not None and hasattr(sim_env, "timeout"):
            for _ in range(travel_time):
                yield sim_env.timeout(1)
                self.agv_env.step((agv_id, job_id))
        else:
            for _ in range(travel_time):
                self.agv_env.step((agv_id, job_id))

        # Compute clean Semi-MDP dispatch reward after delivery completes (DQN & PPO)
        if getattr(self, "dispatch_mode", "dqn") in ("dqn", "ppo") and not getattr(self, "eval_mode", False):
            wait_delta = max(0, getattr(self.agv_env, "wait_steps", 0) - wait_before)
            trip_reward = (
                10.0                        # Successful delivery reward
                - 0.25 * pickup_dist        # Minimize empty deadhead pickup distance
                - 0.60 * wait_delta         # Penalize corridor congestion / blocking
                - 2.00 * was_busy           # Penalize queuing onto an already busy AGV
            )
            next_state = self.get_enriched_state(current_machine, next_machine)
            now = sim_env.now if (sim_env is not None and hasattr(sim_env, "now")) else self.agv_env.time
            done = bool(now >= getattr(self.agv_env, "max_time", 200))

            self.agent.store(state, action_int, trip_reward, next_state, done)
            self.agent.train()

        # Deliver job to destination machine queue
        job.machine_list[next_machine].job_arrival(job)