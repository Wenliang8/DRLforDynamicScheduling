import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.actor = nn.Linear(256, action_dim)
        self.critic = nn.Linear(256, 1)

    def forward(self, x):
        h = self.shared(x)
        return self.actor(h), self.critic(h)


class PPOAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        epochs=4,
        rollout_len=128,
        ent_coef=0.01,
        vf_coef=0.5,
    ):
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.rollout_len = rollout_len
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef

        self.model = ActorCritic(state_dim, action_dim)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

        self.buffer = []
        self._last_log_prob = 0.0
        self._last_value = 0.0
        self._last_mask = None

    def select_action(self, state, candidate_indices=None, deterministic=False):
        s_t = torch.FloatTensor(np.array(state)).unsqueeze(0)
        with torch.no_grad():
            logits, value = self.model(s_t)
            logits = logits.squeeze(0)

            mask = torch.zeros(self.action_dim, dtype=torch.bool)
            if candidate_indices is not None and len(candidate_indices) > 0:
                for idx in candidate_indices:
                    if 0 <= idx < self.action_dim:
                        mask[idx] = True
            else:
                mask[:] = True

            masked_logits = logits.masked_fill(~mask, -1e9)
            dist = Categorical(logits=masked_logits)

            if deterministic:
                action = torch.argmax(masked_logits)
            else:
                action = dist.sample()

            self._last_log_prob = float(dist.log_prob(action).item())
            self._last_value = float(value.squeeze().item())
            self._last_mask = mask.numpy()

        return int(action.item())

    def store(self, s, a, r, ns, done):
        mask = self._last_mask if self._last_mask is not None else np.ones(self.action_dim, dtype=bool)
        self.buffer.append((s, a, r, ns, float(done), self._last_log_prob, self._last_value, mask))

    def train(self):
        if len(self.buffer) < self.rollout_len:
            return

        states, actions, rewards, next_states, dones, old_log_probs, values, masks = zip(*self.buffer)

        with torch.no_grad():
            last_ns = torch.FloatTensor(np.array(next_states[-1])).unsqueeze(0)
            _, next_val = self.model(last_ns)
            next_val = float(next_val.squeeze().item())

        advantages = np.zeros(len(rewards), dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            non_terminal = 1.0 - dones[t]
            next_v = next_val if t == len(rewards) - 1 else values[t + 1]
            delta = rewards[t] + self.gamma * next_v * non_terminal - values[t]
            gae = delta + self.gamma * self.gae_lambda * non_terminal * gae
            advantages[t] = gae

        returns = advantages + np.array(values, dtype=np.float32)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        s_t = torch.FloatTensor(np.array(states))
        a_t = torch.LongTensor(actions)
        old_lp_t = torch.FloatTensor(old_log_probs)
        ret_t = torch.FloatTensor(returns)
        adv_t = torch.FloatTensor(advantages)
        mask_t = torch.BoolTensor(np.array(masks))

        for _ in range(self.epochs):
            logits, vals = self.model(s_t)
            masked_logits = logits.masked_fill(~mask_t, -1e9)
            dist = Categorical(logits=masked_logits)

            new_lp = dist.log_prob(a_t)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_lp - old_lp_t)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t

            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = (vals.squeeze(-1) - ret_t).pow(2).mean()
            loss = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
            self.optimizer.step()

        self.buffer.clear()