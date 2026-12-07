"""Learned macro-strategy policy (the learner) and PPO training utilities.

The network is trained offline on the training problem set over the five
generic actions and frozen at test time.  During a test run, a per-action bias
vector is adapted online with a bandit policy-gradient step; this lets the
learner also pick up the domain operators, which do not exist in training.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
    TORCH_OK = True
except Exception:  # pragma: no cover - torch is a declared dependency
    TORCH_OK = False

STATE_DIM = 9
N_GENERIC = 5


if TORCH_OK:
    class PolicyNet(nn.Module):
        def __init__(self, state_dim: int = STATE_DIM, n_actions: int = N_GENERIC, hidden: int = 64):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(state_dim, hidden), nn.Tanh(),
                                      nn.Linear(hidden, hidden), nn.Tanh())
            self.pi = nn.Linear(hidden, n_actions)
            self.v = nn.Linear(hidden, 1)

        def forward(self, s):
            h = self.body(s)
            return self.pi(h), self.v(h).squeeze(-1)


class MacroPolicy:
    """Frozen network logits for the generic actions + online action biases."""

    def __init__(self, n_actions: int, net=None, bias_lr: float = 0.1, rng=None):
        self.K = n_actions
        self.net = net
        self.bias = np.zeros(n_actions)
        self.bias_lr = bias_lr
        self.r_bar = 0.5
        self.last_probs: Optional[np.ndarray] = None

    @classmethod
    def load(cls, path: Optional[str], n_actions: int, **kw) -> "MacroPolicy":
        net = None
        if path and TORCH_OK:
            net = PolicyNet()
            net.load_state_dict(torch.load(path, map_location="cpu"))
            net.eval()
        return cls(n_actions, net, **kw)

    def generic_logits(self, state: np.ndarray) -> np.ndarray:
        if self.net is None:
            return np.zeros(N_GENERIC)
        with torch.no_grad():
            logits, _ = self.net(torch.as_tensor(state, dtype=torch.float32)[None])
        return logits[0].numpy().astype(float)

    def probs(self, state: np.ndarray) -> np.ndarray:
        g = self.generic_logits(state)
        logits = np.empty(self.K)
        logits[:N_GENERIC] = g
        if self.K > N_GENERIC:                      # domain actions start at the mean generic logit
            logits[N_GENERIC:] = g.mean()
        logits = logits + self.bias
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        self.last_probs = p
        return p

    def adapt(self, action: int, reward: float):
        """Bandit policy-gradient step on the action biases."""
        if self.last_probs is None:
            return
        grad = -self.last_probs.copy()
        grad[action] += 1.0
        self.bias += self.bias_lr * (reward - self.r_bar) * grad
        self.r_bar += 0.1 * (reward - self.r_bar)


# ----------------------------------------------------------------- training
def ppo_update(net, optimizer, batch: Dict[str, np.ndarray], clip: float = 0.2,
               epochs: int = 8, minibatch: int = 256, value_coef: float = 0.5,
               entropy_coef: float = 0.01, max_grad_norm: float = 1.0, rng=None) -> Dict:
    s_all = torch.as_tensor(batch["states"], dtype=torch.float32)
    a_all = torch.as_tensor(batch["actions"], dtype=torch.long)
    lp_all = torch.as_tensor(batch["logp"], dtype=torch.float32)
    ret_all = torch.as_tensor(batch["returns"], dtype=torch.float32)
    adv_all = torch.as_tensor(batch["adv"], dtype=torch.float32)
    adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)
    rng = rng if rng is not None else np.random.default_rng()
    n = len(a_all)
    info = {}
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(n), max(1, n // minibatch)):
            idx = torch.as_tensor(idx, dtype=torch.long)
            logits, v = net(s_all[idx])
            dist = torch.distributions.Categorical(logits=logits)
            ratio = torch.exp(dist.log_prob(a_all[idx]) - lp_all[idx])
            adv = adv_all[idx]
            loss_pi = -torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv).mean()
            loss_v = ((v - ret_all[idx]) ** 2).mean()
            ent = dist.entropy().mean()
            loss = loss_pi + value_coef * loss_v - entropy_coef * ent
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
            optimizer.step()
            info = dict(loss_pi=float(loss_pi), loss_v=float(loss_v), entropy=float(ent))
    return info


def gae(rewards: List[float], values: List[float], gamma: float = 0.99, lam: float = 0.95):
    adv = np.zeros(len(rewards))
    last = 0.0
    for t in reversed(range(len(rewards))):
        nv = values[t + 1] if t + 1 < len(values) else 0.0
        delta = rewards[t] + gamma * nv - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + np.asarray(values[:len(rewards)])
