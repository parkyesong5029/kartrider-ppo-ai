"""PyTorch Actor-Critic network (MLP + optional Frame Stacking or LSTM) with obs normalization."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Categorical


def _layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class RunningObsNormalizer:
    """Welford running mean/variance normalizer for 1D float32 observations."""

    def __init__(self, dim: int, clip: float = 5.0, eps: float = 1e-6) -> None:
        self.dim = dim
        self.clip = clip
        self.eps = eps
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4

    def update(self, batch: np.ndarray) -> None:
        x = np.asarray(batch, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        std = np.sqrt(self.var + self.eps)
        out = (x - self.mean) / std
        return np.clip(out, -self.clip, self.clip).astype(np.float32, copy=False)

    def state_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "clip": self.clip,
            "eps": self.eps,
            "mean": self.mean.tolist(),
            "var": self.var.tolist(),
            "count": float(self.count),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.dim = int(state["dim"])
        self.clip = float(state.get("clip", 5.0))
        self.eps = float(state.get("eps", 1e-6))
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])


class FrameStacker:
    """Vectorized frame stacker for [N, obs_dim] observations."""

    def __init__(self, num_envs: int, obs_dim: int, stack_size: int = 1) -> None:
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.stack_size = max(1, int(stack_size))
        self.buf = np.zeros((num_envs, self.stack_size, obs_dim), dtype=np.float32)

    @property
    def out_dim(self) -> int:
        return self.obs_dim * self.stack_size

    def reset_all(self, obs: np.ndarray) -> np.ndarray:
        self.buf[:] = obs[:, None, :]
        return self.get()

    def reset_mask(self, obs: np.ndarray, done_mask: np.ndarray) -> np.ndarray:
        idx = np.flatnonzero(done_mask)
        if len(idx) > 0:
            self.buf[idx] = obs[idx, None, :]
        return self.get()

    def push(self, obs: np.ndarray) -> np.ndarray:
        if self.stack_size == 1:
            self.buf[:, 0, :] = obs
        else:
            self.buf[:, :-1, :] = self.buf[:, 1:, :]
            self.buf[:, -1, :] = obs
        return self.get()

    def get(self) -> np.ndarray:
        return self.buf.reshape(self.num_envs, self.out_dim).copy()


class KartActorCritic(nn.Module):
    """Separate Actor & Critic MLP (or shared+LSTM) supporting Discrete, MultiDiscrete, and MultiBinary."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        action_mode: str = "discrete",
        hidden_dim: int = 256,
        use_lstm: bool = False,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.action_mode = action_mode
        self.hidden_dim = hidden_dim
        self.use_lstm = use_lstm

        if use_lstm:
            self.encoder = nn.Sequential(
                _layer_init(nn.Linear(obs_dim, hidden_dim)),
                nn.Tanh(),
                _layer_init(nn.Linear(hidden_dim, hidden_dim)),
                nn.Tanh(),
            )
            self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=False)
            for name, param in self.lstm.named_parameters():
                if "bias" in name:
                    nn.init.constant_(param, 0.0)
                elif "weight" in name:
                    nn.init.orthogonal_(param, 1.0)
            self.actor_head = nn.Sequential(
                _layer_init(nn.Linear(hidden_dim, hidden_dim // 2)),
                nn.Tanh(),
                _layer_init(nn.Linear(hidden_dim // 2, num_actions), std=0.01),
            )
            self.critic_head = nn.Sequential(
                _layer_init(nn.Linear(hidden_dim, hidden_dim // 2)),
                nn.Tanh(),
                _layer_init(nn.Linear(hidden_dim // 2, 1), std=1.0),
            )
            self.actor_net = None
            self.critic_net = None
        else:
            # Separate Actor & Critic MLPs prevent large critic value gradients from perturbing steering/drift logits
            self.encoder = None
            self.lstm = None
            self.actor_net = nn.Sequential(
                _layer_init(nn.Linear(obs_dim, hidden_dim)),
                nn.Tanh(),
                _layer_init(nn.Linear(hidden_dim, hidden_dim)),
                nn.Tanh(),
                _layer_init(nn.Linear(hidden_dim, num_actions), std=0.01),
            )
            self.critic_net = nn.Sequential(
                _layer_init(nn.Linear(obs_dim, hidden_dim)),
                nn.Tanh(),
                _layer_init(nn.Linear(hidden_dim, hidden_dim)),
                nn.Tanh(),
                _layer_init(nn.Linear(hidden_dim, 1), std=1.0),
            )
            self.actor_head = None
            self.critic_head = None

            # Smart KartRider output bias init for MultiDiscrete([steer(3), accel(3), drift(2), boost(2), exceed(2)]):
            # Start mostly holding Up while actively exploring steering, drift (~18%), boost (~27%), exceed (~18%).
            if action_mode == "multidiscrete" and num_actions == 12:
                with torch.no_grad():
                    self.actor_net[-1].bias.copy_(
                        torch.tensor(
                            [0.0, 0.0, 0.0, 1.5, 0.0, -0.8, 0.75, -0.75, 0.5, -0.5, 0.75, -0.75],
                            dtype=torch.float32,
                        )
                    )

    def init_lstm_state(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not self.use_lstm:
            return None
        h = torch.zeros(1, batch_size, self.hidden_dim, device=device)
        c = torch.zeros(1, batch_size, self.hidden_dim, device=device)
        return (h, c)

    def _encode_lstm(
        self,
        x: torch.Tensor,
        lstm_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        done: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        assert self.encoder is not None and self.lstm is not None and lstm_state is not None
        feat = self.encoder(x)
        batch_size = lstm_state[0].shape[1]
        if feat.shape[0] == batch_size:
            if done is not None:
                mask = (1.0 - done).view(1, batch_size, 1)
                lstm_state = (lstm_state[0] * mask, lstm_state[1] * mask)
            out, new_state = self.lstm(feat.unsqueeze(0), lstm_state)
            return out.squeeze(0), new_state

        seq_len = feat.shape[0] // batch_size
        feat_seq = feat.view(seq_len, batch_size, self.hidden_dim)
        done_seq = done.view(seq_len, batch_size) if done is not None else None
        outputs = []
        h, c = lstm_state
        for t in range(seq_len):
            if done_seq is not None:
                mask = (1.0 - done_seq[t]).view(1, batch_size, 1)
                h, c = h * mask, c * mask
            step_out, (h, c) = self.lstm(feat_seq[t : t + 1], (h, c))
            outputs.append(step_out)
        out = torch.cat(outputs, dim=0).reshape(seq_len * batch_size, self.hidden_dim)
        return out, (h, c)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Stateless forward (also used for ONNX export when use_lstm=False)."""
        assert self.actor_net is not None and self.critic_net is not None
        return self.actor_net(x), self.critic_net(x).squeeze(-1)

    def get_value(
        self,
        x: torch.Tensor,
        lstm_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        done: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_lstm:
            feat, _ = self._encode_lstm(x, lstm_state, done)
            assert self.critic_head is not None
            return self.critic_head(feat).squeeze(-1)
        assert self.critic_net is not None
        return self.critic_net(x).squeeze(-1)

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: torch.Tensor | None = None,
        lstm_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        done: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        if self.use_lstm:
            feat, new_state = self._encode_lstm(x, lstm_state, done)
            assert self.actor_head is not None and self.critic_head is not None
            logits = self.actor_head(feat)
            value = self.critic_head(feat).squeeze(-1)
        else:
            assert self.actor_net is not None and self.critic_net is not None
            logits = self.actor_net(x)
            value = self.critic_net(x).squeeze(-1)
            new_state = None

        if self.action_mode == "discrete":
            dist = Categorical(logits=logits, validate_args=False)
            if action is None:
                action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()
        elif self.action_mode == "multidiscrete":
            # Fast zero-sync Gumbel-max sampling for rollouts, validate_args=False Categorical for updates
            splits = torch.split(logits, [3, 3, 2, 2, 2], dim=-1)
            if action is None:
                acts = []
                log_prob = torch.zeros(logits.shape[0], dtype=logits.dtype, device=logits.device)
                entropy = torch.zeros(logits.shape[0], dtype=logits.dtype, device=logits.device)
                for s in splits:
                    lp = torch.log_softmax(s, dim=-1)
                    if deterministic:
                        c = torch.argmax(s, dim=-1)
                    else:
                        gumbel = -torch.empty_like(lp).exponential_().log()
                        c = torch.argmax(lp + gumbel, dim=-1)
                    acts.append(c)
                    log_prob = log_prob + lp.gather(-1, c.unsqueeze(-1)).squeeze(-1)
                action = torch.stack(acts, dim=-1)
            else:
                dists = [Categorical(logits=s, validate_args=False) for s in splits]
                log_prob = sum(d.log_prob(action[..., i]) for i, d in enumerate(dists))
                entropy = sum(d.entropy() for d in dists)
        else:
            dist = Bernoulli(logits=logits, validate_args=False)
            if action is None:
                action = (logits > 0.0).float() if deterministic else dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)

        return action, log_prob, entropy, value, new_state
