"""
Sentence-level scheduler networks for TPM-DPO.

Exploitation + exploration architecture for adaptive per-sample beta prediction.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExploitationNetwork(nn.Module):
    """
    f^s: Predict reward from encoded representation.

    MLP with residual connections.
    Returns both prediction and hidden states for exploration network.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 512, num_layers: int = 4):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        self.layers.append(nn.Linear(hidden_dim, 1))
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [batch, input_dim] encoded arm context
        Returns:
            output: [batch] predicted reward
            h: [batch, hidden_dim * (num_layers-2)] hidden states for f^s'
        """
        hidden_states = []
        x = self.relu(self.layers[0](x))

        for layer in self.layers[1:-1]:
            identity = x
            x = self.relu(layer(x))
            hidden_states.append(x)
            x = x + identity  # residual connection
            x = self.layer_norm(x)

        output = self.layers[-1](x)

        # Concatenate hidden states for exploration network
        h = torch.cat(hidden_states, dim=-1) if hidden_states else x

        return output.squeeze(-1), h


class ExplorationNetwork(nn.Module):
    """
    f^s': Predict uncertainty from exploitation hidden states.

    Learns the prediction error of f^s.
    High output = high uncertainty = explore more.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 512, num_layers: int = 4):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        self.layers.append(nn.Linear(hidden_dim, 1))
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.relu = nn.ReLU()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: [batch, input_dim] hidden states from f^s
        Returns:
            output: [batch] uncertainty estimate
        """
        x = self.relu(self.layers[0](h))

        for layer in self.layers[1:-1]:
            identity = x
            x = self.relu(layer(x))
            x = x + identity  # residual connection
            x = self.layer_norm(x)

        output = self.layers[-1](x)
        return output.squeeze(-1)


class SentenceScheduler(nn.Module):
    """
    Sentence-level scheduler with exploitation + exploration networks.

    score_i = f^s(x_i) + lambda * f^s'(h^s_i)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        num_layers: int = 4,
        lambda_explore: float = 0.1,
    ):
        super().__init__()
        self.lambda_explore = lambda_explore

        # Exploitation network
        self.f_exploit = ExploitationNetwork(input_dim, hidden_dim, num_layers)

        # Exploration network input dim = hidden_dim * (num_layers - 2)
        explore_input_dim = hidden_dim * max(1, num_layers - 2)
        self.f_explore = ExplorationNetwork(explore_input_dim, hidden_dim, num_layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [batch, input_dim] encoded features
        Returns:
            scores: [batch] final scores (exploitation + lambda*exploration)
            exploit_scores: [batch] f^s output
            h: [batch, hidden_dim] hidden states (for training f^s')
        """
        x = x.float()
        
        exploit_scores, h = self.f_exploit(x)
        explore_scores = self.f_explore(h)

        scores = exploit_scores + self.lambda_explore * explore_scores

        return scores, exploit_scores, h

    def get_explore_scores(self, h: torch.Tensor) -> torch.Tensor:
        """Get exploration scores from cached hidden states."""
        return self.f_explore(h)


def compute_sample_reward(
    margin: torch.Tensor, logp: torch.Tensor, reward: torch.Tensor
) -> torch.Tensor:
    """
    Compute sample-level reward (NO batch-level).

    Matches paper Eq. (reward): r_i = sigmoid(2*m_i + 0.5*(1 - p_i))
    when reward proxy = margin (so margin + reward = 2*margin).

    Args:
        margin: [batch] advantage margin (z_theta - gamma)(x, y^w, y^l)
        logp: [batch] confidence p_i = sigmoid(log pi(y^w|x)/tau), tau=10, in [0,1].
        reward: [batch] reward proxy, typically same as margin

    Returns:
        rewards: [batch] sample-level rewards in [0, 1]
    """
    margin = margin.float()
    logp = logp.float()
    reward = reward.float()
    # r_i = sigmoid(2*m_i + 0.5*(1 - p_i)) when reward = margin
    raw = margin + 0.5 * (1 - logp) + reward

    # Normalize to [0, 1]
    rewards = torch.sigmoid(raw)

    return rewards


def scores_to_beta(
    scores: torch.Tensor,
    beta_min: float,
    beta_max: float,
    method: str = "sigmoid",
) -> torch.Tensor:
    """
    Convert scheduler scores to per-sentence beta.

    Args:
        scores: [batch] raw scheduler scores
        beta_min: minimum beta (e.g., beta/(1+epsilon))
        beta_max: maximum beta (e.g., beta/(1-epsilon))
        method: "sigmoid" (independent) or "softmax" (relative)

    Returns:
        beta: [batch] per-sentence beta values
    """
    scores = scores.float()
    
    if method == "sigmoid":
        # Independent per-sample (recommended)
        weights = torch.sigmoid(scores)
        beta = beta_min + weights * (beta_max - beta_min)
    elif method == "softmax":
        # Relative within batch
        weights = F.softmax(scores, dim=0)
        beta = beta_min + weights * len(scores) * (beta_max - beta_min)
        beta = torch.clamp(beta, beta_min, beta_max)
    else:
        raise ValueError(f"Unknown method: {method}")

    return beta


def train_scheduler_step(
    scheduler: SentenceScheduler,
    optimizer: torch.optim.Optimizer,
    features: torch.Tensor,
    rewards: torch.Tensor,
    cached_exploit_scores: torch.Tensor,
) -> dict:
    """
    One training step for the scheduler (delayed supervision).

    Args:
        scheduler: SentenceScheduler instance
        optimizer: optimizer for scheduler
        features: [batch, dim] cached features from previous round
        rewards: [batch] cached rewards from previous round
        cached_exploit_scores: [batch] f^s outputs from previous round

    Returns:
        dict with loss values
    """
    optimizer.zero_grad()

    features = features.float()
    rewards = rewards.float()
    cached_exploit_scores = cached_exploit_scores.float()

    # Forward
    scores, exploit_scores, h = scheduler(features)

    # Loss for f^s: MSE(f^s(x), reward)
    loss_exploit = F.mse_loss(exploit_scores, rewards)

    # Loss for f^s': MSE(f^s'(h), reward - f^s(x))
    # Use CACHED exploit scores, not current (delayed)
    explore_target = rewards - cached_exploit_scores
    explore_scores = scheduler.get_explore_scores(h)
    loss_explore = F.mse_loss(explore_scores, explore_target)

    # Total loss
    loss = loss_exploit + loss_explore
    loss.backward()
    optimizer.step()

    return {
        "loss_exploit": loss_exploit.item(),
        "loss_explore": loss_explore.item(),
        "loss_total": loss.item(),
    }
