"""Reward terms and potential-based shaping."""

import numpy as np


def potential(dist, cfg):
    return -cfg.k_phi * dist


def reward_terms(cfg, dist_prev, dist, clearance, action, prev_action, success, collision, timeout,
                 trimmed=0.0):
    """Return every reward term separately. The reward is their sum."""
    next_potential = potential(dist, cfg)
    if cfg.zero_terminal_potential and (success or collision):
        next_potential = 0.0
    shortfall = max(0.0, (cfg.d_safe - clearance) / cfg.d_safe)
    return {
        "goal": cfg.r_goal * float(success),
        "collision": cfg.r_col * float(collision),
        "timeout": cfg.r_timeout * float(timeout),
        "shaping": float(cfg.gamma * next_potential - potential(dist_prev, cfg)),
        "clearance": -cfg.k_clear * float(shortfall) ** 2,
        "smoothness": -cfg.lam_smooth * float(np.linalg.norm(action - prev_action)),
        "step": cfg.r_step,
        "shield": -cfg.lam_shield * trimmed,
    }
