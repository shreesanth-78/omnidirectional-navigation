"""Omnidirectional navigation for the Unitree Go2."""

from gymnasium.envs.registration import register

register(id="Go2Nav2D-v0", entry_point="go2_nav.envs:Go2Nav2DEnv")
