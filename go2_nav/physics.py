"""A walking Go2 in MuJoCo that follows velocity commands.

A trained walking controller from the rl_sar project turns the command (vx, vy, wz) into
joint targets 50 times per second. PD control turns these into torques in every physics
step. scripts/fetch_go2.py downloads the robot model and the controllers.
"""

import math
import zipfile
from collections import deque
from pathlib import Path

import numpy as np
import yaml

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "go2"
WALKERS = ("robot_lab", "himloco")
# Joint order of the controller settings. The joint mapping of a controller refers to it.
JOINTS = [f"{leg}_{part}" for leg in ("FR", "FL", "RR", "RL") for part in ("hip", "thigh", "calf")]
CONTROL_DT = 0.02
SUBSTEPS = 8


def load_layers(path):
    """Weights and biases of an exported controller in the order of its layers.

    The files are TorchScript archives, which recent PyTorch versions cannot load. The
    numbers are read directly and no code from the archive is run.
    """
    with zipfile.ZipFile(path) as archive:
        count = sum(name.startswith("policy/data/") for name in archive.namelist())
        arrays = [
            np.frombuffer(archive.read(f"policy/data/{i}"), dtype="<f4") for i in range(count)
        ]
    return [(w.reshape(len(b), -1), b) for w, b in zip(arrays[::2], arrays[1::2])]


def forward(layers, x):
    """Fully connected network with ELU between the layers."""
    for i, (weight, bias) in enumerate(layers):
        x = weight @ x + bias
        if i < len(layers) - 1:
            x = np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))
    return x


def build_model():
    """The Go2 on a flat floor. The foot friction of the robot model applies."""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(ASSETS / "go2.xml"))
    spec.option.timestep = CONTROL_DT / SUBSTEPS
    spec.worldbody.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.85, 0.87, 0.9, 1]
    )
    spec.worldbody.add_light(pos=[0, 0, 8], dir=[0, 0, -1])
    return spec


class WalkingGo2:
    """Physics simulation of the robot and its walking controller."""

    def __init__(self, walker="robot_lab", joint_damping=None, spec=None):
        import mujoco

        self.mj = mujoco
        folder = ASSETS / "walkers" / walker
        cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))[f"go2/{walker}"]
        layers = load_layers(folder / cfg["model_name"])
        # The second network of himloco estimates the velocity and a latent state.
        self.actor, self.estimator = layers[:4], layers[4:]
        self.model = (spec or build_model()).compile()
        if joint_damping is not None:
            self.model.dof_damping[6:] = joint_damping
        self.data = mujoco.MjData(self.model)
        order = [JOINTS[i] for i in cfg["joint_mapping"]]
        joints = [self.model.joint(f"{name}_joint") for name in order]
        self.q_index = np.array([j.qposadr[0] for j in joints])
        self.v_index = np.array([j.dofadr[0] for j in joints])
        self.motors = np.array([self.model.actuator(name).id for name in order])
        self.base = self.model.body("base").id
        self.kp, self.kd, self.limit, self.scale, self.default, self.command_scale = (
            np.array(cfg[key], dtype=float)
            for key in ("rl_kp", "rl_kd", "torque_limits", "action_scale", "default_dof_pos",
                        "commands_scale")
        )
        self.scales = {k: cfg[f"{k}_scale"] for k in ("ang_vel", "dof_pos", "dof_vel")}
        self.parts = cfg["observations"]
        self.frames = len(cfg["observations_history"]) or 1
        # Called after every control step, for example to draw the robot.
        self.on_control = None
        self.reset([0.0, 0.0], 0.0)

    def reset(self, pos, yaw, settle=1.0):
        """Place the robot and let it stand for a moment."""
        self.mj.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = [*pos, 0.33]
        self.data.qpos[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        self.data.qpos[self.q_index] = self.default
        self.action = np.zeros(12)
        self.history = deque(maxlen=self.frames)
        self.mj.mj_forward(self.model, self.data)
        self.walk(np.zeros(3), settle)
        # Standing up moves the robot a little, so put it back to the requested pose.
        turn = yaw - self.yaw
        half = np.array([math.cos(turn / 2), 0.0, 0.0, math.sin(turn / 2)])
        quat = np.zeros(4)
        self.mj.mju_mulQuat(quat, half, self.data.qpos[3:7])
        c, s = math.cos(turn), math.sin(turn)
        self.data.qvel[:2] = np.array([[c, -s], [s, c]]) @ self.data.qvel[:2]
        self.data.qpos[3:7] = quat
        self.data.qpos[:2] = pos
        self.mj.mj_forward(self.model, self.data)

    @property
    def pos(self):
        return self.data.qpos[:2].copy()

    @property
    def yaw(self):
        w, x, y, z = self.data.qpos[3:7]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    @property
    def velocity(self):
        """Velocity (vx, vy, wz) in the heading frame."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        vx, vy = self.data.qvel[:2]
        rotation = self.data.xmat[self.base].reshape(3, 3)
        return np.array([c * vx + s * vy, -s * vx + c * vy, (rotation @ self.data.qvel[3:6])[2]])

    @property
    def fallen(self):
        """Whether the body is tilted by more than 60 degrees or close to the floor."""
        upright = self.data.xmat[self.base][8]
        return bool(upright < 0.5 or self.data.qpos[2] < 0.15)

    def _observe(self, command):
        rotation = self.data.xmat[self.base].reshape(3, 3)
        parts = {
            "ang_vel": self.data.qvel[3:6] * self.scales["ang_vel"],
            "gravity_vec": -rotation[2],
            "commands": command * self.command_scale,
            "dof_pos": (self.data.qpos[self.q_index] - self.default) * self.scales["dof_pos"],
            "dof_vel": self.data.qvel[self.v_index] * self.scales["dof_vel"],
            "actions": self.action,
        }
        frame = np.concatenate([parts[name] for name in self.parts])
        # The latest frame comes first. The first frame fills the whole history.
        self.history.appendleft(frame)
        while len(self.history) < self.frames:
            self.history.append(frame)
        return np.clip(np.concatenate(self.history), -100.0, 100.0)

    def _act(self, obs):
        if self.estimator:
            estimate = forward(self.estimator, obs)
            latent = estimate[3:] / max(np.linalg.norm(estimate[3:]), 1e-12)
            obs = np.concatenate([obs[: len(obs) // self.frames], estimate[:3], latent])
        return forward(self.actor, obs)

    def walk(self, command, seconds):
        """Follow a command for some time and return the mean velocity."""
        steps = round(seconds / CONTROL_DT)
        total = np.zeros(3)
        for _ in range(steps):
            self.action = self._act(self._observe(np.asarray(command, dtype=float)))
            target = self.default + self.scale * self.action
            for _ in range(SUBSTEPS):
                torque = self.kp * (target - self.data.qpos[self.q_index])
                torque -= self.kd * self.data.qvel[self.v_index]
                self.data.ctrl[self.motors] = np.clip(torque, -self.limit, self.limit)
                self.mj.mj_step(self.model, self.data)
            total += self.velocity
            if self.on_control:
                self.on_control()
        return total / max(steps, 1)
