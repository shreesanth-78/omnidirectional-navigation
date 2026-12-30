"""The navigation task with a walking Go2 in MuJoCo instead of the 2D motion model."""

from ..physics import WalkingGo2
from .go2_nav_2d import Go2Nav2DEnv


class Go2NavWalkingEnv(Go2Nav2DEnv):
    """Obstacles, sensors, shield and end of an episode are those of the 2D environment.

    Only the motion differs: the walking controller follows the command on simulated legs.
    Obstacles are not solid in the physics simulation. A collision is a contact of the
    robot circle with an obstacle or a wall, as in 2D, or a fall. The observed velocity is
    the mean over the last step.
    """

    def __init__(self, cfg=None, stage=None, joint_damping=None):
        super().__init__(cfg, stage)
        self.robot = WalkingGo2(joint_damping=joint_damping)

    def _start_episode(self):
        super()._start_episode()
        self.robot.reset(self.pos, self.yaw)

    def _move(self):
        self.vel = self.robot.walk(self.cmd, self.cfg.dt)
        self.pos, self.yaw = self.robot.pos, self.robot.yaw

    def _fallen(self):
        return self.robot.fallen
