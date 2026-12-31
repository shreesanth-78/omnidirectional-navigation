"""Watch a trained policy drive the robot, live in a window or saved as a GIF.

Needs the trained models of the release in runs/. The MuJoCo simulator also needs
scripts/fetch_go2.py once.

Examples:
  python scripts/simulate.py                                 walking Go2 in MuJoCo, best version
  python scripts/simulate.py --simulator 2d                  same task in the 2D simulator
  python scripts/simulate.py --version full --suite C2       another version, easier traffic
  python scripts/simulate.py --command 0.5 0 0               only walk, without navigation
  python scripts/simulate.py --save demo.gif --episodes 1    no window, write a GIF
"""

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def project_python(root, prefix):
    """Python of the project environment, or None if it is already in use or not installed."""
    python = root / "omni_nav" / "Scripts" / "python.exe"
    if not python.exists() or Path(prefix).resolve() == (root / "omni_nav").resolve():
        return None
    return python


# Another Python, such as the one of Anaconda, does not have the right packages. This has to
# happen before they are imported.
if __name__ == "__main__" and (python := project_python(ROOT, sys.prefix)):
    print("using the Python of the project environment omni_nav", flush=True)
    sys.exit(subprocess.call([str(python), *sys.argv]))

import numpy as np  # noqa: E402

sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from evaluate import SENSORS, load_run  # noqa: E402
from evaluate_all import ROWS, run_folder  # noqa: E402

from go2_nav.config import EnvCfg, apply_overrides  # noqa: E402
from go2_nav.curriculum import EVAL_SEED_START, SUITES  # noqa: E402
from go2_nav.physics import ASSETS, CONTROL_DT  # noqa: E402
from go2_nav.wrappers import make_env  # noqa: E402

# Row 8 uses the same policies as row 7.
VERSIONS = {name: row for row, (name, _, prediction) in ROWS.items() if prediction == "trained"}
ORANGE, GREEN, GREY = (0.96, 0.45, 0.19, 1.0), (0.0, 0.72, 0.58, 1.0), (0.55, 0.58, 0.62, 1.0)
LIGHT = (0.7, 0.74, 0.8, 1.0)
RESULTS = {"success": "goal reached", "collision": "collision", "timeout": "out of time"}


class WindowClosed(Exception):
    pass


def open_viewer(model, data):
    """Open the MuJoCo window. Returns the window and a function that closes it.

    MuJoCo destroys its window as soon as the user closes it, even while this program is
    still drawing, which can crash. Here the window waits until the drawing has stopped.
    """
    import mujoco.viewer

    simulate = mujoco.viewer._Simulate
    destroy, stopped, destroyed = simulate.destroy, threading.Event(), threading.Event()

    def destroy_later(window):
        stopped.wait()
        destroy(window)
        destroyed.set()

    simulate.destroy = destroy_later
    viewer = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)

    def close():
        viewer.close()
        stopped.set()
        destroyed.wait(5.0)
        simulate.destroy = destroy

    return viewer, close


class MujocoView:
    """Shows the walking robot, the obstacles, their predicted positions, goal and walls."""

    def __init__(self, robot, save=None, speed=1.0):
        import mujoco

        self.mj, self.robot, self.speed, self.images = mujoco, robot, speed, []
        self.base = self.env = None
        self.text = ""
        model = robot.model
        model.vis.headlight.ambient[:] = 0.45
        model.vis.headlight.diffuse[:] = 0.35
        model.light_type[:] = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        model.light_diffuse[:] = 0.4
        self.viewer = self.renderer = None
        if save:
            self.renderer = mujoco.Renderer(model, 340, 480)
            self.camera = mujoco.MjvCamera()
        else:
            self.viewer, self.close_viewer = open_viewer(model, robot.data)
            self.camera = self.viewer.cam
        self.camera.distance, self.camera.elevation, self.camera.azimuth = 6.0, -35.0, 90.0
        self.steps, self.next_frame = 0, time.perf_counter()
        robot.on_control = self.draw

    def start(self, env):
        """Look along the way to the goal at the beginning of an episode."""
        self.env, self.base = env, env.unwrapped
        way = self.base.goal - self.base.pos
        self.camera.azimuth = float(np.rad2deg(np.arctan2(way[1], way[0])))
        self.camera.lookat[:] = [*self.base.pos, 0.2]
        self.next_frame = time.perf_counter()

    def add(self, scene, kind, pos, size, color):
        if scene.ngeom >= scene.maxgeom:
            return
        self.mj.mjv_initGeom(
            scene.geoms[scene.ngeom], kind, np.array(size, dtype=float), np.array(pos, dtype=float),
            np.eye(3).ravel(), np.array(color, dtype=np.float32),
        )
        scene.ngeom += 1

    def add_world(self, scene):
        cylinder, box = self.mj.mjtGeom.mjGEOM_CYLINDER, self.mj.mjtGeom.mjGEOM_BOX
        for line in range(-6, 7):  # A grid of 1 m makes the motion visible.
            self.add(scene, box, [line, 0, 0.001], [0.01, 6, 0.001], LIGHT)
            self.add(scene, box, [0, line, 0.001], [6, 0.01, 0.001], LIGHT)
        if self.base is None:
            return
        half = self.base.cfg.half_size
        for sign in (-1, 1):
            self.add(scene, box, [sign * half, 0, 0.1], [0.03, half, 0.1], GREY)
            self.add(scene, box, [0, sign * half, 0.1], [half, 0.03, 0.1], GREY)
        self.add(scene, cylinder, [*self.base.goal, 0.005], [self.base.cfg.goal_radius, 0.005, 0], GREEN)
        for pos, radius in zip(self.base.obstacles.pos, self.base.obstacles.radius):
            self.add(scene, cylinder, [*pos, 0.45], [radius, 0.45, 0], ORANGE)
        if hasattr(self.env, "predicted"):
            for pos, radius in zip(self.env.predicted[-1], self.env.tracker.radius):
                self.add(scene, cylinder, [*pos, 0.004], [max(radius, 0.05), 0.004, 0], (*ORANGE[:3], 0.35))

    def draw(self):
        """Called 50 times per second of simulated time."""
        self.steps += 1
        self.camera.lookat[:2] += 0.04 * (self.robot.pos - self.camera.lookat[:2])
        if self.renderer:
            if self.steps % 5 == 0:
                self.renderer.update_scene(self.robot.data, self.camera)
                self.add_world(self.renderer.scene)
                self.images.append(self.renderer.render().copy())
            return
        if not self.viewer.is_running():
            raise WindowClosed
        with self.viewer.lock():
            self.viewer.user_scn.ngeom = 0
            self.add_world(self.viewer.user_scn)
        self.viewer.set_texts(
            (self.mj.mjtFontScale.mjFONTSCALE_150, self.mj.mjtGridPos.mjGRID_TOPLEFT, self.text, "")
        )
        self.viewer.sync()
        self.next_frame = max(self.next_frame + CONTROL_DT / self.speed, time.perf_counter() - 0.1)
        time.sleep(max(0.0, self.next_frame - time.perf_counter()))

    def pause(self, seconds):
        """Keep the last picture for a moment."""
        if self.renderer:
            self.images += self.images[-1:] * round(10 * seconds)
            return
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            if not self.viewer.is_running():
                raise WindowClosed
            self.viewer.sync()
            time.sleep(0.02)

    def close(self):
        self.robot.on_control = None
        if self.viewer:
            self.close_viewer()


class PlotView:
    """Top view of the 2D simulator."""

    def __init__(self, save=None, speed=1.0):
        import make_figures
        import matplotlib.pyplot as plt

        if not save:
            plt.switch_backend("TkAgg")
        self.plt, self.figures = plt, make_figures
        self.save, self.speed, self.images, self.text = save, speed, [], ""
        self.fig, self.ax = plt.subplots(figsize=(6, 6.5), dpi=80 if save else 100)
        if not save:
            plt.show(block=False)

    def start(self, env):
        self.env, self.frames = env, []

    def draw(self):
        began = time.perf_counter()
        base, predicts = self.env.unwrapped, hasattr(self.env, "predicted")
        self.frames.append(dict(
            pos=base.pos.copy(), yaw=base.yaw, obstacles=base.obstacles.pos.copy(),
            predicted=self.env.predicted.copy() if predicts else np.empty((3, 0, 2)),
            track_radius=self.env.tracker.radius.copy() if predicts else np.empty(0),
        ))
        self.ax.clear()
        self.figures.setup_arena(self.ax, base)
        self.figures.draw_scene(self.ax, base, self.frames, len(self.frames) - 1)
        self.figures.scene_legend(self.ax)
        self.ax.set_title(self.text, loc="left", fontsize=10)
        if self.save:
            self.fig.canvas.draw()
            self.images.append(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy())
            return
        if not self.plt.fignum_exists(self.fig.number):
            raise WindowClosed
        self.plt.pause(max(0.001, base.cfg.dt / self.speed - (time.perf_counter() - began)))

    def pause(self, seconds):
        if self.save:
            self.images += self.images[-1:] * round(10 * seconds)
        else:
            self.plt.pause(seconds)

    def close(self):
        self.plt.close(self.fig)


def drive(model, env, view, seeds, title):
    """Run the episodes, show them and return their results."""
    walking, results = isinstance(view, MujocoView), []
    for number, seed in enumerate(seeds, 1):
        if walking:  # The robot stands up first, which is not part of the episode.
            env.unwrapped.robot.on_control = None
        obs, _ = env.reset(seed=seed)
        view.start(env)
        if walking:
            env.unwrapped.robot.on_control = view.draw
        memory, first, done, steps = None, np.ones(1, dtype=bool), False, 0
        while not done:
            view.text = f"{title}, episode {number} of {len(seeds)}, {steps * env.unwrapped.cfg.dt:.1f} s"
            if not walking:
                view.draw()
            action, memory = model.predict(obs, state=memory, episode_start=first, deterministic=True)
            first = np.zeros(1, dtype=bool)
            obs, _, terminated, truncated, info = env.step(action)
            done, steps = terminated or truncated, steps + 1
        result = next(text for key, text in RESULTS.items() if info["episode_metrics"][key])
        view.text = f"{title}, episode {number}: {result} after {steps * env.unwrapped.cfg.dt:.1f} s"
        view.draw()
        print(f"episode {seed - EVAL_SEED_START}: {result} after {steps * env.unwrapped.cfg.dt:.1f} s", flush=True)
        results.append(result)
        view.pause(1.5)
    return results


def write_gif(path, images):
    from PIL import Image

    frames = [Image.fromarray(image).quantize(64) for image in images]
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0)
    print(f"saved {path}")


def main(arguments=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--simulator", choices=("mujoco", "2d"), default="mujoco")
    parser.add_argument("--version", choices=VERSIONS, default="pshield", help="which trained version")
    parser.add_argument("--train-seed", type=int, choices=range(5), default=0)
    parser.add_argument("--run", type=Path, help="folder of your own training run instead of --version")
    parser.add_argument("--suite", choices=SUITES, default="C4", help="kind of traffic")
    parser.add_argument("--sensors", choices=SENSORS, default="nominal", help="noise, blind area or delay")
    parser.add_argument("--episode", type=int, default=0, help="number of the first test episode")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--speed", type=float, default=1.0, help="2 is twice as fast as real time")
    parser.add_argument("--command", nargs=3, type=float, metavar=("VX", "VY", "WZ"),
                        help="only walk with this speed for 10 s, in m/s and rad/s")
    parser.add_argument("--save", type=Path, help="write a GIF instead of opening a window")
    args = parser.parse_args(arguments)
    if args.speed <= 0 or args.episode < 0 or args.episodes < 1:
        parser.error("speed and episodes must be positive, episode must not be negative")
    if (args.simulator == "mujoco" or args.command) and not (ASSETS / "go2.xml").exists():
        parser.error("the robot model is missing, run: python scripts/fetch_go2.py")

    if args.command:
        from go2_nav.physics import WalkingGo2

        robot = WalkingGo2()
        view = MujocoView(robot, args.save, args.speed)
        view.text = "command vx {:g} m/s, vy {:g} m/s, wz {:g} rad/s".format(*args.command)
        env = None
    else:
        run = args.run or run_folder(ROOT / "runs", VERSIONS[args.version], args.train_seed)
        if not (run / "model.zip").exists():
            parser.error(f"no trained model in {run}, unpack go2-nav-models.zip from the release here")
        model, record = load_run(run)
        cfg = apply_overrides(apply_overrides(EnvCfg(), record["env"]), SENSORS[args.sensors])
        base = None
        if args.simulator == "mujoco":
            from go2_nav.envs.go2_nav_walking import Go2NavWalkingEnv as base
        env = make_env(record["mode"], cfg, SUITES[args.suite], record.get("frames", 1), base)
        if args.simulator == "mujoco":
            view = MujocoView(env.unwrapped.robot, args.save, args.speed)
        else:
            view = PlotView(args.save, args.speed)
    try:
        if args.command:
            speed = robot.walk(args.command, 10.0)
            print("mean speed: vx {:.2f} m/s, vy {:.2f} m/s, wz {:.2f} rad/s".format(*speed))
        else:
            seeds = range(EVAL_SEED_START + args.episode, EVAL_SEED_START + args.episode + args.episodes)
            results = drive(model, env, view, seeds, f"{run.name}, {args.suite}")
            print(f"{results.count('goal reached')} of {len(results)} episodes reached the goal")
        if args.save:
            write_gif(args.save, view.images)
    except WindowClosed:
        print("window closed")
    finally:
        view.close()


if __name__ == "__main__":
    main()
