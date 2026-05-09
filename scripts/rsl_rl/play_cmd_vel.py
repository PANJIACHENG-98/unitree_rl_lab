#!/usr/bin/env python3

import argparse
import os
import time
from importlib.metadata import version

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

TASK = "Unitree-G1-29dof-Velocity"

# -----------------------------------------------------------------------------
# argparse
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Play Unitree RL policy with ROS2 Bridge /cmd_vel input.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--use_pretrained_checkpoint", action="store_true", help="Use the pre-trained checkpoint.")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")

# cmd_vel / ROS2 bridge options
parser.add_argument("--cmd_topic", type=str, default="/cmd_vel", help="ROS2 Twist topic name.")
parser.add_argument("--timeout", type=float, default=0.5, help="cmd_vel timeout in seconds.")
parser.add_argument("--lin_x_scale", type=float, default=1.0, help="Scale factor for linear.x.")
parser.add_argument("--lin_y_scale", type=float, default=1.0, help="Scale factor for linear.y.")
parser.add_argument("--ang_z_scale", type=float, default=1.0, help="Scale factor for angular.z.")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)

args_cli = parser.parse_args()

if args_cli.video:
    args_cli.enable_cameras = True

# -----------------------------------------------------------------------------
# launch omniverse app
# -----------------------------------------------------------------------------
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -----------------------------------------------------------------------------
# everything after app launch
# -----------------------------------------------------------------------------
import gymnasium as gym
import torch
import omni.graph.core as og
import omni.kit.app

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg

from rsl_rl.runners import OnPolicyRunner


def enable_ros2_bridge():
    """Enable the new ROS2 bridge extension."""
    ext_mgr = omni.kit.app.get_app().get_extension_manager()
    try:
        ext_mgr.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
    except Exception:
        pass


def build_cmd_vel_graph(topic_name: str):
    """
    Create/reuse:
      OnPlaybackTick -> ROS2SubscribeTwist
      ROS2Context -> ROS2SubscribeTwist.context
    """
    keys = og.Controller.Keys
    ros2_prefix = "isaacsim.ros2.bridge"
    graph_path = "/World/CmdVelGraph_G1"

    try:
        graph = og.get_graph_by_path(graph_path)
        if graph is not None:
            print(f"[INFO] Reusing existing graph: {graph_path}")
            return graph_path, ros2_prefix
    except Exception:
        pass

    og.Controller.edit(
        {
            "graph_path": graph_path,
            "evaluator_name": "execution",
        },
        {
            keys.CREATE_NODES: [
                ("tick", "omni.graph.action.OnPlaybackTick"),
                ("context", f"{ros2_prefix}.ROS2Context"),
                ("sub_twist", f"{ros2_prefix}.ROS2SubscribeTwist"),
            ],
            keys.SET_VALUES: [
                ("sub_twist.inputs:topicName", topic_name),
                ("sub_twist.inputs:queueSize", 10),
                ("context.inputs:useDomainIDEnvVar", True),
            ],
            keys.CONNECT: [
                ("tick.outputs:tick", "sub_twist.inputs:execIn"),
                ("context.outputs:context", "sub_twist.inputs:context"),
            ],
        },
    )

    print(f"[INFO] Built ROS2 graph: {graph_path}")
    return graph_path, ros2_prefix


def get_graph_output_vec3(attr_path: str):
    """Read vec3 output attribute from OmniGraph."""
    try:
        attr = og.Controller.attribute(attr_path)
        if attr is None or not attr.is_valid():
            return (0.0, 0.0, 0.0)
        value = attr.get()
        if value is None:
            return (0.0, 0.0, 0.0)
        return (float(value[0]), float(value[1]), float(value[2]))
    except Exception:
        return (0.0, 0.0, 0.0)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def main():
    enable_ros2_bridge()
    graph_path, ros2_prefix = build_cmd_vel_graph(args_cli.cmd_topic)

    # parse configuration exactly like repo play.py
    env_cfg = parse_env_cfg(
        TASK,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(TASK, args_cli)

    # play mode override
    env_cfg.scene.num_envs = 1
    env_cfg.curriculum = None
    env_cfg.episode_length_s = 1.0e6

    # command limits
    cmd_limit = env_cfg.commands.base_velocity.limit_ranges
    lin_x_min, lin_x_max = cmd_limit.lin_vel_x
    lin_y_min, lin_y_max = cmd_limit.lin_vel_y
    ang_z_min, ang_z_max = cmd_limit.ang_vel_z

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")

    # resolve checkpoint like repo play.py
    if args_cli.use_pretrained_checkpoint:
        from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

        resume_path = get_published_pretrained_checkpoint("rsl_rl", TASK)
        if not resume_path:
            raise RuntimeError("No pre-trained checkpoint is available for this task.")
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # create environment
    env = gym.make(TASK, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent if required
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # video wrapper
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play_cmd_vel"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during play.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)

    # inference policy
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # get initial observations
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = env.get_observations()
    else:
        obs = env.get_observations()

    dt = env.unwrapped.step_dt

    # 依据当前日志中的 observation manager:
    # base_ang_vel(15) + projected_gravity(15) + velocity_commands(15) + ...
    CMD_SLICE = slice(30, 45)

    lin_attr_path = f"{graph_path}/sub_twist.outputs:linearVelocity"
    ang_attr_path = f"{graph_path}/sub_twist.outputs:angularVelocity"

    last_nonzero_stamp = 0.0
    timestep = 0

    print(f"[INFO] Fixed task: {TASK}")
    print(f"[INFO] ROS2 graph prefix: {ros2_prefix}")
    print(f"[INFO] Subscribed topic: {args_cli.cmd_topic}")
    print(f"[INFO] Linear attr:  {lin_attr_path}")
    print(f"[INFO] Angular attr: {ang_attr_path}")
    print(f"[INFO] Command slice: {CMD_SLICE}")
    print(
        f"[INFO] Command limits: "
        f"x=({lin_x_min}, {lin_x_max}), "
        f"y=({lin_y_min}, {lin_y_max}), "
        f"wz=({ang_z_min}, {ang_z_max})"
    )

    while simulation_app.is_running():
        start_time = time.time()

        # Read Twist from ROS2 Bridge graph
        lin = get_graph_output_vec3(lin_attr_path)
        ang = get_graph_output_vec3(ang_attr_path)

        raw_vx = lin[0] * args_cli.lin_x_scale
        raw_vy = lin[1] * args_cli.lin_y_scale
        raw_wz = ang[2] * args_cli.ang_z_scale

        # update timestamp only when non-zero command appears
        if abs(raw_vx) > 1e-6 or abs(raw_vy) > 1e-6 or abs(raw_wz) > 1e-6:
            last_nonzero_stamp = time.time()

        if time.time() - last_nonzero_stamp > args_cli.timeout:
            vx, vy, wz = 0.0, 0.0, 0.0
        else:
            vx = clamp(raw_vx, lin_x_min, lin_x_max)
            vy = clamp(raw_vy, lin_y_min, lin_y_max)
            wz = clamp(raw_wz, ang_z_min, ang_z_max)

        cmd_tensor = torch.tensor([[vx, vy, wz] * 5], dtype=obs.dtype, device=env.unwrapped.device)

        with torch.inference_mode():
            # inject cmd_vel into policy observations
            obs[:, CMD_SLICE] = cmd_tensor

            actions = policy(obs)
            obs, _, _, _ = env.step(actions)

            # keep next observation aligned with external command
            obs[:, CMD_SLICE] = cmd_tensor

        if args_cli.video:
            timestep += 1
            if timestep == args_cli.video_length:
                break

        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()