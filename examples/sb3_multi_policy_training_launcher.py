import argparse
import signal
import subprocess
import time

# Launches `stable_baselines3_example` scripts for training multiple policies.


parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument(
    "--env_path",
    default=None,
    type=str,
    help="The Godot binary to use, do not include for in editor training.",
)
parser.add_argument(
    "--n_policies",
    default=2,
    type=int,
)

args, extras = parser.parse_known_args()

base_port = 11008

env_path = args.env_path
n_policies = args.n_policies

proc = None  # We store the last open process here
started_processes = []

try:
    print("-- Starting Training Scripts: -- ")
    for policy_idx in range(n_policies - 1, -1, -1):
        sb3_base_args = [
            "python",
            "stable_baselines3_example.py",
            f"--n_policies={n_policies}",
            f"--port={base_port + policy_idx}",
        ] + extras
        print(sb3_base_args)
        if policy_idx == 0:
            proc = subprocess.Popen(
                sb3_base_args + [f"--env_path={env_path}"] if args.env_path else sb3_base_args,
            )
        else:
            proc = subprocess.Popen(sb3_base_args)
        started_processes.append(proc)

        # time.sleep(1)

    while proc.poll() is None:
        time.sleep(1)

except KeyboardInterrupt:
    pass
finally:
    for proc in started_processes:
        # Send the keyboard interrupt signal to the training script (so it can handle cleanup)
        proc.send_signal(signal.SIGINT)
