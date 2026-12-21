"""Read-only diagnostic of baseline optimizer state coverage."""

import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(4)

    print("===== OPTIMIZER STATE DIAGNOSTIC =====", flush=True)

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    optimizer = checkpoint["optimizer_state_dict"]
    groups = optimizer["param_groups"]
    states = optimizer["state"]

    registered_ids = [
        pid for group in groups for pid in group["params"]
    ]

    registered = set(registered_ids)
    initialized = set(states)

    missing = registered - initialized
    unexpected = initialized - registered

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Registered parameter IDs:", len(registered_ids))
    print("Unique parameter IDs:", len(registered))
    print("Initialized optimizer states:", len(initialized))
    print("Missing state count:", len(missing))
    print("Missing state IDs:", sorted(missing))
    print("Unexpected state count:", len(unexpected))
    print("Unexpected state IDs:", sorted(unexpected))

    print("\n===== PARAMETER GROUP ANALYSIS =====")

    for index, group in enumerate(groups):
        ids = set(group["params"])

        print("\nGroup:", index)
        print("Registered parameters:", len(ids))
        print("Initialized states:", len(ids & initialized))
        print("Missing state IDs:", sorted(ids - initialized))
        print("Current learning rate:", group["lr"])
        print("Weight decay:", group["weight_decay"])

    print("\n===== OPTIMIZER STEP DISTRIBUTION =====")

    step_counts = {}

    for pid, state in states.items():
        step = state.get("step")

        if isinstance(step, torch.Tensor):
            step = step.item()

        step_counts[step] = step_counts.get(step, 0) + 1

    for step, count in step_counts.items():
        print("Step:", step, "| Parameter tensors:", count)

    print("\n===== MODEL STATE ORDER =====")

    for index, (name, tensor) in enumerate(
        checkpoint["model_state_dict"].items()
    ):
        print(index, name, tuple(tensor.shape))

    print("\n===== DIAGNOSTIC COMPLETED =====")


if __name__ == "__main__":
    main()
