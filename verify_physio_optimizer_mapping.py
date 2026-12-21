"""Read-only verification of PhysioNet-MI optimizer parameter mapping."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from models.model_for_physio import Model


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("PASS:", message, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(4)

    print("===== OPTIMIZER MAPPING VERIFICATION =====")

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    config = SimpleNamespace(**checkpoint["training_config"])

    check(config.optimizer == "AdamW", "Optimizer is AdamW")
    check(config.multi_lr is True, "Multiple learning rates enabled")
    check(config.frozen is False, "Backbone fine-tuning enabled")

    # Pretrained values are unnecessary for registration verification.
    config.use_pretrained_weights = False

    model = Model(config)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    print("PASS: Model checkpoint loaded with strict matching")

    backbone_params = []
    other_params = []

    names_by_identity = {}

    for name, param in model.named_parameters():
        names_by_identity[id(param)] = name

        if "backbone" in name:
            backbone_params.append(param)
            param.requires_grad = not config.frozen
        else:
            other_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": config.lr},
            {"params": other_params, "lr": config.lr * 5},
        ],
        weight_decay=config.weight_decay,
    )

    reconstructed = optimizer.state_dict()
    saved = checkpoint["optimizer_state_dict"]

    check(
        len(reconstructed["param_groups"])
        == len(saved["param_groups"]) == 2,
        "Both optimizers contain two parameter groups",
    )

    mapping = {}

    for index, group in enumerate(optimizer.param_groups):
        reconstructed_ids = reconstructed["param_groups"][index]["params"]
        saved_ids = saved["param_groups"][index]["params"]

        check(
            reconstructed_ids == saved_ids,
            f"Group {index} parameter ID order matches",
        )

        check(
            len(group["params"]) == len(saved_ids),
            f"Group {index} parameter count matches",
        )

        for pid, param in zip(saved_ids, group["params"]):
            mapping[pid] = (
                names_by_identity[id(param)],
                param,
            )

    check(len(mapping) == 121, "All 121 parameter IDs mapped")

    states = saved["state"]

    missing = set(mapping) - set(states)
    unexpected = set(states) - set(mapping)

    check(not unexpected, "No unexpected optimizer state IDs")

    print("\n===== PARAMETER MAPPING =====")

    for pid, (name, param) in mapping.items():
        status = "INITIALIZED" if pid in states else "MISSING"

        print(
            pid,
            name,
            tuple(param.shape),
            "requires_grad:", param.requires_grad,
            "state:", status,
        )

    check(missing == {0}, "Only optimizer state ID 0 is missing")

    missing_name, missing_param = mapping[0]

    check(
        missing_name == "backbone.patch_embedding.mask_encoding",
        "Missing state maps to mask_encoding",
    )

    check(
        tuple(missing_param.shape) == (200,),
        "Mask parameter contains 200 values",
    )

    check(
        missing_param.requires_grad,
        "Trainer enables gradients for mask_encoding",
    )

    print("\n===== OPTIMIZER STATE SHAPE VERIFICATION =====")

    expected_steps = (
        checkpoint["epoch"] * checkpoint["batches_per_epoch"]
    )

    for pid, state in states.items():
        name, param = mapping[pid]

        for key in ("exp_avg", "exp_avg_sq"):
            if state[key].shape != param.shape:
                raise AssertionError(
                    f"Shape mismatch: {name}, {key}"
                )

            if state[key].dtype != param.dtype:
                raise AssertionError(
                    f"Dtype mismatch: {name}, {key}"
                )

        step = state["step"]

        if isinstance(step, torch.Tensor):
            step = step.item()

        if step != expected_steps:
            raise AssertionError(
                f"Unexpected optimizer step: {name}, {step}"
            )

    check(len(states) == 120, "Exactly 120 initialized states")

    print("PASS: All optimizer moment shapes match mapped parameters")
    print("PASS: All optimizer moment dtypes match mapped parameters")
    print("PASS: All initialized states have expected step counts")

    print("\n===== FINAL MAPPING SUMMARY =====")
    print("Registered parameter tensors:", len(mapping))
    print("Initialized optimizer states:", len(states))
    print("Missing optimizer IDs:", sorted(missing))
    print("Missing parameter name:", missing_name)
    print("Missing parameter shape:", tuple(missing_param.shape))
    print("Expected optimizer steps:", expected_steps)

    print("\n===== OPTIMIZER MAPPING VERIFICATION PASSED =====")


if __name__ == "__main__":
    main()
