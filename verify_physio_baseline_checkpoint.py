"""Read-only verification of the 50-epoch PhysioNet-MI baseline."""

import csv
import math
import argparse
from pathlib import Path

import torch


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print(f"PASS: {message}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(4)

    model_dir = args.model_dir
    checkpoint_path = model_dir / "latest_checkpoint.pth"
    best_path = model_dir / "best_model.pth"
    csv_path = model_dir / "training_metrics.csv"

    print("===== BASELINE CHECKPOINT VERIFICATION =====")
    print("Experiment directory:", model_dir)

    for path in (checkpoint_path, best_path, csv_path):
        check(path.is_file() and path.stat().st_size > 0,
              f"Artifact exists: {path.name}")

    check(not list(model_dir.glob("*.tmp")),
          "No temporary checkpoint files")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    required_keys = {
        "format_version",
        "epoch",
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "best_model_state_dict",
        "best_epoch",
        "best_acc",
        "best_kappa",
        "best_f1",
        "best_cm",
        "rng_state",
        "training_config",
        "batches_per_epoch",
        "metrics_history",
    }

    check(set(checkpoint) == required_keys,
          "All 15 checkpoint fields match expected schema")

    check(checkpoint["format_version"] == 1,
          "Checkpoint format version is 1")

    check(checkpoint["epoch"] == 50,
          "Completed epoch is 50")

    check(checkpoint["best_epoch"] == 11,
          "Best validation epoch is 11")

    check(checkpoint["batches_per_epoch"] == 197,
          "Training batches per epoch: 197")

    config = checkpoint["training_config"]

    expected_config = {
        "seed": 3407,
        "cuda": 0,
        "epochs": 50,
        "batch_size": 32,
        "lr": 0.0001,
        "weight_decay": 0.05,
        "optimizer": "AdamW",
        "clip_value": 1.0,
        "dropout": 0.1,
        "classifier": "all_patch_reps",
        "downstream_dataset": "PhysioNet-MI",
        "datasets_dir": (
            "/mnt/projects/duant_project/chotan_project/"
            "datasets/PhysioNet-MI/processed"
        ),
        "num_of_classes": 4,
        "model_dir": "checkpoints/physio_baseline_862447",
        "num_workers": 0,
        "label_smoothing": 0.1,
        "multi_lr": True,
        "frozen": False,
        "use_pretrained_weights": True,
        "foundation_dir": "pretrained_weights/pretrained_weights.pth",
        "skip_test": True,
        "resume": None,
        "stop_after_epoch": None,
    }

    check(config == expected_config,
          "Complete training configuration matches runtime log")

    model = checkpoint["model_state_dict"]
    embedded_best = checkpoint["best_model_state_dict"]

    standalone_best = torch.load(
        best_path,
        map_location="cpu",
        weights_only=True,
    )

    check(len(model) == 121,
          "Final model contains 121 state tensors")

    check(model.keys() == embedded_best.keys()
          == standalone_best.keys(),
          "All model state keys match")

    check(sum(t.numel() for t in model.values()) == 44399047,
          "Final model contains 44,399,047 tensor values")

    for name, tensor in model.items():
        best = embedded_best[name]
        standalone = standalone_best[name]

        if not (
            tensor.shape == best.shape == standalone.shape
            and tensor.dtype == best.dtype == standalone.dtype
        ):
            raise AssertionError(f"Tensor structure mismatch: {name}")

        if not torch.isfinite(tensor).all().item():
            raise AssertionError(f"Non-finite final weights: {name}")

        if not torch.isfinite(best).all().item():
            raise AssertionError(f"Non-finite best weights: {name}")

        if not torch.equal(best, standalone):
            raise AssertionError(f"Best-model mismatch: {name}")

    check(True, "All model tensors have consistent shapes and dtypes")
    check(True, "Final and best model weights are finite")
    check(True, "Standalone and embedded best weights match exactly")

    optimizer = checkpoint["optimizer_state_dict"]
    groups = optimizer["param_groups"]
    states = optimizer["state"]

    check(len(groups) == 2,
          "Optimizer contains two parameter groups")

    parameter_ids = [
        pid for group in groups for pid in group["params"]
    ]

    check(len(parameter_ids) == len(set(parameter_ids)) == 121,
          "Optimizer contains 121 unique parameter IDs")

    # Independently verified by optimizer mapping job 863266.
    # ID 0 maps to backbone.patch_embedding.mask_encoding.
    # Downstream classification does not supply a mask, so AdamW
    # does not initialize optimizer state for this unused parameter.

    expected_missing_ids = {0}

    missing_ids = set(parameter_ids) - set(states)
    unexpected_ids = set(states) - set(parameter_ids)

    check(missing_ids == expected_missing_ids,
          "Only the verified mask parameter lacks optimizer state")

    check(not unexpected_ids,
          "No unexpected optimizer state IDs")

    check(set(states) == set(parameter_ids) - expected_missing_ids,
          "Optimizer states match all expected active parameter IDs")

    check(len(states) == 120,
          "Optimizer contains exactly 120 initialized states")

    for group in groups:
        if group["lr"] != 1e-6:
            raise AssertionError("Unexpected final optimizer LR")

        if group["weight_decay"] != 0.05:
            raise AssertionError("Unexpected weight decay")

    for pid, state in states.items():
        if state["step"].item() != 9850:
            raise AssertionError(f"Unexpected optimizer step: {pid}")

        for key in ("exp_avg", "exp_avg_sq"):
            if not torch.isfinite(state[key]).all().item():
                raise AssertionError(
                    f"Non-finite optimizer state: {pid}.{key}"
                )

        if state["exp_avg"].shape != state["exp_avg_sq"].shape:
            raise AssertionError(f"Optimizer shape mismatch: {pid}")

        if (state["exp_avg_sq"] < 0).any().item():
            raise AssertionError(f"Negative second moment: {pid}")

    check(True, "Optimizer update counters equal 9,850")
    check(True, "Optimizer moment tensors are finite and consistent")
    check(True, "Final optimizer learning rates and weight decay match")

    scheduler = checkpoint["scheduler_state_dict"]

    check(scheduler["T_max"] == 9850,
          "Scheduler T_max equals 9,850")

    check(scheduler["last_epoch"] == 9850,
          "Scheduler completed 9,850 updates")

    check(scheduler["eta_min"] == 1e-6,
          "Scheduler minimum learning rate matches")

    check(scheduler["base_lrs"] == [0.0001, 0.0005],
          "Scheduler initial learning rates match")

    check(scheduler["_last_lr"] == [1e-6, 1e-6],
          "Scheduler final learning rates match")

    history = checkpoint["metrics_history"]

    check(len(history) == 50,
          "Training history contains 50 records")

    check([row["epoch"] for row in history] == list(range(1, 51)),
          "Training history contains consecutive epochs 1-50")

    best_row = max(history, key=lambda row: row["val_kappa"])

    check(best_row["epoch"] == 11,
          "Maximum validation kappa occurs at epoch 11")

    expected_metrics = {
        "best_acc": ("val_balanced_accuracy", 0.5466673021542333),
        "best_kappa": ("val_kappa", 0.3956050096185315),
        "best_f1": ("val_weighted_f1", 0.546715991502862),
    }

    for key, (field, expected) in expected_metrics.items():
        check(checkpoint[key] == best_row[field] == expected,
              f"{key} matches expected value: {expected}")

    running_best = -math.inf

    for row in history:
        for key, value in row.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise AssertionError(f"Non-finite metric: {key}")

        improved = row["val_kappa"] > running_best

        if row["is_best"] != improved:
            raise AssertionError(
                f"Incorrect best flag at epoch {row['epoch']}"
            )

        if improved:
            running_best = row["val_kappa"]

    check(True, "All recorded metrics are finite")
    check(True, "All best-model selection flags are correct")

    expected_cm = [
        [258, 49, 64, 64],
        [45, 230, 87, 70],
        [80, 68, 225, 61],
        [59, 70, 69, 235],
    ]

    check(checkpoint["best_cm"] == expected_cm,
          "Best validation confusion matrix matches training log")

    with csv_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        csv_rows = list(reader)
        csv_fields = reader.fieldnames

    check(len(csv_rows) == len(history),
          "CSV and checkpoint contain the same number of epochs")

    check(set(csv_fields) == set(history[0]),
          "CSV and checkpoint metric fields match")

    for saved, row in zip(history, csv_rows):
        for key, expected in saved.items():
            if row[key] != str(expected):
                raise AssertionError(
                    f"CSV mismatch: epoch {saved['epoch']}, {key}"
                )

    check(True, "Every CSV metric matches checkpoint history")

    rng = checkpoint["rng_state"]

    check(set(rng) == {"python", "numpy", "torch", "cuda"},
          "All four RNG sources are present")

    check(isinstance(rng["python"], tuple)
          and len(rng["python"]) == 3,
          "Python RNG state structure is valid")

    numpy_rng = rng["numpy"]

    check(set(numpy_rng) == {
        "algorithm", "keys", "position",
        "has_gauss", "cached_gaussian"
    }, "NumPy RNG fields match expected schema")

    check(numpy_rng["algorithm"] == "MT19937"
          and len(numpy_rng["keys"]) == 624
          and 0 <= numpy_rng["position"] <= 624,
          "NumPy RNG algorithm and state dimensions match")

    check(isinstance(rng["torch"], torch.Tensor)
          and rng["torch"].dtype == torch.uint8
          and rng["torch"].ndim == 1
          and rng["torch"].numel() > 0,
          "PyTorch CPU RNG tensor is present")

    check(isinstance(rng["cuda"], list)
          and len(rng["cuda"]) == 1,
          "One CUDA RNG state is present")

    check(all(
        isinstance(t, torch.Tensor)
        and t.dtype == torch.uint8
        and t.ndim == 1
        and t.numel() > 0
        for t in rng["cuda"]
    ), "CUDA RNG tensor structure is valid")

    print("\n===== FINAL RESULT =====")
    print("PASS: All baseline checkpoint verification checks completed")


if __name__ == "__main__":
    main()
