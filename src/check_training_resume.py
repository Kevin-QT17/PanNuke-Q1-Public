"""Verify interruption and weighted-sampler recovery with a synthetic workload."""

import argparse
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from src import pannuke_training as training


def _same(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _same(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            _same(a, b)
    else:
        assert left == right, (left, right)


def verify(device="cpu"):
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        return _verify(device)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def _verify(device):
    torch.set_num_threads(2)
    truth = np.zeros((16, 16, 5), dtype=np.int32)
    truth[3:11, 4:12, 0] = 1
    items = [dict(image=torch.tensor([(i+1)/8, 1.]), foreground=torch.tensor(truth),
                  sample_id=str(i), tissue="fixture") for i in range(7)]
    options = training.RunOptions("synthetic", "synthetic", "fixture", "local", "0"*64,
                                  0, 42, 3, 4, 2, device, device == "cuda")

    class Adapter:
        def __init__(self, picks):
            self.picks = picks

        def forward(self, model, batch):
            x = batch["image"]
            if torch.is_grad_enabled():
                self.picks.extend(batch["sample_id"])
                x = x + (random.random() + np.random.random() + torch.rand(()).item()) * .01
                x = x + torch.rand((), device=x.device) * .01
            return model(x)

        def loss(self, output, batch):
            return (output.float() - .2).square().mean()

        def decode(self, output, batch):
            return [truth] * len(output)

    def run(directory, picks, interrupt=False, expected_rng=None):
        training.seed_before_model_init(42)
        model = torch.nn.Linear(2, 1).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01, foreach=False)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=.8)
        sampler = torch.utils.data.WeightedRandomSampler(
            [1, 2, 3, 1, 2, 3, 4], 7, replacement=True, generator=torch.Generator().manual_seed(42))
        fit = torch.utils.data.DataLoader(items, batch_size=3, sampler=sampler,
                                          generator=torch.Generator().manual_seed(11))
        selection = torch.utils.data.DataLoader(items[:2], batch_size=2,
                                                generator=torch.Generator().manual_seed(12))
        loaders = fit, selection, selection
        original_pass = training._pass
        original_restore = training._restore_random_state

        def stop_after_checkpoint(*args, **kwargs):
            if interrupt and args[5] == 2:
                raise InterruptedError
            return original_pass(*args, **kwargs)

        def check_restore(state, loaders, target):
            original_restore(state, loaders, target)
            _same(expected_rng, training._random_state(loaders, target))

        restore = check_restore if expected_rng is not None else original_restore
        with patch.object(training, "_pass", stop_after_checkpoint), patch.object(
                training, "_restore_random_state", restore):
            return training.train(model, Adapter(picks), optimizer, scheduler, loaders, options, directory)

    def state(directory, name):
        return torch.load(directory / name, map_location="cpu", weights_only=True)

    with TemporaryDirectory(prefix="pannuke-resume-fixture-") as scratch:
        direct, resumed = (Path(scratch) / name for name in ("direct", "resumed"))
        uninterrupted, interrupted = [], []
        run(direct, uninterrupted)
        try:
            run(resumed, interrupted, interrupt=True)
        except InterruptedError:
            pass
        else:
            raise AssertionError("The interruption fixture did not interrupt.")
        first = state(resumed, "last_checkpoint.pth")
        assert first["epoch"] == 1 and len(interrupted) == 7
        report = run(resumed, interrupted, expected_rng=first["random_state"])
        assert uninterrupted == interrupted and len(interrupted) == 21
        a, b = (state(folder, "last_checkpoint.pth") for folder in (direct, resumed))
        for key in ("model_state", "optimizer_state", "scheduler_state", "scaler_state", "random_state"):
            _same(a[key], b[key])
        for filename, field in (("best_eligible_checkpoint.pth", "best_eligible"),
                                ("best_unconstrained_checkpoint.pth", "best_unconstrained"),
                                ("minimum_validation_loss_checkpoint.pth", "minimum_validation_loss")):
            if report[field] is not None:
                assert state(resumed, filename)["epoch"] == report[field]["epoch"]
        assert report["minimum_validation_loss"] == min(report["history"],
                                                        key=lambda row: row["validation_loss"])
    return {"device": device, "sample_sequence": "exact", "states": "exact", "epochs": 3,
            "min_loss_checkpoint": True, "partial_accumulation_window": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    print(verify(parser.parse_args().device))
