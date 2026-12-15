"""PyTorch training and checkpoint selection for caller-supplied data loaders."""

import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from src.pannuke_metrics import Metrics


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _atomic_output(path, writer):
    with TemporaryDirectory(prefix=".write-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        writer(temporary)
        temporary.replace(path)


def seed_worker(worker_id):
    import torch
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


@dataclass(frozen=True)
class RunOptions:
    dataset_version_id: str
    split_id: str
    model: str
    source_commit: str
    configuration_sha256: str
    validation_fold: int
    seed: int
    epochs: int
    checkpoint_patience: int
    accumulation: int = 1
    device: str = "cuda"
    amp: bool = True
    gradient_clip_norm: float | None = None
    deterministic: bool = True


def checkpoint_rank(record):
    return (
        record["validation_instance_macro_f1"], record["validation_dice"], record["validation_iou"],
        -record["validation_loss"], -record["epoch"],
    )


def eligible_checkpoint(record):
    gaps = tuple(record[name] for name in ("gap_loss", "gap_dice", "gap_iou"))
    return all(value is not None and 0 <= value < 0.10 for value in gaps)


def _gap(first, second):
    return abs(first - second) if first is not None and second is not None else None


def _move(tensor_or_metadata, device):
    import torch
    if torch.is_tensor(tensor_or_metadata):
        return tensor_or_metadata.to(device)
    if isinstance(tensor_or_metadata, dict):
        return {key: _move(value, device) for key, value in tensor_or_metadata.items()}
    return tensor_or_metadata


def _runtime_seed(options, epoch, loader, training):
    seed = options.seed + 1009 * epoch
    seed_before_model_init(seed)
    if getattr(loader, "generator", None) is not None:
        loader.generator.manual_seed(seed)
    if training and hasattr(getattr(loader, "dataset", None), "set_epoch"):
        loader.dataset.set_epoch(epoch)


def seed_before_model_init(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _loader_generators(loaders):
    import torch
    for index, loader in enumerate(loaders):
        batch_sampler = getattr(loader, "batch_sampler", None)
        for name, owner in (("loader", loader), ("sampler", getattr(loader, "sampler", None)),
                            ("batch_sampler", batch_sampler),
                            ("batch_sampler.sampler", getattr(batch_sampler, "sampler", None))):
            generator = getattr(owner, "generator", None)
            if isinstance(generator, torch.Generator):
                yield f"{index}.{name}", generator


def _random_state(loaders, device):
    import torch
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": (algorithm, keys.tolist(), position, has_gauss, cached_gaussian),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "generators": {name: generator.get_state() for name, generator in _loader_generators(loaders)}}


def _restore_random_state(state, loaders, device):
    import torch
    generators = dict(_loader_generators(loaders))
    if state["generators"].keys() != generators.keys():
        raise ValueError("Checkpoint does not match the loader/sampler generator configuration.")
    algorithm, keys, position, has_gauss, cached_gaussian = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])
    for name, generator in generators.items():
        generator.set_state(state["generators"][name])


def _alias_checkpoint(source, target):
    def save(path):
        try:
            path.hardlink_to(source)
        except OSError:
            shutil.copyfile(source, path)
    _atomic_output(target, save)


class TrainingBudgetExceeded(RuntimeError):
    """The allotted fit time expired before an epoch finished."""


def _pass(model, loader, adapter, device, options, epoch, optimizer=None, scaler=None, *, deadline=None):
    import torch
    training = optimizer is not None
    model.train(training)
    _runtime_seed(options, epoch, loader, training)
    metrics = None if training else Metrics()
    losses, sample_count, window_count = 0.0, 0, 0
    if training:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader, 1):
            if deadline is not None and perf_counter() >= deadline:
                raise TrainingBudgetExceeded()
            batch = _move(batch, device)
            size = len(batch["image"])
            with torch.autocast(device_type=device.type, enabled=options.amp and device.type == "cuda"):
                outputs = adapter.forward(model, batch)
                loss = adapter.loss(outputs, batch)
                if loss.ndim or not torch.isfinite(loss).item():
                    raise ValueError("Adapter must return a finite scalar mean loss per sample.")
            losses += float(loss.detach()) * size
            sample_count += size
            if training:
                scaler.scale(loss * size).backward()
                window_count += size
                if step % options.accumulation == 0 or step == len(loader):
                    scaler.unscale_(optimizer)
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.div_(window_count)
                    if options.gradient_clip_norm is not None:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), options.gradient_clip_norm,
                                                       error_if_nonfinite=True)
                    elif any(parameter.grad is not None and not torch.isfinite(parameter.grad).all().item()
                             for parameter in model.parameters()):
                        raise FloatingPointError("Non-finite gradient after unscaling.")
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    window_count = 0
            else:
                pred = adapter.decode(outputs, batch)
                truth = batch["foreground"].detach().cpu().numpy()
                if len(pred) != size:
                    raise ValueError("Adapter returned a different number of predictions from the batch.")
                for index in range(size):
                    metrics.add(truth[index], pred[index], batch["tissue"][index])
    if not sample_count:
        raise RuntimeError("Empty training or evaluation loader.")
    return losses / sample_count, None if training else metrics.summary()


def train(model, adapter, optimizer, scheduler, loaders, options, directory, *, deadline=None):
    """Fit against caller-controlled partitions. Loss and decoding live in the adapter."""
    import torch
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    identity = asdict(options)
    if options.epochs < 1 or options.accumulation < 1 or options.checkpoint_patience < 1:
        raise ValueError("Invalid epoch, accumulation or early-stopping budget.")
    device = torch.device(options.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by this run configuration.")
    torch.use_deterministic_algorithms(options.deterministic)
    model.to(device)
    model_parameters = {id(parameter) for parameter in model.parameters()}
    if any(id(parameter) not in model_parameters for group in optimizer.param_groups for parameter in group["params"]):
        raise ValueError("Move the model to the target device before constructing the optimizer.")
    scaler = torch.amp.GradScaler("cuda", init_scale=1024., enabled=options.amp and device.type == "cuda")
    last_path = path / "last_checkpoint.pth"
    history, best, best_unconstrained = [], None, None
    minimum_loss = None
    stop_reason = "EPOCH_LIMIT"
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Checkpoint identity does not match this run.")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler_state"])
        scaler.load_state_dict(state["scaler_state"])
        history, best, best_unconstrained = state["history"], state["best"], state["best_unconstrained"]
        minimum_loss = state.get("minimum_loss")
        if "random_state" in state:
            _restore_random_state(state["random_state"], loaders, device)
        elif len(history) < options.epochs and any(
                getattr(getattr(loader, "sampler", None), "replacement", False) for loader in loaders):
            raise ValueError("Legacy weighted-sampler checkpoint lacks RNG state for an exact resume.")

    def report():
        summary = {
            "identity": identity, "history": history, "best_eligible": best, "best_unconstrained": best_unconstrained,
            "minimum_validation_loss": minimum_loss, "stop_reason": stop_reason,
            "status": "ELIGIBLE_CHECKPOINT_AVAILABLE" if best else "NO_ELIGIBLE_CHECKPOINT",
            "torch": str(torch.__version__), "device": str(device),
            "parameter_count_total": sum(p.numel() for p in model.parameters()),
            "parameter_count_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "gpu_model": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        }
        selection = {key: value for key, value in summary.items() if key != "history"}
        _atomic_output(path / "checkpoint_selection.json",
                       lambda output: output.write_text(_json(selection) + "\n", encoding="utf-8"))
        if history:
            fields = list(dict.fromkeys(key for row in history for key in row))

            def write_history(output):
                with output.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    for row in history:
                        writer.writerow({key: _json(value) if isinstance(value, dict) else value
                                         for key, value in row.items()})

            _atomic_output(path / "training_history.csv", write_history)
        return summary

    for epoch in range(len(history) + 1, options.epochs + 1):
        if best_unconstrained is not None and len(history) >= options.checkpoint_patience:
            stalled_rank = epoch - 1 - best_unconstrained["epoch"] >= options.checkpoint_patience
            best_loss_epoch = min(history, key=lambda row: (row["validation_loss"], row["epoch"]))["epoch"]
            stalled_loss = epoch - 1 - best_loss_epoch >= options.checkpoint_patience
            if stalled_rank and stalled_loss:
                stop_reason = "EARLY_STOPPING"
                break
        started = perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        try:
            training_loss, _ = _pass(model, loaders[0], adapter, device, options, epoch, optimizer, scaler,
                                     deadline=deadline)
            train_eval_loss, train_metrics = _pass(model, loaders[1], adapter, device, options, epoch, deadline=deadline)
            val_loss, val_metrics = _pass(model, loaders[2], adapter, device, options, epoch, deadline=deadline)
        except TrainingBudgetExceeded:
            stop_reason = "TIME_BUDGET"
            break
        record_valid = all(val_metrics[name] is not None for name in ("instance_macro_f1", "dice", "iou"))
        record = {
            "epoch": epoch, "optimization_loss": training_loss, "training_evaluation_loss": train_eval_loss,
            "validation_loss": val_loss, "validation_instance_macro_f1": val_metrics["instance_macro_f1"],
            "training_instance_macro_f1": train_metrics["instance_macro_f1"],
            "training_dice": train_metrics["dice"], "training_iou": train_metrics["iou"],
            "validation_dice": val_metrics["dice"], "validation_iou": val_metrics["iou"],
            "gap_loss": abs(train_eval_loss - val_loss), "gap_dice": _gap(train_metrics["dice"], val_metrics["dice"]),
            "gap_iou": _gap(train_metrics["iou"], val_metrics["iou"]),
            "training_evaluation_metrics": train_metrics, "validation_metrics": val_metrics,
            "elapsed_seconds": perf_counter() - started,
            "peak_gpu_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "learning_rate": learning_rate,
            "optimizer_updates": (len(loaders[0]) + options.accumulation - 1) // options.accumulation,
        }
        record["eligible"] = record_valid and eligible_checkpoint(record)
        history.append(record)
        if scheduler is not None:
            scheduler.step()

        snapshot = {"identity": identity, "epoch": epoch, "model_state": model.state_dict(), "selection": record}
        selected = []
        if record_valid and (best_unconstrained is None or checkpoint_rank(record) > checkpoint_rank(best_unconstrained)):
            best_unconstrained = record
            selected.append(path / "best_unconstrained_checkpoint.pth")
        if record["eligible"] and (best is None or checkpoint_rank(record) > checkpoint_rank(best)):
            best = record
            selected.append(path / "best_eligible_checkpoint.pth")
        prior_loss = min((row["validation_loss"] for row in history[:-1]), default=math.inf)
        if val_loss < prior_loss:
            minimum_loss = record
            selected.append(path / "minimum_validation_loss_checkpoint.pth")
        if selected:
            _atomic_output(selected[0], lambda output: torch.save(snapshot, output))
            for alias in selected[1:]:
                _alias_checkpoint(selected[0], alias)
        state = {
            **snapshot, "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state": scaler.state_dict(), "history": history, "best": best,
            "best_unconstrained": best_unconstrained,
            "minimum_loss": minimum_loss, "random_state": _random_state(loaders, device),
        }
        _atomic_output(last_path, lambda output: torch.save(state, output))
        report()
    return report()
