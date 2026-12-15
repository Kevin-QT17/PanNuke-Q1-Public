"""CPU smoke test for training, evaluation, and resume using synthetic masks."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import label
import torch

from src.pannuke_metrics import Metrics
from src.pannuke_training import RunOptions, train


def synthetic_patch(y, x):
    foreground = np.zeros((32, 32, 5), dtype=np.int32)
    foreground[y:y+8, x:x+8, 0] = 1
    image = np.zeros((3, 32, 32), dtype=np.float32)
    image[0] = foreground[..., 0]
    return {"image": image, "foreground": foreground, "tissue": "synthetic"}


def metric_fixture():
    reference = synthetic_patch(5, 7)["foreground"]
    summaries = {}
    for description, masks in (
        ("correct", reference),
        ("missed", np.zeros_like(reference)),
        ("wrong_class", np.roll(reference, 1, axis=-1)),
    ):
        metric = Metrics()
        metric.add(reference, masks, "synthetic")
        summaries[description] = metric.summary()
    assert summaries["correct"]["instance_macro_f1"] == 1
    assert summaries["missed"]["instance_detection_f1"] == 0
    assert summaries["wrong_class"]["instance_detection_f1"] == 1
    assert summaries["wrong_class"]["instance_macro_f1"] == 0
    return summaries


class ToyAdapter:
    def forward(self, model, batch):
        return model(batch["image"])[:, 0]

    def loss(self, outputs, batch):
        truth = (batch["foreground"][..., 0] > 0).float()
        return torch.nn.functional.binary_cross_entropy_with_logits(
            outputs, truth, pos_weight=outputs.new_tensor(10.0)
        )

    def decode(self, outputs, batch):
        predictions = []
        for mask in (outputs.detach().cpu().numpy() > 0):
            channels = np.zeros((*mask.shape, 5), dtype=np.int32)
            channels[..., 0], _ = label(mask)
            predictions.append(channels)
        return predictions


class ToyModel(torch.nn.Conv2d):
    def __init__(self):
        super().__init__(3, 1, kernel_size=1)
        torch.nn.init.zeros_(self.weight)
        torch.nn.init.zeros_(self.bias)


def smoke():
    torch.set_num_threads(2)
    metric_fixture()
    fit = [synthetic_patch(y, x) for y, x in ((1, 2), (9, 5), (18, 19), (4, 21))]
    validation = [synthetic_patch(y, x) for y, x in ((7, 9), (17, 3))]
    loader = torch.utils.data.DataLoader(fit, batch_size=2)
    loaders = (loader, loader, torch.utils.data.DataLoader(validation, batch_size=2))
    options = RunOptions(
        dataset_version_id="synthetic", split_id="toy-cohorts", model="toy-conv", source_commit="demo",
        configuration_sha256="public-demo", validation_fold=0, seed=17, epochs=6,
        checkpoint_patience=3, device="cpu", amp=False,
    )
    with TemporaryDirectory(prefix="pannuke-public-smoke-") as temporary:
        directory = Path(temporary)
        model = ToyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.8)
        first = train(model, ToyAdapter(), optimizer, None, loaders, options, directory)
        assert first["best_eligible"]["validation_instance_macro_f1"] == 1
        assert (directory / "best_eligible_checkpoint.pth").is_file()
        resumed = ToyModel()
        resume_optimizer = torch.optim.SGD(resumed.parameters(), lr=0.8)
        second = train(resumed, ToyAdapter(), resume_optimizer, None, loaders, options, directory)
        assert first["history"] == second["history"]
        torch.testing.assert_close(resumed.weight, model.weight)
        return {"synthetic_validation": True, "checkpoint_written": True, "resume_verified": True,
                "epochs_logged": len(first["history"])}


if __name__ == "__main__":
    print(smoke())
