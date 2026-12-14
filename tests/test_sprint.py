"""Small deterministic regression checks for sampling and epoch resumption."""
import logging
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

from common.dataset import make_dataloader
from common.engine import train_model
from common.utils import seed_everything
from train_model2 import group_weights


def test_group_mass():
    labels = np.array([0, 0, 0, 0, 0, 1, 2, 3])
    w = group_weights(labels, [1, 1, 1, 1, 2, 3, 4, 5])
    np.testing.assert_allclose(np.bincount(labels, weights=w), 1)
    assert w[4] == 2 * w[0]


def test_resume_replays_loader_and_dropout(tmp_path):
    labels = torch.arange(16) % 4
    data = TensorDataset(torch.arange(16 * 3 * 8 * 8).reshape(16, 3, 8, 8).byte(), labels)

    def run(name, epochs, resume=False):
        seed_everything(123)
        model = nn.Sequential(nn.Flatten(), nn.Dropout(.2), nn.Linear(192, 4))
        loader = make_dataloader(data, 4, True, True, labels.numpy())
        opt = torch.optim.AdamW(model.parameters())
        sched = torch.optim.lr_scheduler.StepLR(opt, 4)
        last = tmp_path / (name + ".pt")
        train_model(model, loader, make_dataloader(data, 4), opt, sched, nn.CrossEntropyLoss(),
                    epochs, torch.device("cpu"), tmp_path / "best.pt", last, tmp_path / "log.csv",
                    None, {}, logging.getLogger(), image_size=8, ema_decay=.9, resume=resume)
        return torch.load(last, weights_only=True)

    full = run("full", 2)
    run("partial", 1)
    resumed = run("partial", 2, True)
    for key in ("model_state_dict", "raw_model_state_dict"):
        for name, tensor in full[key].items():
            assert torch.equal(tensor, resumed[key][name])
    assert full["scheduler_state_dict"] == resumed["scheduler_state_dict"]
