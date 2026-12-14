"""Experimental embedding snapshots (issue #64) must not change training."""
import logging
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'COMEBin'))
from simclr import SimCLR, parse_snapshot_epochs  # noqa: E402


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(140, 8), torch.nn.BatchNorm1d(8),
                                       torch.nn.Dropout(0.5), torch.nn.Linear(8, 4))

    def forward(self, kmer, cov):
        return self.net(torch.cat([cov, kmer], 1)), cov


def test_parse():
    assert parse_snapshot_epochs('') == set()
    assert parse_snapshot_epochs('120, 160,') == {120, 160}


def test_snapshot_keeps_rng_and_train_mode(tmp_path):
    torch.manual_seed(0)
    model = TinyModel()
    model.train()
    s = SimCLR.__new__(SimCLR)
    s.model, s.logger = model, logging.getLogger('t')
    s.args = types.SimpleNamespace(output_path=str(tmp_path), out_dim=4, device=torch.device('cpu'))
    data = [torch.randn(2500, 140)]
    state = torch.get_rng_state()
    bn_mean = model.net[1].running_mean.clone()
    s._save_snapshot(data, 136, 120)
    assert torch.equal(state, torch.get_rng_state())
    assert torch.equal(bn_mean, model.net[1].running_mean)
    assert model.training
    emb = np.load(tmp_path / 'snapshots' / 'embeddings_e0120.npy')
    model.eval()
    with torch.no_grad():
        ref = model(data[0][:, -136:], data[0][:, :-136])[0].numpy()
    assert emb.shape == (2500, 4) and np.allclose(emb, ref)
    assert not list((tmp_path / 'snapshots').glob('.*tmp*'))
