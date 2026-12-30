import torch
import e5, tms
from e0 import grid
from e1 import ARMS


def setup():
    n, m, imp, dens, seed = grid("C2")
    return m, imp[::20], dens[::20], seed


def test_no_remedy_equals_tms_train():
    m, imp, dens, seed = setup()
    W, b = tms.train(m, imp, dens, 200, 1024, 1e-3, seed, quant=ARMS["int3_tensor"])
    W2, What, b2, fr = e5.train(m, imp, dens, "int3_tensor", 1e-3, seed, steps=200)
    assert torch.equal(W, W2) and torch.equal(b, b2) and torch.equal(What, ARMS["int3_tensor"](W)) and not fr.any()


def test_freeze_stays_on_lattice_and_keeps_codes(monkeypatch):
    m, imp, dens, seed = setup()
    monkeypatch.setattr(e5, "F_START", 0.005)          # freeze on the first oscillation
    monkeypatch.setattr(e5, "F_END", 0.005)
    W, What, b, fr = e5.train(m, imp, dens, "int3_tensor", 3e-3, seed, True, True, steps=600)
    assert fr.any()
    code = What / (W.abs().amax((-2, -1), keepdim=True) / 3)
    assert torch.allclose(code, code.round(), atol=1e-4) and code.abs().max() <= 3 + 1e-4
