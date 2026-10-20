import torch
import pytest
from quantlib import ste, int_sym, ternary_absmean, binary, QUANTIZERS

torch.manual_seed(0)
W = torch.randn(4, 128, 32)  # TransformerLens W_Q layout: [n_heads, d_model, d_head]


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_int_sym_level_count(bits):
    # symmetric INT-b uses levels -(2^(b-1)-1)..+(2^(b-1)-1): at most 2^b - 1 values
    assert int_sym(W, bits).unique().numel() <= 2**bits - 1


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_int_sym_error_at_most_half_step(bits):
    s = W.abs().max() / (2 ** (bits - 1) - 1)
    assert (int_sym(W, bits) - W).abs().max() <= s / 2 + 1e-6


def test_int2_is_ternary_absmax():
    s = W.abs().max()
    assert set(int_sym(W, 2).unique().tolist()) <= {-s.item(), 0.0, s.item()}


def test_ternary_absmean_values():
    g = W.abs().mean().item()
    vals = ternary_absmean(W).unique()
    assert vals.numel() == 3
    assert torch.allclose(vals, torch.tensor([-g, 0.0, g]))


def test_binary_two_values_even_at_mean():
    w = torch.tensor([-1.0, 0.0, 1.0])  # middle element equals mean(W)
    vals = binary(w).unique()
    b = w.abs().mean()
    assert torch.allclose(vals, torch.stack([-b, b]))


def test_per_head_scale_shape():
    # dims=(1, 2) reduces within each head -> one scale per head
    out = ternary_absmean(W, dims=(1, 2))
    for h in range(4):
        g = W[h].abs().mean().item()
        assert torch.allclose(out[h].unique(), torch.tensor([-g, 0.0, g]))


def test_ste_forward_and_grad():
    w = torch.randn(5, requires_grad=True)
    out = ste(w, int_sym(w, 2))
    assert torch.equal(out, int_sym(w, 2).detach())
    up = torch.randn(5)
    out.backward(up)
    assert torch.equal(w.grad, up)  # identity gradient through the rounding


def test_registry_arms():
    assert set(QUANTIZERS) == {"fp32", "int8", "int4", "int3", "int2", "ternary", "binary"}
    assert QUANTIZERS["fp32"] is None
    assert QUANTIZERS["int3"](W).unique().numel() <= 7


# ---- Paper 2 additions (W stacked as (instances, m, n), columns = features) ----
W2 = torch.randn(3, 2, 50)


@pytest.mark.parametrize("bits", [5, 6])
def test_int5_int6_levels_and_error(bits):
    # D8 adds INT5/INT6; same two checks as the shared INT tests
    s = W.abs().max() / (2 ** (bits - 1) - 1)
    assert int_sym(W, bits).unique().numel() <= 2**bits - 1
    assert (int_sym(W, bits) - W).abs().max() <= s / 2 + 1e-6


@pytest.mark.parametrize("q", [ternary_absmean, binary, lambda w, dims: int_sym(w, 2, dims)])
def test_per_tensor_is_per_instance(q):
    # dims=(-2,-1): each instance matrix gets its own scale, so outputs match one-by-one quantization
    out = q(W2, dims=(-2, -1))
    for k in range(3):
        assert torch.allclose(out[k], q(W2[k], dims=None))


def test_per_feature_ternary_columns():
    # dims=(-2,): column i takes values in {-g_i, 0, g_i}, g_i = mean|W_i|
    out = ternary_absmean(W2, dims=(-2,))
    for k in range(3):
        for i in range(50):
            g = W2[k, :, i].abs().mean()
            assert torch.isclose(out[k, :, i, None], g * torch.tensor([-1.0, 0.0, 1.0])).any(-1).all()


def test_binary_never_zero():
    for dims, center in [(None, True), ((-2, -1), True), ((-2,), False)]:
        assert (binary(W2, dims=dims, center=center) != 0).all()


def test_per_feature_binary_reaches_all_diagonals_m2():
    # D9: four columns, one per quadrant. Uncentred per-feature binary keeps all 4 sign patterns;
    # centring each length-2 column collapses them to the 2 anti-diagonals.
    w = torch.tensor([[1.0, -1.0, -1.0, 1.0], [2.0, 2.0, -2.0, -2.0]])[None]
    signs = lambda out: {tuple(c) for c in out[0].sign().T.tolist()}
    assert signs(binary(w, dims=(-2,), center=False)) == {(1, 1), (-1, 1), (-1, -1), (1, -1)}
    assert signs(binary(w, dims=(-2,), center=True)) <= {(1, -1), (-1, 1)}


@pytest.mark.parametrize("q", [ternary_absmean, binary, lambda w, dims: int_sym(w, 4, dims)])
def test_zero_input_no_nan(q):
    for dims in [None, (-2,)]:
        assert torch.isfinite(q(torch.zeros(3, 2, 5), dims=dims)).all()
