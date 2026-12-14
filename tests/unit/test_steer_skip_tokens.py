"""CPU tests for steering's skip_token_ids mask (mia/core/hooks/steer_skip.py).

The modules are loaded by path: ``import mia`` imports vLLM, which these tests do not need.
Run: python -m pytest tests/unit/test_steer_skip_tokens.py -q
"""
import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


skip = _load("steer_skip", "mia/core/hooks/steer_skip.py")
ops = _load("mia_ops", "mia/core/hooks/ops.py")


def test_resolve_absent_and_normalised():
    assert skip.resolve_skip_token_ids(None) == ()
    assert skip.resolve_skip_token_ids({"coefficient": 1.0}) == ()
    assert skip.resolve_skip_token_ids({"skip_token_ids": [7, 3, 7]}) == (3, 7)
    assert skip.resolve_skip_token_ids({"skip_token_ids": []}) == ()


@pytest.mark.parametrize("bad", ["151655", 151655, [1.5], [-1], [True], [{"id": 1}], {"a": 1}])
def test_resolve_rejects_malformed(bad):
    with pytest.raises(ValueError):
        skip.resolve_skip_token_ids({"skip_token_ids": bad})


def test_mask_only_inside_requesting_spans():
    img = 9
    # request 0: rows 0-3 (two image tokens); request 1: rows 4-5, also has token 9 but no skip ids
    input_ids = torch.tensor([1, img, img, 2, img, 3, 0, 0], dtype=torch.int32)
    mask = skip.token_skip_mask(input_ids, [(0, 4, (img,)), (4, 6, ())], n=8)
    assert mask.tolist() == [False, True, True, False, False, False, False, False]


def test_mask_none_without_ids_and_clamped_to_width():
    ids = torch.tensor([5, 5, 5], dtype=torch.int32)
    assert skip.token_skip_mask(ids, [(0, 3, ())], n=3) is None
    assert skip.token_skip_mask(ids, [(0, 3, (5,))], n=2).tolist() == [True, True]


def test_mask_refuses_missing_input_ids():
    with pytest.raises(ValueError):
        skip.token_skip_mask(None, [(0, 2, (5,))], n=2)
    with pytest.raises(ValueError):
        skip.token_skip_mask(torch.tensor([5], dtype=torch.int32), [(0, 2, (5,))], n=2)


def test_routing_mask_leaves_masked_rows_unsteered_and_others_exact():
    """Through the real steer op: masked rows are bit-identical to the input, others get +c*v."""
    torch.manual_seed(0)
    n, hidden, layers = 6, 8, 3
    vec_table = torch.randn(2, hidden)
    coeff_all = torch.full((layers, n), 1.5)
    vec_id_all = torch.ones((layers, n), dtype=torch.int64)
    mode_all = torch.zeros((layers, n), dtype=torch.int64)
    avg_proj = torch.zeros(2)
    input_ids = torch.tensor([4, 151655, 151655, 151655, 7, 8], dtype=torch.int32)
    mask = skip.token_skip_mask(input_ids, [(0, n, (151655,))], n)
    skip.apply_skip_to_routing(coeff_all, mode_all, mask)
    assert coeff_all[:, 1:4].eq(0).all() and coeff_all[:, [0, 4, 5]].eq(1.5).all()

    residual = torch.randn(n, hidden)
    before = residual.clone()
    ops._steer_buffer_impl(residual, coeff_all[1], vec_id_all[1], vec_table, avg_proj, mode_all[1])
    assert torch.equal(residual[1:4], before[1:4])
    expect = before[[0, 4, 5]] + 1.5 * vec_table[1]
    assert torch.allclose(residual[[0, 4, 5]], expect)


def test_adjust_rs_rows_also_unsteered():
    n, hidden = 3, 4
    coeff_all = torch.zeros((1, n))                      # adjust_rs routes coefficient 0
    mode_all = torch.ones((1, n), dtype=torch.int64)     # ... and mode 1
    mask = torch.tensor([False, True, False])
    skip.apply_skip_to_routing(coeff_all, mode_all, mask)
    assert mode_all.tolist() == [[1, 0, 1]]
    vec_table = torch.eye(hidden)[:2]
    residual = torch.ones(n, hidden)
    before = residual.clone()
    ops._steer_buffer_impl(residual, coeff_all[0], torch.ones(n, dtype=torch.int64), vec_table,
                           torch.tensor([0.0, 5.0]), mode_all[0])
    assert torch.equal(residual[1], before[1])
    assert not torch.equal(residual[0], before[0])
