"""Token masks for steering: steer a request's positions except those holding listed token ids.

A steer config may carry ``skip_token_ids``: a list of token ids (for example a vision-language
model's image placeholder tokens). Rows of that request whose input token id is in the list get
no steering at any steered layer; every other row is steered as before. Without the key nothing
changes. Imports only torch and numpy so the logic can be tested without vLLM.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

SKIP_KEY = "skip_token_ids"

_IDS_CACHE: Dict[tuple, torch.Tensor] = {}


def resolve_skip_token_ids(cfg: Optional[dict]) -> Tuple[int, ...]:
    """The sorted, de-duplicated ``skip_token_ids`` of a steer config; () if absent.

    Raises ValueError for anything but a list of non-negative integers: a control that silently
    steered the tokens it should skip would be indistinguishable from a working one.
    """
    raw = (cfg or {}).get(SKIP_KEY)
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes, dict)) or not isinstance(raw, Iterable):
        raise ValueError(f"steering.{SKIP_KEY} must be a list of token ids, got {raw!r}")
    out = set()
    for x in raw:
        if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or int(x) < 0:
            raise ValueError(f"steering.{SKIP_KEY} must hold non-negative ints, got {x!r}")
        out.add(int(x))
    return tuple(sorted(out))


def _ids_tensor(ids: Tuple[int, ...], like: torch.Tensor) -> torch.Tensor:
    key = (ids, like.device, like.dtype)
    t = _IDS_CACHE.get(key)
    if t is None:
        t = torch.tensor(ids, dtype=like.dtype, device=like.device)
        _IDS_CACHE[key] = t
    return t


def token_skip_mask(input_ids: torch.Tensor, spans: List[Tuple[int, int, Tuple[int, ...]]],
                    n: int) -> Optional[torch.Tensor]:
    """Bool mask over the first ``n`` rows of a step, True where steering must be skipped.

    ``spans`` lists ``(start, end, ids)`` per request: its half-open row range in the step and
    its skip ids. Rows outside every span are False. Returns None if no span has ids.
    """
    spans = [(int(s), min(int(e), int(n)), ids) for s, e, ids in spans if ids]
    if not spans:
        return None
    if input_ids is None or int(input_ids.shape[0]) < max(e for _, e, _ in spans):
        raise ValueError("skip_token_ids needs the step's input token ids for every steered row")
    mask = torch.zeros(int(n), dtype=torch.bool, device=input_ids.device)
    for start, end, ids in spans:
        if end > start:
            mask[start:end] = torch.isin(input_ids[start:end], _ids_tensor(ids, input_ids))
    return mask


def apply_skip_to_routing(coeff_all: torch.Tensor, mode_all: torch.Tensor,
                          mask: Optional[torch.Tensor]) -> None:
    """Zero the routed coefficient and mode at masked rows of every layer (in place).

    A row with coefficient 0 in add_vector mode adds nothing, which is how unsteered rows are
    routed already.
    """
    if mask is None:
        return
    w = int(mask.shape[0])
    coeff_all[:, :w].masked_fill_(mask, 0)
    mode_all[:, :w].masked_fill_(mask, 0)


__all__ = ["SKIP_KEY", "resolve_skip_token_ids", "token_skip_mask", "apply_skip_to_routing"]
