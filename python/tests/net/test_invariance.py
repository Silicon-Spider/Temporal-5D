"""Relative encoding (section 4): no absolute positions anywhere in the network.

* Storing the boards in a different order (timelines reordered) changes nothing but the
  order of per-board and per-square outputs.
* Translating every timeline by +k and every time by +2j changes nothing at all - the
  4D RoPE relative property, registers included (per-board registers rotate with their
  board on timeline and time; global registers are position-free - B8, M20) - and
  B15's displacement bias (the v1 default), which sees only displacements, and B17's
  key-side Shaw term (behind its flag), which dots the unrotated query with its pair's class.
* A position's outputs do not depend on what else is in its batch - section 15.2's row "a position
  evaluated in a padded batch = the same position evaluated alone" (G9) at the network's level,
  under the row's protocol: batches that mix sizes and board sizes and hold the adversarial
  constructions (duplicated boards, deep travel, many timelines), three seeds, in FP32 and in BF16,
  the shipped trunk, each at a tolerance matched to its arithmetic (``PADDED_BOUNDS``), the BF16 arm
  also checked for the precision it ran at (``BF16_PRECISION``); and at F1's 16 layers (slow). The
  row holds to tolerance, not bit for bit: a forward's last bits move
  with the batch's size and padding (BUILD_LOG issues 262, 277, 723). At the evaluator's level, with
  the planner's buckets: ``tests/engine/test_pool.py``.

Each holds for either acting player (register A7 reads the input from the acting player's side:
the other acting player mirrors the ranks and negates the timelines - ``test_perspective.py``).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from t5d.net import NetConfig, build_model, collate, permute_boards, synthetic_state, translate
from tests.net.test_cache import GEOMETRIES, TRUNK_ATOL
from tests.net.test_d8 import shifted

FLAG_SETS = {
    "v1": dict(),
    "b5": dict(rope_per_head=True),
    "no_table": dict(displacement_bias=False),
    "routing_typed_pointer_submit": dict(routing_table=True, typed_edge_bias=True, submit_head="pointer"),
    "b17_shaw": dict(shaw_key_term=True, shaw_init_std=1.0),
}

ATOL = 1e-5  # FP32 trunk: reordering changes only floating-point summation order


def _assert_same(a, b, atol=ATOL, board_perm=None, token_perm=None):
    for name in ("value_logits", "wdl_logits", "moves_left_log", "short_term", "value_error", "effort_logits"):
        x, y = getattr(a, name), getattr(b, name)
        assert torch.allclose(x, y, atol=atol), (name, float((x - y).abs().max()))
    for name, valid in (("policy_logits", a.move_valid), ("soft_policy_logits", a.move_valid), ("opp_reply_logits", a.opp_move_valid)):
        if getattr(a, name) is None:
            assert getattr(b, name) is None, name
            continue
        x, y = getattr(a, name)[valid], getattr(b, name)[valid]
        assert torch.allclose(x, y, atol=atol), (name, float((x - y).abs().max()))
    boards_a = a.board_logits[0] if board_perm is None else a.board_logits[0, board_perm]
    assert torch.allclose(boards_a, b.board_logits[0], atol=atol)
    sq_a = a.square_logits[0] if token_perm is None else a.square_logits[0, token_perm]
    mask = b.square_mask[0]
    assert torch.allclose(sq_a[mask], b.square_logits[0][mask], atol=atol)


def _token_perm(order: np.ndarray, n_boards: int) -> torch.Tensor:
    """Old token index of each token of the permuted position (66 per board, 16 global)."""
    new = [np.arange(66) + 66 * int(old) for old in order]
    return torch.from_numpy(np.concatenate(new + [66 * n_boards + np.arange(16)]))


@pytest.mark.parametrize("flags", list(FLAG_SETS), ids=list(FLAG_SETS))
def test_timeline_storage_order_does_not_matter(flags):
    model = build_model(NetConfig(trunk_dtype="fp32", **FLAG_SETS[flags]), seed=1).eval()
    base = synthetic_state(21, 24, n_timelines=6)
    for state in (base, shifted(base, legal=None)):  # either acting player (A7)
        timelines = np.unique(state.timeline)
        shuffled = np.random.default_rng(3).permutation(timelines)
        # Reorder whole timelines (and the boards within each, backwards for good measure).
        order = np.concatenate([np.flatnonzero(state.timeline == p)[::-1] for p in shuffled])
        assert not np.array_equal(order, np.arange(state.n_boards))
        a = model(collate([state]))
        b = model(collate([permute_boards(state, order)]))
        _assert_same(a, b, board_perm=torch.from_numpy(order), token_perm=_token_perm(order, state.n_boards))


TRANSLATION_CASES = [
    pytest.param(flags, recenter, id=f"{'recentred' if recenter else 'raw-coords'}-{flags}")
    for flags in FLAG_SETS
    for recenter in (False, True)
]


@pytest.mark.parametrize(("flags", "recenter"), TRANSLATION_CASES)
def test_translation_invariance(flags, recenter):
    cfg = NetConfig(trunk_dtype="fp32", rope_recenter=recenter, **FLAG_SETS[flags])
    model = build_model(cfg, seed=2).eval()
    base = synthetic_state(22, 20)
    for state in (base, shifted(base, legal=None)):  # either acting player (A7)
        a = model(collate([state]))
        for dp, dh in ((7, 30), (-11, 400)):
            b = model(collate([translate(state, dp=dp, dh=dh)]))
            if recenter:
                # Recentring makes the translated input identical, bit for bit.
                assert torch.equal(a.value_logits, b.value_logits) and torch.equal(a.board_logits, b.board_logits)
            else:
                # Raw coordinates: the rotation itself must cancel the shift. FP32 angles of up
                # to ~400 rad carry ~3e-5 rad of rounding, yet the measured output change is
                # ~1.5e-6 at +400 half-turns (2.2e-6 at +1000), so the same bound holds.
                _assert_same(a, b)


def test_translation_invariance_default_config(model_default):
    """The shipped configuration (BF16 trunk, recentred coordinates): exact."""
    state = synthetic_state(23, 12)
    a = model_default(collate([state]))
    b = model_default(collate([translate(state, dp=5, dh=16)]))
    assert torch.equal(a.value_logits, b.value_logits) and torch.equal(a.policy_logits, b.policy_logits)


def test_batch_composition_does_not_matter(model_fp32):
    """Padding is masked: a position's outputs are the same alone and in any batch."""
    small, big, mid = synthetic_state(24, 3), synthetic_state(25, 11), synthetic_state(26, 6)
    alone = model_fp32(collate([small]))
    together = model_fp32(collate([big, small, mid]))
    assert torch.allclose(alone.value_logits[0], together.value_logits[1], atol=ATOL)
    m = alone.move_valid[0].sum()
    assert torch.allclose(alone.policy_logits[0, :m], together.policy_logits[1, :m], atol=ATOL)
    assert torch.allclose(alone.board_logits[0], together.board_logits[1, :3], atol=ATOL)
    nb = 3 * 66
    assert torch.allclose(alone.square_logits[0, :nb], together.square_logits[1, :nb], atol=ATOL)


# --- section 15.2's padded-batch row under its protocol (G9) --------------------------------------------

#: The row's batches: ``test_cache.py``'s geometries - section 15.2's adversarial constructions
#: (duplicated boards, deep travel, many timelines) among them - beside positions of one to three
#: boards (an int: that many boards), so that each batch pads all its members but the longest, on
#: two board sizes. (The register arm is left out: a batch shares its register counts.)
PADDED_BATCHES = (
    ("many_timelines", 3, "duplicated", "small_board"),
    ("deep_travel", 1, "standard", "even_start", 2),
)

#: The row's tolerances by the trunk's precision: bounds on the largest difference between a position
#: in a padded batch and the same position alone - of the trunk output over the position's own
#: tokens ("trunk_max"; "trunk_rms" its RMS), of the value and policy logits, and of any head
#: ("heads": those two and every other). Matched to the arithmetic, from the gaps measured on
#: ``PADDED_BATCHES`` (2026-11-28; CPU, torch 2.13.0, 12 threads; model seeds 0-9 at 2 layers and 0-2
#: at 16, the tests' seeds among them; ``docs/MEASUREMENTS.md``), the largest at 2 / 16 layers:
#:
#: * FP32 - two summation orders of one function: any head 1.9e-6 / 2.1e-6, the trunk 2.3e-6 / 2.4e-6.
#:   The heads at this file's ``ATOL``, the row's tolerance everywhere (``tests/engine/test_pool.py``),
#:   4.7x the largest; the trunk at ``test_cache.py``'s FP32 bound, 8.4x.
#: * BF16 - the same two orders, each matmul's result rounded to BF16's 8-bit significand: trunk RMS 1.7e-3 /
#:   2.1e-3, max 1.3e-2 / 1.1e-2, value 9.1e-4 / 1.4e-3, policy 7.3e-3 / 8.7e-3, any head 9.6e-3 /
#:   1.1e-2 - the size of the BF16 cache's distance from the live BF16 pass (``test_cache.py``: RMS
#:   2.0e-3, max 1.4e-2, value 1.4e-3, policy 9.7e-3). The comparison had no BF16 bound before
#:   2026-11-28; each is set 5.5x to 6.1x above the largest gap over both depths.
#:
#: The mutant the test makes - padding tokens as keys - misses by at least trunk RMS 0.29, max 1.3,
#: value 0.69, policy 0.40, any head 0.72 (either precision, either depth): 7.9x to 86x the BF16
#: bounds, over 60,000x FP32's.
PADDED_BOUNDS = {
    "fp32": {"trunk_max": TRUNK_ATOL, "heads": ATOL},
    "bf16": {"trunk_rms": 1.2e-2, "trunk_max": 8e-2, "value": 8e-3, "policy": 5e-2, "heads": 6e-2},
}
#: The BF16 arm's precision check (``_check_padded``'s ``exact``). ``PADDED_BOUNDS`` alone cannot tell a
#: padded batch computed at another precision from the position alone in BF16: with the batch run in
#: FP32 and the position alone in BF16 (the review's mutant M4b, 2026-11-29) every gap stays inside
#: them - BF16's whole distance from FP32 is the size of the noise they bound. So each member's trunk
#: output (RMS over its own tokens) is also measured against the FP32 twin's evaluation of the same
#: position alone (same weights; the FP32 network of the same seed), in the batch and alone: both
#: distances must be BF16's - the batch's above ``"floor"``, and the two within ``"factor"`` of each
#: other. Measured on ``PADDED_BATCHES`` (2026-11-29; CPU, torch 2.13.0, 12 threads; model seeds 0-9
#: at 2 layers and 0-2 at 16, the tests' seeds among them): BF16's distance 1.92e-3 at the least (2.03e-3
#: over the tests' cases), the two distances within a factor of 1.017 of each other at most (1.007 over
#: the tests' cases); the FP32 network's padded batch, what M4b's batch is, 2.7e-7 at most. The floor
#: sits 3.8x under the least BF16 distance and 1,800x over FP32's; the factor allows 15x the largest
#: departure from 1.
BF16_PRECISION = {"floor": 5e-4, "factor": 1.25}
#: The largest gaps the row's tests met, by precision and depth (printed at the module's end under ``-s``);
#: in BF16 also the least distance from FP32 and the largest ratio of the two distances (``BF16_PRECISION``).
PADDED_MET: dict[str, dict[str, float]] = {}


@pytest.fixture(scope="module", autouse=True)
def _report_padded_gaps():
    yield
    for case, met in PADDED_MET.items():
        print(f"\na padded batch against the position alone, {case}: " + ", ".join(f"{k} {v:.2e}" for k, v in met.items()))


def _padded_states(seed: int) -> list[list]:
    """``PADDED_BATCHES``' positions for one seed, each a draw of its own."""
    batches = []
    for b, members in enumerate(PADDED_BATCHES):
        states = []
        for i, what in enumerate(members):
            spec = dict(n=what, kw={}) if isinstance(what, int) else GEOMETRIES[what]
            states.append(synthetic_state(7000 + 100 * seed + 10 * b + i, spec["n"], **spec["kw"]))
        batches.append(states)
    return batches


def _own_tokens(state, batch) -> torch.Tensor:
    """A position's own tokens in a padded batch: the batch's first ``n_body`` and, past the padding,
    the global registers."""
    return torch.cat([torch.arange(state.layout.n_body), batch.body_len + torch.arange(batch.global_regs)])


def _alone_gaps(alone, together, i: int, state, batch) -> dict[str, float]:
    """How far position ``i`` of a padded batch is from the same position alone (``PADDED_BOUNDS``'
    figures): its own tokens (``_own_tokens``), its moves, opponent moves and boards the first of their
    rows. Every head the network returns counts in ``"heads"`` - the optional ones where built, and the
    submit logits where finite, their masked entries (-inf) required on both sides alike (until
    2026-11-29 the submit, soft submit, optimistic and reply logits were left out: the review's L-5)."""
    m, n, m_opp = state.moves.shape[0], state.n_boards, state.opp_moves.shape[0]
    own = _own_tokens(state, batch)

    def gap(x, y) -> float:
        assert x.shape == y.shape, (tuple(x.shape), tuple(y.shape))
        return float((x - y).abs().max()) if x.numel() else 0.0

    d = alone.trunk[0] - together.trunk[i, own]
    out = {"trunk_rms": float(d.pow(2).mean().sqrt()), "trunk_max": float(d.abs().max())}
    out["value"] = gap(alone.value_logits[0], together.value_logits[i])
    out["policy"] = gap(alone.policy_logits[0], together.policy_logits[i, :m])
    heads = [out["value"], out["policy"]]
    for name in ("wdl_logits", "short_term", "value_error", "moves_left_log", "effort_logits", "submit_raw"):
        heads.append(gap(getattr(alone, name)[0], getattr(together, name)[i]))
    for name, rows in (("soft_policy_logits", m), ("optimistic_logits", m), ("opp_reply_logits", m_opp), ("leave_logits", n)):
        if getattr(alone, name) is None:
            assert getattr(together, name) is None, name
            continue
        heads.append(gap(getattr(alone, name)[0], getattr(together, name)[i, :rows]))
    heads.append(gap(alone.board_logits[0], together.board_logits[i, :n]))
    sq = alone.square_mask[0]
    heads.append(gap(alone.square_logits[0][sq], together.square_logits[i, own][sq]))
    for name in ("submit_logits", "soft_submit_logits", "optimistic_submit_logits"):  # -inf where masked
        if getattr(alone, name) is None:
            assert getattr(together, name) is None, name
            continue
        x, y = getattr(alone, name)[0], getattr(together, name)[i]
        if bool(torch.isfinite(x)) or bool(torch.isfinite(y)):
            heads.append(abs(float(x - y)))  # one side masked: inf, which fails every bound
        else:
            assert bool(x == y), (name, "the masked entries", float(x), float(y))
    out["heads"] = float(np.max(heads))  # numpy's max: a NaN stays a NaN, and fails every bound
    return out


def _check_padded(model, states, batch, bounds: dict[str, float], met: dict[str, float] | None = None, exact=None) -> None:
    """Every position of ``batch`` against the same position alone, within ``bounds``; with ``exact`` (a
    BF16 ``model``'s FP32 twin), each also at BF16's distance from FP32, in the batch as alone
    (``BF16_PRECISION``)."""
    together = model(batch, return_trunk=True)
    for i, state in enumerate(states):
        alone = model(collate([state]), return_trunk=True)
        g = _alone_gaps(alone, together, i, state, batch)
        if met is not None:
            met.update({k: max(met.get(k, 0.0), v) for k, v in g.items()})
        over = {k: (g[k], bound) for k, bound in bounds.items() if not g[k] <= bound}
        assert not over, ("outside PADDED_BOUNDS", i, state.n_boards, over)
        if exact is not None:
            ref = exact(collate([state]), return_trunk=True).trunk[0]
            padded = float((together.trunk[i, _own_tokens(state, batch)] - ref).pow(2).mean().sqrt())
            one = float((alone.trunk[0] - ref).pow(2).mean().sqrt())
            ratio = max(padded / one, one / padded) if padded > 0 and one > 0 else float("inf")
            if met is not None:
                met["fp32 distance, least"] = min(met.get("fp32 distance, least", float("inf")), padded, one)
                met["fp32 distance ratio, largest"] = max(met.get("fp32 distance ratio, largest", 0.0), ratio)
            floor, factor = BF16_PRECISION["floor"], BF16_PRECISION["factor"]
            assert padded > floor and ratio < factor, ("not at BF16's distance from FP32", i, state.n_boards, padded, one)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_a_padded_batch_evaluates_each_position_as_alone(dtype, seed):
    """Section 15.2: "A position evaluated in a padded batch = the same position evaluated alone |
    Padding and bucketing are invisible | G9", under the row's protocol - random weights at the v1's
    width (2 layers), three seeds, batches that mix 1 to 18 boards and 5x5 with 8x8 boards and hold
    the adversarial constructions (``PADDED_BATCHES``), every member compared (the longest, which
    has no padding of its own, too) on its trunk output and every head, in FP32 and in BF16 - the
    shipped trunk - within ``PADDED_BOUNDS``, and in BF16 each member at BF16's distance from the
    FP32 twin's evaluation of it, in the batch as alone (``BF16_PRECISION``: a batch run at another
    precision than the position alone fails). And the comparison sees padding: a batch whose padding
    tokens are keys (a mutant - every token marked valid) is outside the bounds."""
    model = build_model(NetConfig(trunk_dtype=dtype, n_layers=2), seed=seed).eval()
    exact = build_model(NetConfig(trunk_dtype="fp32", n_layers=2), seed=seed).eval() if dtype == "bf16" else None
    met = PADDED_MET.setdefault(f"{dtype}, 2 layers", {})
    batches = _padded_states(seed)
    for states in batches:
        batch = collate(states)
        sizes = sorted(s.n_tokens for s in states)
        assert sizes[-2] < sizes[-1] and len(set(sizes)) >= 3, "one longest member, every other padded, by several amounts"
        _check_padded(model, states, batch, PADDED_BOUNDS[dtype], met, exact)
    assert {(s.width, s.height) for s in batches[0]} == {(8, 8), (5, 5)}
    batch = collate(batches[0])
    with pytest.raises(AssertionError, match="outside PADDED_BOUNDS"):
        _check_padded(model, batches[0], replace(batch, valid=torch.ones_like(batch.valid)), PADDED_BOUNDS[dtype])


@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_a_padded_batch_evaluates_each_position_as_alone_at_full_depth(dtype, request):
    """The same row at F1's 16 layers, on batches of their own: the network exactly as shipped (BF16
    trunk, ``model_default``) and its FP32 twin (seed 0 both), at the 2-layer test's bounds - the BF16
    one also against its FP32 twin for its precision (``BF16_PRECISION``)."""
    model = request.getfixturevalue("model_default" if dtype == "bf16" else "model_fp32")
    exact = request.getfixturevalue("model_fp32") if dtype == "bf16" else None
    met = PADDED_MET.setdefault(f"{dtype}, 16 layers", {})
    for states in _padded_states(3):
        _check_padded(model, states, collate(states), PADDED_BOUNDS[dtype], met, exact)
