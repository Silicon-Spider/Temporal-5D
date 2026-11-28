"""Stage N4: the network (random weights) on real engine positions, dense and cached.

The committed F1 network (BF16 trunk, 16 layers) and a small FP32 configuration run on
positions the engine produced: starts of several variants (board sizes 3x3 to 8x8, odd and
even), the records' positions and random play with branched and inactive timelines. The
policy logits cover exactly each position's candidate moves - the engine's move list - and
nothing else; positions batch together; the cached path equals one full block-causal pass
on real positions (``net/cache.py``'s reference), at the tolerances of ``tests/net/test_cache.py``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from t5d.engine import Game
from t5d.engine.play import random_position_game
from t5d.net import NetConfig, build_model, collate, relayout
from t5d.net.cache import CachedEvaluator, reference_output
from tests.engine.helpers import RECORDS, requires_engine
from tests.net.test_cache import TRUNK_ATOL, _close
from tests.net.test_invariance import _alone_gaps

pytestmark = requires_engine


def _record_positions(key: str) -> list:
    with Game.from_pgn(RECORDS[key]) as g:
        out = [g.position()]
        out.extend(g.position() for _ in g.replay())
    return out


@pytest.fixture(scope="module")
def mixed_positions():
    """Real positions of several sizes and shapes."""
    out = []
    for name in ("Standard", "Standard - Two Timelines", "Very Small - Open", "Focused - Just Kings", "Misc - Timeline Battleground"):
        with Game.variant(name) as g:
            out.append(g.position())
    out.append(_record_positions("branching")[-1])
    out.append(_record_positions("cross_timeline")[-1])
    for variant, boards in (("Standard", 12), ("Very Small - Open", 20)):
        with random_position_game(variant, seed=3, boards=boards) as g:
            out.append(g.position())
    return out


def _covers_exactly_the_moves(out, positions):
    for i, pos in enumerate(positions):
        m = pos.move_count
        assert int(out.move_valid[i].sum()) == m and bool(out.move_valid[i, :m].all())
        logits = out.policy_logits[i]
        assert torch.isfinite(logits[:m]).all()
        assert torch.isinf(logits[m:]).all() and (logits[m:] < 0).all()
        assert torch.isfinite(out.value_logits[i]).all() and out.value_logits.shape[1] == 51


def test_f1_runs_on_real_positions(model_default, mixed_positions):
    """The default configuration exactly as shipped (F1, BF16 trunk, dense) on each position."""
    for pos in mixed_positions[:7]:
        out = model_default(collate([pos.state]))
        _covers_exactly_the_moves(out, [pos])
        probs = out.value_probs()[0]
        assert torch.allclose(probs.sum(), torch.tensor(1.0), atol=1e-5)


#: Section 15.2's padded-batch row on real positions, FP32: the row's tolerance everywhere
#: (``tests/net/test_invariance.py``'s ``ATOL``, ``tests/engine/test_pool.py``'s), an absolute
#: bound on the largest difference of any head - 1e-4 until 2026-11-28, and the policy and value
#: logits alone until 2026-11-29. Measured on the test's batch (2026-11-29; CPU, torch 2.13.0, 12
#: threads), every head the network returns (``test_invariance._alone_gaps``): at most 1.4e-6 under
#: the test's model seed (the policy and value logits 1.1e-6, as measured on 2026-11-28) and 1.9e-6
#: over model seeds 0-7, so the bound sits 5.2x above the largest; the trunk output over the
#: position's own tokens at ``test_cache.py``'s FP32 bound, ``TRUNK_ATOL`` - 1.4e-6 and 1.9e-6, 10x.
BATCH_ATOL = 1e-5


def test_a_small_network_batches_mixed_real_positions(mixed_positions):
    """One padded batch of nine real positions - 3x3, 4x4, 5x5 and 8x8 boards, from one board to twenty -
    covers each position's moves exactly, and each position's evaluation in it is its evaluation
    alone (section 15.2's padded-batch row): every head the network returns within ``BATCH_ATOL``,
    the trunk output over the position's own tokens within ``TRUNK_ATOL`` (``test_invariance``'s
    ``_alone_gaps``)."""
    model = build_model(NetConfig(trunk_dtype="fp32", n_layers=2), seed=5).eval()
    batch = collate([p.state for p in mixed_positions])
    out = model(batch, return_trunk=True)
    _covers_exactly_the_moves(out, mixed_positions)
    for i, pos in enumerate(mixed_positions):  # a position's evaluation does not depend on its batch
        g = _alone_gaps(model(collate([pos.state]), return_trunk=True), out, i, pos.state, batch)
        assert g["heads"] <= BATCH_ATOL and g["trunk_max"] <= TRUNK_ATOL, (i, g)


def test_every_switch_on_real_positions(mixed_positions):
    """B5, B10-B12 and B15 (the v1 default) on, with the typed relations the engine builds."""
    flags = dict(rope_per_head=True, routing_table=True, typed_edge_bias=True, board_pair_smolgen=True)
    model = build_model(NetConfig(trunk_dtype="fp32", n_layers=2, **flags), seed=2).eval()
    from t5d.engine import relations_for

    rel = relations_for(model.cfg)
    assert rel == ("attack", "defence", "pin", "xray", "check")
    with Game.from_pgn(RECORDS["branching"]) as g:
        g.replay_all()
        pos = g.position(relations=rel)
    assert (pos.state.edges[:, 2] > 0).any()
    out = model(collate([pos.state]))
    _covers_exactly_the_moves(out, [pos])


@pytest.mark.parametrize("seed", [0, 1])
def test_cached_equals_one_full_pass_on_a_real_game(seed):
    """Positions along a real game, evaluated incrementally (one causal epoch, the store shared
    across them) against one full block-causal pass each - FP32, 2 layers, every output at
    ``tests/net/test_cache.py``'s tolerances (its ``_close``; until 2026-11-28 the trunk, the value
    and the policy logits alone, the heads at 1e-4)."""
    model = build_model(NetConfig(trunk_dtype="fp32", n_layers=2, attn_scope="block_causal"), seed=seed).eval()
    cached = CachedEvaluator(model)
    positions = _record_positions("branching")
    epoch = cached.root_epoch(positions[0].state)
    for pos in positions:
        out = cached.evaluate(pos.state, epoch)
        _close(out, reference_output(model, pos.state))
        _covers_exactly_the_moves(out, [pos])
    assert cached.store.hits > 0  # later positions reuse earlier positions' frozen boards


def test_cached_equals_one_full_pass_on_random_play():
    model = build_model(NetConfig(trunk_dtype="fp32", n_layers=2, attn_scope="block_causal"), seed=4).eval()
    cached = CachedEvaluator(model)
    with random_position_game("Standard - Two Timelines", seed=7, boards=24) as g:
        root = g.position()
        epoch = cached.root_epoch(root.state)
        for move in range(min(3, root.move_count)):
            child = g.copy()
            child.expand(square_features="none")
            child.apply(move)
            if not child.info().obligations_met:
                pos = child.position()  # mid-action, before the shift
                _close(cached.evaluate(pos.state, epoch), reference_output(model, pos.state))
            child.close()
        _close(cached.evaluate(root.state, epoch), reference_output(model, root.state))


def test_f1_cached_on_a_real_position():
    """F1 as shipped but block-causal (BF16 trunk): cached against the BF16 full pass, at the
    BF16 bounds of tests/net/test_cache.py - 3.1-4x the gaps measured on the finished v1 over
    these positions and MT-04's three variants (``test_cached_variants.py``; model seeds 0-2,
    2026-11-28): trunk RMS 2.0e-3 / max 1.2e-2, policy 9.5e-3, value 1.4e-3."""
    model = build_model(NetConfig(attn_scope="block_causal"), seed=0).eval()
    cached = CachedEvaluator(model)
    positions = _record_positions("cross_timeline")
    epoch = cached.root_epoch(positions[2].state)
    for pos in positions[2:]:
        out = cached.evaluate(pos.state, epoch)
        ref = reference_output(model, pos.state)
        err = (out.trunk - ref.trunk).float()
        assert float(err.pow(2).mean().sqrt()) < 8e-3 and float(err.abs().max()) < 5e-2
        v = out.move_valid
        assert float((out.policy_logits[v] - ref.policy_logits[v]).abs().max()) < 3e-2
        assert float((out.value_logits - ref.value_logits).abs().max()) < 5e-3
        _covers_exactly_the_moves(out, [pos])


def test_a_position_with_no_moves_evaluates():
    """After Standard's one present board is played no further move exists, and the present
    has shifted: the action's only candidate is the submit action (D8), probability one."""
    model = build_model(NetConfig(trunk_dtype="fp32", n_layers=1), seed=0).eval()
    with Game.variant("Standard") as g:
        g.apply(g.moves()[0])
        pos = g.position()
    assert pos.move_count == 0 and pos.shifted and pos.submit_possible and pos.submit_legal
    out = model(collate([pos.state]))
    assert out.policy_logits.shape == (1, 0) and torch.isfinite(out.value_logits).all()
    np.testing.assert_allclose(out.value_probs().sum().item(), 1.0, atol=1e-5)
    assert out.submit_log_prob().item() == pytest.approx(0.0, abs=1e-6)


def _shift_pair(variant: str, seed: int):
    """Seeded random play from ``variant`` to the first state whose present has shifted inside
    the action, and the same game submitted: (the shifted state's position, the submitted one's)."""
    from t5d.engine.play import ROYAL_IDS

    rng = np.random.default_rng(seed)
    g = Game.variant(variant)
    g.set_legality(False)
    try:
        for _ in range(200):
            if g.info().obligations_met:
                before = g.position()
                g.submit()
                return before, g.position()
            x = g.expand(square_features="none")
            g.apply(int(rng.choice(np.flatnonzero(~np.isin(x.moves["captured"], ROYAL_IDS)))))
        raise AssertionError("no shift met")
    finally:
        g.close()


@pytest.mark.parametrize("registers", [(2, 16), (2, 0), (0, 0)], ids=["registers-2-16", "registers-2-0", "registers-0-0"])
@pytest.mark.parametrize("variant", ["Standard", "Standard - Two Timelines"])
def test_the_acting_player_alone_tells_a_shifted_action_from_the_opponents_turn(variant, registers):
    """Register D8 on real positions: an action whose present has shifted and the opponent's
    turn start after its submission hold the same boards; the network's token input differs in
    the acting player alone - which under register A7 is the frame of every token (owners, side
    to move, mirrored coordinates), so every token's embedding moves; the acting colour's own
    embedding alone moves the global registers, or with none (ablation 3's arms without them)
    every board token (a placeholder, spec issue 225) - and the network's outputs
    differ, also where the acting player is the only difference: the shifted state's own
    boards, edges and moves read as the other player's (the moves and edges, the acting
    player's, would tell the two apart without it)."""
    from t5d.net.state import TOKEN_BOARD_REGISTER, TOKEN_GLOBAL_REGISTER, TOKEN_SQUARE

    shifted_pos, submitted = _shift_pair(variant, seed=11)
    r, g = registers
    a, b = relayout(shifted_pos.state, r, g), relayout(submitted.state, r, g)
    assert a.shifted and not b.shifted and a.acting_player != b.acting_player
    assert np.array_equal(a.piece, b.piece) and np.array_equal(a.half_turn, b.half_turn) and np.array_equal(a.is_head, b.is_head)
    model = build_model(NetConfig(trunk_dtype="fp32", n_layers=2, regs_per_board=r, global_regs=g), seed=1).eval()
    ba, bb = collate([a]), collate([b])
    differs = (model.embed_tokens(ba) - model.embed_tokens(bb)).abs().amax(dim=-1)[0] > 0
    assert bool(differs.all())  # A7: the acting player's view of every token
    colour_only = replace(ba, acting_player=bb.acting_player)
    differs = (model.embed_tokens(ba) - model.embed_tokens(colour_only)).abs().amax(dim=-1)[0] > 0
    kind = ba.kind[0]
    carriers = kind == TOKEN_GLOBAL_REGISTER if g else (kind == TOKEN_SQUARE) | (kind == TOKEN_BOARD_REGISTER)
    assert torch.equal(differs, carriers)
    oa, ob = model(ba), model(bb)
    assert not torch.allclose(oa.value_logits, ob.value_logits)
    assert bool(oa.submit_possible[0]) and not bool(ob.submit_possible[0])
    alone = replace(a, acting_player=1 - a.acting_player, submit_possible=False, submit_legal=False)
    oc = model(collate([alone]))
    for name in ("value_logits", "wdl_logits", "moves_left_log", "submit_raw"):
        assert not torch.allclose(getattr(oa, name), getattr(oc, name)), name
    # These shifted states have no move left to score (the policy is empty); the policy's
    # dependence is ``tests/net/test_d8.py``'s, on synthetic states with moves.
    if oa.policy_logits.numel():
        assert not torch.allclose(oa.policy_logits, oc.policy_logits)
