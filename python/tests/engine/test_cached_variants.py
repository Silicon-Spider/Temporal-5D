"""Section 15.2 rows 1, 4, 5 and 6 on every named variant the engine sets up (MT-04; register C2,
C17, C19, C20, C23): the cached path equals one full block-causal pass on real engine positions.

``tests/net/test_cache.py`` holds the rows on synthetic multiverses; ``test_network.py`` and
``test_evaluator.py`` hold them on a few real games. Section 15.2's protocol names "every variant"
among its adversarial constructions, so here every variant of the engine's table
(``helpers.ENGINE_VARIANTS``, ``engine/src/variants.cpp``) is played at random from its start - two
seeds, travel favoured for White, so that timelines branch and some go inactive - and every state
of the play is evaluated: each turn start, each state inside an action (mid-action, D8), each
state whose present has shifted (with the shift reached, the action sometimes goes on with optional
moves before it is submitted), and the submitted state after it. The variants cover boards of 3x3
to 8x8, odd and even (+-0) starts, the T0 board, the royal queen and the common king (Reversed
Royalty), brawns (Just Brawns) and unicorns (Timeline Strategos); no variant of the table holds a
dragon or a princess. Engine positions use the lineage reading only (C23; spec issue 50).

* ``test_cached_equals_full_pass_on_every_variant``: the positions of a game evaluated
  incrementally - one epoch, one store shared along the game - against ``reference_output``,
  under both of C20's readings, with the v1 configuration (B15's table, B16's status key biases,
  A6's turn-state counts and A7's acting-player frame - each the default, A7 cached per
  perspective, spec issue 303) and with the step-1 heads and A8's board-layout embedding on. D4's
  reply head is compared on each state's opponent-move space as training builds it
  (``train.reply_map.map_reply``, from the opponent's next action in the same play): the engine's
  conversion supplies none (``convert.py``: a training target's, never needed at inference).
* ``test_step_api_cached_equals_dense_on_every_variant``: the C step API's leaves (the engine's
  search, tree and graph mode, its evaluation cache off so that a transposition reaches the
  evaluator again), through ``CachedNetworkEvaluator`` and ``NetworkEvaluator(scope=
  "block_causal")`` - or, with C3's root refresh, against the two-level reference - and every
  leaf met twice (two move orders of one action, or two searches) evaluated bit for bit alike.
* One store across games, epochs and searches (on two variants and hand-built positions): two
  diverging games through one store and epoch, two refresh epochs sharing one store, one
  ``CachedNetworkEvaluator`` following its search to a new root; boards alike but for a has-moved
  marker, or alike but for their past, keep their own entries.
* C3's anchor is the root leaf's input (issue 259): ``start_epoch`` hands ``start`` the root
  expanded as the search expands its leaves - under every split and legality setting the position
  has the first leaf's moves and edges - so the root refresh's evaluation of the root leaf is the
  dense pass over it, at roots whose pseudo-legal and legal moves differ.
* ``test_every_n2_switch_with_relations_on_three_variants``: section 6's switches, with the
  typed relations the engine builds (``relations_for``: attack, defence, pin, x-ray, check).
* ``test_f1_bf16_cached_on_three_variants`` (slow): F1 as shipped but block-causal, BF16.

Tolerances are ``test_cache.py``'s: FP32 2e-5 on the trunk and on every head (its ``_close``,
absolute; the heads at 1e-4 until 2026-11-28), bitwise where two paths compute the same thing in the
same order; the step API's evaluations at the same 2e-5, every value finite where it must be
(``_evals_close``; 1e-4 until 2026-11-29, and the flat form's per-board logits uncompared);
the BF16 bounds of ``test_network.py``.
Random play is for exercising shapes, never evidence about real games (``play.py``).
"""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import replace

import numpy as np
import pytest
import torch

from t5d.engine import Game
from t5d.engine.capi import T5D_MOVE_TRAVEL, T5D_NO_LIMIT, T5D_SPLIT_BOARD_MOVE, T5D_SPLIT_FLAT, T5D_SPLIT_TREE
from t5d.engine.evaluator import CachedNetworkEvaluator, Evaluation, NetworkEvaluator, _split, run_search, state_of
from t5d.engine.play import ROYAL_IDS
from t5d.net import NetConfig, build_model
from t5d.net.cache import CacheConfig, CachedEvaluator, input_digest, reference_output, state_digest
from t5d.net.state import PIECE_IDS, RELATION_IDS, to_piece_centric
from tests.engine.helpers import ENGINE_VARIANTS, requires_engine
from tests.net.test_cache import HEAD_ATOL, _close

pytestmark = requires_engine

R1, R2 = "past_and_epoch_history", "causal_past"
SEEDS = (0, 1)
BOARDS = 16  # random play stops at the first turn start with this many boards
PLAYOUTS = 16  # per search of the step-API test

#: The configurations of the main test: the v1's (B15, B16, A6 and A7 are its defaults), and
#: the same with the step-1 items that are off by default and that the cache supports - A8's
#: board-layout embedding (a prototype; per board and intrinsic, ``test_cache.py``'s a8 case),
#: D4's reply head and D9's optimistic policy (D3's heads and D4's soft policy are on in both).
CONFIGS = {
    "v1": {},
    "step1": dict(board_layout_embedding=True, opp_reply=True, optimistic_policy=True),
    # Register A5 under the cache (decision 7): each state converted at the network's edge, strictly,
    # its destination tokens on superseded boards live (``tests/net/test_cache_a5.py``).
    "a5": dict(piece_centric=True),
}

#: Section 6's switches (stage N2), each set with the typed relations it reads.
N2_FLAG_SETS = {
    "n2-all": dict(routing_table=True, typed_edge_bias=True, board_pair_smolgen=True, rope_per_head=True),
    "typed-directed": dict(typed_edge_bias=True, typed_edge_directed=True, routing_table=True, relations_head_direction="forward"),
    "routing-regs-self": dict(routing_table=True, masked_head_registers="self", same_board_registers="registers"),
    "mg4-raw-reverse": dict(move_graph_heads=4, rope_recenter=False, move_graph_direction="reverse"),
    "no-table-n2": dict(displacement_bias=False, routing_table=True, typed_edge_bias=True),
    "b17-n2-all": dict(shaw_key_term=True, shaw_init_std=1.0, routing_table=True, typed_edge_bias=True, board_pair_smolgen=True),
    "a8-n2-all": dict(board_layout_embedding=True, layout_padding="centre", routing_table=True, typed_edge_bias=True, rope_per_head=True),
}
THREE_VARIANTS = ("Standard - Two Timelines", "Misc - Timeline Battleground", "Very Small - Open")

#: The largest gaps met, per tolerance class (printed at the module's end under ``-s``).
GAPS = {"fp32 trunk": 0.0, "fp32 heads": 0.0, "step-api fp32": 0.0}


@pytest.fixture(scope="module", autouse=True)
def _report_gaps():
    yield
    print("\nlargest gaps, cached against dense:", {k: f"{v:.2e}" for k, v in GAPS.items()})
    for name, met in sorted(EVALS_MET.items()):
        print(f"  _evals_close, {name or '(outside pytest)'}:", {k: f"{v:.2e}" for k, v in met.items()})


def _model(seed: int, dtype: str = "fp32", layers: int = 2, **flags):
    return build_model(NetConfig(trunk_dtype=dtype, n_layers=layers, attn_scope="block_causal", **flags), seed=seed).eval()


# --- random play: every state of every action ---------------------------------------------------


def _playable(game: Game) -> tuple[np.ndarray, object]:
    """The moves random play may make (never a royal capture) and the expansion."""
    x = game.expand(square_features="none")
    return np.flatnonzero(~np.isin(x.moves["captured"], ROYAL_IDS)), x


def _walk(variant: str, seed: int, boards: int = BOARDS, max_states: int = 60):
    """Seeded pseudo-legal random play from ``variant``'s start, yielding the game at every state
    (the same handle - read it before the next one) until a turn start with ``boards`` boards.
    Travel is drawn with probability 0.8 for White and 0.1 for Black (when both kinds exist), so
    that White's timelines outnumber Black's and some go inactive. With the present shifted the
    action goes on with an optional move three times in ten. A move after which the action can
    neither go on nor be submitted (Timeline Tactician's first action must jump into the board
    without a White piece, T13) is passed over for another."""
    rng = np.random.default_rng(seed)
    game = Game.variant(variant)
    game.set_legality(False)
    try:
        for _ in range(max_states):
            info = game.info()
            yield game
            if info.boards >= boards and info.moves_made == 0:
                return
            if info.obligations_met and (not info.may_move or rng.random() >= 0.3):
                game.submit()
                continue
            order = np.zeros(0, dtype=np.int64)
            if info.may_move:
                ok, x = _playable(game)
                travel = (x.moves["flags"][ok] & T5D_MOVE_TRAVEL) != 0
                if travel.any() and (~travel).any():
                    first = ok[travel] if rng.random() < (0.8 if info.to_move == 0 else 0.1) else ok[~travel]
                    order = np.concatenate([rng.permutation(first), rng.permutation(np.setdiff1d(ok, first))])
                else:
                    order = rng.permutation(ok)
            nxt = None
            for move in order.tolist():
                child = game.copy()
                child.set_legality(False)
                child.expand(square_features="none")
                child.apply(int(move))
                ci = child.info()
                if ci.obligations_met or (ci.may_move and _playable(child)[0].size):
                    nxt = child
                    break
                child.close()
            if nxt is None:
                if not info.obligations_met:
                    return  # stuck: no move lets the action go on
                game.submit()
                continue
            game.close()
            game = nxt
    finally:
        game.close()


def _positions(variant: str, seed: int, relations=()) -> list:
    return [g.position(relations=relations) for g in _walk(variant, seed)]


def _coverage(positions) -> dict[str, bool]:
    states = [p.state for p in positions]
    start = len(set(states[0].timeline.tolist()))
    return {
        "branched": any(len(set(s.timeline.tolist())) > start for s in states),
        "inactive": any(bool((~s.active).any()) for s in states),
        "mid-action": any(not s.shifted and int(s.turn_state[2]) > 0 for s in states),
        "shifted": any(s.shifted for s in states),
        "black acting": any(int(s.acting_player) == 1 for s in states),
    }


def _with_replies(positions) -> list:
    """Each position's state with D4's reply move space (``opp_moves``) as training builds it
    (``train.targets.reply_targets``): the opponent's next action in the same play - the run of
    states after this action whose acting player is the other - mapped onto this state
    (``map_reply``; no played move is needed for the move space). The engine's conversion
    supplies none (``convert.py``); the last action's states have no next action and keep none."""
    from t5d.train.reply_map import map_reply

    states = [p.state for p in positions]
    acting = [int(s.acting_player) for s in states]
    out = []
    for i, s in enumerate(states):
        j = i
        while j < len(states) and acting[j] == acting[i]:
            j += 1
        k = j
        while k < len(states) and acting[k] != acting[i]:
            k += 1
        points = states[j:k]
        if not points:
            out.append(s)
            continue
        out.append(replace(s, opp_moves=map_reply(s, points, [-1] * len(points)).moves))
    return out


def _check(out, ref, what) -> None:
    """``test_cache.py``'s FP32 comparison of every output, the gaps recorded."""
    GAPS["fp32 trunk"] = max(GAPS["fp32 trunk"], float((out.trunk - ref.trunk).abs().max()))
    v = out.move_valid
    heads = [(out.value_logits, ref.value_logits), (out.wdl_logits, ref.wdl_logits), (out.submit_raw, ref.submit_raw)]
    heads += [(out.policy_logits[v], ref.policy_logits[v]), (out.board_logits, ref.board_logits)]
    if out.opp_reply_logits is not None:
        heads.append((out.opp_reply_logits[out.opp_move_valid], ref.opp_reply_logits[out.opp_move_valid]))
    GAPS["fp32 heads"] = max(GAPS["fp32 heads"], *(float((a - b).abs().max()) if a.numel() else 0.0 for a, b in heads))
    _close(out, ref, what=what)


# --- (a) and (b): cached = one full pass along a real game, every variant -----------------------


@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize("variant", ENGINE_VARIANTS)
def test_cached_equals_full_pass_on_every_variant(variant, config):
    """Section 15.2 rows 1 and 4 (C2, C17, C20): the positions of random play from ``variant``'s
    start - every turn start, mid-action, shifted and submitted state - evaluated incrementally in
    one epoch opened at a mid-game root, the store shared along the game, each equal to one full
    block-causal pass. Under ``causal_past`` (R2) the shared causal epoch evaluates the whole game,
    the root's past included; under ``past_and_epoch_history`` (R1) the root's frozen boards are
    the epoch's history and every later state is evaluated against the reference with that
    history. Two seeds per variant; together they branch, leave a timeline inactive, and reach
    every kind of state."""
    seen = dict.fromkeys(("branched", "inactive", "mid-action", "shifted", "black acting"), False)
    replies = transient = 0
    for seed in SEEDS:
        positions = _positions(variant, seed)
        seen = {k: seen[k] or v for k, v in _coverage(positions).items()}
        states = _with_replies(positions)
        if CONFIGS[config].get("piece_centric"):  # A5 has no reply head (issue 251): its states take no reply space
            none = np.zeros((0, 3), dtype=np.int64)
            states = [to_piece_centric(replace(s, opp_moves=none), strict=True) for s in states]
            transient += sum(int(s.transient.sum()) for s in states)
        r = len(states) // 3
        for supersession in (R2, R1):
            model = _model(10 * seed + (supersession == R1), supersession_scope=supersession, **CONFIGS[config])
            cached = CachedEvaluator(model)
            root = states[r]
            assert (~root.is_head).any(), "the root has a history"
            epoch = cached.root_epoch(root)
            history_from = root if supersession == R1 else None
            for i, state in enumerate(states if supersession == R2 else states[r:]):
                ref = reference_output(model, state, history_from=history_from)
                out = cached.evaluate(state, epoch)
                _check(out, ref, what=(variant, config, seed, supersession, i))
                if model.cfg.opp_reply:
                    replies += int(out.opp_move_valid.sum())
                    assert torch.isfinite(out.opp_reply_logits[out.opp_move_valid]).all()
            assert cached.store.hits > 0, "later states reuse earlier states' frozen boards"
    assert all(seen.values()), (variant, seen)
    assert replies > 0 or not CONFIGS[config].get("opp_reply"), "D4's reply head compared on some moves"
    # Random play is pseudo-legal and lands travel on history boards on most variants; A5's live
    # destination tokens there are counted (Turn Zero and some small boards may offer none).
    GAPS["a5 transient tokens"] = GAPS.get("a5 transient tokens", 0.0) + transient


# --- (d): the C step API, cached against dense on the search's own leaves -----------------------


def _leaf_key(state) -> bytes:
    """What a leaf's evaluation is a function of: the state (its boards, flags, acting player and
    turn state - ``state_digest``), its candidate moves, edges and submit flags."""
    h = hashlib.blake2b(state_digest(state).encode(), digest_size=16)
    for a in (state.moves, state.edges):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(bytes([bool(state.submit_possible), bool(state.submit_legal)]))
    return h.digest()


#: The step API's FP32 tolerance (``_evals_close``): ``test_cache.py``'s bound on a head, absolute, on
#: an evaluation's move, WDL and categorical logits, its flat-form per-board logits (since 2026-11-29),
#: and its submit logit, error and moves-left against a reference's - two summation orders of one
#: function. Measured over every file that
#: calls the helper (2026-11-29; CPU, torch 2.13.0, 12 threads; ``docs/MEASUREMENTS.md``), the largest:
#: the logits 1.61e-6 (``test_cached_tree_form.py``; 1.49e-6 here, 1.43e-6 in ``test_phase_form.py``,
#: 9.5e-7 in ``test_piece_centric_engine.py``), the scalars 1.35e-6 (here) - so the bound sits 12x
#: and 15x above them. Until 2026-11-29: 1e-4 on the logits, 62x their largest, and ``1e-4 + 1e-5
#: |reference|`` on the scalars.
EVALS_ATOL = HEAD_ATOL

#: What ``_evals_close`` compared, the largest by calling test file (as ``test_cache.MET["close"]``;
#: printed at this module's end under ``-s``): the logits, the three scalars, and the per-board logits
#: (``"board_logits"``, where an evaluation gave them).
EVALS_MET: dict[str, dict[str, float]] = {}


def _evals_close(a, b, what) -> float:
    """Two evaluations of the step API within ``EVALS_ATOL``: the move, WDL and categorical logits and
    the flat form's per-board logits (``board_logits``; given on both sides or on neither), every entry
    finite on both sides - a NaN fails (numpy's ``assert_allclose``, used here until 2026-11-29,
    passes two NaNs in one place) - and the submit logit, error and moves-left, NaN ("none given")
    on both sides or on neither. Returns the move, WDL and categorical logits' largest difference."""
    caller = os.environ.get("PYTEST_CURRENT_TEST", "").split("::", 1)[0]
    met = EVALS_MET.setdefault(caller, {"logits": 0.0, "scalars": 0.0})

    def arrays(name: str) -> float | None:
        x, y = getattr(a, name), getattr(b, name)
        if x is None or y is None:
            assert x is None and y is None, (what, name, "given on one side only")
            return None
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape, (what, name, x.shape, y.shape)
        assert np.isfinite(x).all() and np.isfinite(y).all(), (what, name, "not finite")
        d = float(np.abs(x - y).max()) if x.size else 0.0
        assert d <= EVALS_ATOL, (what, name, d)
        return d

    gap = max(arrays(name) or 0.0 for name in ("policy_logits", "wdl_logits", "value_logits"))
    met["logits"] = max(met["logits"], gap)
    boards = arrays("board_logits")
    if boards is not None:
        met["board_logits"] = max(met.get("board_logits", 0.0), boards)
    for name in ("submit_logit", "error", "moves_left"):
        x, y = float(getattr(a, name)), float(getattr(b, name))
        assert np.isnan(x) == np.isnan(y) and (np.isnan(x) or abs(x - y) <= EVALS_ATOL), (what, name, x, y)
        if not np.isnan(x):
            met["scalars"] = max(met["scalars"], abs(x - y))
    return gap


def _evaluation(**changes) -> Evaluation:
    """An evaluation with every value ``_evals_close`` compares given (a hand-made one: three moves,
    three boards), with ``changes``."""
    f32 = np.float32
    ev = Evaluation(
        policy_logits=np.array([0.5, -1.25, 2.0], dtype=f32),
        wdl_logits=np.array([0.25, -0.5, 1.0], dtype=f32),
        value_logits=np.linspace(-1.0, 1.0, 51, dtype=f32),
        submit_logit=0.75,
        error=0.125,
        moves_left=12.0,
        board_logits=np.array([0.1, -0.4, 1.2], dtype=f32),
    )
    return replace(ev, **changes)


def _moved_evaluation(ev: Evaluation, name: str, delta: float) -> Evaluation:
    value = getattr(ev, name)
    if isinstance(value, np.ndarray):
        value = value.copy()
        value[0] += delta
        return replace(ev, **{name: value})
    return replace(ev, **{name: value + delta})


EVALS_COMPARED = ("policy_logits", "wdl_logits", "value_logits", "board_logits", "submit_logit", "error", "moves_left")


@pytest.mark.parametrize("name", EVALS_COMPARED)
def test_evals_close_fails_what_its_bound_excludes(name, monkeypatch):
    """``_evals_close``'s strictness, pinned (the review of 2026-11-29, L-1 and L-6): its bound is
    absolute, so one value of any array or scalar it compares 5e-5 off fails - as the old helper (1e-4
    on the logits, ``1e-4 + 1e-5 |reference|`` on the scalars, the per-board logits uncompared) would
    not - and 1e-6 off passes."""
    monkeypatch.setattr(sys.modules[__name__], "EVALS_MET", {})  # the moved values are no gap a test met
    ev = _evaluation()
    _evals_close(ev, _moved_evaluation(ev, name, 1e-6), "pinned")
    with pytest.raises(AssertionError, match=f"'{name}'"):
        _evals_close(ev, _moved_evaluation(ev, name, 5e-5), "pinned")


def test_evals_close_fails_a_nan_and_a_missing_side(monkeypatch):
    """L-6 (the review of 2026-11-29): a NaN in an array fails, on one side or on both in one place
    (numpy's ``assert_allclose`` passed the latter); per-board logits given on one side only fail; a
    scalar's NaN - the contract's "none given" - passes on both sides and fails on one."""
    monkeypatch.setattr(sys.modules[__name__], "EVALS_MET", {})
    ev = _evaluation()
    for name in ("policy_logits", "wdl_logits", "value_logits", "board_logits"):
        nan = _moved_evaluation(ev, name, np.nan)
        for a, b in ((ev, nan), (nan, ev), (nan, nan)):
            with pytest.raises(AssertionError, match="not finite"):
                _evals_close(a, b, "nan")
    for a, b in ((ev, _evaluation(board_logits=None)), (_evaluation(board_logits=None), ev)):
        with pytest.raises(AssertionError, match="given on one side only"):
            _evals_close(a, b, "missing")
    _evals_close(_evaluation(board_logits=None), _evaluation(board_logits=None), "neither")
    for name in ("submit_logit", "error", "moves_left"):
        none = _evaluation(**{name: np.nan})
        _evals_close(none, none, "none given")
        with pytest.raises(AssertionError, match=f"'{name}'"):
            _evals_close(ev, none, "one side")


def _evals_identical(a, b) -> bool:
    arrays = all(np.array_equal(getattr(a, n), getattr(b, n)) for n in ("policy_logits", "wdl_logits", "value_logits"))
    return arrays and all(np.array_equal(getattr(a, n), getattr(b, n), equal_nan=True) for n in ("submit_logit", "error", "moves_left"))


class _CachedAgainstDense:
    """The search's evaluator: ``CachedNetworkEvaluator``'s evaluations, each checked on its leaf
    against the dense path's - ``NetworkEvaluator(scope="block_causal")``, or with a root refresh
    the two-level reference (``reference_output`` with the search's root as the anchor) - and
    against every earlier evaluation of the same leaf, bit for bit (``seen``: shared across
    searches)."""

    def __init__(self, model, refresh: bool, seen: dict) -> None:
        self.model = model
        #: Register A5: the references read each leaf's A5 view, converted strictly as the cached
        #: evaluator converts it (``CachedNetworkEvaluator._fit``).
        self.a5 = bool(model.cfg.piece_centric)
        self.transient = 0
        self.refresh = refresh
        self.cached = CachedNetworkEvaluator(CachedEvaluator(model, CacheConfig(root_refresh=refresh)))
        self.dense = NetworkEvaluator(model, scope="block_causal")
        self.root = None
        self.seen = seen
        self.leaves = self.repeats = 0
        self.keys: list[bytes] = []

    def _view(self, position):
        state = state_of(position)
        return to_piece_centric(state, strict=True) if self.a5 else state

    def start(self, root):
        self.root = self._view(root)
        return self.cached.start(root)

    def __call__(self, positions):
        evs = self.cached(positions)
        if self.refresh:
            views = [self._view(p) for p in positions]
            refs = [_split(reference_output(self.model, v, anchor=self.root), [v])[0] for v in views]
        else:
            refs = self.dense(positions)
        if self.a5:
            self.transient += sum(int(self._view(p).transient.sum()) for p in positions)
        for p, ev, ref in zip(positions, evs, refs, strict=True):
            GAPS["step-api fp32"] = max(GAPS["step-api fp32"], _evals_close(ev, ref, (self.refresh, self.leaves)))
            key = _leaf_key(state_of(p))
            self.keys.append(key)
            first = self.seen.setdefault(key, ev)
            if first is not ev:
                assert _evals_identical(first, ev), ("a leaf met twice is evaluated twice alike", self.refresh, self.leaves)
                self.repeats += 1
            self.leaves += 1
        return evs


def _search_root(variant: str, boards: int = 8) -> Game:
    """A copy of random play's first turn start with ``boards`` boards or more whose search has
    something to evaluate (random play is pseudo-legal: a turn start may be terminal, or play
    stuck before it - then the next seed's play)."""
    from t5d.engine.search import Search

    for seed in range(5, 15):
        for g in _walk(variant, seed, boards=boards):
            if g.info().boards >= boards and g.info().moves_made == 0:
                with Search(g) as probe:
                    if not probe.info().root_finished:
                        return g.copy()
    raise AssertionError(f"random play from {variant!r} reached no live turn start with {boards} boards")


def _search(model, root: Game, refresh: bool, graph: int, seen: dict, playouts: int = PLAYOUTS, ev=None):
    """One search from ``root`` through the C step API with the cached path checked leaf by leaf
    (``_CachedAgainstDense``: a new one, or ``ev`` carried over from an earlier search); its
    evaluation cache off. The evaluator and the search's summary."""
    from t5d.engine.search import Search, search_params

    params = search_params(seed=1 + graph, graph=graph, eval_cache_entries=0, batch_size=4)
    with Search(root, params=params) as search:
        ev = _CachedAgainstDense(model, refresh, seen) if ev is None else ev
        before = ev.leaves
        stats, _ = run_search(search, ev, playouts=playouts, batch_size=4)
        info = search.info()
    assert stats.leaves == ev.leaves - before > 0
    return ev, info


@pytest.mark.parametrize("variant", ENGINE_VARIANTS)
def test_step_api_cached_equals_dense_on_every_variant(variant):
    """Section 15.2 rows 1, 5 and 6 through the engine's search (the C step API, ``run_search``):
    from a random-play root with branched timelines, the search's leaves - the root (a turn start),
    then mostly the states inside its action: mid-action and, where the search gets that far,
    shifted (Turn Zero's searches reach none), a few beyond the root's submit - in the leaf's own
    move order, evaluated by the cached path equal the dense
    block-causal path's (with C3's root refresh, the two-level reference), in tree and in graph
    mode (C11). The search's evaluation cache is off, so a state the search reaches twice - two
    orders of one action's moves on two boards (an intra-turn transposition: the tree search meets
    it as two leaves; the graph search as one node, its second path a transposition hit) - reaches
    the evaluator again, as does a leaf the second search shares with the first; each such pair is
    bitwise identical, though the cached path's stores were filled along different paths."""
    model = _model(ENGINE_VARIANTS.index(variant))
    with _search_root(variant) as root:
        for refresh in (False, True):
            seen: dict = {}
            evs = [_search(model, root, refresh, graph, seen)[0] for graph in (0, 1)]
            assert evs[1].repeats > 0, (variant, refresh)  # the graph search met the tree search's leaves


@pytest.mark.parametrize("variant", ENGINE_VARIANTS)
def test_a5_step_api_cached_equals_dense_on_every_variant(variant):
    """The same through the engine's search with register A5 (decision 7): ``CachedNetworkEvaluator``
    converts each leaf at the network's edge, strictly, and every leaf equals the dense block-causal
    path's (``NetworkEvaluator`` converts alike) or, with C3's root refresh, the two-level reference
    over its A5 view - in tree and graph mode, a leaf met twice evaluated twice alike."""
    model = _model(100 + ENGINE_VARIANTS.index(variant), piece_centric=True)
    with _search_root(variant) as root:
        for refresh in (False, True):
            seen: dict = {}
            evs = [_search(model, root, refresh, graph, seen)[0] for graph in (0, 1)]
            assert evs[1].repeats > 0, (variant, refresh)
            GAPS["a5 transient tokens"] = GAPS.get("a5 transient tokens", 0.0) + sum(e.transient for e in evs)


@pytest.mark.parametrize("variant", ["Standard - Two Timelines", "Misc - Timeline Battleground"])
def test_two_orders_of_one_action_through_the_step_api(variant):
    """Section 15.2 row 4 (C20, C21) engine-side: at a root with several boards to move, the
    tree search (its evaluation cache off) reaches one state by two orders of moves and sends
    both leaves to the cached path, whose store reached each along its own path - the
    two evaluations are bitwise identical (``_CachedAgainstDense``); the graph search (C11) meets
    the same state as a transposition hit, and every leaf it evaluates is bitwise the tree
    search's. Both readings of C3: the causal epoch and the root refresh."""
    model = _model(2)
    with _search_root(variant) as root:
        assert int(root.position().state.turn_state[0]) >= 2, "several boards to move"
        for refresh in (False, True):
            seen: dict = {}
            tree, _ = _search(model, root, refresh, 0, seen, playouts=64)
            graph, info = _search(model, root, refresh, 1, seen, playouts=64)
            assert tree.leaves > len(set(tree.keys)), (variant, refresh, "no state reached twice")
            assert info.transposition_hits > 0 and graph.repeats > 0, (variant, refresh)


# --- C3's anchor: the root leaf's input (issue 259) -------------------------------------------------

#: The splits a search expands its leaves under, and its legality settings: the default budget,
#: exact, the pseudo-legal seam (``legal_moves_only`` off: the leaves' moves are the pseudo-legal
#: ones, ``Game.position``'s default), and a budget that binds (no full check, 10 nodes: at these
#: roots its moves are neither the exact ones nor those of the budget with its two numbers swapped).
SPLITS = {"ply": T5D_SPLIT_BOARD_MOVE, "tree": T5D_SPLIT_TREE, "flat": T5D_SPLIT_FLAT}
BINDING = {"legality_checks": 0, "legality_nodes": 10}
LEGALITY = {
    "budgeted": {},
    "exact": {"legality_checks": T5D_NO_LIMIT, "legality_nodes": T5D_NO_LIMIT},
    "pseudo-legal-seam": {"legal_moves_only": 0},
    "binding": BINDING,
}
ANCHOR_VARIANTS = ("Standard - Two Timelines", "Misc - Timeline Battleground")


def _differing_root(variant: str, boards: int = 8) -> Game:
    """A copy of random play's first live turn start with ``boards`` boards or more whose
    pseudo-legal moves - ``Game.position``'s default expansion - are not the moves its search
    expands its leaves with (the legal ones at the search's default budget)."""
    from t5d.engine.search import Search, search_params

    p = search_params()
    for seed in range(5, 45):
        for g in _walk(variant, seed, boards=boards):
            info = g.info()
            if info.boards < boards or info.moves_made != 0:
                continue
            with Search(g) as probe:
                live = not probe.info().root_finished
            pseudo = g.position().state.moves
            leaf = g.position(legal_moves=True, legality_checks=p.legality_checks, legality_nodes=p.legality_nodes).state.moves
            if live and (pseudo.shape != leaf.shape or not np.array_equal(pseudo, leaf)):
                return g.copy()
    raise AssertionError(f"random play from {variant!r} reached no live turn start whose pseudo-legal and legal moves differ")


class _FirstLeaf:
    """Wraps an evaluator: the position its ``start`` was given, and the first leaf's position and
    evaluation (a fresh search's first leaf is its root)."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.started = self.first = self.first_eval = None

    def start(self, root):
        self.started = state_of(root)
        return self.inner.start(root)

    def __call__(self, positions):
        evs = self.inner(positions)
        if self.first is None:
            self.first, self.first_eval = state_of(positions[0]), evs[0]
        return evs


def _first_leaf(model, root: Game, params) -> _FirstLeaf:
    """One playout of a search from ``root``: its root leaf through the cached path with C3's root
    refresh."""
    from t5d.engine.search import Search

    ev = _FirstLeaf(CachedNetworkEvaluator(CachedEvaluator(model, CacheConfig(root_refresh=True))))
    with Search(root, params=params) as search:
        run_search(search, ev, playouts=1, batch_size=4)
        assert search.info().evaluations == 1
    return ev


@pytest.mark.parametrize("variant", ANCHOR_VARIANTS)
def test_the_root_refresh_anchors_at_the_root_leafs_input(variant):
    """C3's anchor (issue 259): ``start_epoch`` hands the evaluator's ``start`` the root leaf's own
    input. Under the ply split, the tree form and the flat form, at the search's default legality
    budget, exactly, and on the pseudo-legal seam, the position ``start`` gets has the first
    gathered leaf's - the root's - candidate moves (source, destination and promotion, in order),
    its edges (the move graph and the typed relations) and every input ``state_digest`` covers, and
    the epoch is anchored at it. Non-vacuous: at these roots ``Game.position()``'s default
    expansion - the pseudo-legal moves - is not the leaf's (mutant: the anchor built from it), and
    under the binding budget the leaf's moves are neither the exact expansion's nor the swapped
    budget's (mutants: the anchor's budget dropped, or its two numbers swapped)."""
    from t5d.engine.search import search_params

    model = _model(3)
    with _differing_root(variant) as root:
        pseudo = root.position().state
        exact = root.position(legal_moves=True, legality_checks=T5D_NO_LIMIT, legality_nodes=T5D_NO_LIMIT).state.moves
        swapped = root.position(legal_moves=True, legality_checks=BINDING["legality_nodes"], legality_nodes=BINDING["legality_checks"])
        swapped = swapped.state.moves
        checked = 0
        for split, flag in SPLITS.items():
            for name, legality in LEGALITY.items():
                ev = _first_leaf(model, root, search_params(seed=3, split=flag, eval_cache_entries=0, batch_size=4, **legality))
                a, b, what = ev.started, ev.first, (variant, split, name)
                assert np.array_equal(a.moves, b.moves) and np.array_equal(a.edges, b.edges), what
                assert state_digest(a) == state_digest(b) == ev.inner.epoch.anchor, what
                if split != "flat":  # the flat form's leaves offer no submit (the generator ends turns)
                    assert (a.submit_possible, a.submit_legal) == (b.submit_possible, b.submit_legal), what
                if name == "binding":  # the budget binds, and each of its numbers is read as itself
                    assert not np.array_equal(b.moves, exact) and not np.array_equal(b.moves, swapped), what
                else:
                    assert (not np.array_equal(pseudo.moves, b.moves)) == (name != "pseudo-legal-seam"), what
                checked += 1
        assert checked == len(SPLITS) * len(LEGALITY)


def test_the_anchor_follows_a_binding_legality_budget():
    """C3's anchor under a legality budget that changes the moves: at Two Timelines' differing root
    the budget (checks 0, nodes 10) binds - its leaf has 51 candidates where the pseudo-legal
    expansion has 52, the exact one 50 and the budget with its numbers swapped (10, 0) 50 - so the
    anchor has the leaf's moves only when ``start_epoch`` passes both numbers, each to its own
    parameter. Under the ply split and the tree form."""
    from t5d.engine.search import search_params

    model = _model(3)
    with _differing_root("Standard - Two Timelines") as root:
        exact = root.position(legal_moves=True, legality_checks=T5D_NO_LIMIT, legality_nodes=T5D_NO_LIMIT).state.moves
        swapped = root.position(legal_moves=True, legality_checks=10, legality_nodes=0).state.moves
        for split in (T5D_SPLIT_BOARD_MOVE, T5D_SPLIT_TREE):
            params = search_params(seed=3, split=split, eval_cache_entries=0, batch_size=4, **BINDING)
            ev = _first_leaf(model, root, params)
            a, b = ev.started, ev.first
            assert not np.array_equal(b.moves, exact) and not np.array_equal(b.moves, swapped), "the budget binds (non-vacuous)"
            assert np.array_equal(a.moves, b.moves) and np.array_equal(a.edges, b.edges), split
            assert state_digest(a) == state_digest(b) == ev.inner.epoch.anchor


def _logit_gap(a, b) -> float:
    """The largest gap between two evaluations' move, WDL and categorical logits."""
    return max(
        float(np.abs(np.asarray(getattr(a, n)) - np.asarray(getattr(b, n))).max(initial=0.0))
        for n in ("policy_logits", "wdl_logits", "value_logits")
    )


#: The root leaf against the dense pass: one function through two summation orders (measured under
#: 1e-6 on these roots, FP32, 2 layers), where the anchor built from the pseudo-legal expansion
#: misses by 2.4e-5 to 3.6e-4 - so the bound sits between them, tighter than ``_evals_close``'s
#: (2e-5 since 2026-11-29; 1e-4 before, which the smallest of those misses passed).
ROOT_DENSE_BOUND = 1e-5


@pytest.mark.parametrize("supersession", [R2, R1])
@pytest.mark.parametrize("variant", ANCHOR_VARIANTS)
def test_the_root_refresh_at_an_engine_root_is_the_dense_pass(variant, supersession):
    """C3 (section 7.9: "at the root the two-level mask reduces to full dense attention") on engine
    roots whose pseudo-legal and legal moves differ: with the root refresh, the cached path's
    evaluation of the root leaf - through the step API, under each split - is the dense pass over
    that leaf (``NetworkEvaluator(scope="dense")``) within ``ROOT_DENSE_BOUND``. The test's teeth, in
    the test: an epoch anchored on the pseudo-legal expansion (main before issue 259) has its
    history conditioned on another move graph, and its evaluation of the same leaf misses the dense
    pass by more than the bound."""
    from t5d.engine.search import search_params

    model = _model(5 + (supersession == R1), supersession_scope=supersession)
    dense = NetworkEvaluator(model, scope="dense")
    with _differing_root(variant) as root:
        for split, flag in SPLITS.items():
            ev = _first_leaf(model, root, search_params(seed=3, split=flag, eval_cache_entries=0, batch_size=4))
            assert ev.inner.epoch.kind == "root"
            want = dense([ev.first])[0]
            GAPS["step-api fp32"] = max(GAPS["step-api fp32"], _evals_close(ev.first_eval, want, (variant, split)))
            assert _logit_gap(ev.first_eval, want) < ROOT_DENSE_BOUND, (variant, split, _logit_gap(ev.first_eval, want))
        stale = CachedNetworkEvaluator(CachedEvaluator(model, CacheConfig(root_refresh=True)))
        stale.start(root.position())  # the pseudo-legal expansion: one state_digest with the leaf, other moves
        assert stale.epoch.anchor == state_digest(ev.first)
        assert _logit_gap(stale([ev.first])[0], want) > ROOT_DENSE_BOUND, (variant, "the stale anchor misses the dense pass")


def test_start_reopens_at_a_root_whose_moves_differ():
    """``start``'s shortcut (BUILD_LOG issue 274): one evaluator is started at a root under one legality
    policy - the pseudo-legal moves - then at the same root under another - the search's legal ones:
    one ``state_digest``, other moves and edges. The second start opens a root refresh of its own,
    whose root leaf is the dense pass over the legal input (it would miss it reading the first
    refresh's move graph - ``test_the_root_refresh_at_an_engine_root_is_the_dense_pass``'s stale
    anchor); started there again it continues that epoch, computing nothing; and the first epoch's
    entries are gone (issue 273)."""
    from t5d.engine.search import search_params

    model = _model(3)
    dense = NetworkEvaluator(model, scope="dense")
    p = search_params()
    with _differing_root("Standard - Two Timelines") as root:
        pseudo = root.position().state
        legal, again = (
            root.position(legal_moves=True, legality_checks=p.legality_checks, legality_nodes=p.legality_nodes).state for _ in range(2)
        )
        assert state_digest(pseudo) == state_digest(legal) and not np.array_equal(pseudo.moves, legal.moves)
        assert input_digest(pseudo) != input_digest(legal) == input_digest(again)
        ev = CachedNetworkEvaluator(CachedEvaluator(model, CacheConfig(root_refresh=True)))
        first = ev.start(pseudo)
        second = ev.start(legal)
        assert second is not first and second.anchor == first.anchor and second.key != first.key
        assert _logit_gap(ev([legal])[0], dense([legal])[0]) < ROOT_DENSE_BOUND
        computed = dict(ev.cached.store.computed)
        assert ev.start(again) is second and ev.cached.store.computed == computed
        assert {k[0] for k in ev.cached.store.entries} == {second.key}


# --- one store across games, epochs and searches --------------------------------------------------

TWO_VARIANTS = ("Standard", "Misc - Timeline Strategos")


@pytest.mark.parametrize("variant", TWO_VARIANTS)
def test_one_store_across_two_games_and_two_epochs(variant):
    """Row 1 with the store shared beyond one game and one epoch (section 7.2's content-addressed
    entries; C3's epochs): two games diverging from one start (random play's two seeds) through one
    store and one causal epoch, every state of both equal to its full pass - the second game reuses
    the first's entries only where a board and its whole past agree; then two root refreshes at
    two points of one game sharing one store - every board frozen at the first anchor is history
    of both, each epoch's entries its own refresh's - each later state equal to the two-level
    reference of its own anchor."""
    model = _model(41)
    games = [[p.state for p in _positions(variant, seed)] for seed in SEEDS]
    cached = CachedEvaluator(model)
    epoch = cached.root_epoch(games[0][0])
    for seed, states in zip(SEEDS, games, strict=True):
        for i, state in enumerate(states):
            _check(cached.evaluate(state, epoch), reference_output(model, state), what=(variant, "causal", seed, i))
    assert cached.store.hits > 0
    states = games[0]
    refreshed = CachedEvaluator(model, CacheConfig(root_refresh=True))
    anchors = (len(states) // 3, 2 * len(states) // 3)
    assert (~states[anchors[0]].is_head).any()
    for a in anchors:
        epoch = refreshed.root_epoch(states[a])
        for i in range(a, len(states), 2):
            ref = reference_output(model, states[i], anchor=states[a])
            _check(refreshed.evaluate(states[i], epoch), ref, what=(variant, "refresh", a, i))


@pytest.mark.parametrize("variant", TWO_VARIANTS)
def test_one_cached_evaluator_follows_its_search_to_a_new_root(variant):
    """C3 through the step API: one ``CachedNetworkEvaluator`` (root refresh on) serves a search
    at a root, then a search at the state after one more action - as self-play's fresh search per
    move does (C14) - and the second search's leaves equal the two-level reference anchored at
    the new root: ``start`` opens a new epoch when the root changes."""
    from t5d.engine.play import random_action
    from t5d.engine.search import Search

    model = _model(43)
    with _search_root(variant) as root:
        ev, _ = _search(model, root, True, 0, {})
        rng = np.random.default_rng(0)
        for _ in range(20):
            child = root.copy()
            child.set_legality(False)
            assert random_action(child, rng) > 0
            with Search(child) as probe:
                if not probe.info().root_finished:
                    break
            child.close()
        else:
            raise AssertionError("no live child")
        with child:
            first = ev.cached.epoch
            ev.seen = {}  # another root, another epoch: a leaf's evaluation may differ
            _search(model, child, True, 0, ev.seen, ev=ev)
            assert ev.cached.epoch is not first and ev.cached.epoch.anchor == state_digest(ev.root)


def test_boards_alike_but_for_a_marker_or_a_past_keep_their_own_entries():
    """Section 7.2's entry key on engine positions, through one store and one causal epoch: a
    board's identity holds its has-moved markers - two games from 5DFEN starts that differ only in
    a rook's marker, each played one move so that the start board is frozen - and a board's digest
    holds its past - Standard after 1. Nf3 Nf6 2. Ng1 Ng8 and after 1. Nc3 Nc6 2. Nb1 Nb8 (knights
    carry no marker), whose third-turn boards are alike with different pasts, frozen by 3. e4. Each
    state equals its full pass."""
    model = _model(47)
    cached = CachedEvaluator(model)
    epoch = None
    games = []
    for board in ("[1k2/4/4/R2K*:0:1:w]", "[1k2/4/4/R*2K*:0:1:w]"):
        with Game.from_fen([board]) as g:
            g.set_legality(False)
            g.expand(square_features="none")
            states = [g.position().state]
            g.apply(0)
            states.append(g.position().state)
            games.append(states)
    for pgn in ("1. Nf3 / Nf6\n2. Ng1 / Ng8\n3. e4 / e5\n", "1. Nc3 / Nc6\n2. Nb1 / Nb8\n3. e4 / e5\n"):
        with Game.from_pgn(f'[Board "Standard"]\n[Mode "5D"]\n\n{pgn}') as g:
            games.append([g.position().state] + [g.position().state for _ in g.replay()])
    x, y = games[0][0], games[1][0]
    assert np.array_equal(x.piece, y.piece) and int((x.moved != y.moved).sum()) == 1, "alike but for one marker"
    a, b = games[2][5], games[3][5]  # after 3. e4: the third turn's first board is frozen in both
    alike = [i for i in range(a.n_boards) if np.array_equal(a.piece[i], b.piece[i]) and a.half_turn[i] == b.half_turn[i] == 6]
    assert alike and not a.is_head[alike[0]], "a frozen board alike in both games, with different pasts"
    for g, states in enumerate(games):
        for i, state in enumerate(states):
            if epoch is None:
                epoch = cached.root_epoch(state)
            _check(cached.evaluate(state, epoch), reference_output(model, state), what=(g, i))


# --- every N2 switch, with the relations the engine builds ---------------------------------------


@pytest.mark.parametrize("flags", list(N2_FLAG_SETS))
def test_every_n2_switch_with_relations_on_three_variants(flags):
    """Row 1 under section 6's switches (B5, B9-B12, B15's no-table arm, B17, A8 with the
    structure), each network's positions converted with the relations it reads
    (``relations_for``) - attack, defence, pin, x-ray and check edges (B11, engine ABI round 3)
    among them - on three variants: 8x8 with an even start, 5x5 with three timelines, 4x4."""
    from t5d.engine import relations_for

    model = _model(7, **N2_FLAG_SETS[flags])
    rel = relations_for(model.cfg)
    types: set[int] = set()
    for variant in THREE_VARIANTS:
        positions = _positions(variant, seed=2, relations=rel)
        cached = CachedEvaluator(model)
        epoch = cached.root_epoch(positions[len(positions) // 3].state)
        for i, pos in enumerate(positions):
            types |= set(pos.state.edges[:, 2].tolist())
            _check(cached.evaluate(pos.state, epoch), reference_output(model, pos.state), what=(flags, variant, i))
    want = {RELATION_IDS["move"]} | {RELATION_IDS[r] for r in rel}
    assert types == want, (flags, sorted(types), sorted(want))


# --- F1 in BF16 -------------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("variant", ["Standard - Turn Zero", "Standard - Reversed Royalty", "Misc - Timeline Strategos"])
def test_f1_bf16_cached_on_three_variants(variant):
    """F1 as shipped but block-causal (BF16 trunk, 16 layers): cached against the BF16 full pass
    on random play, at ``test_network.py``'s BF16 bounds (``test_f1_cached_on_a_real_position``) -
    the T0 board, the royal queen beside a common king, the unicorn."""
    model = build_model(NetConfig(attn_scope="block_causal"), seed=0).eval()
    positions = _positions(variant, seed=3)[::2]
    special = {"Standard - Turn Zero": "the T0 board", "Standard - Reversed Royalty": "Y", "Misc - Timeline Strategos": "U"}[variant]
    if special in PIECE_IDS:
        assert any((p.state.piece == PIECE_IDS[special]).any() for p in positions), special
    else:
        assert any((p.state.half_turn < 2).any() for p in positions), special  # the T0 board: Black's turn 0, half-turn 1
    cached = CachedEvaluator(model)
    epoch = cached.root_epoch(positions[len(positions) // 3].state)
    for i, pos in enumerate(positions):
        out = cached.evaluate(pos.state, epoch)
        ref = reference_output(model, pos.state)
        err = (out.trunk - ref.trunk).float()
        v = out.move_valid
        gaps = {
            "bf16 trunk rms": float(err.pow(2).mean().sqrt()),
            "bf16 trunk max": float(err.abs().max()),
            "bf16 policy": float((out.policy_logits[v] - ref.policy_logits[v]).abs().max()) if bool(v.any()) else 0.0,
            "bf16 value": float((out.value_logits - ref.value_logits).abs().max()),
        }
        for k, g in gaps.items():
            GAPS[k] = max(GAPS.get(k, 0.0), g)
        bounds = {"bf16 trunk rms": 8e-3, "bf16 trunk max": 5e-2, "bf16 policy": 3e-2, "bf16 value": 5e-3}
        assert all(gaps[k] < b for k, b in bounds.items()), (variant, i, gaps)
        assert torch.isfinite(out.value_logits).all()
