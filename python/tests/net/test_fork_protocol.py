"""Section 15.2's C3a row under the full protocol: "A refresh fork leaves sibling subtrees unchanged |
Copy-on-write isolation | C3a".

``test_cache.py::test_refresh_fork_leaves_siblings_unchanged`` holds the row on one root (the
"standard" geometry, seed 6, the default C20 reading). Section 15.2's protocol asks for several
seeds and the adversarial constructions; this module runs the same assertions over them - the
duplicated, deep-travel, many-timeline, small-board and even-start geometries of ``test_cache.py``,
and positions on 3x3, 4x4, 6x6 and 7x7 boards (``BOARD_SIZES``, since 2026-11-29: with the 8x8 and
5x5 of those geometries, every square size the rulebook's variants use), three seeds each, both C20
readings, and under each seed both parent epochs, the causal and the root-refreshed one - with no
change to the code under test (the gate lane's done-means audit, 2026-10-24). Per commit each seed
runs one parent (causal for the even seeds, root-refreshed for seed 1 - all the row ran until
2026-11-28), the added board sizes under the default C20 reading alone; the rest is ``slow``.

The assertions are the row's: a node refresh forks a new epoch for its subtree; the sibling
subtree's evaluations are bitwise unchanged, the parent epoch's store entries untouched (same keys,
same tensors), and every node of the forked subtree equals the two-level mask anchored at the
refreshed node (FP32, ``test_cache.py``'s tolerances).

What the row cannot be run on yet: an engine variant. The protocol's "every variant" has no refresh
fork to meet - the engine's search has no refresh ladder and its evaluator refuses the node-refresh
flag (BUILD_LOG issue 271; ``tests/engine/test_phase_form.py::test_the_engine_path_refuses_node_refreshes``)
- so a fork exists only in the search-tree fixture, on synthetic positions. That part of the row,
and only that part, waits on issue 271. The board sizes never did: the fixture's synthetic positions
take any size, and until 2026-11-29 the module ran 8x8 and 5x5 alone because no one had added the
others (the review of 2026-11-29, M-3). (No turn-zero board: the fixture's positions have none.)
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from t5d.net import synthetic_state
from t5d.net.cache import CacheConfig, CachedEvaluator, reference_output
from t5d.net.tree import Multiverse, SearchTree
from tests.net.test_cache import R1, R2, _close, _identical, _jump_targets, _model, _random_moves
from tests.net.test_cache import _root as _cache_root

#: The board sizes ``test_cache.py``'s geometries lack (they have 8x8 and 5x5): roots of their own, drawn
#: as those are (``synthetic_state``), with enough boards and timelines for a past board to jump into
#: and a second timeline to play on.
BOARD_SIZES = {
    "board_3x3": dict(n=10, kw=dict(n_timelines=3, width=3, height=3)),
    "board_4x4": dict(n=12, kw=dict(n_timelines=4, width=4, height=4)),
    "board_6x6": dict(n=12, kw=dict(n_timelines=4, width=6, height=6)),
    "board_7x7": dict(n=14, kw=dict(n_timelines=4, width=7, height=7)),
}
GEOMETRIES = ("duplicated", "deep_travel", "many_timelines", "small_board", "even_start", *BOARD_SIZES)
SEEDS = (0, 1, 2)


def _root(geometry: str, seed: int) -> Multiverse:
    """``test_cache.py``'s root for its geometries; for ``BOARD_SIZES``, the same draw on that size."""
    if geometry not in BOARD_SIZES:
        return _cache_root(geometry, seed)
    spec = BOARD_SIZES[geometry]
    root = Multiverse.from_state(synthetic_state(1000 + seed, spec["n"], **spec["kw"]), seed=seed)
    assert (root.state().width, root.state().height) == (spec["kw"]["width"], spec["kw"]["height"]), geometry
    return root


def _forked_tree(model, geometry: str, root_refresh: bool, seed: int):
    """A root with two sibling subtrees - A, reached by a jump into a past board (it branches),
    and B, by a physical move on another timeline - each two levels deep with boards superseded
    inside it (``test_cache.py``'s construction, on any geometry)."""
    root = _root(geometry, seed)
    cfg = CacheConfig(root_refresh=root_refresh, node_refresh=True, refresh_visit_threshold=3)
    tree = SearchTree(CachedEvaluator(model, cfg), root)
    ps = sorted(root.heads())
    jump = next(((p, k) for p in ps for k in _jump_targets(root, p) if not root.is_head(k)), None)
    assert jump is not None, (geometry, seed, "no past board to jump into")
    p, past = jump
    a = tree.child(tree.root, ("jump", p, past))
    b = tree.child(tree.root, ("physical", next(q for q in ps if q != p)))
    for parent in (a, b):
        rng = np.random.default_rng(seed + len(tree.root.children))
        node = parent
        for move in _random_moves(parent.universe, rng, 3, jump_prob=0.3):
            node = tree.child(node, move)
        tree.child(parent, ("physical", sorted(parent.universe.heads())[-1]))
    return tree, a, b


def _cases():
    """Every geometry, both C20 readings, both parents. Per commit: each seed's parent by seed, on
    ``test_cache.py``'s geometries under both readings and on ``BOARD_SIZES`` under the default one
    (``causal_past``; 17 s here); the rest is ``slow``."""
    for other_parent in (False, True):
        for supersession in (R2, R1):
            for geometry in GEOMETRIES:
                slow = other_parent or (geometry in BOARD_SIZES and supersession != R2)
                ids = f"{geometry}-{supersession}-{'other-parent' if other_parent else 'parent-by-seed'}"
                yield pytest.param(geometry, supersession, other_parent, marks=[pytest.mark.slow] if slow else [], id=ids)


@pytest.mark.parametrize(("geometry", "supersession", "other_parent"), list(_cases()))
def test_refresh_fork_leaves_siblings_unchanged_under_the_protocol(geometry, supersession, other_parent):
    """(c) of ``test_cache.py`` on every adversarial geometry and every board size from 3x3 to 8x8,
    three seeds, both C20 readings, and each parent epoch on every seed: causal for even seeds and
    root-refreshed for odd ones ("parent-by-seed"), and the other way round ("other-parent", slow)."""
    for seed in SEEDS:
        root_refresh = bool(seed % 2) != other_parent
        model = _model(20 + seed, supersession_scope=supersession)
        tree, a, b = _forked_tree(model, geometry, root_refresh, seed)
        store = tree.evaluator.store
        nodes = list(tree.nodes())
        before = {id(n): tree.evaluate(n) for n in nodes}
        old = tree.root.epoch
        snapshot = {k: (e.kv.clone(), e.out.clone()) for k, e in store.entries.items() if k[0] == old.key}
        new = tree.refresh(a)
        what = (geometry, supersession, seed, root_refresh)
        assert a.epoch is new and new.parent is old and new.kind == "node", what
        assert all(d.epoch is new for d in a.descendants()), what
        assert tree.root.epoch is old and b.epoch is old and all(d.epoch is old for d in b.descendants()), what
        after = {id(n): tree.evaluate(n) for n in nodes}
        forked = {id(a)} | {id(d) for d in a.descendants()}
        changed = 0
        for n in nodes:
            if id(n) in forked:
                changed += not torch.allclose(before[id(n)].trunk, after[id(n)].trunk, atol=1e-3)
                _close(after[id(n)], reference_output(model, n.state, anchor=a.state), what=what)
            else:
                assert _identical(before[id(n)], after[id(n)]), what
        assert changed == len(forked), (what, "every forked node's evaluation moved with its epoch")
        assert set(store.epoch_keys(old.key)) == set(snapshot), (what, "the parent epoch gained or lost no entry")
        for k, (kv, out) in snapshot.items():
            assert torch.equal(store[k].kv, kv) and torch.equal(store[k].out, out), what
        assert all(k[0] in (old.key, new.key) for k in store.entries), what
