// The main search under allocation failure, the second round (t5d/mcts.hpp;
// build-log issue 600's review round): the tests of the review of lane
// fix535's c61ed3a - most of them its own probes, adopted (its mutation pass,
// P1-P13) - each section naming the finding it answers.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

#include "t5d/assets.hpp"
#include "t5d/ladder.hpp"
#include "t5d/mcts.hpp"
#include "t5d/search.hpp"
#include "t5d/turngen.hpp"
#include "t5d/variants.hpp"
#include "test_alloc.hpp"
#include "test_framework.hpp"
#include "test_positions.hpp"

using namespace t5d;
using namespace t5d::mcts;

namespace {

GameState start(const char* name) { return variant_start(*find_variant(name)); }

// A position `actions` legal actions into a variant (each the first listed).
GameState after(const char* name, int actions) {
  GameState s = start(name);
  for (int a = 0; a < actions; ++a) {
    const ActionList list = list_legal_actions(s, 1, Detector::Hypercuboid);
    if (list.actions.empty()) break;
    s = list.actions.front().result;
  }
  return s;
}

// A split, tree or graph, the verification ladder off (its jobs answer on
// other threads, and what arrives when changes what a call allocates).
SearchParams base(TurnSplit split, bool graph) {
  SearchParams p;
  p.expand.square_features = SquareFeatures::None;
  p.batch_size = 8;
  p.split = split;
  p.graph = graph;
  p.hunt = false;
  p.settling = false;
  p.asset_map = false;
  return p;
}

const char* split_name(TurnSplit s) {
  return s == TurnSplit::Flat ? "flat" : s == TurnSplit::Tree ? "tree-form" : "ply";
}

// The allocations `f` makes on this thread: test_alloc's countdown armed out
// of reach, and read back.
template <class F>
long long allocations_of(F&& f) {
  constexpr long long kFar = std::numeric_limits<long long>::max();
  const t5d_test::alloc::FailAfter far(kFar);
  f();
  return kFar - t5d_test::alloc::fail_countdown;
}

// `f` with its allocation `k` failing: whether it threw std::bad_alloc - and a
// fault that fired must come out of the call (review finding L8: a failure
// swallowed would never reach the caller as T5D_ERR_MEMORY).
template <class F>
bool faulted(long long k, F&& f) {
  bool threw = false;
  bool fired = false;
  {
    const t5d_test::alloc::FailAfter fault(k);
    try {
      f();
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    fired = t5d_test::alloc::fail_countdown < 0;
  }
  CHECK(threw || !fired);
  return threw;
}

std::uint64_t sum_edges(const Search& s) {
  std::uint64_t e = 0;
  for (NodeId id = 0; id < s.node_count(); ++id) e += s.node(id).edge_count;
  return e;
}

std::uint64_t expanded_nodes(const Search& s) {
  std::uint64_t e = 0;
  for (NodeId id = 0; id < s.node_count(); ++id) e += s.node(id).expanded ? 1u : 0u;
  return e;
}

// D2's flat form, after a fault: what is wrong with the nodes - one count per
// stuck node (every turn start here has turns), per node whose priors are not
// the softmax of its turn scores (FlatPrior::Generated, no steering: each
// turn's logit is its score, as a float), per node marked complete while a
// full listing has more turns.
std::size_t flat_wrongs(const Search& s) {
  struct Even final : public TurnScorer {
    double leave(int) const override { return 0.0; }
    double move(const Move&, int) const override { return 0.0; }
  };
  std::size_t wrong = 0;
  for (NodeId id = 0; id < s.node_count(); ++id) {
    const NodeView v = s.node(id);
    if (v.stuck) ++wrong;
    if (v.expanded && v.edge_count > 0) {
      double sum = 0;
      double top = -std::numeric_limits<double>::infinity();
      for (std::size_t i = 0; i < v.edge_count; ++i) top = std::max(top, s.edge(id, i).logit);
      double z = 0;
      for (std::size_t i = 0; i < v.edge_count; ++i) z += std::exp(s.edge(id, i).logit - top);
      bool off = false;
      for (std::size_t i = 0; i < v.edge_count; ++i) {
        const EdgeView e = s.edge(id, i);
        sum += e.prior;
        const double want = std::exp(e.logit - top) / z;
        if (!(e.prior > 0) || std::abs(e.prior - want) > 1e-5 * want + 1e-12) off = true;
      }
      if (!(std::abs(sum - 1.0) < 1e-9) || off) ++wrong;
    }
    if (!v.expanded || !v.children_complete) continue;
    const Even even;
    TurnGenerator listing(*v.state, even, s.params().flat_unit);
    std::size_t all = 0;
    while (listing.next()) ++all;
    if (all != v.edge_count) ++wrong;
  }
  return wrong;
}

// The ladder tests' asset position (test_ladder.cpp): the White queen's board
// in turn 1 flagged, the king's travel move onto it boosted.
GameState asset_position() {
  return t5d_test::game({"[k4/5/5/5/Q3K:0:1:w]", "[k4/5/5/5/4K:0:1:b]", "[k4/5/5/5/3K1:0:2:w]"}, BoardSize{5, 5});
}

// The synchronous ladder with its asset map and no job (test_ladder.cpp's
// sync_params with Hunt and the settling scans off), under the flat form.
SearchParams flat_steered() {
  SearchParams p;
  p.expand.square_features = SquareFeatures::None;
  p.synchronous = true;
  p.hunt = false;
  p.settling = false;
  p.split = TurnSplit::Flat;
  return p;
}

}  // namespace

// ---- L8: every fault that fires comes out of the call -------------------------------------------

TEST(mcts_fault_every_injected_fault_surfaces) {
  // Nothing in the search catches an allocation failure for good: every catch
  // puts back what it changed and rethrows (the C API turns it into
  // T5D_ERR_MEMORY). A call that returns after the injected fault fired
  // swallowed it (review finding L8; the review's P7). Every allocation of a
  // gather, a deliver, advance and advance_to (strided past 1,500 points),
  // each on a fresh search, under every split - the ladder off, and on with
  // its asset map and its asynchronous jobs (their own threads' allocations
  // take no part in this thread's countdown; the asset map, on this thread,
  // rethrows since review finding L12).
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  const GameState far = after("Standard - Two Timelines", 3);
  struct Arm {
    TurnSplit split;
    bool graph;
    bool ladder;
  };
  for (const Arm& arm : {Arm{TurnSplit::BoardMove, true, false}, Arm{TurnSplit::BoardMove, false, false},
                         Arm{TurnSplit::Tree, false, false}, Arm{TurnSplit::Tree, true, false},
                         Arm{TurnSplit::Flat, true, false},
                         Arm{TurnSplit::Flat, false, false}, Arm{TurnSplit::BoardMove, false, true},
                         Arm{TurnSplit::Flat, false, true}}) {
    SearchParams p = base(arm.split, arm.graph);
    if (arm.ladder) {
      p.hunt = true;
      p.settling = true;
      p.asset_map = true;
      p.verification_threads = 1;
    }
    const GameState root = start("Standard - Two Timelines");
    const auto prepared = [&] {
      Search s(root, p);
      s.run(*uniform, Limits{24});
      return s;
    };
    std::size_t faults = 0;
    for (int op = 0; op < 4; ++op) {
      const std::size_t leaves = arm.split == TurnSplit::Flat ? 2 : 8;
      const auto setup = [&](Search& s, std::vector<Evaluation>& ev) {
        if (op != 1) return;
        (void)s.gather(leaves);
        ev.resize(s.requests().size());
        uniform->evaluate(s.requests(), ev);
      };
      const auto act = [&](Search& s, std::vector<Evaluation>& ev) {
        switch (op) {
          case 0: (void)s.gather(leaves); break;
          case 1: s.deliver(ev); break;
          case 2: s.advance(s.choose().index); break;
          default: s.advance_to(far, 0); break;
        }
      };
      long long total = 0;
      {
        Search s = prepared();
        std::vector<Evaluation> ev;
        setup(s, ev);
        if (op == 1 && ev.empty()) continue;
        total = allocations_of([&] { act(s, ev); });
      }
      const long long stride = total > 3000 ? 1 + total / 1500 : 1;
      for (long long k = 0; k < total; k += stride) {
        Search s = prepared();
        std::vector<Evaluation> ev;
        setup(s, ev);
        const bool threw = faulted(k, [&] { act(s, ev); });  // a fault that fired, thrown
        if (op == 0 && !threw) s.abandon();
        faults += threw ? 1u : 0u;
        CHECK_NOTHROW(s.check_invariants());
      }
    }
    std::printf("  %s %s, ladder %s: %zu faults, each thrown\n", split_name(arm.split), arm.graph ? "graph" : "tree",
                arm.ladder ? "on" : "off", faults);
    CHECK(faults > 0);
  }
}

// ---- L12: the asset map's allocation failures, through the search -------------------------------

TEST(mcts_fault_the_asset_maps_failures_reach_the_caller) {
  // assess_board caught every std::exception - std::bad_alloc included - so a
  // failure inside the asset map's assessment never reached the search's
  // caller, and the map kept the material-only fallback for the ladder's life
  // (review finding L12; the map's own test is in test_assets.cpp). Through
  // the search - the asset map on, the flat form steering every expansion -
  // every allocation of a delivery after 0 to 8 playouts, each on a fresh
  // search: each fault that fires is thrown (faulted's check), and the search
  // keeps every invariant.
  const GameState s0 = asset_position();
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  const SearchParams p = flat_steered();
  std::size_t faults = 0;
  for (const std::uint64_t n : {0u, 1u, 2u, 3u, 5u, 8u}) {
    const auto prepared = [&] {
      Search s(s0, p);
      if (n > 0) s.run(*uniform, Limits{n});
      (void)s.gather(1);
      return s;
    };
    long long total = 0;
    {
      Search s = prepared();
      std::vector<Evaluation> ev(s.requests().size());
      if (ev.empty()) continue;
      uniform->evaluate(s.requests(), ev);
      total = allocations_of([&] { s.deliver(ev); });
    }
    for (long long k = 0; k < total; ++k) {
      Search s = prepared();
      std::vector<Evaluation> ev(s.requests().size());
      uniform->evaluate(s.requests(), ev);
      faults += faulted(k, [&] { s.deliver(ev); }) ? 1u : 0u;  // each fault thrown
      CHECK_NOTHROW(s.check_invariants());
    }
  }
  std::printf("  the asset map in the search: %zu delivery faults, each thrown\n", faults);
  CHECK(faults > 0);
}

// ---- M1: a batch whose request list or buffers fail ---------------------------------------------

TEST(mcts_fault_a_batch_whose_requests_or_buffers_fail_is_abandoned) {
  // gather filled its request list after its try, and run sized its evaluation
  // buffers before its own: a failure there left the batch waiting - the
  // leaves pending, virtual loss on their paths, the requests cut short - and
  // every later gather and run refused ("a batch is waiting") until abandon
  // (review finding M1; the list grows whenever a gather asks more than any
  // before it). Every allocation of a fresh search's first gather, of its
  // second, and of run(16), each on a fresh search: the search keeps every
  // invariant and the next gather or run goes through, with no abandon.
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  struct Arm {
    TurnSplit split;
    bool graph;
    const char* variant;
  };
  for (const Arm& arm : {Arm{TurnSplit::BoardMove, false, "Standard - Two Timelines"},
                         Arm{TurnSplit::BoardMove, true, "Standard - Two Timelines"},
                         Arm{TurnSplit::Tree, false, "Standard - Two Timelines"},
                         Arm{TurnSplit::Tree, true, "Standard - Two Timelines"},
                         Arm{TurnSplit::Flat, false, "Standard"}, Arm{TurnSplit::Flat, true, "Standard"}}) {
    const SearchParams p = base(arm.split, arm.graph);
    const GameState root = start(arm.variant);
    const auto deliver_all = [&](Search& s) {
      std::vector<Evaluation> ev(s.requests().size());
      if (ev.empty()) return;
      uniform->evaluate(s.requests(), ev);
      s.deliver(ev);
    };
    std::size_t faults[3] = {0, 0, 0};
    long long totals[3] = {0, 0, 0};
    for (int phase = 0; phase < 3; ++phase) {
      // phase 0: the first gather; 1: the second (after the first's batch); 2: run(16).
      const auto prepared = [&] {
        Search s(root, p);
        if (phase == 1) {
          (void)s.gather(8);
          deliver_all(s);
        }
        return s;
      };
      const auto act = [&](Search& s) {
        if (phase == 2) {
          s.run(*uniform, Limits{16});
        } else {
          (void)s.gather(8);
        }
      };
      {
        Search s = prepared();
        totals[phase] = allocations_of([&] { act(s); });
      }
      for (long long k = 0; k < totals[phase]; ++k) {
        Search s = prepared();
        const bool threw = faulted(k, [&] { act(s); });
        if (!threw) continue;
        ++faults[phase];
        CHECK_NOTHROW(s.check_invariants());  // no batch waiting
        if (phase == 2) {
          CHECK_NOTHROW(s.run(*uniform, Limits{16}));  // no abandon first
        } else {
          CHECK_NOTHROW((void)s.gather(8));
          deliver_all(s);
        }
        CHECK_NOTHROW(s.check_invariants());
      }
    }
    std::printf("  %s %s: first gather %lld allocations (%zu faults), second %lld (%zu), run(16) %lld (%zu)\n",
                split_name(arm.split), arm.graph ? "graph" : "tree", totals[0], faults[0], totals[1], faults[1],
                totals[2], faults[2]);
    CHECK(faults[0] > 0);
    CHECK(faults[1] > 0);
    CHECK(faults[2] > 0);
  }
}

// ---- M2: a failed pull leaves its node as it found it -------------------------------------------

TEST(mcts_fault_a_failed_pull_leaves_its_node_as_it_found_it) {
  // pull_turns puts back the node's turns and priors as it found them (the
  // review's P3). Every allocation of one gather of a single leaf, each on a
  // fresh search, against an untouched twin: every node both hold with as many
  // turns in both has the twin's priors and logits bit for bit (a pull that
  // threw, or none), and the root's side tables too; and densely, no node
  // stuck, every node's priors the softmax of its turn scores, no node
  // complete with a turn missing.
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  for (const char* variant : {"Standard", "Standard - Two Timelines"}) {
    for (const bool graph : {false, true}) {
      SearchParams p = base(TurnSplit::Flat, graph);
      p.root_noise = true;  // the root's noise-free scores too
      const GameState root = start(variant);
      const std::uint64_t playouts = std::string(variant) == "Standard" ? 60u : 24u;
      const auto prepared = [&] {
        Search s(root, p);
        s.run(*uniform, Limits{playouts});
        return s;
      };
      const Search twin = prepared();
      long long total = 0;
      {
        Search s = prepared();
        total = allocations_of([&] { (void)s.gather(1); });
      }
      std::size_t faults = 0;
      std::size_t changed = 0;
      std::size_t wrong = 0;
      std::size_t compared = 0;
      for (long long k = 0; k < total; ++k) {
        Search s = prepared();
        const bool threw = faulted(k, [&] { (void)s.gather(1); });
        if (!threw) s.abandon();
        faults += threw ? 1u : 0u;
        CHECK_NOTHROW(s.check_invariants());
        wrong += flat_wrongs(s);
        for (NodeId id = 0; id < twin.node_count(); ++id) {
          const NodeView a = s.node(id);
          const NodeView b = twin.node(id);
          if (!a.expanded || !b.expanded || a.edge_count != b.edge_count) continue;
          ++compared;
          for (std::size_t i = 0; i < a.edge_count; ++i) {
            const EdgeView x = s.edge(id, i);
            const EdgeView y = twin.edge(id, i);
            if (std::memcmp(&x.prior, &y.prior, sizeof(double)) != 0 ||
                std::memcmp(&x.logit, &y.logit, sizeof(double)) != 0) {
              ++changed;
              break;
            }
          }
        }
        const std::vector<RootChild> rc = s.root_children();
        const std::vector<RootChild> tc = twin.root_children();
        if (rc.size() == tc.size()) {
          for (std::size_t i = 0; i < rc.size(); ++i) {
            if (rc[i].prior_noise_free != tc[i].prior_noise_free || rc[i].prior_unsteered != tc[i].prior_unsteered) {
              ++changed;
              break;
            }
          }
        }
      }
      std::printf("  flat %s %s: %lld allocations, %zu faults, %zu node comparisons, %zu changed, %zu wrong\n",
                  variant, graph ? "graph" : "tree", total, faults, compared, changed, wrong);
      CHECK_EQ(changed, std::size_t{0});
      CHECK_EQ(wrong, std::size_t{0});
      CHECK(faults > 0);
    }
  }
}

TEST(mcts_fault_a_failed_root_pull_leaves_the_root_as_it_was) {
  // The root's later pulls run flat_priors' root block - I15's and E10's side
  // tables, the per-edge counts grown (review finding M2; the review's P3b).
  // Searches of N playouts, N where the next gather of one leaf widens the root
  // (fault-free); every allocation of that gather, each on a fresh search,
  // against the untouched twin: where the root's turns did not grow, its
  // priors, logits and side tables - noise-free, unsteered, boost, steered
  // visits, PV flags - are the twin's bit for bit; and the checks of the test
  // above.
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  for (const bool graph : {false, true}) {
    SearchParams p = base(TurnSplit::Flat, graph);
    p.root_noise = true;
    const GameState root = start("Standard - Two Timelines");
    std::size_t sizes = 0;
    std::size_t faults = 0;
    std::size_t compared = 0;
    std::size_t changed = 0;
    std::size_t wrong = 0;
    for (std::uint64_t n = 8; n < 160 && sizes < 3; ++n) {
      const auto prepared = [&] {
        Search s(root, p);
        s.run(*uniform, Limits{n});
        return s;
      };
      const Search twin = prepared();
      {
        Search s = prepared();
        (void)s.gather(1);
        s.abandon();
        if (s.node(s.root()).edge_count == twin.node(twin.root()).edge_count) continue;
      }
      ++sizes;
      long long total = 0;
      {
        Search s = prepared();
        total = allocations_of([&] { (void)s.gather(1); });
      }
      for (long long k = 0; k < total; ++k) {
        Search s = prepared();
        const bool threw = faulted(k, [&] { (void)s.gather(1); });
        if (!threw) s.abandon();
        faults += threw ? 1u : 0u;
        CHECK_NOTHROW(s.check_invariants());
        wrong += flat_wrongs(s);
        if (s.node(s.root()).edge_count != twin.node(twin.root()).edge_count) continue;
        ++compared;
        const std::vector<RootChild> a = s.root_children();
        const std::vector<RootChild> b = twin.root_children();
        bool same = a.size() == b.size();
        for (std::size_t i = 0; same && i < a.size(); ++i) {
          same = std::memcmp(&a[i].prior, &b[i].prior, sizeof(double)) == 0 &&
                 std::memcmp(&a[i].prior_noise_free, &b[i].prior_noise_free, sizeof(double)) == 0 &&
                 std::memcmp(&a[i].prior_unsteered, &b[i].prior_unsteered, sizeof(double)) == 0 &&
                 std::memcmp(&a[i].boost, &b[i].boost, sizeof(double)) == 0 &&
                 a[i].steered_visits == b[i].steered_visits && a[i].was_pv == b[i].was_pv;
        }
        for (std::size_t i = 0; same && i < s.node(s.root()).edge_count; ++i) {
          const EdgeView x = s.edge(s.root(), i);
          const EdgeView y = twin.edge(twin.root(), i);
          same = std::memcmp(&x.prior, &y.prior, sizeof(double)) == 0 &&
                 std::memcmp(&x.logit, &y.logit, sizeof(double)) == 0;
        }
        if (!same) ++changed;
      }
    }
    std::printf("  flat %s, root noise: %zu search sizes widening the root, %zu faults, %zu roots compared, %zu "
                "changed, %zu wrong\n",
                graph ? "graph" : "tree", sizes, faults, compared, changed, wrong);
    CHECK(sizes > 0);
    CHECK_EQ(changed, std::size_t{0});
    CHECK_EQ(wrong, std::size_t{0});
  }
}

TEST(mcts_fault_a_failed_exhausting_pull_leaves_the_node_incomplete) {
  // The one pull whose rollback must clear children_complete - H37's only guard
  // on this route (review finding M2; the review's P3c): a later pull that
  // generates a node's last turns, so that the generator is exhausted and the
  // node marked complete, and then fails in flat_priors. From Standard (about
  // 20 turns a node: with widening, a node's third visit generates its last),
  // at the default widening: every search of 3 to 9 playouts whose next gather
  // of one leaf completes a node (fault-free), every allocation of that gather
  // on a fresh search - no node complete with a turn missing (a full listing),
  // no node stuck, priors the softmax of the turn scores.
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  for (const bool graph : {false, true}) {
    const SearchParams p = base(TurnSplit::Flat, graph);
    const GameState root = start("Standard");
    std::size_t sizes = 0;
    std::size_t faults = 0;
    std::size_t wrong = 0;
    for (std::uint64_t n = 3; n <= 9; ++n) {
      const auto prepared = [&] {
        Search s(root, p);
        s.run(*uniform, Limits{n});
        return s;
      };
      const Search twin = prepared();
      bool completes = false;
      {
        Search s = prepared();
        (void)s.gather(1);
        s.abandon();
        for (NodeId id = 0; id < twin.node_count(); ++id) {
          const NodeView a = twin.node(id);
          if (a.expanded && !a.children_complete && s.node(id).children_complete) completes = true;
        }
      }
      if (!completes) continue;
      ++sizes;
      long long total = 0;
      {
        Search s = prepared();
        total = allocations_of([&] { (void)s.gather(1); });
      }
      for (long long k = 0; k < total; ++k) {
        Search s = prepared();
        const bool threw = faulted(k, [&] { (void)s.gather(1); });
        if (!threw) s.abandon();
        faults += threw ? 1u : 0u;
        CHECK_NOTHROW(s.check_invariants());
        wrong += flat_wrongs(s);
      }
    }
    std::printf("  flat %s: %zu search sizes (3-9 playouts) whose next leaf completes a node, %zu faults, %zu wrong\n",
                graph ? "graph" : "tree", sizes, faults, wrong);
    CHECK(sizes > 0);
    CHECK(faults > 0);
    CHECK_EQ(wrong, std::size_t{0});
  }
}

TEST(mcts_fault_an_undone_expansion_leaves_a_fresh_leaf) {
  // expand_flat's undo leaves "the node a leaf again, as it came" (the review's
  // P6): every allocation of a deliver, each on a fresh search - every node
  // not expanded reads as a node never expanded: no turn, k0 and instantiated
  // at their defaults, its children "complete" (the default), not stuck.
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  for (const bool graph : {false, true}) {
    const SearchParams p = base(TurnSplit::Flat, graph);
    const GameState root = start("Standard");
    const auto prepared = [&] {
      Search s(root, p);
      s.run(*uniform, Limits{16});
      (void)s.gather(4);
      return s;
    };
    long long total = 0;
    {
      Search s = prepared();
      std::vector<Evaluation> ev(s.requests().size());
      uniform->evaluate(s.requests(), ev);
      total = allocations_of([&] { s.deliver(ev); });
    }
    std::size_t faults = 0;
    std::size_t unlike = 0;
    for (long long k = 0; k < total; ++k) {
      Search s = prepared();
      std::vector<Evaluation> ev(s.requests().size());
      uniform->evaluate(s.requests(), ev);
      faults += faulted(k, [&] { s.deliver(ev); }) ? 1u : 0u;
      CHECK_NOTHROW(s.check_invariants());
      for (NodeId id = 0; id < s.node_count(); ++id) {
        const NodeView v = s.node(id);
        if (v.expanded) continue;
        if (v.edge_count != 0 || v.k0 != 1.0 || v.instantiated != 0 || !v.children_complete || v.stuck) ++unlike;
      }
    }
    std::printf("  flat %s: a deliver of %lld allocations, %zu faults, %zu unexpanded nodes unlike a fresh leaf\n",
                graph ? "graph" : "tree", total, faults, unlike);
    CHECK_EQ(unlike, std::size_t{0});
    CHECK(faults > 0);
  }
}

// ---- L6: the counts the rollbacks restore -------------------------------------------------------

TEST(mcts_fault_counts_describe_the_nodes_made) {
  // make_node and unmake_last_node restore the counts classify() makes (review
  // finding L6; the review's P1). Every count is recounted from the nodes held:
  // the verdicts by asking the detector again under the search's own budget (a
  // node budget: deterministic), the turn caps and game ends from the nodes'
  // terminals - with a detector given no budget (every verdict Unknown) and a
  // turn cap that caps every turn start after Black's first. Every allocation
  // of one gather, each on a fresh search.
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  struct Arm {
    TurnSplit split;
    bool graph;
    std::size_t leaves;
  };
  for (const Arm& arm : {Arm{TurnSplit::BoardMove, true, 8}, Arm{TurnSplit::BoardMove, false, 8},
                         Arm{TurnSplit::Flat, true, 2}, Arm{TurnSplit::Flat, false, 2}}) {
    SearchParams p = base(arm.split, arm.graph);
    p.mate_nodes = 0;
    p.turn_cap.turns = 1;
    const GameState root = start("Standard");
    const auto prepared = [&] {
      Search s(root, p);
      s.run(*uniform, Limits{40});
      return s;
    };
    const auto recount_ok = [&](const Search& s) {
      std::uint64_t unknown = 0;
      std::uint64_t checks = 0;
      std::uint64_t caps = 0;
      std::uint64_t mates = 0;
      std::uint64_t stales = 0;
      for (NodeId id = 0; id < s.node_count(); ++id) {
        const NodeView v = s.node(id);
        if (!v.turn_start) continue;
        ++checks;
        SearchBudget b;
        b.max_nodes = p.mate_nodes;
        b.max_bytes = p.mate_bytes;
        if (detect_mate(*v.state, p.detector, b).verdict == Outcome::Unknown) ++unknown;
        if (v.terminal == Terminal::TurnCap) ++caps;
        if (v.terminal == Terminal::Checkmate) ++mates;
        if (v.terminal == Terminal::Stalemate) ++stales;
      }
      const mcts::SearchStats& st = s.stats();
      return st.nodes_created == s.node_count() && st.mate_checks == checks && st.unknown_verdicts == unknown &&
             st.turn_caps == caps && st.checkmates == mates && st.stalemates == stales;
    };
    {
      const Search s = prepared();
      REQUIRE(recount_ok(s));
      REQUIRE(s.stats().unknown_verdicts > 0);
    }
    long long total = 0;
    {
      Search s = prepared();
      total = allocations_of([&] { (void)s.gather(arm.leaves); });
    }
    std::size_t faults = 0;
    std::size_t bad = 0;
    for (long long k = 0; k < total; ++k) {
      Search s = prepared();
      const bool threw = faulted(k, [&] { (void)s.gather(arm.leaves); });
      if (!threw) s.abandon();
      faults += threw ? 1u : 0u;
      CHECK_NOTHROW(s.check_invariants());
      if (!recount_ok(s)) ++bad;
    }
    std::printf("  %s %s: %lld allocations, %zu faults, %zu with counts off\n", split_name(arm.split),
                arm.graph ? "graph" : "tree", total, faults, bad);
    CHECK_EQ(bad, std::size_t{0});
    CHECK(faults > 0);
  }
}

TEST(mcts_fault_flat_turns_counted_and_drops_reported) {
  // generated_turns counts the turns taken in - in a search never re-rooted,
  // the sum of the nodes' turns, whatever failed - and a dropped generator is
  // always a pull that threw, the throw going on (review finding L6; the
  // review's P2). Every allocation of a gather and of the deliver after it,
  // each on a fresh search, widening on and off.
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  for (const bool graph : {false, true}) {
    for (const bool widening : {true, false}) {
      SearchParams p = base(TurnSplit::Flat, graph);
      p.widening = widening;
      const GameState root = start("Standard");
      const auto prepared = [&] {
        Search s(root, p);
        s.run(*uniform, Limits{16});
        return s;
      };
      {
        const Search s = prepared();
        REQUIRE_EQ(s.stats().generated_turns, sum_edges(s));
      }
      long long total_g = 0;
      long long total_d = 0;
      {
        Search s = prepared();
        total_g = allocations_of([&] { (void)s.gather(4); });
        std::vector<Evaluation> ev(s.requests().size());
        uniform->evaluate(s.requests(), ev);
        total_d = allocations_of([&] { s.deliver(ev); });
      }
      std::size_t faults = 0;
      std::size_t unreported = 0;
      std::size_t miscounted = 0;
      for (int phase = 0; phase < 2; ++phase) {
        const long long total = phase == 0 ? total_g : total_d;
        for (long long k = 0; k < total; ++k) {
          Search s = prepared();
          std::vector<Evaluation> ev;
          if (phase == 1) {
            (void)s.gather(4);
            ev.resize(s.requests().size());
            uniform->evaluate(s.requests(), ev);
          }
          const std::uint64_t dropped0 = s.stats().dropped_generators;
          const bool threw = faulted(k, [&] {
            if (phase == 0) {
              (void)s.gather(4);
            } else {
              s.deliver(ev);
            }
          });
          if (!threw && phase == 0) s.abandon();
          faults += threw ? 1u : 0u;
          if (s.stats().dropped_generators != dropped0 && !threw) ++unreported;
          CHECK_NOTHROW(s.check_invariants());
          if (s.stats().generated_turns != sum_edges(s)) ++miscounted;
          s.run(*uniform, Limits{4});
          CHECK_NOTHROW(s.check_invariants());
          if (s.stats().generated_turns != sum_edges(s)) ++miscounted;
          CHECK(s.stats().fallback_listings <= s.stats().stopped_generators);
        }
      }
      std::printf("  flat %s widening %s: %lld + %lld allocations, %zu faults, %zu drops unreported, %zu miscounted\n",
                  graph ? "graph" : "tree", widening ? "on" : "off", total_g, total_d, faults, unreported, miscounted);
      CHECK_EQ(unreported, std::size_t{0});
      CHECK_EQ(miscounted, std::size_t{0});
      CHECK(faults > 0);
    }
  }
}

TEST(mcts_fault_key_collisions_count_the_nodes_made) {
  // ensure_child's collision branch makes an unshared node and counts it once
  // the node exists (review finding L6; the review's P9). Keys cut to 3 bits
  // (the key_bits seam): collisions everywhere; in a graph never re-rooted the
  // count is the nodes whose identity (key, moves made) an earlier node holds.
  // Every allocation of a gather, each on a fresh search.
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  for (const TurnSplit split : {TurnSplit::BoardMove, TurnSplit::Flat}) {
    SearchParams p = base(split, true);
    p.key_bits = 3;
    const GameState root = after("Standard - Two Timelines", 1);
    const std::size_t leaves = split == TurnSplit::Flat ? 2 : 8;
    const auto prepared = [&] {
      Search s(root, p);
      s.run(*uniform, Limits{40});
      return s;
    };
    const auto recount = [](const Search& s) {
      std::vector<std::pair<std::uint64_t, int>> ids;
      for (NodeId id = 0; id < s.node_count(); ++id) ids.emplace_back(s.node(id).key, s.node(id).moves_made);
      std::sort(ids.begin(), ids.end());
      std::uint64_t c = 0;
      for (std::size_t i = 1; i < ids.size(); ++i) c += ids[i] == ids[i - 1] ? 1u : 0u;
      return c;
    };
    {
      const Search s = prepared();
      REQUIRE(s.stats().key_collisions > 0);
      REQUIRE_EQ(s.stats().key_collisions, recount(s));
    }
    long long total = 0;
    {
      Search s = prepared();
      total = allocations_of([&] { (void)s.gather(leaves); });
    }
    std::size_t faults = 0;
    std::size_t off = 0;
    for (long long k = 0; k < total; ++k) {
      Search s = prepared();
      const bool threw = faulted(k, [&] { (void)s.gather(leaves); });
      if (!threw) s.abandon();
      faults += threw ? 1u : 0u;
      CHECK_NOTHROW(s.check_invariants());
      if (s.stats().key_collisions != recount(s)) ++off;
    }
    std::printf("  %s graph, 3-bit keys: %lld allocations, %zu faults, %zu with the collision count off\n",
                split_name(split), total, faults, off);
    CHECK_EQ(off, std::size_t{0});
    CHECK(faults > 0);
  }
}

TEST(mcts_fault_boosted_turns_and_suggestions_count_once) {
  // pull_turns' rollback puts back asset_boosted_edges and suggestion_edges
  // (turn_boost counts each boost a turn it takes in gets): a pull that threw
  // raises them by no more than the turns it kept (review finding L6; the
  // review's P13 through the public interface, and Hunt's suggestions with
  // hunt_suggest on - a turn matches at most one suggestion). The asset
  // position under the flat form, the synchronous ladder; every third
  // allocation (every one of the first and last 64) of a gather of one leaf
  // and of its deliver, each on a fresh search after 15 playouts - and with
  // Hunt's suggestions, the deliver that expands the root as well, though not
  // a fresh search's first gather: Hunt runs inside it (begin_decision), and a
  // fault in its prover's tree was build-log issue 603's (this toolchain's
  // std::deque, not the search's rollback) when this test was written. That
  // gather is swept, every allocation of it, by
  // mcts_fault_an_allocation_failure_inside_a_ladder_job_is_no_contradiction
  // (below), since the build switched the compiler's assumption off.
  const GameState s0 = asset_position();
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  for (const bool suggest : {false, true}) {
    for (const bool graph : {false, true}) {
      SearchParams p = flat_steered();
      p.graph = graph;
      if (suggest) {
        p.asset_map = false;
        p.hunt_suggest = true;  // Hunt (prove-only) answers before the root's expansion, its suggestions priors
        p.hunt_depth = 3;
        p.sync_job_nodes = 3000;
      }
      const auto counted = [&](const Search& s) {
        return suggest ? s.stats().suggestion_edges : s.stats().asset_boosted_edges;
      };
      std::size_t faults = 0;
      std::size_t over = 0;
      std::uint64_t most = 0;
      for (const std::uint64_t n : {std::uint64_t{0}, std::uint64_t{15}}) {
        const auto prepared = [&] {
          Search s(s0, p);
          if (n > 0) s.run(*uniform, Limits{n});
          return s;
        };
        {
          const Search s = prepared();
          most = std::max(most, counted(s));
        }
        for (int phase = 0; phase < 2; ++phase) {
          // The asset map: after 15 playouts (the review's P13); Hunt's
          // suggestions: the root's own expansion too, not the fresh search's
          // first gather - Hunt's own allocations (issue 603).
          if (n == 0 && (!suggest || phase == 0)) continue;
          long long total = 0;
          {
            Search s = prepared();
            if (phase == 0) {
              total = allocations_of([&] { (void)s.gather(1); });
            } else {
              (void)s.gather(1);
              std::vector<Evaluation> ev(s.requests().size());
              if (ev.empty()) continue;
              uniform->evaluate(s.requests(), ev);
              total = allocations_of([&] { s.deliver(ev); });
            }
          }
          for (long long k = 0; k < total; k += k < 64 || k + 64 >= total ? 1 : 3) {
            Search s = prepared();
            std::vector<Evaluation> ev;
            if (phase == 1) {
              (void)s.gather(1);
              ev.resize(s.requests().size());
              uniform->evaluate(s.requests(), ev);
            }
            const std::uint64_t count0 = counted(s);
            const std::uint64_t turns0 = sum_edges(s);
            const bool threw = faulted(k, [&] {
              if (phase == 0) {
                (void)s.gather(1);
              } else {
                s.deliver(ev);
              }
            });
            if (phase == 0 && !threw) s.abandon();
            faults += threw ? 1u : 0u;
            CHECK_NOTHROW(s.check_invariants());
            if (counted(s) - count0 > sum_edges(s) - turns0) ++over;
            s.run(*uniform, Limits{4});
            CHECK_NOTHROW(s.check_invariants());
            most = std::max(most, counted(s));
          }
        }
      }
      std::printf("  flat %s, %s: %zu faults, up to %llu counted, %zu counted beyond the turns kept\n",
                  graph ? "graph" : "tree", suggest ? "Hunt's suggestions" : "asset map", faults,
                  static_cast<unsigned long long>(most), over);
      CHECK(faults > 0);
      CHECK(most > 0);  // not vacuous: boosts (or suggestions) were counted
      CHECK_EQ(over, std::size_t{0});
    }
  }
}

TEST(mcts_fault_boosted_turns_recounted_at_the_root) {
  // P13's bound above (a failed pull raises asset_boosted_edges by no more than
  // the turns it kept) let a rollback that forgets the count through: the
  // review's mutant M28, re-run on the fixed tree, survived it. Here the count
  // is recounted through the public interface instead (review finding L6):
  // with the asset map steering the root alone and every turn generated at
  // once (widening off), it is exactly the number of root children a boost
  // raised (RootChild::boost > 0). Every allocation of the delivery that
  // expands a fresh search's root, each on a fresh search: after each fault,
  // and after searching on, the count and the recount agree.
  const GameState s0 = asset_position();
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  const auto boosted_root = [](const Search& s) {
    std::uint64_t b = 0;
    for (const RootChild& c : s.root_children()) b += c.boost > 0 ? 1u : 0u;
    return b;
  };
  for (const bool graph : {false, true}) {
    SearchParams p = flat_steered();
    p.graph = graph;
    p.asset_root_only = true;
    p.widening = false;
    const auto prepared = [&](std::vector<Evaluation>& ev) {
      Search s(s0, p);
      (void)s.gather(1);  // the root alone, waiting for its evaluation
      ev.resize(s.requests().size());
      uniform->evaluate(s.requests(), ev);
      return s;
    };
    long long total = 0;
    std::uint64_t boosted = 0;
    {
      std::vector<Evaluation> ev;
      Search s = prepared(ev);
      REQUIRE_EQ(ev.size(), std::size_t{1});
      total = allocations_of([&] { s.deliver(ev); });
      boosted = s.stats().asset_boosted_edges;
      REQUIRE(boosted > 0);
      REQUIRE_EQ(boosted_root(s), boosted);
    }
    std::size_t faults = 0;
    std::size_t off = 0;
    for (long long k = 0; k < total; ++k) {
      std::vector<Evaluation> ev;
      Search s = prepared(ev);
      faults += faulted(k, [&] { s.deliver(ev); }) ? 1u : 0u;
      CHECK_NOTHROW(s.check_invariants());
      if (s.stats().asset_boosted_edges != boosted_root(s)) ++off;
      s.run(*uniform, Limits{4});
      CHECK_NOTHROW(s.check_invariants());
      if (s.stats().asset_boosted_edges != boosted_root(s)) ++off;
    }
    std::printf("  flat %s, the root steered alone: its expansion makes %lld allocations, %zu faults, %llu turns "
                "boosted, %zu counts off the recount\n",
                graph ? "graph" : "tree", total, faults, static_cast<unsigned long long>(boosted), off);
    CHECK(faults > 0);
    CHECK_EQ(off, std::size_t{0});
  }
}

// ---- L9, L10: a root hook that throws, a failed re-root with the ladder on ----------------------

TEST(mcts_fault_a_root_hook_that_throws_after_the_reroot) {
  // reroot counts stats_.reroots before the root hook, and advance_to takes its
  // node back only if that count did not move: a hook that throws after the
  // re-root leaves the new root in place, its node kept (review finding L9;
  // the review's P4).
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  const GameState root = start("Standard - Two Timelines");
  const GameState far = after("Standard - Two Timelines", 3);
  for (const TurnSplit split : {TurnSplit::BoardMove, TurnSplit::Flat}) {
    for (const bool graph : {false, true}) {
      for (const bool to_far : {false, true}) {
        const SearchParams p = base(split, graph);
        Search s(root, p);
        s.run(*uniform, Limits{40});
        int calls = 0;
        s.set_root_hook([&calls](const GameState&, std::uint64_t) {
          if (calls++ == 0) throw std::runtime_error("the root hook");
        });
        bool threw = false;
        try {
          if (to_far) {
            s.advance_to(far, 0);
          } else {
            s.advance(s.choose().index);
          }
        } catch (const std::runtime_error&) {
          threw = true;
        }
        CHECK(threw);
        CHECK_EQ(s.stats().reroots, std::uint64_t{1});
        CHECK_NOTHROW(s.check_invariants());
        CHECK_EQ(s.stats().nodes_created - s.stats().nodes_collected, std::uint64_t{s.node_count()});
        if (to_far) {
          CHECK_EQ(s.node_count(), std::size_t{1});
          CHECK(s.root_state() == far);
        }
        s.run(*uniform, Limits{10});
        CHECK_NOTHROW(s.check_invariants());
      }
    }
  }
}

TEST(mcts_fault_a_failed_reroot_with_the_ladder_on) {
  // reroot ends the ladder's decision after building its table: a fault before
  // that leaves the decision open, as a search that never tried to re-root has
  // it - the verdicts it takes and the jobs it runs after both search on
  // alike (review finding L10; the review's P5). The synchronous mode (H15)
  // keeps both deterministic; every allocation of advance.
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  for (const TurnSplit split : {TurnSplit::BoardMove, TurnSplit::Flat}) {
    SearchParams p;
    p.expand.square_features = SquareFeatures::None;
    p.batch_size = 8;
    p.split = split;
    p.synchronous = true;
    p.sync_job_nodes = 2000;
    const GameState root = start("Standard - Two Timelines");
    const auto prepared = [&] {
      Search s(root, p);
      s.run(*uniform, Limits{40});
      return s;
    };
    const auto line = [](const Search& s) {
      const mcts::SearchStats& t = s.stats();
      char b[256];
      std::snprintf(b, sizeof b, "hunt %llu/%llu settle %llu/%llu/%llu cancelled %llu pv %llu verdicts %zu digest %llx",
                    static_cast<unsigned long long>(t.hunt_runs), static_cast<unsigned long long>(t.hunt_mates),
                    static_cast<unsigned long long>(t.settling_runs), static_cast<unsigned long long>(t.settling_proven),
                    static_cast<unsigned long long>(t.settling_disproven),
                    static_cast<unsigned long long>(t.ladder_cancelled), static_cast<unsigned long long>(t.pv_changes),
                    s.verdicts().size(), static_cast<unsigned long long>(s.digest()));
      return std::string(b);
    };
    Search stayed = prepared();
    const std::size_t index = stayed.choose().index;
    stayed.run(*uniform, Limits{16});
    const std::string want = line(stayed);
    long long total = 0;
    {
      Search s = prepared();
      total = allocations_of([&] { s.advance(index); });
    }
    std::size_t faults = 0;
    std::size_t differ = 0;
    for (long long k = 0; k < total; ++k) {
      Search s = prepared();
      if (!faulted(k, [&] { s.advance(index); })) continue;
      ++faults;
      CHECK_NOTHROW(s.check_invariants());
      s.run(*uniform, Limits{16});
      CHECK_NOTHROW(s.check_invariants());
      if (line(s) != want) ++differ;
    }
    std::printf("  %s, ladder on: a re-root of %lld allocations, %zu faults, %zu unlike the search that never "
                "re-rooted\n",
                split_name(split), total, faults, differ);
    CHECK(faults > 0);
    CHECK_EQ(differ, std::size_t{0});
  }
}

// ---- M3: the graph's table after a re-root ------------------------------------------------------

TEST(mcts_the_graph_after_a_reroot_finds_its_nodes) {
  // reroot builds the graph's table itself (review finding M3; the review's
  // P8). With full keys there is no collision, so a graph holds each (state,
  // moves made) once: a transposition into a carried node must find it. After
  // two re-roots and runs after each, no two nodes hold one state with one
  // count - under the ply split, where transpositions inside an action are
  // common, and the flat form - and check_invariants reads the table itself.
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  for (const TurnSplit split : {TurnSplit::BoardMove, TurnSplit::Flat}) {
    for (const char* variant : {"Standard - Two Timelines", "Standard"}) {
      const SearchParams p = base(split, true);
      Search s(start(variant), p);
      s.run(*uniform, Limits{300});
      s.advance(s.choose().index);
      CHECK_NOTHROW(s.check_invariants());
      s.run(*uniform, Limits{300});
      s.advance(s.choose().index);
      CHECK_NOTHROW(s.check_invariants());
      s.run(*uniform, Limits{300});
      CHECK_NOTHROW(s.check_invariants());
      REQUIRE_EQ(s.stats().key_collisions, std::uint64_t{0});
      std::size_t duplicates = 0;
      std::vector<std::pair<std::uint64_t, NodeId>> keys;
      for (NodeId id = 0; id < s.node_count(); ++id) keys.emplace_back(s.node(id).key, id);
      std::sort(keys.begin(), keys.end());
      for (std::size_t i = 1; i < keys.size(); ++i) {
        for (std::size_t j = i; j-- > 0 && keys[j].first == keys[i].first;) {
          const NodeView a = s.node(keys[i].second);
          const NodeView b = s.node(keys[j].second);
          if (a.moves_made == b.moves_made && *a.state == *b.state) ++duplicates;
        }
      }
      std::printf("  %s %s: %zu nodes after two re-roots, %llu transpositions, %zu duplicated\n", split_name(split),
                  variant, s.node_count(), static_cast<unsigned long long>(s.stats().transposition_hits), duplicates);
      CHECK_EQ(duplicates, std::size_t{0});
    }
  }
}

TEST(mcts_a_reroot_under_key_collisions_keeps_the_first_node_in_the_table) {
  // reroot enters the kept nodes in their new order, as register_node entered
  // them: of two with one identity - a key collision - the first keeps the
  // entry (review finding M3; the review's P10). Keys cut to 3 bits, a run,
  // two re-roots and runs after each, check_invariants (which reads the table:
  // every entry the lowest id of its identity) after every step. D2's tree
  // form too: its path-local nodes are in no table and in no collision, and a
  // re-root onto one enters it first (§8.5).
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  for (const TurnSplit split : {TurnSplit::BoardMove, TurnSplit::Flat, TurnSplit::Tree}) {
    SearchParams p = base(split, true);
    p.key_bits = 3;
    Search s(after("Standard - Two Timelines", 1), p);
    s.run(*uniform, Limits{150});
    CHECK_NOTHROW(s.check_invariants());
    for (int r = 0; r < 2; ++r) {
      s.advance(s.choose().index);
      CHECK_NOTHROW(s.check_invariants());
      s.run(*uniform, Limits{100});
      CHECK_NOTHROW(s.check_invariants());
    }
    std::printf("  %s graph, 3-bit keys: %zu nodes, %llu collisions, %llu transpositions\n", split_name(split),
                s.node_count(), static_cast<unsigned long long>(s.stats().key_collisions),
                static_cast<unsigned long long>(s.stats().transposition_hits));
    CHECK(s.stats().key_collisions > 0);
  }
}

// ---- L1: D2's tree form - inherited expansions and a carried root's re-evaluation ---------------

namespace {

// In a tree, and under graph search (`graph`; §8.5: the carried root was a
// path-local node, a graph node since the re-root).
void tree_form_reevaluation_is_whole_or_not_at_all(bool graph) {
  // A carried root the tree form inherited is evaluated by the first batch
  // after the re-root (reevaluate). A fault there left it expanded, evaluated
  // and no longer inherited - never re-evaluated for the rest of the decision,
  // its priors the inherited ones or in the wrong order (review finding L1).
  // Every allocation of that batch's deliver, each on a fresh search: either
  // the root is still inherited, and its next batch makes the search the
  // fault-free twin's (H15's digest), or the fault came after a complete
  // re-evaluation and the search is the twin's already.
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  const SearchParams p = base(TurnSplit::Tree, graph);
  const auto prepared = [&] {
    Search s(start("Standard - Two Timelines"), p);
    s.run(*uniform, Limits{60});
    s.advance(s.choose().index);
    return s;
  };
  const auto deliver_next = [&](Search& s) {
    const std::size_t n = s.gather(8);
    if (n == 0) return;
    std::vector<Evaluation> ev(n);
    uniform->evaluate(s.requests(), ev);
    s.deliver(ev);
  };
  {
    const Search s = prepared();
    REQUIRE(s.node(s.root()).inherited);
    REQUIRE(s.node(s.root()).expanded);
  }
  Search twin = prepared();
  deliver_next(twin);
  const std::uint64_t want = twin.digest();
  REQUIRE(!twin.node(twin.root()).inherited);
  long long total = 0;
  {
    Search s = prepared();
    (void)s.gather(8);
    std::vector<Evaluation> ev(s.requests().size());
    uniform->evaluate(s.requests(), ev);
    total = allocations_of([&] { s.deliver(ev); });
  }
  std::size_t faults = 0;
  std::size_t inherited = 0;
  std::size_t unlike = 0;
  for (long long k = 0; k < total; ++k) {
    Search s = prepared();
    (void)s.gather(8);
    std::vector<Evaluation> ev(s.requests().size());
    uniform->evaluate(s.requests(), ev);
    if (!faulted(k, [&] { s.deliver(ev); })) continue;
    ++faults;
    CHECK_NOTHROW(s.check_invariants());
    if (s.node(s.root()).inherited) {
      ++inherited;
      deliver_next(s);  // re-evaluated now
    }
    if (s.digest() != want) ++unlike;
    CHECK_NOTHROW(s.check_invariants());
    s.run(*uniform, Limits{10});
    CHECK_NOTHROW(s.check_invariants());
  }
  std::printf("  tree form, %s, a carried root's re-evaluation: %lld allocations, %zu faults (%zu left it inherited), "
              "%zu unlike the twin\n",
              graph ? "graph" : "tree", total, faults, inherited, unlike);
  CHECK(inherited > 0);
  CHECK_EQ(unlike, std::size_t{0});
}

// In a tree, and under graph search (`graph`; §8.5: the gate of the move into
// a child is judged, allocating, before the child is made).
void tree_form_inherited_expansion_is_whole_or_not_at_all(bool graph) {
  // inherit set a node's edges and inherited flag before set_priors, which
  // allocates (the asset map's steering included): a fault left the node
  // inherited with edges but not expanded, and a re-root onto it then had it
  // evaluated while still inherited ("an inherited node evaluated") (review
  // finding L1). With the ladder's asset map on, every allocation of a gather
  // after 1 to 3 playouts, each on a fresh search: no node is left inherited
  // and not expanded, and a re-root onto the root child that gather made, then
  // a batch, keeps every invariant.
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  SearchParams p = base(TurnSplit::Tree, graph);
  p.asset_map = true;
  std::size_t faults = 0;
  std::size_t half = 0;
  std::size_t rerooted = 0;
  for (const std::uint64_t warm : {1u, 2u, 3u}) {
    const auto prepared = [&] {
      Search s(start("Standard - Two Timelines"), p);
      s.run(*uniform, Limits{warm});
      return s;
    };
    long long total = 0;
    {
      Search s = prepared();
      total = allocations_of([&] { (void)s.gather(8); });
    }
    for (long long k = 0; k < total; ++k) {
      Search s = prepared();
      const std::size_t nodes0 = s.node_count();
      if (!faulted(k, [&] { (void)s.gather(8); })) continue;
      ++faults;
      CHECK_NOTHROW(s.check_invariants());
      for (NodeId id = 0; id < s.node_count(); ++id) {
        if (s.node(id).inherited && !s.node(id).expanded) ++half;
      }
      // The root child this gather made (the one whose expansion failed, if any).
      const std::vector<RootChild> ch = s.root_children();
      std::size_t index = ch.size();
      for (std::size_t i = 0; i < ch.size(); ++i) {
        if (ch[i].child != kNoNode && ch[i].child >= nodes0 && !s.node(ch[i].child).expanded) index = i;
      }
      if (index == ch.size()) continue;
      ++rerooted;
      s.advance(index);
      const std::size_t n = s.gather(8);
      if (n > 0) {
        std::vector<Evaluation> ev(n);
        uniform->evaluate(s.requests(), ev);
        s.deliver(ev);
      }
      CHECK_NOTHROW(s.check_invariants());
    }
  }
  std::printf("  tree form, %s, asset map on: %zu faults, %zu nodes left inherited and not expanded, %zu re-roots onto "
              "the child the gather made\n",
              graph ? "graph" : "tree", faults, half, rerooted);
  CHECK(faults > 0);
  CHECK(rerooted > 0);
  CHECK_EQ(half, std::size_t{0});
}

}  // namespace

TEST(mcts_fault_a_tree_form_reevaluation_is_whole_or_not_at_all) {
  for (const bool graph : {false, true}) tree_form_reevaluation_is_whole_or_not_at_all(graph);
}

TEST(mcts_fault_a_tree_form_inherited_expansion_is_whole_or_not_at_all) {
  for (const bool graph : {false, true}) tree_form_inherited_expansion_is_whole_or_not_at_all(graph);
}

// ---- L3: a re-root with the ladder's verdicts waiting -------------------------------------------

TEST(mcts_fault_a_reroot_with_verdicts_waiting_loses_none_it_has_not_taken) {
  // At a re-root the old decision ends: its waiting verdicts are taken from
  // the ladder and recorded (review finding L3). VerificationLadder::take moved
  // them out one at a time, so a fault there destroyed some and left husks the
  // search later recorded as proven Hunt verdicts with no first action; now it
  // makes room first and cannot fail part-way. After the take, a fault loses
  // the verdicts not yet recorded (documented), but each verdict recorded is
  // counted, the tree is as it was, and no proof enters (the channel off).
  // The synchronous ladder, two verdicts of the decision asked and not taken
  // (White mates in one on a 5 x 5 board); every allocation of a re-root onto
  // a root child whose node exists (so that the re-root alone allocates: a
  // node made for it stays, linked under the old root, as t5d/mcts.hpp says).
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  SearchParams p;
  p.expand.square_features = SquareFeatures::None;
  p.asset_map = false;
  p.hunt = true;
  p.settling = true;
  p.hunt_with_settling = true;
  p.synchronous = true;
  const GameState mate_in_one = t5d_test::game({"[k4/4Q/1K3/5/5:0:1:w]"}, BoardSize{5, 5});
  const auto prepared = [&] {
    Search s(mate_in_one, p);
    s.run(*uniform, Limits{8});
    const std::shared_ptr<VerificationLadder> l = s.shared_ladder();
    l->ask(LadderJob::Hunt, s.root_state(), {}, 5, 0, 25'000);
    l->ask(LadderJob::RootSettling, s.root_state(), {}, 5, 0, 25'000);
    return s;
  };
  const auto husks = [](const Search& s) {
    std::size_t h = 0;
    for (const LadderVerdict& v : s.verdicts()) {
      if (v.status == ProofStatus::Proven && v.first_action.empty()) ++h;
    }
    return h;
  };
  const auto counted = [](const Search& s) {
    return s.stats().hunt_runs + s.stats().settling_runs == s.verdicts().size();
  };
  std::size_t index = 0;
  {
    const Search s = prepared();
    const std::vector<RootChild> ch = s.root_children();
    while (index < ch.size() && ch[index].child == kNoNode) ++index;
    REQUIRE(index < ch.size());
  }
  long long total = 0;
  std::size_t want = 0;
  {
    Search s = prepared();
    REQUIRE(counted(s));
    const std::size_t before = s.verdicts().size();
    total = allocations_of([&] { s.advance(index); });
    want = s.verdicts().size() - before;
    REQUIRE_EQ(want, std::size_t{2});
  }
  std::size_t faults = 0;
  std::size_t lost = 0;
  for (long long k = 0; k < total; ++k) {
    Search s = prepared();
    const std::uint64_t digest = s.digest();
    const std::size_t before = s.verdicts().size();
    if (!faulted(k, [&] { s.advance(index); })) continue;
    ++faults;
    CHECK_NOTHROW(s.check_invariants());
    CHECK_EQ(s.digest(), digest);  // the tree as it was
    CHECK_EQ(husks(s), std::size_t{0});
    CHECK(counted(s));
    CHECK_EQ(s.stats().proofs_injected, std::uint64_t{0});
    s.advance(index);  // the retry goes through
    CHECK_NOTHROW(s.check_invariants());
    CHECK_EQ(husks(s), std::size_t{0});
    CHECK(counted(s));
    CHECK_EQ(s.stats().proofs_injected, std::uint64_t{0});
    if (s.verdicts().size() - before < want) ++lost;
  }
  std::printf("  a re-root with 2 verdicts waiting: %lld allocations, %zu faults, %zu lost a verdict taken and not yet "
              "recorded\n",
              total, faults, lost);
  CHECK(faults > 0);
}

// ---- L5: the counts with every generator stopped before its first turn --------------------------

TEST(mcts_fault_fallback_listings_and_stops_count_the_expansions_kept) {
  // A generator budget too small for any first turn: every expansion's
  // generator stops before its first turn and E4's listing stands in, so
  // fallback_listings and stopped_generators both count the expanded nodes
  // (test_mcts.cpp asserts it fault-free). A fault in the root's first
  // expansion - in its listing, or in the priors after it - undoes the
  // expansion, which is made again later: the counts still describe one stop
  // and one listing per node expanded (review findings L5 and L6; the review's
  // P2b - a first pull's stop is uncounted with its undone expansion). Dense
  // at the start and over the last 64 allocations, where the priors are.
  const std::unique_ptr<Evaluator> random = make_evaluator(BuiltinEvaluator::Random, 6);
  SearchParams p = base(TurnSplit::Flat, false);
  p.generator_nodes = 3;
  const GameState root = after("Standard - Two Timelines", 2);
  const auto first_batch = [&](Search& s) {
    const std::size_t n = s.gather(8);
    REQUIRE_EQ(n, std::size_t{1});
    std::vector<Evaluation> ev(n);
    random->evaluate(s.requests(), ev);
    return ev;
  };
  long long total = 0;
  {
    Search s(root, p);
    const std::vector<Evaluation> ev = first_batch(s);
    total = allocations_of([&] { s.deliver(ev); });
    REQUIRE_EQ(s.stats().fallback_listings, expanded_nodes(s));
    REQUIRE_EQ(s.stats().stopped_generators, expanded_nodes(s));
  }
  std::size_t faults = 0;
  std::size_t listed_off = 0;
  std::size_t stopped_off = 0;
  for (long long k = 0; k < total; k += k < 2000 || k + 64 >= total ? 1 : 7) {
    Search s(root, p);
    const std::vector<Evaluation> ev = first_batch(s);
    faults += faulted(k, [&] { s.deliver(ev); }) ? 1u : 0u;
    CHECK_NOTHROW(s.check_invariants());
    s.run(*random, Limits{12});
    CHECK_NOTHROW(s.check_invariants());
    if (s.stats().fallback_listings != expanded_nodes(s)) ++listed_off;
    if (s.stats().stopped_generators != expanded_nodes(s)) ++stopped_off;
  }
  std::printf("  fallback: %lld allocations in the root's first expansion, %zu faults; listings off %zu, stops off %zu\n",
              total, faults, listed_off, stopped_off);
  CHECK_EQ(listed_off, std::size_t{0});
  CHECK_EQ(stopped_off, std::size_t{0});
  CHECK(faults > 0);
}

// ---- L11: the flat root's steering tables -------------------------------------------------------

TEST(mcts_the_flat_roots_steering_tables) {
  // test_ladder.cpp's asset-map checks, under the flat form (review finding
  // L11; the review's P12): with every turn generated (widening off, so both
  // searches normalise over one set), each root child's unsteered prior is the
  // plain search's noise-free prior and its boost what steering added, only a
  // turn that travels into a board's past boosted, and the steered visits the
  // search counts; under SteeredRule::BoostedChild every visit of a boosted
  // child counts steered, and without steering none does.
  const GameState s = asset_position();
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  const auto travels_in = [&s](const RootChild& c) {
    return std::any_of(c.moves.begin(), c.moves.end(), [&s](const Move& m) {
      return !m.physical() && m.to_half_turn < s.multiverse().timeline(m.to_timeline)->last_half_turn();
    });
  };
  for (const SteeredRule rule : {SteeredRule::BoostedChild, SteeredRule::Counterfactual}) {
    SearchParams p = flat_steered();
    p.widening = false;
    p.steered_rule = rule;
    SearchParams plain = p;
    plain.asset_map = false;
    Search steered(s, p);
    Search unsteered(s, plain);
    steered.run(*uniform, Limits{200});
    unsteered.run(*uniform, Limits{200});
    const std::vector<RootChild> a = steered.root_children();
    const std::vector<RootChild> b = unsteered.root_children();
    REQUIRE_EQ(a.size(), b.size());
    std::size_t boosted = 0;
    std::size_t off = 0;
    std::size_t visits_off = 0;
    std::uint64_t steered_visits = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      REQUIRE(a[i].moves == b[i].moves);
      if (a[i].boost > 0) {
        ++boosted;
        if (!travels_in(a[i])) ++off;
      }
      if (std::abs(a[i].prior_unsteered - b[i].prior_noise_free) > 1e-12) ++off;
      if (std::abs(a[i].boost - (a[i].prior_noise_free - a[i].prior_unsteered)) > 1e-15) ++off;
      if (a[i].steered_visits > a[i].visits) ++visits_off;
      if (rule == SteeredRule::BoostedChild && a[i].steered_visits != (a[i].boost > 0 ? a[i].visits : 0u)) ++visits_off;
      if (b[i].steered_visits != 0) ++visits_off;  // no steering, no steered visit
      steered_visits += a[i].steered_visits;
    }
    std::printf("  flat, %s rule: %zu root children, %zu boosted, %llu steered visits\n",
                rule == SteeredRule::BoostedChild ? "boosted-child" : "counterfactual", a.size(), boosted,
                static_cast<unsigned long long>(steered_visits));
    CHECK(boosted > 0);
    CHECK(steered_visits > 0);
    CHECK_EQ(steered_visits, steered.stats().steered_visits);
    CHECK_EQ(off, std::size_t{0});
    CHECK_EQ(visits_off, std::size_t{0});
    CHECK_NOTHROW(steered.check_invariants());
  }
}

// ---- M1 beside issue 535: a re-listing under the pull's rollback --------------------------------

namespace {

// Delegates to another evaluator after sleeping: a run's deadline passes inside its batch, between
// gather and deliver (the flat form's generator and fallback listing).
class SleepFirst final : public Evaluator {
 public:
  SleepFirst(Evaluator& inner, double seconds) : inner_(inner), seconds_(seconds) {}
  void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds_));
    inner_.evaluate(batch, out);
  }
  void on_new_root(const GameState& root, std::uint64_t epoch) override { inner_.on_new_root(root, epoch); }

 private:
  Evaluator& inner_;
  double seconds_;
};

}  // namespace

TEST(mcts_fault_a_failed_relisting_leaves_the_root_to_be_listed) {
  // The engine lane's M1 (a flat node whose fallback listing the deadline cut is listed again
  // outside the deadline, never stuck) met issue 535's exception safety in the merge of main
  // 4e9267e: the re-listing ran outside pull_turns' rollback, so a fault in it left the node's
  // turn tables part-built, or the node with no turn and no longer to be listed - stuck for good.
  // A flat root so cut (its generator stopped before a turn, the listing at a passed deadline),
  // then every allocation of the gather that lists it, failing in turn - densely at the start and
  // over the last 64, every 5th between: the invariants hold, no generator is counted dropped (the
  // root had none), a gather that threw leaves the root without turns and not stuck, and a later
  // playout lists it and visits a child.
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  SleepFirst slow(*uniform, 0.03);
  SearchParams p = base(TurnSplit::Flat, false);
  p.generator_nodes = 1;
  const GameState root = start("Standard");
  const auto prepared = [&] {
    Search s(root, p);
    Limits cut{64};
    cut.seconds = 0.01;
    REQUIRE(s.run(slow, cut) == StopReason::Deadline);
    REQUIRE(s.root_children().empty());
    REQUIRE(!s.node(s.root()).stuck);
    return s;
  };
  long long total = 0;
  {
    Search s = prepared();
    total = allocations_of([&] { (void)s.gather(1); });
    REQUIRE(!s.root_children().empty());
  }
  std::size_t faults = 0;
  std::size_t unlisted = 0;
  std::size_t wrong = 0;
  for (long long k = 0; k < total; k += k < 400 || k + 64 >= total ? 1 : 5) {
    Search s = prepared();
    const std::uint64_t dropped = s.stats().dropped_generators;
    const bool threw = faulted(k, [&] { (void)s.gather(1); });
    if (!threw) s.abandon();
    faults += threw ? 1u : 0u;
    CHECK_NOTHROW(s.check_invariants());
    if (s.stats().dropped_generators != dropped) ++wrong;
    if (s.root_children().empty()) {
      ++unlisted;
      if (s.node(s.root()).stuck || s.stats().stuck != 0) ++wrong;
    }
    if (s.run(*uniform, Limits{1}) != StopReason::Playouts || s.root_children().empty()) ++wrong;
    CHECK_NOTHROW(s.check_invariants());
  }
  std::printf("  re-listing: %lld allocations in the gather, %zu faults, %zu left unlisted, %zu wrong\n", total,
              faults, unlisted, wrong);
  CHECK_EQ(wrong, std::size_t{0});
  CHECK(unlisted > 0);
  CHECK(faults > 0);
}

// ---- Build-log issues 603 and 604: an allocation failure inside a ladder job's prover -----------

#ifndef T5D_TEST_SCRATCH
#error "T5D_TEST_SCRATCH: a directory the tests may write"
#endif

namespace {

#if defined(_WIN32)
int fd_of(std::FILE* f) { return _fileno(f); }
int fd_dup(int fd) { return _dup(fd); }
int fd_dup2(int from, int to) { return _dup2(from, to); }
void fd_close(int fd) { (void)_close(fd); }
#else
int fd_of(std::FILE* f) { return fileno(f); }
int fd_dup(int fd) { return dup(fd); }
int fd_dup2(int from, int to) { return dup2(from, to); }
void fd_close(int fd) { (void)close(fd); }
#endif

// Standard error into a file while it lives - the ladder reports a
// contradiction there and nowhere else. end() puts standard error back, passes
// on what was written (a failing check's message is not lost) and returns it.
class CapturedStderr {
 public:
  explicit CapturedStderr(std::filesystem::path file) : file_(std::move(file)) {
    std::fflush(stderr);
    std::FILE* f = std::fopen(file_.string().c_str(), "wb");
    if (f == nullptr) throw std::runtime_error("cannot write " + file_.string());
    saved_ = fd_dup(fd_of(stderr));
    const bool ok = saved_ >= 0 && fd_dup2(fd_of(f), fd_of(stderr)) >= 0;
    std::fclose(f);
    if (!ok) {
      if (saved_ >= 0) fd_close(saved_);
      saved_ = -1;
      throw std::runtime_error("cannot redirect standard error");
    }
  }
  ~CapturedStderr() {
    try {
      (void)end();
    } catch (...) {
    }
  }
  CapturedStderr(const CapturedStderr&) = delete;
  CapturedStderr& operator=(const CapturedStderr&) = delete;

  std::string end() {
    if (saved_ < 0) return text_;
    std::fflush(stderr);
    (void)fd_dup2(saved_, fd_of(stderr));
    fd_close(saved_);
    saved_ = -1;
    std::ifstream in(file_, std::ios::binary);
    text_.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    std::fputs(text_.c_str(), stderr);
    return text_;
  }

 private:
  std::filesystem::path file_;
  int saved_ = -1;
  std::string text_;
};

// A ladder job's node budget in the test below: small, so that every
// allocation of the job can be failed in turn, and large enough for its
// prover's tree to outgrow a std::deque's first map (the test requires it).
constexpr std::uint64_t kFaultedJobNodes = 400;

// The synchronous ladder answers each job where it is asked, on the search's
// thread - inside a fresh search's first gather, the root's Hunt or its
// settling scan - so the job's allocations take part in this thread's fault
// countdown. The gather's allocations are failed in turn, each on a fresh
// search with a ladder of its own - every one of them (`most` 0), or about
// `most` of them evenly spread with the first and the last 64 all taken. The
// prover's tree is a std::deque, and the fault-free job's tree is required to
// hold enough nodes to have reallocated the deque's map, so a sweep of every
// allocation includes the one right after a map reallocation (build-log issue
// 603: with g++ 16.2's default -fassume-sane-operators-new-delete a failure
// there left the deque pointing into freed memory; the engine now builds with
// the assumption off, and this test could not run on that compiler before).
// What must hold at every fault (issue 604):
//  * the fault comes out of the call (faulted's check);
//  * the ladder counts no contradiction and prints none - a std::bad_alloc
//    was counted and reported as "a contradiction in the rules code" - and a
//    fault inside the job is counted out of memory, once;
//  * the search keeps every invariant, at once and after searching on, and
//    the ladder's counts add up (asked = answered + cancelled + discarded +
//    contradictions + out of memory once nothing waits);
//  * over a sweep of every allocation: each allocation of the gather failed
//    exactly once, every fault out of the call, and the faults inside the job
//    exactly the job's allocations as the fault-free run counted them (the
//    ladder's job hook), so that no allocation of the job goes unfailed;
//  * the prover the fault left behind states no false fact: the settling
//    scans share the game's prover, which is asked again at the principal
//    line's changes, and no verdict of the search that faulted says proven
//    where the fault-free twin's verdict of the same question says disproven,
//    or the reverse.
void sweep_ladder_job_faults(long long most) {
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  const GameState root = asset_position();
  std::filesystem::create_directories(T5D_TEST_SCRATCH);
  const std::filesystem::path capture_file = std::filesystem::path(T5D_TEST_SCRATCH) / "ladder-fault-stderr.txt";
  constexpr std::uint64_t kOn = 12;  // playouts searched on after each fault
  struct Arm {
    const char* name;
    bool hunt;
    bool settling;
  };
  for (const Arm& arm : {Arm{"Hunt", true, false}, Arm{"the root's settling scan", false, true}}) {
    SearchParams p;
    p.expand.square_features = SquareFeatures::None;
    p.synchronous = true;
    p.asset_map = false;
    p.hunt = arm.hunt;
    p.settling = arm.settling;
    p.sync_job_nodes = kFaultedJobNodes;
    p.settling_debounce = 1;  // the game's prover asked again soon after the fault
    // Fault-free: the gather's allocations, the job's answer inside it, the
    // size of its prover's tree, the allocations the job makes (the ladder's
    // test-only job hook reads this thread's countdown as the job begins and
    // once its verdict is filed) - and the twin's verdicts after searching on.
    long long total = 0;
    long long job = 0;
    std::vector<LadderVerdict> twin;
    {
      Search s(root, p);
      REQUIRE(s.shared_ladder() != nullptr);
      long long began = 0;
      int jobs = 0;
      s.shared_ladder()->set_job_hook_for_tests([&](bool begins) {
        if (begins) {
          began = t5d_test::alloc::fail_countdown;
          ++jobs;
        } else {
          job += began - t5d_test::alloc::fail_countdown;
        }
      });
      total = allocations_of([&] { (void)s.gather(1); });
      s.shared_ladder()->set_job_hook_for_tests(nullptr);
      REQUIRE_EQ(jobs, 1);
      REQUIRE_EQ(s.verdicts().size(), std::size_t{1});  // the root's question, answered inside the gather
      REQUIRE(s.verdicts().front().job == (arm.hunt ? LadderJob::Hunt : LadderJob::RootSettling));
      REQUIRE(s.verdicts().front().stats.tree_nodes >= 64);  // the deque's map was reallocated
      s.abandon();
      s.run(*uniform, Limits{kOn});
      twin = s.verdicts();
      const VerificationLadder::Stats st = s.shared_ladder()->stats();
      REQUIRE_EQ(st.contradictions + st.out_of_memory, std::uint64_t{0});
    }
    std::size_t faults = 0;
    std::size_t in_jobs = 0;
    std::size_t asked_again = 0;
    std::size_t flips = 0;
    std::string printed;
    // Which allocations of the gather were failed, and how often each.
    std::vector<int> failed_at(static_cast<std::size_t>(total), 0);
    const long long stride = most <= 0 || total <= most ? 1 : 1 + total / most;
    {
      CapturedStderr capture(capture_file);
      for (long long k = 0; k < total; k += k < 64 || k + 64 >= total ? 1 : stride) {
        Search s(root, p);
        REQUIRE(s.shared_ladder() != nullptr);
        ++failed_at[static_cast<std::size_t>(k)];
        const bool threw = faulted(k, [&] { (void)s.gather(1); });
        if (!threw) s.abandon();
        faults += threw ? 1u : 0u;
        const VerificationLadder::Stats st = s.shared_ladder()->stats();
        CHECK_EQ(st.contradictions, std::uint64_t{0});  // an allocation failure is none
        CHECK(st.out_of_memory <= 1);
        if (st.out_of_memory != 0) {
          ++in_jobs;
          CHECK(threw);                 // the job's failure reached the caller
          CHECK(s.verdicts().empty());  // and gave no verdict
        }
        CHECK_NOTHROW(s.check_invariants());
        s.run(*uniform, Limits{kOn});
        CHECK_NOTHROW(s.check_invariants());
        const VerificationLadder::Stats after = s.shared_ladder()->stats();
        CHECK_EQ(after.contradictions, std::uint64_t{0});
        CHECK_EQ(after.out_of_memory, st.out_of_memory);
        CHECK_EQ(after.asked,
                 after.answered + after.cancelled + after.discarded + after.contradictions + after.out_of_memory);
        if (st.out_of_memory != 0 && after.asked > st.asked) ++asked_again;
        for (const LadderVerdict& v : s.verdicts()) {
          for (const LadderVerdict& t : twin) {
            if (v.job != t.job || v.depth != t.depth || !(v.position == t.position)) continue;
            const bool decided = v.status != ProofStatus::Unknown && t.status != ProofStatus::Unknown;
            if (decided && v.status != t.status) ++flips;
          }
        }
      }
      printed = capture.end();
    }
    std::printf("  %s: %lld allocations in the gather (every %lld%s failed), %lld of them the job's; %zu faults, %zu "
                "of them inside the job (each counted out of memory, none a contradiction), %zu searches asked the "
                "ladder again after one, %zu facts flipped\n",
                arm.name, total, stride, stride == 1 ? "" : " between the first and the last 64", job, faults, in_jobs,
                asked_again, flips);
    CHECK(printed.find("a contradiction in the rules code") == std::string::npos);  // nothing reported
    CHECK(in_jobs > (stride == 1 ? 100u : 20u));  // not vacuous: the faults fell in the prover
    CHECK(faults >= in_jobs);
    if (stride == 1) {
      // Every allocation of the gather failed, each exactly once, and each
      // fault came out of the call (the mutation pass's S2 and S2b: a sweep
      // stopping early passed every check) ...
      CHECK(std::all_of(failed_at.begin(), failed_at.end(), [](int n) { return n == 1; }));
      CHECK_EQ(faults, static_cast<std::size_t>(total));
      // ... and the faults inside the job are exactly the job's allocations,
      // as the fault-free run counted them - no margin: the run is
      // deterministic, and a fault at the job's n-th allocation fails that
      // allocation (S3: the same 32 allocations failed over and over passed
      // the floor above, which counts faults, not distinct allocations).
      CHECK_EQ(in_jobs, static_cast<std::size_t>(job));
    }
    CHECK_EQ(flips, std::size_t{0});
    if (arm.settling) {
      CHECK(asked_again > 0);  // the game's prover, asked again after its failure
    }
  }
}

}  // namespace

TEST(mcts_fault_an_allocation_failure_inside_a_ladder_job_is_no_contradiction) {
  // Every allocation of the gather, Hunt's and the root settling scan's alike
  // (sweep_ladder_job_faults).
  sweep_ladder_job_faults(0);
}

TEST(mcts_fault_an_allocation_failure_on_the_ladders_worker_thread_is_no_contradiction) {
  // Issue 604 on the asynchronous ladder (review findings M1, L2, and the
  // mutation pass's L8 and L9 of 2026-11-29): its jobs run on its worker
  // thread, out of reach of the tests' fault countdown (it is per thread) -
  // so the ladder's test-only job hook arms the countdown there, on the
  // worker, just before the job's prover starts, and reads and disarms it
  // once the job's outcome is filed. Every allocation of the worker's
  // handling of a Hunt job and of a root settling scan is failed in turn, on
  // a fresh ladder each time (one prover thread, a node budget, no clock:
  // deterministic). The last of them is the room for the verdict (done_
  // starts empty): before the fix a failure there left the worker thread's
  // function by exception, and the process ended (std::terminate). At each
  // fault: the job is counted out of memory, never a contradiction, nothing
  // printed, no verdict given, and take() rethrows the std::bad_alloc - once;
  // the ladder's counts add up.
  const GameState root = asset_position();
  SearchParams params;
  params.expand.square_features = SquareFeatures::None;
  params.verification_threads = 1;  // the prover on the worker thread alone
  const LadderOptions options = ladder_options(params);
  REQUIRE(!options.synchronous);
  std::filesystem::create_directories(T5D_TEST_SCRATCH);
  const std::filesystem::path capture_file =
      std::filesystem::path(T5D_TEST_SCRATCH) / "worker-thread-fault-stderr.txt";
  for (const LadderJob kind : {LadderJob::Hunt, LadderJob::RootSettling}) {
    // Fault-free: the allocations of the job's handling on the worker thread.
    long long total = 0;
    {
      constexpr long long kFar = std::numeric_limits<long long>::max();
      VerificationLadder ladder(options, root.rules(), root.multiverse().ruleset());
      long long left = 0;
      ladder.set_job_hook_for_tests([&left](bool begins) {
        if (begins) {
          t5d_test::alloc::fail_countdown = kFar;
        } else {
          left = t5d_test::alloc::fail_countdown;
          t5d_test::alloc::fail_countdown = -1;
        }
      });
      (void)ladder.begin_decision();
      ladder.ask(kind, root, {}, 3, 0, kFaultedJobNodes);
      ladder.wait_idle();
      total = kFar - left;
      REQUIRE_EQ(ladder.take().size(), std::size_t{1});
      const VerificationLadder::Stats st = ladder.stats();
      REQUIRE_EQ(st.contradictions + st.out_of_memory, std::uint64_t{0});
      REQUIRE(total > 100);
    }
    std::size_t faults = 0;
    std::size_t rethrown = 0;
    std::string printed;
    {
      CapturedStderr capture(capture_file);
      for (long long k = 0; k < total; ++k) {
        VerificationLadder ladder(options, root.rules(), root.multiverse().ruleset());
        bool fired = false;
        ladder.set_job_hook_for_tests([k, &fired](bool begins) {
          if (begins) {
            t5d_test::alloc::fail_countdown = k;
          } else {
            fired = t5d_test::alloc::fail_countdown < 0;
            t5d_test::alloc::fail_countdown = -1;
          }
        });
        (void)ladder.begin_decision();
        ladder.ask(kind, root, {}, 3, 0, kFaultedJobNodes);
        ladder.wait_idle();
        const VerificationLadder::Stats st = ladder.stats();
        CHECK(fired);  // every allocation counted fault-free is one the job makes again
        faults += fired ? 1u : 0u;
        CHECK_EQ(st.asked, std::uint64_t{1});
        CHECK_EQ(st.contradictions, std::uint64_t{0});   // an allocation failure is none (L8)
        CHECK_EQ(st.out_of_memory, std::uint64_t{1});    // ... it is counted out of memory, once (L8)
        bool threw = false;
        try {
          (void)ladder.take();
        } catch (const std::bad_alloc&) {
          threw = true;
        }
        CHECK(threw);  // ... and reaches the caller through take() (L9)
        rethrown += threw ? 1u : 0u;
        CHECK(ladder.take().empty());  // rethrown once, and no verdict
        const VerificationLadder::Stats after = ladder.stats();
        CHECK_EQ(after.asked,
                 after.answered + after.cancelled + after.discarded + after.contradictions + after.out_of_memory);
      }
      printed = capture.end();
    }
    std::printf("  the asynchronous ladder's %s job: %lld allocations on its worker thread, %zu faults, each counted "
                "out of memory and rethrown by take() (%zu), none a contradiction\n",
                kind == LadderJob::Hunt ? "Hunt" : "root settling", total, faults, rethrown);
    CHECK(printed.find("a contradiction in the rules code") == std::string::npos);  // nothing reported (L8)
    CHECK_EQ(faults, static_cast<std::size_t>(total));
    CHECK_EQ(rethrown, static_cast<std::size_t>(total));
  }
}
