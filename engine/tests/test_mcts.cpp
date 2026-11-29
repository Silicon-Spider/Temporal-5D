// The main search (t5d/mcts.hpp; engine stage E6a): design spec §15.4's
// invariants under uniform and random evaluators - visit counts consistent
// through backup, virtual loss always released, solved bounds propagating and
// never contradicting, LCB and secure child choosing only among eligible
// children, re-rooting keeping only reachable nodes while state-keyed facts
// survive, the synchronous mode bit-reproducible, MCGS transposition hits
// returning identical evaluations - and the mechanics behind them: both D2
// arms, the legal-move children, dead ends, widening, noise, the turn cap,
// H37's "unknown is never terminal", the disabled proof store.
//
// The positions are written for these tests. Where a test rests on a rules
// fact (a mate, a stalemate, a forced loss), the fact is derived by hand in a
// comment where that is short, and is in every case RE-CHECKED by the test
// itself with E4's exhaustive detectors (t5d/search.hpp) - the rules are E4's
// and the gate's to prove; these tests prove the search.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "t5d/expand.hpp"
#include "t5d/fen.hpp"
#include "t5d/fingerprint.hpp"
#include "t5d/mcts.hpp"
#include "t5d/movegen.hpp"
#include "t5d/prover.hpp"
#include "t5d/search.hpp"
#include "t5d/state.hpp"
#include "t5d/variants.hpp"
#include "test_framework.hpp"
#include "test_game_tree.hpp"
#include "test_mate_refs.hpp"
#include "test_play.hpp"
#include "test_positions.hpp"
#include "test_rulesets.hpp"
#include "test_solver_refs.hpp"
#include "test_support.hpp"
#include "test_tiny.hpp"

using namespace t5d;
using namespace t5d::mcts;
using t5d_test::game;

namespace {

GameState variant(const char* name, const RuleOptions& rules = {}) {
  const Variant* v = find_variant(name);
  if (v == nullptr) throw std::logic_error(std::string("no variant ") + name);
  return variant_start(*v, rules);
}

// Search parameters that keep the tests fast: no square features (the
// built-in evaluators read none).
SearchParams fast(SearchParams p = {}) {
  p.expand.square_features = SquareFeatures::None;
  return p;
}

// The candidate list a search under `p` scores at `state` with `moves_made`
// made (EvalCache's candidates): the leaf's expansion made again, outside any
// deadline - the search's own options.
std::uint64_t candidates_of(const GameState& state, const SearchParams& p, int moves_made) {
  ExpandOptions o = p.expand;
  o.legal_moves = p.legal_moves_only;
  o.legality = p.legality;
  Expansion x;
  expand(state, o, x, moves_made);
  return candidate_digest(x);
}

// An evaluator that forwards to another and records what it was asked.
class Recording final : public Evaluator {
 public:
  explicit Recording(Evaluator& inner) : inner_(inner) {}
  void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
    inner_.evaluate(batch, out);
    for (std::size_t i = 0; i < batch.size(); ++i) {
      keys.push_back(batch[i].key);
      seen.emplace(batch[i].key, out[i]);
      ++calls;
    }
  }
  void on_new_root(const GameState& root, std::uint64_t epoch) override {
    ++new_roots;
    inner_.on_new_root(root, epoch);
  }
  std::vector<std::uint64_t> keys;
  std::multimap<std::uint64_t, Evaluation> seen;
  std::size_t calls = 0;
  std::size_t new_roots = 0;

 private:
  Evaluator& inner_;
};

// An evaluator that throws on its n-th call.
class Failing final : public Evaluator {
 public:
  explicit Failing(int fail_on) : fail_on_(fail_on) {}
  void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
    if (++calls_ == fail_on_) throw std::runtime_error("the evaluator failed");
    for (std::size_t i = 0; i < batch.size(); ++i) {
      out[i].logits.assign(batch[i].expansion->moves().size(), 0.0f);
      out[i].wdl = wdl_of(0.0);
      out[i].value = two_hot(0.0);
    }
  }

 private:
  int fail_on_;
  int calls_ = 0;
};

// One move far more likely than the rest: a sharp policy.
class Sharp final : public Evaluator {
 public:
  void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
    for (std::size_t i = 0; i < batch.size(); ++i) {
      out[i].logits.assign(batch[i].expansion->moves().size(), 0.0f);
      if (!out[i].logits.empty()) out[i].logits[0] = 30.0f;
      out[i].wdl = wdl_of(0.0);
      out[i].value = two_hot(0.0);
    }
  }
};

Outcome verdict_of(const GameState& s) { return detect_mate(s, Detector::Hypercuboid).verdict; }

// Every configuration the invariants are checked under.
struct Config {
  const char* name;
  TurnSplit split;
  bool graph;
  bool widening;
  bool e2;
  bool e3;
  NodeKey key;
  bool proof_channel;  // off by rule (H41); the invariants hold either way
};
const std::vector<Config> kConfigs = {
    {"ply tree, solver", TurnSplit::BoardMove, false, true, false, false, NodeKey::State, true},
    {"ply graph", TurnSplit::BoardMove, true, true, false, false, NodeKey::State, false},
    {"ply graph origins, solver", TurnSplit::BoardMove, true, true, true, true, NodeKey::StateAndOrigins, true},
    {"ply tree, no widening, E2+E3", TurnSplit::BoardMove, false, false, true, true, NodeKey::State, false},
    // D2's flat form: whole turns generated best first (it replaced the
    // enumerating whole-turn arm's two configurations).
    {"flat tree, solver", TurnSplit::Flat, false, true, false, false, NodeKey::State, true},
    {"flat graph, E2+E3", TurnSplit::Flat, true, true, true, true, NodeKey::State, false},
    // D2's tree form (§8.2's interaction gates, the default readings): a tree,
    // and under MCGS, where only evaluated nodes are graph nodes (§8.5, C11;
    // the 2026-11-15 review settling build-log spec issue 301).
    {"tree form, solver", TurnSplit::Tree, false, true, false, false, NodeKey::State, true},
    {"tree form, no widening, E2+E3", TurnSplit::Tree, false, false, true, true, NodeKey::StateAndOrigins, false},
    {"tree form graph, solver", TurnSplit::Tree, true, true, false, false, NodeKey::State, true},
    {"tree form graph origins, no widening, E2+E3", TurnSplit::Tree, true, false, true, true, NodeKey::StateAndOrigins,
     false},
};

SearchParams params_of(const Config& c) {
  SearchParams p = fast();
  p.split = c.split;
  p.graph = c.graph;
  p.widening = c.widening;
  p.variance_scaled_cpuct = c.e2;
  p.uncertainty_weighted_backup = c.e2;
  p.variance_bonus = c.e3;
  p.node_key = c.key;
  p.proof_channel = c.proof_channel;
  return p;
}

// The two positions most tests start from: the Standard start, and a
// position a few actions into Standard - Two Timelines (two boards to play
// each turn: the ply split's intra-turn transpositions).
GameState two_timelines_after(int actions) {
  GameState s = variant("Standard - Two Timelines");
  const std::unique_ptr<Evaluator> u = make_evaluator(BuiltinEvaluator::Uniform);
  for (int a = 0; a < actions; ++a) {
    const ActionList list = list_legal_actions(s, 1, Detector::Hypercuboid);
    if (list.actions.empty()) break;
    s = list.actions.front().result;
  }
  return s;
}

}  // namespace

// ---- §15.4: visit counts consistent through backup -------------------------------------

TEST(mcts_visit_counts_are_consistent_through_backup) {
  for (const Config& c : kConfigs) {
    for (const GameState& start : {variant("Standard"), two_timelines_after(2)}) {
      const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 7);
      Search search(start, params_of(c));
      search.run(*ev, Limits{120});
      CHECK_NOTHROW(search.check_invariants());
      const NodeView root = search.node(search.root());
      CHECK_EQ(static_cast<std::uint64_t>(root.visits), search.stats().playouts);
      // The root's visits are its own evaluation plus its children's.
      std::uint64_t through = 0;
      for (std::size_t i = 0; i < root.edge_count; ++i) through += search.edge(search.root(), i).visits;
      CHECK_EQ(static_cast<std::uint64_t>(root.visits), root.ends + through);
      CHECK(search.stats().playouts >= 120 || search.root_solved());
      if (c.graph) CHECK(search.stats().key_collisions == 0);
    }
  }
}

// ---- §15.4: virtual loss always released -------------------------------------------------

TEST(mcts_virtual_loss_is_released_by_delivery_and_abandon) {
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 3);
  SearchParams p = fast();
  p.batch_size = 8;
  Search search(variant("Standard"), p);
  search.run(*ev, Limits{40});
  // A batch in flight carries virtual loss on its paths.
  const std::size_t n = search.gather(8);
  REQUIRE(n > 0);
  CHECK(search.node(search.root()).virtual_loss > 0);
  CHECK_THROWS_AS(search.check_invariants(), std::logic_error);  // a batch is waiting
  search.abandon();
  CHECK_NOTHROW(search.check_invariants());
  // Gathered again and delivered: released, and backed up.
  const std::uint64_t before = search.stats().playouts;
  const std::size_t m = search.gather(8);
  REQUIRE(m > 0);
  std::vector<Evaluation> out(m);
  ev->evaluate(search.requests(), out);
  search.deliver(out);
  CHECK_NOTHROW(search.check_invariants());
  CHECK(search.stats().playouts >= before + m);
}

TEST(mcts_virtual_loss_is_released_by_delivery_and_abandon_in_every_configuration) {
  // The test above under every configuration the invariants are checked in -
  // D2's flat and tree forms, graphs, E2+E3 and the solver among them (the
  // gate lane's done-means audit, 2026-10-24: delivery and abandon were tested
  // under the default ply split only), from two roots: the Standard start and
  // Two Timelines a few actions in (two boards to play each turn).
  std::size_t batches = 0;
  for (const Config& c : kConfigs) {
    for (const bool two : {false, true}) {
      const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 5 + batches);
      SearchParams p = params_of(c);
      p.batch_size = 8;
      p.hunt = p.settling = false;  // the ladder's asynchronous verdicts are test_ladder.cpp's
      Search search(two ? two_timelines_after(2) : variant("Standard"), p);
      search.run(*ev, Limits{40});
      const std::size_t n = search.gather(8);
      REQUIRE(n > 0);
      CHECK(search.node(search.root()).virtual_loss > 0);
      CHECK_THROWS_AS(search.check_invariants(), std::logic_error);  // a batch is waiting
      search.abandon();
      CHECK_EQ(search.node(search.root()).virtual_loss, 0u);
      CHECK_NOTHROW(search.check_invariants());
      const std::uint64_t before = search.stats().playouts;
      const std::size_t m = search.gather(8);
      REQUIRE(m > 0);
      std::vector<Evaluation> out(m);
      ev->evaluate(search.requests(), out);
      search.deliver(out);
      CHECK_EQ(search.node(search.root()).virtual_loss, 0u);
      CHECK_NOTHROW(search.check_invariants());
      CHECK(search.stats().playouts >= before + m);
      // ... and the search runs on.
      search.run(*ev, Limits{20});
      CHECK_NOTHROW(search.check_invariants());
      ++batches;
    }
  }
  CHECK_EQ(batches, 2 * kConfigs.size());
}

TEST(mcts_a_batch_is_bounded_in_visits_of_every_kind) {
  // A batch of 8 is 8 visits: the leaves sent for evaluation plus the visits
  // completed without the evaluator (here the mate and the turn cap's
  // terminals). Never a run's worth of terminal visits behind one pending
  // leaf's virtual loss.
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
  SearchParams p = fast();
  p.batch_size = 8;
  p.proof_channel = false;
  p.turn_cap.turns = 1;  // every turn start after Black's first action is capped
  Search search(game({"[k4/4Q/1K3/5/5:0:1:w]"}, BoardSize{5, 5}), p);
  std::size_t gathers = 0;
  std::size_t completed_without = 0;
  for (int i = 0; i < 100; ++i) {
    const std::uint64_t before = search.stats().playouts;
    const std::size_t n = search.gather(8, 1u << 30);
    const std::uint64_t done = search.stats().playouts - before;
    CHECK(done + n <= 8);
    completed_without += static_cast<std::size_t>(done);
    ++gathers;
    if (n == 0) {
      if (done == 0) break;
      continue;
    }
    std::vector<Evaluation> out(n);
    ev->evaluate(search.requests(), out);
    search.deliver(out);
  }
  CHECK(gathers > 10);
  CHECK(completed_without > 0);
  CHECK_NOTHROW(search.check_invariants());
}

TEST(mcts_virtual_loss_is_released_when_the_evaluator_fails) {
  for (const Config& c : kConfigs) {
    Failing failing(3);
    Search search(two_timelines_after(1), params_of(c));
    CHECK_THROWS_AS(search.run(failing, Limits{200}), std::runtime_error);
    CHECK_NOTHROW(search.check_invariants());
    // ... and the search goes on afterwards.
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
    search.run(*ev, Limits{30});
    CHECK_NOTHROW(search.check_invariants());
  }
}

TEST(mcts_a_malformed_evaluation_is_refused_and_released) {
  Search search(variant("Standard"), fast());
  const std::size_t n = search.gather(4);
  REQUIRE(n == 1);  // the root is the only leaf
  std::vector<Evaluation> out(1);
  out[0].logits.assign(3, 0.0f);  // the Standard start has 20 moves
  out[0].wdl = wdl_of(0.0);
  out[0].value = two_hot(0.0);
  CHECK_THROWS_AS(search.deliver(out), std::invalid_argument);
  CHECK_NOTHROW(search.check_invariants());
  // Each malformed field, alone, is refused and the batch released.
  const auto refused = [&](const std::function<void(Evaluation&)>& spoil) {
    CHECK_EQ(search.gather(4), std::size_t{1});
    std::vector<Evaluation> bad(1);
    bad[0].logits.assign(20, 0.0f);
    bad[0].wdl = wdl_of(0.25);
    spoil(bad[0]);
    CHECK_THROWS_AS(search.deliver(bad), std::invalid_argument);
    CHECK_NOTHROW(search.check_invariants());
  };
  refused([](Evaluation& e) { e.wdl.fill(0.0f); });                     // D3: the WDL is required
  refused([](Evaluation& e) { e.wdl[1] = -0.1f; });                     // ... a distribution
  refused([](Evaluation& e) { e.wdl[2] = std::nanf(""); });
  refused([](Evaluation& e) { e.value = std::array<float, kValueBins>{}; });  // a categorical given: not all zero
  refused([](Evaluation& e) { e.error = -1.0f; });                      // the error head: >= 0
  refused([](Evaluation& e) { e.error = std::numeric_limits<float>::infinity(); });
  refused([](Evaluation& e) { e.moves_left = -0.5f; });                 // moves-left: >= 0
  refused([](Evaluation& e) { e.logits[2] = std::nanf(""); });
  CHECK_EQ(search.gather(4), std::size_t{1});
  out[0].logits.assign(20, 0.0f);
  out[0].wdl = {0.5f, 0.25f, 0.25f};  // W - L = 0.25, D = 0.25
  out[0].value.reset();                // the categorical, the error head, moves-left: optional
  CHECK_NOTHROW(search.deliver(out));
  const NodeView root = search.node(search.root());
  CHECK(std::abs(root.eval_mean - 0.25) < 1e-12);
  CHECK(std::abs(root.eval_draw - 0.25) < 1e-12);
  CHECK_EQ(root.eval_variance, 0.0);  // no categorical: no uncertainty signal
  CHECK(std::isnan(root.eval_error) && std::isnan(root.eval_moves_left));
}

// ---- §15.4: solved bounds propagating and never contradicting ---------------------------

namespace {

// White to move on one 5x5 board at T1: k a5; Q e4, K b3. Qb4 is mate - the
// queen checks a5 along the diagonal, a4 and b5 are the queen's, b4 is
// guarded by the king, and Black at T1 has no board of its own in the past to
// travel to (rulebook L4: a move lands on a board of the mover's colour). (Qa4
// and Qe5 mate too.)
GameState mate_in_one() { return game({"[k4/4Q/1K3/5/5:0:1:w]"}, BoardSize{5, 5}); }

// White to move on one 4x4 board: k d4; B a2, q c2, K d2. White is in check from
// the queen; c1, d1, c3 and d3 are covered, so Kxc2 is the only move - after
// which Black's king (c4 under the bishop, c3 and d3 under the king) has no
// move and is not in check: stalemate (C10, a draw).
GameState forced_draw() { return game({"[3k/4/B1qK/4:0:1:w]"}, BoardSize{4, 4}); }

// White to move on one 4x4 board: K a3; b d3, n d2, k b1. Every legal action
// of White's leaves Black a mate in one (found and checked by E4's detectors in
// the test; at T2 White could travel, and the detectors judge that too).
GameState forced_loss() { return game({"[4/K2b/3n/1k2:0:1:w]"}, BoardSize{4, 4}); }

// The premise of a forced loss for the side to move, checked with E4's
// detectors: every legal action leads to a position with a mating reply.
bool every_action_allows_mate(const GameState& s) {
  const ActionList acts = list_legal_actions(s, 64, Detector::Hypercuboid);
  if (!acts.stats.exhaustive || acts.actions.empty()) return false;
  for (const LegalAction& a : acts.actions) {
    const ActionList replies = list_legal_actions(a.result, 512, Detector::Hypercuboid);
    if (!replies.stats.exhaustive) return false;
    bool mate = false;
    for (const LegalAction& b : replies.actions) mate = mate || verdict_of(b.result) == Outcome::Checkmate;
    if (!mate) return false;
  }
  return true;
}

}  // namespace

TEST(mcts_solver_proves_a_mate_in_one_and_plays_it) {
  const GameState s = mate_in_one();
  // The premise, by E4's detectors: some legal action mates.
  bool premise = false;
  for (const LegalAction& a : list_legal_actions(s, 100, Detector::Hypercuboid).actions) {
    premise = premise || verdict_of(a.result) == Outcome::Checkmate;
  }
  REQUIRE(premise);
  for (const bool after_shift : {true, false}) {  // Q4: R8's reading, and the Guide-literal one
    RuleOptions rules;
    rules.moves_after_shift = after_shift;
    const GameState start = game({"[k4/4Q/1K3/5/5:0:1:w]"}, BoardSize{5, 5}, rules);
    // Every D2 arm, each as a tree and as MCGS's graph - the tree form under
    // graph search among them (decision 10 of the 2026-11-15 review).
    for (const t5d_test::solver::Arm& arm : t5d_test::solver::arms(t5d_test::solver::Graphs::All)) {
      const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
      SearchParams p = fast();
      p.proof_channel = true;  // the in-tree solver under test (off by rule, H41)
      p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
      p.split = arm.split;
      p.graph = arm.graph;
      Search search(start, p);
      search.run(*ev, Limits{2000});
      if (!search.root_solved()) std::fprintf(stderr, "  the mate in one is not solved under the %s\n", arm.name);
      CHECK(search.root_solved());
      const NodeView root = search.node(search.root());
      CHECK_EQ(root.lo, 1);
      CHECK_EQ(root.hi, 1);
      CHECK(search.stats().playouts < 2000);  // the search stopped once the root was solved
      const Choice c = search.choose();
      CHECK(c.reason == ChoiceReason::ProvenWin);
      const std::vector<RootChild> children = search.root_children();
      const RootChild& chosen = children.at(c.index);
      REQUIRE(chosen.child != kNoNode);
      // Under the ply split and the tree form (its nodes and edges are the ply
      // split's) the mating move leaves White's action open (D8): its node is
      // White's, proven won, and its submit edge reaches the mate.
      NodeId mate = chosen.child;
      if (arm.split != TurnSplit::Flat) {
        const NodeView mid = search.node(mate);
        CHECK(!mid.turn_start);
        CHECK(mid.mover == Colour::White);
        CHECK_EQ(mid.lo, 1);
        mate = kNoNode;
        for (std::size_t i = 0; i < mid.edge_count; ++i) {
          const EdgeView e = search.edge(chosen.child, i);
          if (e.submit) mate = e.child;
        }
        REQUIRE(mate != kNoNode);
      }
      CHECK(search.node(mate).terminal == Terminal::Checkmate);
      CHECK(verdict_of(*search.node(mate).state) == Outcome::Checkmate);
      CHECK_NOTHROW(search.check_invariants());
      // Solved: more running consumes no evaluation.
      const std::uint64_t evaluations = search.stats().evaluations;
      search.run(*ev, Limits{50});
      CHECK_EQ(search.stats().evaluations, evaluations);
    }
  }
}

TEST(mcts_solver_proves_a_draw_when_every_child_is_drawn) {
  const GameState s = forced_draw();
  const ActionList acts = list_legal_actions(s, 16, Detector::Hypercuboid);
  REQUIRE(acts.stats.exhaustive);
  REQUIRE(!acts.actions.empty());
  for (const LegalAction& a : acts.actions) REQUIRE(verdict_of(a.result) == Outcome::Stalemate);
  // The three arms as trees, and the tree form under graph search (decision 10
  // of the 2026-11-15 review; the ply split's and the flat form's graphs prove
  // their draws in mcts_solver_agrees_with_df_pn_on_constructed_mates).
  for (const t5d_test::solver::Arm& arm : t5d_test::solver::arms(t5d_test::solver::Graphs::TreeForm)) {
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 5);
    SearchParams p = fast();
    p.proof_channel = true;  // the in-tree solver under test (off by rule, H41)
    p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
    p.split = arm.split;
    p.graph = arm.graph;
    Search search(s, p);
    search.run(*ev, Limits{200});
    if (!search.root_solved()) std::fprintf(stderr, "  the forced draw is not solved under the %s\n", arm.name);
    CHECK(search.root_solved());
    CHECK_EQ(search.node(search.root()).lo, 0);
    CHECK_EQ(search.node(search.root()).hi, 0);
    const Choice c = search.choose();
    CHECK(c.reason == ChoiceReason::SecureChild);
    CHECK_NOTHROW(search.check_invariants());
  }
}

TEST(mcts_solver_proves_a_loss_when_every_child_is_lost) {
  const GameState s = forced_loss();
  REQUIRE(every_action_allows_mate(s));
  // Every D2 arm, each as a tree and as MCGS's graph - the tree form under
  // graph search among them (decision 10 of the 2026-11-15 review).
  for (const t5d_test::solver::Arm& arm : t5d_test::solver::arms(t5d_test::solver::Graphs::All)) {
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
    SearchParams p = fast();
    p.proof_channel = true;  // the in-tree solver under test (off by rule, H41)
    p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
    p.split = arm.split;
    p.graph = arm.graph;
    Search search(s, p);
    search.run(*ev, Limits{20000});
    if (!search.root_solved()) std::fprintf(stderr, "  the forced loss is not solved under the %s\n", arm.name);
    CHECK(search.root_solved());
    CHECK_EQ(search.node(search.root()).lo, -1);
    CHECK_EQ(search.node(search.root()).hi, -1);
    // Every root child is proven lost: final selection says so.
    const Choice c = search.choose();
    CHECK(c.reason == ChoiceReason::AllLost);
    for (const RootChild& child : search.root_children()) CHECK_EQ(child.hi, -1);
    CHECK_NOTHROW(search.check_invariants());
  }
}

namespace {

// Small positions where Q4's two readings differ: a 4x4 board on timeline 0
// that White must play at T1, and White's own timeline +1 with a board at T2 -
// ahead of the present, so optional: after the shift R8 lets White play it
// before submitting, the Guide-literal reading does not. Kings and a few
// pieces at random (seeded); positions the state rules refuse are skipped.
std::vector<GameState> two_board_positions(const RuleOptions& rules, int count, std::uint64_t seed) {
  t5d_test::Rng rng(seed);
  const char pieces[] = {'Q', 'R', 'N', 'B', 'q', 'r', 'n', 'b'};
  std::vector<GameState> out;
  for (int attempt = 0; attempt < 4000 && static_cast<int>(out.size()) < count; ++attempt) {
    std::vector<std::string> boards;
    for (const char* place : {":0:1:w]", ":+1:2:w]"}) {
      std::string cells(16, '.');
      const auto put = [&](char c) {
        for (;;) {
          const int sq = rng.below(16);
          if (cells[static_cast<std::size_t>(sq)] == '.') {
            cells[static_cast<std::size_t>(sq)] = c;
            return;
          }
        }
      };
      put('K');
      put('k');
      const int extra = rng.below(3);
      for (int i = 0; i < extra; ++i) put(pieces[rng.below(8)]);
      std::string fen = "[";
      for (int rank = 3; rank >= 0; --rank) {
        int blank = 0;
        for (int file = 0; file < 4; ++file) {
          const char c = cells[static_cast<std::size_t>(rank * 4 + file)];
          if (c == '.') {
            ++blank;
            continue;
          }
          if (blank > 0) fen += std::to_string(blank);
          blank = 0;
          fen += c;
        }
        if (blank > 0) fen += std::to_string(blank);
        if (rank > 0) fen += '/';
      }
      boards.push_back(fen + place);
    }
    try {
      GameState s = game(boards, BoardSize{4, 4}, rules, Colour::White);
      if (verdict_of(s) != Outcome::Ongoing) continue;
      out.push_back(std::move(s));
    } catch (const std::exception&) {
    }
  }
  return out;
}

}  // namespace

TEST(mcts_with_the_solver_off_terminals_are_valued_and_nothing_else_is_proven) {
  // The default until the user rules (H23; spec §11.1 item 2): a terminal is
  // valued as its game result, but no bound propagates - no non-terminal node
  // is solved, the search runs every playout, and final selection takes no
  // proof (no ProvenWin, SecureChild or AllLost). The mate in one is still
  // found, by its value.
  CHECK(!SearchParams{}.proof_channel);
  for (const TurnSplit split : {TurnSplit::BoardMove, TurnSplit::Flat}) {
    for (const bool graph : {false, true}) {
      for (int which = 0; which < 3; ++which) {
        const GameState s = which == 0 ? mate_in_one() : which == 1 ? forced_draw() : forced_loss();
        SearchParams p = fast();
        p.split = split;
        p.graph = graph;
        const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
        Search search(s, p);
        search.run(*ev, Limits{1500});
        CHECK_NOTHROW(search.check_invariants());
        CHECK_EQ(search.stats().playouts, std::uint64_t{1500});
        CHECK(!search.root_solved());
        CHECK(search.stats().checkmates + search.stats().stalemates > 0);
        for (NodeId id = 0; id < search.node_count(); ++id) {
          const NodeView n = search.node(id);
          if (n.terminal != Terminal::None) continue;
          CHECK_EQ(n.lo, -1);
          CHECK_EQ(n.hi, 1);
        }
        for (const RootChild& c : search.root_children()) {
          CHECK_EQ(c.lo, -1);
          CHECK_EQ(c.hi, 1);
        }
        const auto [index, reason] = search.choose();
        CHECK(reason == ChoiceReason::Lcb || reason == ChoiceReason::Visits);
        if (which == 0) {
          // The chosen line mates: its moves, then the submission.
          GameState t = s;
          for (const Move& m : search.root_children().at(index).moves) t.apply(m);
          if (split == TurnSplit::Flat || t.obligations_met()) {
            REQUIRE(t.submission_status() == SubmitStatus::Safe);
            t.submit();
            CHECK(verdict_of(t) == Outcome::Checkmate);
          }
          CHECK(search.root_children().at(index).q > 0.5);
        }
      }
    }
  }
}

TEST(mcts_solver_agrees_with_the_brute_force_game_tree_under_both_q4_readings) {
  // The search's proofs against E7's brute-force game tree (test_game_tree.hpp:
  // the reference's enumeration of every move sequence, plain minimax), which
  // shares none of the search's machinery: never opposite verdicts, and every
  // mate in one (Win at distance 1) proved. Under the board-move split the
  // proofs run through mid-action nodes and explicit submit edges (D8).
  std::size_t compared = 0;
  std::size_t search_proofs = 0;
  std::size_t mates_in_one = 0;
  for (const bool after_shift : {true, false}) {
    RuleOptions rules;
    rules.moves_after_shift = after_shift;
    std::vector<GameState> positions = two_board_positions(rules, 10, after_shift ? 41 : 43);
    positions.push_back(game({"[k4/4Q/1K3/5/5:0:1:w]"}, BoardSize{5, 5}, rules));
    positions.push_back(game({"[3k/4/B1qK/4:0:1:w]"}, BoardSize{4, 4}, rules));
    positions.push_back(game({"[4/K2b/3n/1k2:0:1:w]"}, BoardSize{4, 4}, rules));
    for (const GameState& s : positions) {
      t5d_test::GameTree tree;
      const t5d_test::GameValue truth = tree.solve(s, 2);
      if (truth.kind == t5d_test::GameValue::Kind::Unknown) continue;
      for (const TurnSplit split : {TurnSplit::BoardMove, TurnSplit::Flat}) {
        SearchParams p = fast();
        p.proof_channel = true;  // the in-tree solver under test (off by rule, H41)
        p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
        p.split = split;
        p.legality = LegalityOptions::exact();
        const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
        Search search(s, p);
        search.run(*ev, Limits{3000});
        CHECK_NOTHROW(search.check_invariants());
        ++compared;
        const NodeView root = search.node(search.root());
        using Kind = t5d_test::GameValue::Kind;
        if (root.lo == root.hi) ++search_proofs;
        if (root.lo == 1) CHECK(truth.kind == Kind::Win || truth.kind == Kind::Other);
        if (root.hi == -1) CHECK(truth.kind == Kind::Loss || truth.kind == Kind::Other);
        if (root.lo == 0 && root.hi == 0) CHECK(truth.kind != Kind::Win && truth.kind != Kind::Loss);
        if (truth.kind == Kind::Win) CHECK_EQ(root.hi, 1);
        if (truth.kind == Kind::Loss) CHECK_EQ(root.lo, -1);
        if (truth.kind == Kind::Win && truth.distance == 1) {
          ++mates_in_one;
          CHECK_EQ(root.lo, 1);  // complete for a mate in one
        }
      }
    }
  }
  CHECK(compared >= 20);
  CHECK(search_proofs > 0);
  CHECK(mates_in_one >= 4);
}

TEST(mcts_solver_bounds_never_contradict_in_play) {
  // Random play from small variants (where mates and stalemates come quickly)
  // searched at every turn start: the invariant check holds every node's
  // bounds against its children's, and a contradiction would have thrown.
  std::size_t solved_nodes = 0;
  t5d_test::Rng rng(11);
  for (const char* name : {"Focused - Just Kings", "Very Small - Open", "Very Small", "Standard"}) {
    for (int game_no = 0; game_no < 3; ++game_no) {
      GameState s = variant(name);
      for (int ply = 0; ply < 10; ++ply) {
        if (verdict_of(s) != Outcome::Ongoing) break;
        const Config& c = kConfigs[static_cast<std::size_t>(rng.below(static_cast<int>(kConfigs.size())))];
        const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Material);
        SearchParams sp = params_of(c);
        sp.proof_channel = true;
        sp.hunt = sp.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
        Search search(s, sp);
        search.run(*ev, Limits{60});
        CHECK_NOTHROW(search.check_invariants());
        for (NodeId id = 0; id < search.node_count(); ++id) {
          const NodeView n = search.node(id);
          if (n.lo == n.hi) ++solved_nodes;
          CHECK(n.terminal == Terminal::None || !n.expanded);  // terminals are never evaluated
        }
        const ActionList acts = list_legal_actions(s, 64, Detector::Hypercuboid);
        if (acts.actions.empty()) break;
        s = acts.actions[static_cast<std::size_t>(rng.below(static_cast<int>(acts.actions.size())))].result;
      }
    }
  }
  CHECK(solved_nodes > 0);
}

// ---- H41: the solver's proofs against df-pn (§15.4, §11.1) ---------------------------------
//
// At every solved turn start of a finished search (the proof channel on -
// test-only, as every solver test here; no store), the claim derived from the
// solved subtree (Win(k), Loss(k), Draw: tools/solver_proofs.hpp) against
// df-pn in its literal class at depth k - one thread, a node budget,
// deterministic: a Win(k) never disproven, a Loss(k)'s every successor never
// disproven at k - 1, no df-pn proof at a Loss or a Draw, and a Draw's
// successors not all proven lost. Every df-pn proof is certified by E4 alone
// (check_certificate). Zero contradictions; at least a count of decided
// comparisons; under every D2 arm the search has.

namespace {

using t5d::tools::DfpnChecker;
using t5d::tools::DfpnCheckOptions;
using t5d::tools::DfpnTally;
using t5d::tools::SolverClaim;

struct SolverRuns {
  std::size_t searches = 0;
  std::size_t roots_solved = 0;
  // What makes a search a graph search (the mutation pass's G2: a tree-form
  // "graph" arm whose searches ran the plain tree form passed every check):
  // the nodes MCGS's tree form keeps on their path - made by a move that
  // fired no gate (NodeView::path_local; no other arm makes one) - and the
  // edges linked to a node another parent made (SearchStats::transposition_hits).
  std::size_t path_local = 0;
  std::uint64_t transposition_hits = 0;
  // Solved nodes proven lost or drawn (hi < 1) with a live path-local child:
  // an upper bound that rests on an inherited node (the mutation pass's G4).
  std::size_t upper_through_local = 0;
  // Solved non-terminal nodes whose children (those the bound rests on) are
  // at more than one distance - the cases where the derivation's least (Win)
  // or greatest (Loss) decides k (MT-01's review, 2026-11-01, M4).
  std::size_t loss_spread = 0;
  std::size_t win_spread = 0;
};

// Counts the solved nodes of `search` whose supporting children are at more
// than one distance (as tools/solver_proofs.hpp derives them).
void count_spreads(const Search& search, SolverRuns& runs) {
  const std::vector<SolverClaim> claims = t5d::tools::solver_claims(search);
  std::map<NodeId, int> distance;
  for (const SolverClaim& c : claims) distance[c.node] = c.distance;
  for (const SolverClaim& c : claims) {
    if (c.terminal || c.kind == SolverClaim::Kind::Draw) continue;
    const NodeView n = search.node(c.node);
    std::set<int> seen;
    for (std::size_t i = 0; i < n.edge_count; ++i) {
      const EdgeView e = search.edge(c.node, i);
      if (e.pruned || e.unknown || e.child == kNoNode) continue;
      const NodeView ch = search.node(e.child);
      if (ch.dead_end || ch.lo != ch.hi) continue;
      const bool same = ch.mover == n.mover;
      if (c.kind == SolverClaim::Kind::Win && (same ? ch.lo : -ch.hi) != 1) continue;  // a winning child only
      const auto it = distance.find(e.child);
      if (it != distance.end()) seen.insert(same ? it->second : it->second + 1);
    }
    if (seen.size() > 1) ++(c.kind == SolverClaim::Kind::Win ? runs.win_spread : runs.loss_spread);
  }
}

// Searches `s` under `arm` and compares every solved turn start with df-pn;
// returns the root's claim when the root is solved.
std::optional<SolverClaim> solver_against_dfpn(const GameState& s, const t5d_test::solver::Arm& arm,
                                               std::uint64_t playouts, DfpnChecker& checker, DfpnTally& tally,
                                               SolverRuns& runs,
                                               const LegalityOptions& legality = LegalityOptions::exact()) {
  SearchParams p = fast();
  p.proof_channel = true;  // the in-tree solver under test (off by rule, H41)
  p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
  p.asset_map = false;          // ... and the search MT-01 measured (E10's boosts off)
  p.split = arm.split;
  p.graph = arm.graph;
  p.legality = legality;
  p.verify_legality = legality;
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
  Search search(s, p);
  search.run(*ev, Limits{playouts});
  CHECK_NOTHROW(search.check_invariants());
  ++runs.searches;
  for (NodeId id = 0; id < search.node_count(); ++id) {
    const NodeView n = search.node(id);
    runs.path_local += n.path_local ? 1u : 0u;
    if (!n.expanded || n.lo != n.hi || n.hi >= 1) continue;
    for (std::size_t i = 0; i < n.edge_count; ++i) {
      const EdgeView e = search.edge(id, i);
      if (e.pruned || e.child == kNoNode || search.node(e.child).dead_end || !search.node(e.child).path_local) continue;
      ++runs.upper_through_local;
      break;
    }
  }
  runs.transposition_hits += search.stats().transposition_hits;
  const std::size_t before = tally.contradictions.size() + tally.certificate_failures.size();
  checker.check_search(search, tally);
  if (tally.contradictions.size() + tally.certificate_failures.size() != before) {
    std::fprintf(stderr, "  (under the %s)\n", arm.name);
  }
  count_spreads(search, runs);
  if (!search.root_solved()) return std::nullopt;
  ++runs.roots_solved;
  return t5d::tools::solver_claim(search, search.root());
}

// What the arms' searches are counted in: the tree form under graph search
// (decision 10 of the 2026-11-15 review; test_solver_refs.hpp) in a tally of
// its own - held to the same claims and rules, with floors of its own - so
// that the other arms' counts stay the ones their baselines were taken from.
struct SolverTallies {
  DfpnTally tally;
  SolverRuns runs;
  DfpnTally tree_graph;
  SolverRuns tree_graph_runs;
  DfpnTally& tally_of(const t5d_test::solver::Arm& arm) {
    return t5d_test::solver::tree_form_graph(arm) ? tree_graph : tally;
  }
  SolverRuns& runs_of(const t5d_test::solver::Arm& arm) {
    return t5d_test::solver::tree_form_graph(arm) ? tree_graph_runs : runs;
  }
};

void report(const char* what, const DfpnTally& t, const SolverRuns& runs) {
  std::fprintf(stderr,
               "  %s: %zu searches, %zu roots solved; %s\n  %s; solved nodes with children at more than one "
               "distance: %zu losses, %zu wins; path-local nodes %zu, transposition hits %llu\n",
               what, runs.searches, runs.roots_solved, t.summary().c_str(), t.rules_summary().c_str(),
               runs.loss_spread, runs.win_spread, runs.path_local,
               static_cast<unsigned long long>(runs.transposition_hits));
  for (const std::string& c : t.contradictions) std::fprintf(stderr, "  CONTRADICTION: %s\n", c.c_str());
  for (const std::string& c : t.certificate_failures) std::fprintf(stderr, "  CERTIFICATE: %s\n", c.c_str());
}

// Random positions under every ruleset: two_board_positions under both Q4
// readings, and sparse_positions (test_play.hpp) under every ruleset; under
// the three trees and the graph arms `graphs` names, the tree form's graph
// counted apart (SolverTallies).
void every_ruleset_against_dfpn(int two_board, int turns, int games, std::uint64_t playouts,
                                const DfpnCheckOptions& options, t5d_test::solver::Graphs graphs, SolverTallies& out,
                                bool progress = false,
                                const LegalityOptions& legality = LegalityOptions::exact()) {
  std::uint64_t seed = 5100;
  for (const bool after_shift : {true, false}) {
    RuleOptions rules;
    rules.moves_after_shift = after_shift;
    DfpnChecker checker(options);
    for (const GameState& s : two_board_positions(rules, two_board, seed++)) {
      for (const t5d_test::solver::Arm& arm : t5d_test::solver::arms(graphs)) {
        solver_against_dfpn(s, arm, playouts, checker, out.tally_of(arm), out.runs_of(arm), legality);
      }
    }
  }
  const auto start = std::chrono::steady_clock::now();
  for (const RuleOptions& rules : t5d_test::every_ruleset()) {
    DfpnChecker checker(options);
    for (const GameState& s : t5d_test::playable(t5d_test::sparse_positions(rules, games, turns, seed++))) {
      for (const t5d_test::solver::Arm& arm : t5d_test::solver::arms(graphs)) {
        solver_against_dfpn(s, arm, playouts, checker, out.tally_of(arm), out.runs_of(arm), legality);
      }
    }
    if (progress) {  // a long test, so that a run can be followed
      std::fprintf(stderr, "  %s done at %.0f s: %zu searches, %zu decided (the tree form's graph: %zu, %zu)\n",
                   describe(rules).c_str(),
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), out.runs.searches,
                   out.tally.decided, out.tree_graph_runs.searches, out.tree_graph.decided);
    }
  }
}

// The tree form under graph search, on its own tally (SolverTallies): no
// contradiction and no certificate failure; searched wherever the other arms
// were (`others` of them share out.runs); and not vacuous - it decides at
// least half of what one of the other arms decides on average. (Its arm runs
// last on each position, so most of its df-pn questions are answered from
// the checker's memo: its tally's distinct searches and certified proofs are
// few by construction and are not floored - the proofs it is held to were
// certified when the arms before it asked.)
//
// `floors`: the arm's own baseline where one was taken (the default tests:
// deterministic - one thread, node budgets - and the same counts on two runs
// on 2026-11-28 and three on 2026-11-29), with the margins the other arms'
// floors have; none for the long twin, whose relative floor stands.
struct TreeGraphFloors {
  std::size_t min_decided = 0;
  std::size_t max_unknown = std::numeric_limits<std::size_t>::max();
  std::size_t min_inner_claims = 0;
  std::size_t max_inner_claims = std::numeric_limits<std::size_t>::max();
  /// No solved Win node with winning children at two distances - the other
  /// arms' regression guard under exact legality (not held where legality is
  /// budgeted: MCGS with an unknown edge can leave one).
  bool no_win_spread = false;
  /// The graph features the arm's searches exercised, at least (beyond the
  /// "more than none" every run is held to).
  std::size_t min_path_local = 0;
  std::uint64_t min_transposition_hits = 0;
};

void check_tree_form_graph(const char* what, const SolverTallies& out, std::size_t others,
                           const TreeGraphFloors& floors = {}) {
  report(what, out.tree_graph, out.tree_graph_runs);
  CHECK(out.tree_graph.contradictions.empty());
  CHECK(out.tree_graph.certificate_failures.empty());
  CHECK(out.tree_graph_runs.searches > 0);
  CHECK_EQ(out.tree_graph_runs.searches * others, out.runs.searches);
  CHECK(out.tree_graph.decided > 0);
  CHECK(out.tree_graph.decided * others * 2 >= out.tally.decided);
  CHECK(out.tree_graph.decided >= floors.min_decided);
  CHECK(out.tree_graph.unknown <= floors.max_unknown);
  CHECK(out.tree_graph.inner_claims >= floors.min_inner_claims);
  CHECK(out.tree_graph.inner_claims <= floors.max_inner_claims);
  if (floors.no_win_spread) {
    CHECK_EQ(out.tree_graph_runs.win_spread, std::size_t{0});
  }
  // A graph search of the tree form (the mutation pass's G2): it keeps
  // inherited nodes on their path and links transposed edges - and no other
  // arm makes a path-local node.
  CHECK(out.tree_graph_runs.path_local >= floors.min_path_local);
  CHECK(out.tree_graph_runs.transposition_hits >= floors.min_transposition_hits);
  CHECK(out.tree_graph_runs.path_local > 0);
  CHECK(out.tree_graph_runs.transposition_hits > 0);
  CHECK_EQ(out.runs.path_local, std::size_t{0});
}

}  // namespace

TEST(mcts_solver_agrees_with_df_pn_on_constructed_mates) {
  // The fourteen constructed positions under both Q4 readings, under every
  // arm (each as an MCGS graph too). Every root is
  // solved and held to its claim (test_solver_refs.hpp): the mates Win(1) and
  // Win(3), the four draws, the forced loss Loss(2), and the four losses whose
  // defences lose at different speeds - Loss(4) and Loss(6), the longest
  // defence's, which the derivation's greatest decides (M4 of MT-01's review,
  // 2026-11-01; before it three roots were held, and every solved node's
  // children were at one distance). The tree form under graph search (decision
  // 10 of the 2026-11-15 review) is the sixth arm: every root solved and held
  // to the same claim, its comparisons with df-pn counted apart
  // (SolverTallies) so that the five arms' baselines below stay theirs.
  SolverTallies all;
  DfpnTally& tally = all.tally;
  SolverRuns& runs = all.runs;
  DfpnCheckOptions options;
  options.nodes = 500'000;
  std::size_t tree_graph_roots = 0;
  for (const bool after_shift : {true, false}) {
    RuleOptions rules;
    rules.moves_after_shift = after_shift;
    DfpnChecker checker(options);
    for (const t5d_test::solver::Named& n : t5d_test::solver::constructed(rules)) {
      for (const t5d_test::solver::Arm& arm : t5d_test::solver::arms(t5d_test::solver::Graphs::All)) {
        const std::optional<SolverClaim> root =
            solver_against_dfpn(n.state, arm, 20000, checker, all.tally_of(arm), all.runs_of(arm));
        if (std::string(n.claim).empty()) continue;
        if (!root.has_value()) std::fprintf(stderr, "  %s under the %s: the root is not solved\n", n.name, arm.name);
        REQUIRE(root.has_value());
        if (t5d::tools::to_string(*root) != n.claim) {
          std::fprintf(stderr, "  %s under the %s: the root's claim %s, not %s\n", n.name, arm.name,
                       t5d::tools::to_string(*root).c_str(), n.claim);
          CHECK(false);
        } else if (t5d_test::solver::tree_form_graph(arm)) {
          ++tree_graph_roots;
        }
      }
    }
  }
  // The tree form under graph search: all fourteen roots under both Q4
  // readings solved with their claims, every kind of claim among its
  // comparisons.
  CHECK_EQ(tree_graph_roots, std::size_t{28});
  // Its baseline (2026-11-28, the same on two runs and on three on 2026-11-29:
  // 28 searches, 242 decided, 2 unknown, 136 inner claims, 10 losses whose
  // children are at more than one distance; every df-pn question answered
  // from the memo the five arms filled), with the margins of the five arms'
  // floors below.
  TreeGraphFloors floors;
  floors.min_decided = 180;
  floors.max_unknown = 8;
  floors.min_inner_claims = 100;
  floors.max_inner_claims = 177;  // 1.3x the 136 measured
  floors.no_win_spread = true;
  // Its graph features (2026-11-29, the review's fix round: 580 path-local
  // nodes and 44 transposition hits over its 28 searches), at the same margin.
  floors.min_path_local = 430;
  floors.min_transposition_hits = 32;
  check_tree_form_graph("constructed, the tree form under graph search", all, 5, floors);
  CHECK(all.tree_graph.wins > 0 && all.tree_graph.losses > 0 && all.tree_graph.draws > 0);
  CHECK(all.tree_graph_runs.loss_spread >= 6u);
  report("constructed", tally, runs);
  CHECK(tally.contradictions.empty());
  CHECK(tally.certificate_failures.empty());
  CHECK(tally.wins > 0 && tally.losses > 0 && tally.draws > 0);
  CHECK(tally.certified > 10);
  // Coverage (M5): each rule decided, distinct df-pn searches (memo hits not
  // counted), claims inside the proofs, the losses whose children are at more
  // than one distance - and a ceiling on what df-pn leaves undecided. From the
  // baseline (2026-11-01: 1,214 decided, 10 unknown, 214 searches, 684 inner
  // claims; per rule 599 / 140 / 315 / 80 / 80; 50 such losses), with margin.
  // (Under this workload - exact legality, batch 8, no verify - no solved Win
  // node holds winning children at two distances: win_spread is 0, held as a
  // regression guard. It is not so by construction: Search::verify clearing an
  // unknown edge, and MCGS with an unknown edge or batches of 64 or more, can
  // leave one there - mcts_solver_derives_the_least_win_after_verify holds the
  // derivation's least where it does; the review of 2026-11-09, L1.) Inner
  // claims capped too (L4: terminal turn starts are not inner claims).
  CHECK(tally.decided >= 900u);
  CHECK(tally.unknown <= 40u);
  CHECK(tally.searched >= 160u);
  CHECK(tally.inner_claims >= 500u);
  CHECK(tally.inner_claims <= 890u);  // 1.3x the 684 measured
  CHECK_EQ(runs.win_spread, std::size_t{0});
  CHECK(tally.win.decided >= 450u);
  CHECK(tally.loss_here.decided >= 100u);
  CHECK(tally.loss_successors.decided >= 230u);
  CHECK(tally.draw_here.decided >= 60u);
  CHECK(tally.draw_successors.decided >= 60u);
  CHECK(runs.loss_spread >= 30u);
}

TEST(mcts_solver_agrees_with_df_pn_under_every_ruleset) {
  // The three arms as trees, and the tree form under graph search (decision 10
  // of the 2026-11-15 review) on the same positions, counted apart; the ply
  // split's and the flat form's graphs are the long twin's.
  SolverTallies all;
  DfpnTally& tally = all.tally;
  SolverRuns& runs = all.runs;
  DfpnCheckOptions options;
  options.nodes = 50'000;
  every_ruleset_against_dfpn(6, 2, 1, 250, options, t5d_test::solver::Graphs::TreeForm, all);
  // Its baseline (2026-11-28, the same on two runs and on three on 2026-11-29:
  // 543 searches, 209 roots solved, 846 decided, 5 unknown, 445 inner claims;
  // 21 df-pn searches of its own, the rest from the memo the three trees
  // filled), with the margins of the three arms' floors below.
  TreeGraphFloors floors;
  floors.min_decided = 630;
  floors.max_unknown = 15;
  floors.min_inner_claims = 330;
  floors.max_inner_claims = 580;  // 1.3x the 445 measured
  floors.no_win_spread = true;
  // Its graph features (2026-11-29, the review's fix round: 17,372 path-local
  // nodes and 5,252 transposition hits over its 543 searches), at the same margin.
  floors.min_path_local = 12'800;
  floors.min_transposition_hits = 3'880;
  check_tree_form_graph("every ruleset, the tree form under graph search", all, 3, floors);
  report("every ruleset", tally, runs);
  CHECK(tally.contradictions.empty());
  CHECK(tally.certificate_failures.empty());
  CHECK(tally.certified > 10);
  // Coverage (M5 of MT-01's review): from the baseline (2026-11-01: 3,662
  // decided, 21 unknown, 1,707 searches, 2,245 inner claims; per rule 2,411 /
  // 453 / 798; no non-terminal draw among these roots), with margin.
  // (Since build-log issue 411 df-pn draws no verdict from E4's listing under
  // Q3: 3,638 decided, 45 unknown.) Win nodes' spread and inner claims as in
  // the constructed test (L1, L4).
  CHECK(tally.decided >= 2700u);
  CHECK(tally.unknown <= 60u);
  CHECK(tally.searched >= 1250u);
  CHECK(tally.inner_claims >= 1650u);
  CHECK(tally.inner_claims <= 2920u);  // 1.3x the 2,245 measured
  CHECK_EQ(runs.win_spread, std::size_t{0});
  CHECK(tally.win.decided >= 1800u);
  CHECK(tally.loss_here.decided >= 330u);
  CHECK(tally.loss_successors.decided >= 580u);
}

TEST(mcts_solver_proves_through_path_local_nodes_and_transpositions) {
  // The mutation pass of 2026-11-29 (G4, G7): two features of the graph arms
  // decided no proof the solver tests read - a path-local node bounding its
  // parent from above (a loss or a draw proven through an inherited node)
  // and a transposed child raising its parent's lower bound. The positions
  // of test_solver_refs.hpp's graph_decided() turn on them (two mandatory
  // boards: quiet first moves make path-local nodes under the tree form's
  // graph, and two move orders meet in one node under every graph): under
  // both Q4 readings and every arm, each root is solved with its claim, held
  // by df-pn; under the tree form's graph the losses' bounds rest on
  // path-local children. The ply split and the tree form, each as a tree and
  // as a graph: the flat form's two arms are left out - they decide nothing G4
  // or G7 touches, and took about 50 of the test's 57 s with them. Kept apart
  // from the fourteen constructed positions (SolverTallies of its own), whose
  // baselines and floors stay theirs.
  SolverTallies all;
  DfpnCheckOptions options;
  options.nodes = 500'000;
  std::size_t roots = 0;
  for (const bool after_shift : {true, false}) {
    RuleOptions rules;
    rules.moves_after_shift = after_shift;
    DfpnChecker checker(options);
    for (const t5d_test::solver::Named& n : t5d_test::solver::graph_decided(rules)) {
      REQUIRE_EQ(n.state.mandatory_count(), 2);
      for (const t5d_test::solver::Arm& arm : t5d_test::solver::arms(t5d_test::solver::Graphs::All)) {
        if (arm.split == TurnSplit::Flat) continue;
        const std::optional<SolverClaim> root =
            solver_against_dfpn(n.state, arm, 20000, checker, all.tally_of(arm), all.runs_of(arm));
        if (!root.has_value()) std::fprintf(stderr, "  %s under the %s: the root is not solved\n", n.name, arm.name);
        REQUIRE(root.has_value());
        if (t5d::tools::to_string(*root) != n.claim) {
          std::fprintf(stderr, "  %s under the %s: the root's claim %s, not %s\n", n.name, arm.name,
                       t5d::tools::to_string(*root).c_str(), n.claim);
          CHECK(false);
        } else {
          ++roots;
        }
      }
    }
  }
  CHECK_EQ(roots, std::size_t{2 * 4 * 4});  // both readings, four positions, four arms
  report("graph-decided, three arms", all.tally, all.runs);
  report("graph-decided, the tree form under graph search", all.tree_graph, all.tree_graph_runs);
  CHECK(all.tally.contradictions.empty() && all.tree_graph.contradictions.empty());
  CHECK(all.tally.certificate_failures.empty() && all.tree_graph.certificate_failures.empty());
  CHECK(all.tally.losses > 0 && all.tally.wins > 0);
  // G4: the tree form's graph proves losses through inherited nodes - and
  // no other arm has an inherited node to prove one through.
  CHECK(all.tree_graph_runs.upper_through_local > 0);
  CHECK_EQ(all.runs.upper_through_local, std::size_t{0});
  CHECK(all.tree_graph_runs.path_local > 0 && all.tree_graph_runs.transposition_hits > 0);
}

TEST(mcts_df_pn_checker_flags_each_false_claim) {
  // The checker itself, fed false claims (MT-01's review, 2026-11-01): each
  // rule must report a contradiction where it is broken - a Win(k) df-pn
  // disproves; a df-pn proof at a node called Loss or Draw; a Loss whose
  // successor escapes the opponent's mate; a Draw after every action of which
  // the opponent mates - and none on the true claims beside them.
  using t5d_test::solver::forced_draw;
  using t5d_test::solver::forced_loss;
  using t5d_test::solver::mate_in_one;
  using t5d_test::solver::mate_in_two;
  const RuleOptions rules;
  struct Case {
    const char* what;
    GameState state;
    SolverClaim::Kind kind;
    int distance;
    bool contradiction;
  };
  using K = SolverClaim::Kind;
  const std::vector<Case> cases{
      {"Win(1) at the mate in two (the Win rule: df-pn disproves)", mate_in_two(rules), K::Win, 1, true},
      {"Win(3) at the forced draw (the Win rule)", forced_draw(rules), K::Win, 3, true},
      {"Loss(2) at the mate in one (no proof at a Loss: df-pn proves the mover's mate)", mate_in_one(rules), K::Loss,
       2, true},
      {"Loss(2) at the forced draw (the successors: the opponent has no mate)", forced_draw(rules), K::Loss, 2, true},
      {"Draw at the mate in one (no proof at a Draw)", mate_in_one(rules), K::Draw, 0, true},
      {"Draw at the forced loss (the successors: the opponent mates after every action)", forced_loss(rules), K::Draw,
       0, true},
      {"Win(3) at the mate in two (true)", mate_in_two(rules), K::Win, 3, false},
      {"Loss(2) at the forced loss (true)", forced_loss(rules), K::Loss, 2, false},
      {"Draw at the forced draw (true)", forced_draw(rules), K::Draw, 0, false},
  };
  DfpnChecker checker;  // one memo for all: a depth-blind memo would be caught here too
  for (const Case& c : cases) {
    SolverClaim claim;
    claim.kind = c.kind;
    claim.distance = c.distance;
    DfpnTally t;
    checker.check(c.state, claim, t);
    std::fprintf(stderr, "  %s: %zu contradictions (%zu decided, %zu unknown)\n", c.what, t.contradictions.size(),
                 t.decided, t.unknown);
    CHECK(t.decided >= 1);
    CHECK_EQ(t.contradictions.empty(), !c.contradiction);
    CHECK(t.certificate_failures.empty());
  }
}

TEST(mcts_df_pn_checker_memo_keys_on_depth) {
  // A position asked at two depths is two questions: the mate in two is
  // disproven within 1 and proven within 3, never read back across depths.
  DfpnChecker checker;
  DfpnTally t;
  const GameState s = t5d_test::solver::mate_in_two(RuleOptions{});
  CHECK(checker.ask(s, 1, t).status == ProofStatus::Disproven);
  CHECK_EQ(t.searched, std::size_t{1});
  const DfpnChecker::Answer a = checker.ask(s, 3, t);
  CHECK(a.status == ProofStatus::Proven);
  CHECK_EQ(a.distance, 3);
  CHECK_EQ(t.searched, std::size_t{2});
  CHECK(checker.ask(s, 3, t).status == ProofStatus::Proven);  // now a memo hit
  CHECK_EQ(t.searched, std::size_t{2});
  CHECK_EQ(t.questions, std::size_t{3});
}

TEST(long_mcts_solver_agrees_with_df_pn) {
  // Every arm as a tree and as MCGS's graph; the tree form under graph search
  // (decision 10 of the 2026-11-15 review) counted apart, as in the default
  // tests - the five arms' baseline below stays theirs.
  SolverTallies all;
  DfpnTally& tally = all.tally;
  SolverRuns& runs = all.runs;
  DfpnCheckOptions options;
  options.nodes = 200'000;
  options.certificate.max_positions = 20000;
  // Exact legality within a node budget: under Q3's play activation one exact
  // classification can run for many minutes (the flat form on a 5-board 4x4
  // position: over 10 minutes for one search; build-log issue 406). A move the
  // budget leaves unknown proves nothing (the solver's rule (e)).
  every_ruleset_against_dfpn(12, 3, 1, 800, options, t5d_test::solver::Graphs::All, all, true,
                             LegalityOptions::nodes(2'000'000));
  check_tree_form_graph("every ruleset (long), the tree form under graph search", all, 5);
  report("every ruleset (long)", tally, runs);
  CHECK(tally.contradictions.empty());
  CHECK(tally.certificate_failures.empty());
  CHECK(tally.decided >= 1000);
  CHECK(tally.certified > 100);
  // M5's floors and an unknown ceiling for the one MT-01 run that combines
  // budgeted legality with MCGS arms (the review of 2026-11-09, L4), from its
  // baseline (2026-11-08: 29,219 decided, 748 unknown, 7,980 df-pn searches,
  // 24,460 inner claims; per rule 24,152 / 1,507 / 3,552 / 4 / 4), at about
  // 70% (deterministic: one thread, node budgets).
  CHECK(tally.decided >= 20000u);
  CHECK(tally.unknown <= 1500u);
  CHECK(tally.searched >= 5500u);
  CHECK(tally.inner_claims >= 17000u);
  CHECK(tally.inner_claims <= 32000u);
  CHECK(tally.win.decided >= 17000u);
  CHECK(tally.loss_here.decided >= 1000u);
  CHECK(tally.loss_successors.decided >= 2500u);
  CHECK(tally.draw_here.decided >= 2u);
  CHECK(tally.draw_successors.decided >= 2u);
}

// ---- H37: an unknown verdict is never a terminal ------------------------------------------

TEST(mcts_an_unknown_verdict_is_never_terminal) {
  // A detector with no budget answers Unknown everywhere: the mate in one is
  // then never scored as a mate, and nothing is solved.
  SearchParams p = fast();
  p.mate_nodes = 0;
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
  Search search(mate_in_one(), p);
  search.run(*ev, Limits{300});
  CHECK(!search.root_solved());
  CHECK(search.stats().unknown_verdicts > 0);
  CHECK_EQ(search.stats().checkmates, std::uint64_t{0});
  for (NodeId id = 0; id < search.node_count(); ++id) {
    CHECK(search.node(id).terminal == Terminal::None);
    CHECK(search.node(id).lo != search.node(id).hi);
  }
  CHECK_NOTHROW(search.check_invariants());
}

// ---- H19/H23: the proof store stays disabled -----------------------------------------------

TEST(mcts_the_proof_store_stays_disabled_until_the_gate_passes) {
  SearchParams p = fast();
  p.proof_store = true;
  CHECK_THROWS_WITH(Search(variant("Standard"), p), std::invalid_argument, "H23");
}

// ---- I11: the turn cap is a draw, never a proof ---------------------------------------------

TEST(mcts_the_turn_cap_scores_a_draw_and_proves_nothing) {
  SearchParams p = fast();
  p.turn_cap.turns = 1;  // every turn start after the first turn is capped
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Material);
  for (const TurnSplit split : {TurnSplit::BoardMove, TurnSplit::Flat}) {
    p.split = split;
    // From Black's first turn: every reply reaches turn 2's start - capped.
    GameState s = variant("Standard");
    s = list_legal_actions(s, 1, Detector::Hypercuboid).actions.front().result;
    Search search(s, p);
    search.run(*ev, Limits{100});
    CHECK(search.stats().turn_caps > 0);
    std::size_t capped = 0;
    for (NodeId id = 0; id < search.node_count(); ++id) {
      const NodeView n = search.node(id);
      if (n.terminal != Terminal::TurnCap) continue;
      ++capped;
      CHECK(n.lo != n.hi);                       // never a proof
      CHECK_EQ(n.value, 0.0);                    // scored as a draw
      CHECK_EQ(n.draw, n.weight);                // ... D 1 (D3)
    }
    CHECK(capped > 0);
    CHECK(!search.root_solved());
    CHECK_NOTHROW(search.check_invariants());
  }
}

// ---- E5, E9: final selection chooses only among eligible children ---------------------------

TEST(mcts_final_selection_on_constructed_statistics) {
  SearchParams p;
  // A proven win is chosen however few its visits.
  {
    const std::vector<FinalCandidate> c = {{500, 0.4, 0.01, 0, -1, 1}, {3, 0.9, 0, 0, 1, 1}};
    const Choice ch = select_final(c, p);
    CHECK_EQ(ch.index, std::size_t{1});
    CHECK(ch.reason == ChoiceReason::ProvenWin);
  }
  // A proven loss is never chosen while another child is open.
  {
    const std::vector<FinalCandidate> c = {{900, 0.1, 0.01, 0, -1, -1}, {100, -0.2, 0.01, 0, -1, 1}};
    const Choice ch = select_final(c, p);
    CHECK_EQ(ch.index, std::size_t{1});
    CHECK(final_eligible(c, ch.index, ch.reason, p));
    CHECK(!final_eligible(c, 0, ch.reason, p));
  }
  // LCB: a high-Q child with thin evidence (under 15% of the most visits) loses
  // to the incumbent; above the floor, the bound decides.
  {
    p.final_rule = FinalRule::Lcb;
    const std::vector<FinalCandidate> c = {{1000, 0.30, 0.04, 0, -1, 1},
                                           {100, 0.90, 0.04, 0, -1, 1},
                                           {400, 0.36, 0.04, 0, -1, 1}};
    const Choice ch = select_final(c, p);
    CHECK(ch.reason == ChoiceReason::Lcb);
    CHECK(ch.index != std::size_t{1});  // below the 15% floor
    CHECK(final_eligible(c, ch.index, ch.reason, p));
    CHECK(!final_eligible(c, 1, ChoiceReason::Lcb, p));
    // 0.30 - 3 sqrt(0.04/1000) = 0.281 against 0.36 - 3 sqrt(0.04/400) = 0.33.
    CHECK_EQ(ch.index, std::size_t{2});
    // The optional categorical term widens the thinner child's bound most.
    SearchParams q = p;
    q.lcb_categorical_weight = 1.0;
    std::vector<FinalCandidate> d = c;
    d[2].eval_variance = 0.5;
    CHECK_EQ(select_final(d, q).index, std::size_t{0});
  }
  // Visits: the most visits.
  {
    SearchParams q = p;
    q.final_rule = FinalRule::Visits;
    const std::vector<FinalCandidate> c = {{10, 0.9, 0, 0, -1, 1}, {30, -0.5, 0, 0, -1, 1}};
    const Choice ch = select_final(c, q);
    CHECK_EQ(ch.index, std::size_t{1});
    CHECK(ch.reason == ChoiceReason::Visits);
  }
  // A solved draw among the eligible: the secure child - the largest lower
  // bound, 0 for the draw against Q - A/sqrt(n) for the open children.
  {
    // 0.1 - 1/sqrt(50) = -0.041 < 0: the draw.
    const std::vector<FinalCandidate> c = {{50, 0.1, 0.1, 0, -1, 1}, {8, 0.0, 0, 0, 0, 0}};
    const Choice ch = select_final(c, p);
    CHECK(ch.reason == ChoiceReason::SecureChild);
    CHECK_EQ(ch.index, std::size_t{1});
    // 0.3 - 1/sqrt(50) = 0.159 > 0: the open child is the more secure.
    const std::vector<FinalCandidate> d = {{50, 0.3, 0.1, 0, -1, 1}, {8, 0.0, 0, 0, 0, 0}};
    CHECK_EQ(select_final(d, p).index, std::size_t{0});
  }
  // Every child lost: the most visits.
  {
    const std::vector<FinalCandidate> c = {{5, -1, 0, 0, -1, -1}, {9, -1, 0, 0, -1, -1}};
    const Choice ch = select_final(c, p);
    CHECK(ch.reason == ChoiceReason::AllLost);
    CHECK_EQ(ch.index, std::size_t{1});
  }
  CHECK_THROWS_AS(select_final(std::vector<FinalCandidate>{{0, 0, 0, 0, -1, 1}}, p),
                  std::invalid_argument);
}

TEST(mcts_final_selection_chooses_only_eligible_children_at_random) {
  t5d_test::Rng rng(99);
  for (int trial = 0; trial < 3000; ++trial) {
    SearchParams p;
    p.final_rule = rng.below(2) == 0 ? FinalRule::Visits : FinalRule::Lcb;
    p.lcb_categorical_weight = rng.below(2) == 0 ? 0.0 : 0.5;
    const int n = 1 + rng.below(6);
    std::vector<FinalCandidate> c;
    bool any_visit = false;
    for (int i = 0; i < n; ++i) {
      FinalCandidate f;
      f.visits = static_cast<std::uint32_t>(rng.below(4) == 0 ? 0 : rng.below(1000));
      f.q = (rng.below(2001) - 1000) / 1000.0;
      f.variance = rng.below(100) / 100.0;
      f.eval_variance = rng.below(100) / 100.0;
      const int kind = rng.below(8);
      if (kind == 0) f.lo = f.hi = 1;
      if (kind == 1) f.lo = f.hi = -1;
      if (kind == 2) f.lo = f.hi = 0;
      if (kind == 3) f.lo = 0;
      any_visit = any_visit || f.visits > 0;
      c.push_back(f);
    }
    if (!any_visit) {
      CHECK_THROWS_AS(select_final(c, p), std::invalid_argument);
      continue;
    }
    const Choice ch = select_final(c, p);
    CHECK(final_eligible(c, ch.index, ch.reason, p));
    // No proven win left behind; no proven loss while an open child is eligible.
    bool win = false;
    bool open = false;
    for (const FinalCandidate& f : c) {
      win = win || (f.lo == 1 && f.visits > 0);
      open = open || (f.visits > 0 && f.hi > -1);
    }
    if (win) CHECK(ch.reason == ChoiceReason::ProvenWin);
    if (open) CHECK(c[ch.index].hi > -1);
  }
}

TEST(mcts_final_selection_in_searches_is_among_eligible_children) {
  for (const Config& c : kConfigs) {
    for (const FinalRule rule : {FinalRule::Visits, FinalRule::Lcb}) {
      SearchParams p = params_of(c);
      p.final_rule = rule;
      const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 21);
      Search search(two_timelines_after(2), p);
      search.run(*ev, Limits{80});
      const Choice ch = search.choose();
      std::vector<FinalCandidate> cands;
      for (const RootChild& r : search.root_children()) {
        FinalCandidate f;
        f.visits = r.visits;
        f.q = r.q;
        f.lo = r.lo;
        f.hi = r.hi;
        cands.push_back(f);
      }
      CHECK(final_eligible(cands, ch.index, ch.reason, p));
      CHECK(cands.at(ch.index).visits > 0);
    }
  }
}

// ---- C12, C13: re-rooting keeps only reachable nodes; state-keyed facts survive -----------

TEST(mcts_rerooting_keeps_only_reachable_nodes_and_cached_evaluations) {
  for (const Config& c : kConfigs) {
    const std::unique_ptr<Evaluator> inner = make_evaluator(BuiltinEvaluator::Random, 4);
    Recording ev(*inner);
    Search search(two_timelines_after(1), params_of(c));
    std::size_t hooks = 0;
    search.set_root_hook([&hooks](const GameState&, std::uint64_t) { ++hooks; });
    search.run(ev, Limits{200});
    const std::vector<RootChild> children = search.root_children();
    REQUIRE(children.size() >= 2);
    const Choice ch = search.choose();
    const NodeId kept = children[ch.index].child;
    REQUIRE(kept != kNoNode);
    // The nodes the chosen child reaches, by key, before re-rooting.
    std::multiset<std::uint64_t> reachable;
    std::set<NodeId> seen{kept};
    std::vector<NodeId> stack{kept};
    while (!stack.empty()) {
      const NodeId id = stack.back();
      stack.pop_back();
      reachable.insert(search.node(id).key);
      for (std::size_t i = 0; i < search.node(id).edge_count; ++i) {
        const NodeId ch2 = search.edge(id, i).child;
        if (ch2 != kNoNode && seen.insert(ch2).second) stack.push_back(ch2);
      }
    }
    const std::uint32_t kept_visits = search.node(kept).visits;
    // A sibling that will be deleted: its state's evaluation is a state-keyed fact
    // - one with as many boards as the new root (the purge takes fewer: under the
    // flat form a turn that branches makes more boards than one that does not).
    const std::size_t kept_boards = search.node(kept).state->multiverse().board_count();
    NodeId sibling = kNoNode;
    for (std::size_t i = 0; i < children.size(); ++i) {
      if (i != ch.index && children[i].child != kNoNode && search.node(children[i].child).evaluated &&
          !seen.count(children[i].child) &&
          search.node(children[i].child).state->multiverse().board_count() >= kept_boards) {
        sibling = children[i].child;
      }
    }
    // The tree form evaluates a root child only where a gate fires (the rest
    // inherit, and hold no evaluation to keep): then any evaluated node the new
    // root will not reach, and the purge will not take (as many boards).
    for (NodeId id = 0; sibling == kNoNode && id < search.node_count(); ++id) {
      if (id != search.root() && !seen.count(id) && search.node(id).evaluated &&
          search.node(id).state->multiverse().board_count() >= kept_boards) {
        sibling = id;
      }
    }
    REQUIRE(sibling != kNoNode);
    const GameState sibling_state = *search.node(sibling).state;
    const std::uint64_t sibling_key = search.node(sibling).key;
    const int sibling_moves = search.node(sibling).moves_made;
    const std::size_t before = search.node_count();
    search.advance(ch.index);
    CHECK_EQ(hooks, std::size_t{1});
    CHECK_EQ(search.node_count(), reachable.size());
    CHECK(search.node_count() < before);
    std::multiset<std::uint64_t> after;
    for (NodeId id = 0; id < search.node_count(); ++id) after.insert(search.node(id).key);
    CHECK(after == reachable);
    CHECK_EQ(search.node(search.root()).visits, kept_visits);  // statistics carried
    CHECK_NOTHROW(search.check_invariants());
    CHECK(search.stats().nodes_collected == before - search.node_count());
    REQUIRE(search.cache() != nullptr);
    CHECK(search.cache()->find(sibling_key, sibling_moves, 0, sibling_state,
                               candidates_of(sibling_state, params_of(c), sibling_moves), true) != nullptr);
    // Searching on: the evaluator is told of the new root, and never asked
    // about a state the cache holds.
    const std::size_t roots = ev.new_roots;
    search.run(ev, Limits{100});
    CHECK_EQ(ev.new_roots, roots + 1);
    std::map<std::uint64_t, std::size_t> per_key;
    for (const std::uint64_t k : ev.keys) ++per_key[k];
    if (c.graph) {
      for (const auto& [k, count] : per_key) CHECK_EQ(count, std::size_t{1});
    }
  }
}

TEST(mcts_pondering_searches_the_reply_and_reroots_on_it) {
  // Match play: our action, then the opponent's position searched (ponder),
  // then the opponent's actual reply - the tree re-rooted each time.
  for (const TurnSplit split : {TurnSplit::BoardMove, TurnSplit::Flat}) {
    SearchParams p = fast();
    p.split = split;
    p.graph = split == TurnSplit::BoardMove;
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 8);
    const GameState start = two_timelines_after(2);
    Search search(start, p);
    std::vector<Move> ours;
    while (true) {
      search.run(*ev, Limits{40});
      const Choice ch = search.choose();
      const RootChild child = search.root_children().at(ch.index);
      ours.insert(ours.end(), child.moves.begin(), child.moves.end());
      search.advance(ch.index);
      if (search.root_turn_start()) break;
    }
    CHECK(search.root_state().to_move() != start.to_move());
    // Ponder: search the opponent's position.
    search.run(*ev, Limits{60});
    const std::uint64_t pondered = search.node(search.root()).visits;
    CHECK(pondered >= 60);
    // The reply: the first legal action, whatever the tree thought of it.
    const ActionList replies = list_legal_actions(search.root_state(), 1, Detector::Hypercuboid);
    REQUIRE(!replies.actions.empty());
    const GameState expected = replies.actions.front().result;
    search.advance_action(replies.actions.front().moves);
    CHECK(search.root_turn_start());
    CHECK(search.root_state() == expected);
    CHECK_NOTHROW(search.check_invariants());
    search.run(*ev, Limits{40});
    CHECK_NOTHROW(search.check_invariants());
  }
}

namespace {

// A node's move edges that lead to a visited child, most visited first.
std::vector<std::size_t> visited_moves(const Search& search, NodeId id) {
  std::vector<std::size_t> out;
  for (std::size_t i = 0; i < search.node(id).edge_count; ++i) {
    const EdgeView e = search.edge(id, i);
    if (!e.submit && !e.pruned && e.move != nullptr && e.child != kNoNode && e.visits > 0) out.push_back(i);
  }
  std::stable_sort(out.begin(), out.end(),
                   [&](std::size_t a, std::size_t b) { return search.edge(id, a).visits > search.edge(id, b).visits; });
  return out;
}

// A node's submit edge's child, if the submission was made and visited.
NodeId visited_submit(const Search& search, NodeId id) {
  for (std::size_t i = 0; i < search.node(id).edge_count; ++i) {
    const EdgeView e = search.edge(id, i);
    if (e.submit && !e.pruned && e.child != kNoNode && e.visits > 0) return e.child;
  }
  return kNoNode;
}

}  // namespace

TEST(mcts_advancing_a_move_at_a_time_carries_the_tree_at_each_count_a6) {
  // C12 and C13 with A6's count in a node's identity: advance_moves and
  // advance_action find the child the tree holds by its state AND its moves
  // made in the action - a move's is the root's + 1, a submission's 0 - so the
  // child's statistics are carried. A count that is not exact - the
  // turn-start flag's 1 for an action's second move - misses the child and
  // starts a fresh root: the pondered subtree silently dropped, and the
  // opponent's reply at match play (advance_action, a move at a time) never
  // finds its tree. Two Timelines: two moves an action. Tree and graph.
  for (const bool graph : {false, true}) {
    SearchParams p = fast();
    p.split = TurnSplit::BoardMove;
    p.graph = graph;
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 9);
    Search search(variant("Standard - Two Timelines"), p);
    // The root is now the node the tree held, carried: its state, its count and
    // its visits, with nodes below it.
    const auto carried = [&search](const GameState& state, int made, std::uint32_t visits) {
      CHECK(search.root_state() == state);
      CHECK_EQ(search.root_moves_made(), made);
      CHECK_EQ(search.node(search.root()).moves_made, made);
      CHECK_EQ(search.node(search.root()).visits, visits);
      CHECK(search.node_count() > 1);
      CHECK_NOTHROW(search.check_invariants());
    };
    search.run(*ev, Limits{400});
    // (a) Our action a move at a time, by advance_moves - counts 1 and 2 -
    // then its submission (count 0, the opponent's turn start).
    for (int made = 1; made <= 2; ++made) {
      const std::vector<std::size_t> moves = visited_moves(search, search.root());
      REQUIRE(!moves.empty());
      const EdgeView e = search.edge(search.root(), moves.front());
      const GameState state = *search.node(e.child).state;
      const std::uint32_t visits = search.node(e.child).visits;
      search.advance_moves(std::vector<Move>{*e.move});
      carried(state, made, visits);
      search.run(*ev, Limits{200});
    }
    const NodeId submitted = visited_submit(search, search.root());
    REQUIRE(submitted != kNoNode);
    const GameState opponent = *search.node(submitted).state;
    const std::uint32_t opponent_visits = search.node(submitted).visits;
    search.advance_moves({});
    carried(opponent, 0, opponent_visits);
    // (b) Ponder the opponent's turn, then its reply along the line pondered
    // - two moves and the submission, by advance_action.
    search.run(*ev, Limits{800});
    std::vector<Move> reply;
    NodeId reached = kNoNode;
    for (const std::size_t i : visited_moves(search, search.root())) {
      const EdgeView first = search.edge(search.root(), i);
      for (const std::size_t j : visited_moves(search, first.child)) {
        const EdgeView second = search.edge(first.child, j);
        const NodeId after = visited_submit(search, second.child);
        if (after == kNoNode) continue;
        reply = {*first.move, *second.move};
        reached = after;
        break;
      }
      if (reached != kNoNode) break;
    }
    REQUIRE(reached != kNoNode);
    const GameState state = *search.node(reached).state;
    const std::uint32_t visits = search.node(reached).visits;
    search.advance_action(reply);
    carried(state, 0, visits);
  }
}

TEST(mcts_advance_to_a_state_the_tree_does_not_hold_starts_afresh) {
  Search search(variant("Standard"), fast());
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
  search.run(*ev, Limits{10});
  // A reply the widening has not instantiated yet is still found among the
  // root's children; a state two decisions away is not, and starts afresh.
  GameState far = variant("Standard");
  far = list_legal_actions(far, 1, Detector::Hypercuboid).actions.front().result;
  far = list_legal_actions(far, 1, Detector::Hypercuboid).actions.front().result;
  search.advance_to(far, 0);
  CHECK_EQ(search.node_count(), std::size_t{1});
  CHECK(search.root_state() == far);
  search.run(*ev, Limits{10});
  CHECK_NOTHROW(search.check_invariants());
  // An illegal move is refused.
  Move bogus{};
  CHECK_THROWS_AS(search.advance_moves(std::vector<Move>{bogus}), std::invalid_argument);
}

// ---- H15: the synchronous mode is bit-reproducible -----------------------------------------

TEST(mcts_synchronous_mode_is_bit_reproducible) {
  for (const Config& c : kConfigs) {
    for (const bool synchronous : {true, false}) {
      SearchParams p = params_of(c);
      p.synchronous = synchronous;
      p.root_noise = true;
      p.seed = 77;
      const auto digest_of = [&](std::uint64_t seed) {
        const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, seed);
        Search search(two_timelines_after(2), p);
        search.run(*ev, Limits{80});
        return search.digest();
      };
      const std::uint64_t a = digest_of(5);
      CHECK_EQ(a, digest_of(5));
      CHECK(a != digest_of(6));
    }
  }
}

// ---- C11: MCGS transposition hits return identical evaluations --------------------------------

TEST(mcts_graph_transpositions_are_shared_and_evaluated_once) {
  // Two Timelines: White plays both boards each turn, in either order - the
  // ply split's intra-turn transpositions (§8.5).
  for (const NodeKey key : {NodeKey::State, NodeKey::StateAndOrigins}) {
    SearchParams p = fast();
    p.graph = true;
    p.node_key = key;
    p.widening = false;
    const std::unique_ptr<Evaluator> inner = make_evaluator(BuiltinEvaluator::Random, 12);
    Recording ev(*inner);
    Search search(variant("Standard - Two Timelines"), p);
    search.run(ev, Limits{400});
    CHECK(search.stats().transposition_hits > 0);
    CHECK(search.stats().residual_backups > 0);
    // Each state is evaluated once: a transposition costs no evaluation.
    std::map<std::uint64_t, std::size_t> per_key;
    for (const std::uint64_t k : ev.keys) ++per_key[k];
    for (const auto& [k, count] : per_key) CHECK_EQ(count, std::size_t{1});
    CHECK_EQ(ev.calls, search.stats().evaluations);
    // Some node has two parents.
    std::map<NodeId, int> parents;
    for (NodeId id = 0; id < search.node_count(); ++id) {
      for (std::size_t i = 0; i < search.node(id).edge_count; ++i) {
        const NodeId ch = search.edge(id, i).child;
        if (ch != kNoNode) ++parents[ch];
      }
    }
    bool shared = false;
    for (const auto& [id, n] : parents) shared = shared || n > 1;
    CHECK(shared);
    CHECK_NOTHROW(search.check_invariants());
  }
}

TEST(mcts_tree_duplicates_get_bit_identical_evaluations_from_the_cache) {
  // A plain tree holds the transposed states as separate nodes; the state-keyed
  // cache answers the second from the first, bit for bit.
  SearchParams p = fast();
  p.widening = false;
  const std::unique_ptr<Evaluator> inner = make_evaluator(BuiltinEvaluator::Random, 12);
  Recording ev(*inner);
  Search search(variant("Standard - Two Timelines"), p);
  search.run(ev, Limits{400});
  CHECK(search.stats().cache_hits + search.stats().batch_duplicates > 0);
  std::map<std::uint64_t, std::vector<NodeId>> by_key;
  for (NodeId id = 0; id < search.node_count(); ++id) {
    if (search.node(id).expanded) by_key[search.node(id).key].push_back(id);
  }
  std::size_t duplicates = 0;
  for (const auto& [k, ids] : by_key) {
    for (std::size_t i = 1; i < ids.size(); ++i) {
      ++duplicates;
      const NodeView a = search.node(ids[0]);
      const NodeView b = search.node(ids[i]);
      CHECK(*a.state == *b.state);
      CHECK_EQ(a.eval_mean, b.eval_mean);
      CHECK_EQ(a.eval_variance, b.eval_variance);
      REQUIRE_EQ(a.edge_count, b.edge_count);
      for (std::size_t e = 0; e < a.edge_count; ++e) {
        CHECK_EQ(search.edge(ids[0], e).prior, search.edge(ids[i], e).prior);
      }
    }
  }
  CHECK(duplicates > 0);
  // The evaluator never saw a state twice.
  std::map<std::uint64_t, std::size_t> per_key;
  for (const std::uint64_t k : ev.keys) ++per_key[k];
  for (const auto& [k, count] : per_key) CHECK_EQ(count, std::size_t{1});
}

// ---- D2: what the children are, under each arm ----------------------------------------------

TEST(mcts_board_move_children_are_the_legal_moves) {
  SearchParams p = fast();
  p.widening = false;
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 2);
  Search search(two_timelines_after(3), p);
  search.run(*ev, Limits{150});
  std::size_t checked = 0;
  for (NodeId id = 0; id < search.node_count() && checked < 25; ++id) {
    const NodeView n = search.node(id);
    if (!n.expanded || n.stuck) continue;
    ++checked;
    MoveList legal;
    legal_moves(*n.state, legal);
    std::vector<Move> edges;
    std::size_t submits = 0;
    for (std::size_t i = 0; i < n.edge_count; ++i) {
      const EdgeView e = search.edge(id, i);
      if (e.submit) {
        ++submits;
      } else {
        edges.push_back(*e.move);
        // (a) under the default budget: a legal move, or one flagged unknown.
        if (std::find(legal.begin(), legal.end(), *e.move) == legal.end()) CHECK(e.unknown || e.pruned);
      }
    }
    CHECK(edges.size() >= legal.size());
    for (const Move& m : legal) CHECK(std::find(edges.begin(), edges.end(), m) != edges.end());
    // D8: a submit edge exactly where submitting is possible (T5).
    CHECK_EQ(submits, n.state->obligations_met() ? std::size_t{1} : std::size_t{0});
    // Mid-turn nodes keep the mover; terminal detection only at turn starts.
    if (!n.turn_start) CHECK(n.terminal == Terminal::None);
  }
  CHECK(checked > 5);
}

TEST(mcts_board_move_children_are_exactly_the_legal_moves_under_exact_legality) {
  SearchParams p = fast();
  p.widening = false;
  p.legality = LegalityOptions::exact();
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 2);
  Search search(two_timelines_after(3), p);
  search.run(*ev, Limits{100});
  CHECK_EQ(search.stats().unknown_edges, std::uint64_t{0});
  std::size_t checked = 0;
  for (NodeId id = 0; id < search.node_count(); ++id) {
    const NodeView n = search.node(id);
    if (!n.expanded || n.stuck) continue;
    ++checked;
    MoveList legal;
    legal_moves(*n.state, legal);
    // The legal moves, and (D8) the submit edge where submitting is possible.
    const std::size_t submit = n.state->obligations_met() ? 1 : 0;
    CHECK_EQ(n.edge_count, legal.size() + submit);
  }
  CHECK(checked > 5);
}

// ---- E5a's tiers in the search (build-log spec issue 46; parts (a)-(f)) -----------------

namespace {

// A turn start from seeded random legal play at which the FAST classification
// (t5d/legal.hpp: budgeted(0, 0)) leaves at least one move unknown that is in
// fact illegal and one that is in fact legal (the exact classification says).
GameState position_with_unknown_moves() {
  t5d_test::Rng rng(31);
  for (int game_no = 0; game_no < 40; ++game_no) {
    GameState s = variant(game_no % 2 == 0 ? "Standard - Two Timelines" : "Standard");
    for (int a = 0; a < 12; ++a) {
      MoveList moves;
      generate_moves(s, moves);
      std::vector<MoveLegality> fast_class;
      std::vector<MoveLegality> exact_class;
      classify_moves(s, moves, fast_class, LegalityOptions::budgeted(0, 0));
      classify_moves(s, moves, exact_class, LegalityOptions::exact());
      bool unknown_illegal = false;
      bool unknown_legal = false;
      for (std::size_t i = 0; i < moves.size(); ++i) {
        if (fast_class[i] != MoveLegality::Unknown) continue;
        unknown_illegal = unknown_illegal || exact_class[i] == MoveLegality::Illegal;
        unknown_legal = unknown_legal || exact_class[i] == MoveLegality::Legal;
      }
      if (unknown_illegal && unknown_legal) return s;
      const ActionList acts = list_legal_actions(s, 64, Detector::Hypercuboid);
      if (acts.actions.empty()) break;
      s = acts.actions[static_cast<std::size_t>(rng.below(static_cast<int>(acts.actions.size())))].result;
    }
  }
  throw std::logic_error("no position with unknown moves found");
}

}  // namespace

TEST(mcts_unknown_moves_are_kept_flagged_verified_and_pruned) {
  const GameState s = position_with_unknown_moves();
  MoveList pseudo;
  generate_moves(s, pseudo);
  std::vector<MoveLegality> exact_class;
  classify_moves(s, pseudo, exact_class, LegalityOptions::exact());
  const auto exact_of = [&](const Move& m) {
    for (std::size_t i = 0; i < pseudo.size(); ++i) {
      if (pseudo[i] == m) return exact_class[i];
    }
    throw std::logic_error("not a pseudo-legal move");
  };
  for (const bool graph : {false, true}) {
    SearchParams p = fast();
    p.graph = graph;
    p.widening = false;  // every child selectable at once: the unknown ones get picked
    p.asset_map = false;  // the priors the evaluator's (steering would starve the unknown edges)
    p.legality = LegalityOptions::budgeted(0, 0);
    p.verify_legality = LegalityOptions::exact();
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
    Search search(s, p);
    search.run(*ev, Limits{400});
    CHECK(search.stats().unknown_edges > 0);
    CHECK(search.stats().verified_illegal > 0);
    CHECK(search.stats().verified_legal > 0);
    const NodeView root = search.node(search.root());
    double sum = 0;
    for (std::size_t i = 0; i < root.edge_count; ++i) {
      const EdgeView e = search.edge(search.root(), i);
      const MoveLegality truth = exact_of(*e.move);
      CHECK(truth != MoveLegality::Unknown);
      // (a) a proved-illegal move never became an edge: an illegal one is an
      // unknown one, verified (or found a dead end) and pruned.
      if (truth == MoveLegality::Illegal) {
        CHECK(e.unknown || e.verified);
        CHECK(!e.verified || e.pruned);
        CHECK_EQ(e.visits, std::uint32_t{0});  // (c) nothing backed up through it
      }
      if (e.pruned) CHECK(truth == MoveLegality::Illegal);
      if (e.verified && !e.unknown) CHECK(truth == MoveLegality::Legal);
      if (!e.pruned) sum += e.prior;
    }
    CHECK(std::abs(sum - 1.0) < 1e-9);  // renormalised
    CHECK_NOTHROW(search.check_invariants());
    // RootChild says which children are known legal (f: the network's mask is
    // legal or unknown).
    for (const RootChild& c : search.root_children()) {
      CHECK(exact_of(c.moves.at(0)) == MoveLegality::Legal || c.legality == MoveLegality::Unknown);
    }
  }
}

TEST(mcts_an_unknown_edge_proves_nothing_until_verified) {
  // forced_draw: White's only legal move is Kxc2, which stalemates Black. The
  // fast classification refutes the bishop's moves (the queen's capture of d2
  // stands with the board passed) and leaves the king's moves unknown (royal
  // moves). Unverified, the stalemate behind Kxc2 bounds the root from above
  // but proves nothing (e); verified, it proves the draw - unless the
  // verification's own budget leaves it unknown, when it still proves nothing.
  const GameState s = forced_draw();
  for (const int mode : {0, 1, 2}) {  // unverified; verified exactly; verified with no budget
    const bool verify = mode != 0;
    SearchParams p = fast();
    p.proof_channel = true;  // the in-tree solver under test (off by rule, H41)
    p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
    p.widening = false;
    p.legality = LegalityOptions::budgeted(0, 0);
    p.verify_unknown = verify;
    if (mode == 2) p.verify_legality = LegalityOptions::budgeted(0, 0);
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
    Search search(s, p);
    search.run(*ev, Limits{300});
    CHECK(search.stats().unknown_edges > 0);
    const NodeView root = search.node(search.root());
    CHECK_EQ(root.hi, 0);
    if (mode == 1) {
      CHECK(search.root_solved());
      CHECK_EQ(root.lo, 0);
    } else {
      CHECK(!search.root_solved());
      CHECK_EQ(root.lo, -1);
      // Final selection sees no proof through the unknown edge either: no
      // secure child, no proven anything - the ordinary rule.
      for (const RootChild& c : search.root_children()) {
        if (c.legality == MoveLegality::Unknown) CHECK_EQ(c.lo, -1);
      }
      const ChoiceReason reason = search.choose().reason;
      CHECK(reason == ChoiceReason::Lcb || reason == ChoiceReason::Visits);
    }
    if (mode == 2) {
      // Verified and still unknown: the edges stay flagged.
      CHECK(search.stats().verified_unknown > 0);
      std::uint64_t still_unknown = 0;
      for (NodeId id = 0; id < search.node_count(); ++id) {
        for (std::size_t i = 0; i < search.node(id).edge_count; ++i) {
          const EdgeView e = search.edge(id, i);
          if (e.verified && e.unknown) ++still_unknown;
        }
      }
      CHECK_EQ(still_unknown, search.stats().verified_unknown);
    }
    // (e) everywhere: a node's lower bound rests on a child through a known edge.
    for (NodeId id = 0; id < search.node_count(); ++id) {
      const NodeView n = search.node(id);
      if (!n.expanded || n.terminal != Terminal::None || n.lo == -1) continue;
      bool supported = false;
      for (std::size_t i = 0; i < n.edge_count; ++i) {
        const EdgeView e = search.edge(id, i);
        if (e.pruned || e.unknown || e.child == kNoNode) continue;
        const NodeView c = search.node(e.child);
        const int lo = c.mover == n.mover ? c.lo : -c.hi;
        supported = supported || lo >= n.lo;
      }
      CHECK(supported);
    }
    CHECK_NOTHROW(search.check_invariants());
  }
}

TEST(mcts_verify_settles_a_root_child_before_it_is_played) {
  const GameState s = forced_draw();
  SearchParams p = fast();
  p.widening = false;
  p.legality = LegalityOptions::budgeted(0, 0);
  p.verify_unknown = false;
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
  Search search(s, p);
  search.run(*ev, Limits{20});
  std::size_t legal = 0;
  for (std::size_t i = 0; i < search.root_children().size();) {
    const MoveLegality v = search.verify(i);
    CHECK(v != MoveLegality::Unknown);
    if (v == MoveLegality::Legal) {
      ++legal;
      CHECK(search.root_children()[i].legality == MoveLegality::Legal);
      ++i;
    }
  }
  CHECK_EQ(legal, std::size_t{1});  // Kxc2
  CHECK_EQ(search.root_children().size(), std::size_t{1});
  CHECK_NOTHROW(search.check_invariants());
}

TEST(mcts_verify_prunes_a_root_edge_whose_child_was_searched) {
  // With verify_unknown off, selection walks through unknown edges and makes
  // their children; Search::verify then proves some of them illegal and prunes
  // them, a child below (MT-01's review, L2, 2026-11-01). Not a defect: such
  // an edge keeps the statistics already backed up through it (no backup is
  // ever retracted - as for any pruned edge), and every reader skips it:
  // root_children(), selection (no visit more), the bounds (a pruned edge
  // supports nothing: the forced draw is proven from its one live child) and
  // the final choice.
  const GameState s = forced_draw();
  SearchParams p = fast();
  p.widening = false;
  p.legality = LegalityOptions::budgeted(0, 0);
  p.verify_unknown = false;
  p.proof_channel = true;  // the solver's bounds read the edges too (H41: test-only)
  p.hunt = p.settling = false;
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
  Search search(s, p);
  search.run(*ev, Limits{60});
  const NodeId root = search.root();
  for (std::size_t i = 0; i < search.root_children().size();) {
    if (search.verify(i) == MoveLegality::Legal) ++i;
  }
  REQUIRE_EQ(search.root_children().size(), std::size_t{1});  // Kxc2
  std::vector<std::pair<std::size_t, std::uint32_t>> pruned;  // pruned with a child: (edge, visits)
  for (std::size_t i = 0; i < search.node(root).edge_count; ++i) {
    const EdgeView e = search.edge(root, i);
    if (e.pruned && e.child != kNoNode) pruned.emplace_back(i, e.visits);
  }
  REQUIRE(!pruned.empty());
  CHECK_NOTHROW(search.check_invariants());
  search.run(*ev, Limits{200});
  for (const auto& [i, visits] : pruned) CHECK_EQ(search.edge(root, i).visits, visits);
  CHECK_NOTHROW(search.check_invariants());
  REQUIRE(search.root_solved());
  CHECK_EQ(t5d::tools::to_string(t5d::tools::solver_claim(search, root)), std::string("draw"));
  CHECK_EQ(search.choose().index, std::size_t{0});
}

TEST(mcts_flat_children_are_the_legal_turns_best_first) {
  // D2's flat form with widening off: the root's children are every legal
  // turn - as distinct successors (the placeholder unit) and as actions - each
  // a legal action, in non-increasing score (the generator's order), the
  // priors summing to 1 (FlatPrior::Generated) or each exp(score) (Product).
  // (Each score against an independent reference: mcts_flat_scores_are_the_
  // per_board_log_probabilities.)
  const GameState s = two_timelines_after(2);
  const ActionList acts = list_legal_actions(s, 100000, Detector::Hypercuboid);
  REQUIRE(acts.stats.exhaustive);
  const ActionCount successors = count_legal_successors(s, 100000, Detector::Hypercuboid);
  REQUIRE(successors.stats.exhaustive);
  for (const TurnUnit unit : {TurnUnit::Successors, TurnUnit::Actions}) {
    for (const FlatPrior prior : {FlatPrior::Generated, FlatPrior::Product}) {
      SearchParams p = fast();
      p.split = TurnSplit::Flat;
      p.widening = false;
      p.flat_unit = unit;
      p.flat_prior = prior;
      const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 2);
      Search search(s, p);
      // A few playouts: without widening every node generates all its turns -
      // hundreds here, tens of thousands a move or two deeper.
      search.run(*ev, Limits{4});
      const std::vector<RootChild> children = search.root_children();
      CHECK_EQ(children.size(), unit == TurnUnit::Actions ? acts.actions.size() : successors.count);
      CHECK(search.node(search.root()).children_complete);
      std::set<std::string> texts;
      double sum = 0;
      for (std::size_t i = 0; i < children.size(); ++i) {
        const RootChild& c = children[i];
        GameState t = s;
        for (const Move& m : c.moves) {
          REQUIRE(is_pseudo_legal(t, m));
          t.apply(m);
        }
        CHECK(t.submission_status() == SubmitStatus::Safe);
        CHECK(c.legality == MoveLegality::Legal);
        texts.insert(action_text(c.moves, s.multiverse().even()));
        const EdgeView e = search.edge(search.root(), i);
        if (i > 0) CHECK(e.logit <= search.edge(search.root(), i - 1).logit);
        if (prior == FlatPrior::Product) CHECK(std::abs(c.prior - std::exp(e.logit)) < 1e-6 * std::max(c.prior, 1e-30));
        sum += c.prior;
      }
      CHECK_EQ(texts.size(), children.size());  // each once
      if (prior == FlatPrior::Generated) CHECK(std::abs(sum - 1.0) < 1e-9);
      if (prior == FlatPrior::Product) CHECK(sum <= 1.0 + 1e-9);  // the mass on illegal combinations is lost
      CHECK_EQ(search.stats().stopped_generators, std::uint64_t{0});
      CHECK_NOTHROW(search.check_invariants());
    }
  }
}

TEST(mcts_flat_a_stopped_generator_is_never_proven_lost) {
  // H37: a node whose generator a budget stopped has incomplete children, so
  // the solver never proves it lost - the whole-turn arm's truncated listing,
  // now the generator's budget. forced_loss's root generator needs more than
  // this budget to finish; every node's generator stops.
  SearchParams p = fast();
  p.split = TurnSplit::Flat;
  p.proof_channel = true;  // the in-tree solver under test (off by rule, H41)
  p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
  p.flat_fallback = 0;     // the generator alone (the fallback's listing is tested below)
  {
    struct Flat : TurnScorer {
      double leave(int) const override { return 0; }
      double move(const Move&, int) const override { return 0; }
    };
    TurnGenerator g(forced_loss(), Flat{});
    while (g.next()) {
    }
    REQUIRE(g.exhausted());
    REQUIRE(g.stats().nodes > 8);
    p.generator_nodes = g.stats().nodes / 2;
  }
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
  Search search(forced_loss(), p);
  search.run(*ev, Limits{3000});
  CHECK(search.stats().stopped_generators > 0);
  CHECK(!search.node(search.root()).children_complete);
  CHECK(search.node(search.root()).hi == 1);  // incomplete children prove no loss
  CHECK_NOTHROW(search.check_invariants());
  // With the budget the generator needs, the loss is proven.
  SearchParams q = p;
  q.generator_nodes = SearchParams{}.generator_nodes;
  Search complete(forced_loss(), q);
  complete.run(*ev, Limits{20000});
  CHECK(complete.node(complete.root()).children_complete);
  CHECK_EQ(complete.node(complete.root()).hi, -1);
}

TEST(mcts_flat_a_generator_stopped_before_its_first_turn_falls_back_to_the_listing) {
  // A budget too small for any generator to reach its first turn: with the
  // fallback, each node's turns are E4's listing's - legal, scored by the
  // node's policy and ordered by score (each successor once), complete only
  // where the listing was; without it (0), the root is stuck.
  SearchParams p = fast();
  p.split = TurnSplit::Flat;
  p.generator_nodes = 3;  // the generator's set-up alone spends more
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 6);
  const GameState s = two_timelines_after(2);
  Search search(s, p);
  search.run(*ev, Limits{60});
  CHECK(search.stats().fallback_listings > 0);
  CHECK_EQ(search.stats().fallback_listings, search.stats().stopped_generators);
  const std::vector<RootChild> children = search.root_children();
  REQUIRE(!children.empty());
  CHECK(children.size() <= p.flat_fallback);
  for (std::size_t i = 0; i < children.size(); ++i) {
    GameState t = s;
    for (const Move& m : children[i].moves) t.apply(m);
    CHECK(t.submission_status() == SubmitStatus::Safe);
    if (i > 0) CHECK(search.edge(search.root(), i).logit <= search.edge(search.root(), i - 1).logit);
  }
  CHECK(!search.node(search.root()).children_complete);  // hundreds of actions, 64 listed
  CHECK_NOTHROW(search.check_invariants());
  p.flat_fallback = 0;
  Search stuck(s, p);
  stuck.run(*ev, Limits{10});
  CHECK(stuck.node(stuck.root()).stuck);
  CHECK(stuck.root_children().empty());
  CHECK_EQ(stuck.stats().fallback_listings, std::uint64_t{0});
}

// ---- D2's flat form: the review fixes' tests (2026-10-23) ----------------------------------

namespace {

std::uint64_t mixer(std::uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
double unit_of(std::uint64_t h) { return static_cast<double>(h >> 11) * 0x1.0p-53; }

// A flat-form evaluator: each move's logit and each board's "leave it" logit a
// hash of (the state's key, its index) - continuous, distinct board by board -
// with the board logits all given (All), NaN on the mover's first playable
// board (SomeNaN), or none at all (None). It keeps what it gave each state, for
// the reference below.
class PerBoard final : public Evaluator {
 public:
  enum class Boards { All, SomeNaN, None };
  struct Given {
    std::vector<Move> moves;  // the expansion's candidates, in its order
    std::vector<float> logits;
    std::vector<float> board_logits;
    std::map<int, int> board_of;  // a playable timeline's board index in the expansion
  };
  explicit PerBoard(Boards boards, double low_logit = 0.0) : boards_(boards), low_logit_(low_logit) {}
  void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
    for (std::size_t i = 0; i < batch.size(); ++i) {
      const EvalRequest& r = batch[i];
      const Expansion& x = *r.expansion;
      Given g;
      g.moves.assign(x.moves().begin(), x.moves().end());
      g.logits.resize(g.moves.size());
      for (std::size_t j = 0; j < g.moves.size(); ++j) {
        g.logits[j] = static_cast<float>(unit_of(mixer(r.key ^ (j + 1) * 0x9E3779B97F4A7C15ull)) * 6.0 - 3.0);
      }
      // An extremely unlikely move (A-L2): its probability underflows.
      if (low_logit_ != 0.0 && !g.logits.empty()) g.logits[0] = static_cast<float>(low_logit_);
      const std::vector<int> playable = r.state->playable_timelines();
      for (const int t : playable) {
        g.board_of[t] = x.board_index(t, r.state->multiverse().timeline(t)->last_half_turn());
      }
      if (r.board_logits && boards_ != Boards::None) {
        g.board_logits.resize(x.board_count());
        for (std::size_t b = 0; b < g.board_logits.size(); ++b) {
          g.board_logits[b] = static_cast<float>(unit_of(mixer(r.key * 31 + b + 7)) * 4.0 - 2.0);
        }
        if (boards_ == Boards::SomeNaN && !playable.empty()) {
          g.board_logits[static_cast<std::size_t>(g.board_of[playable.front()])] =
              std::numeric_limits<float>::quiet_NaN();
        }
      }
      out[i].logits = g.logits;
      out[i].board_logits = g.board_logits;
      out[i].wdl = {1.0f, 1.0f, 1.0f};
      given_[r.key] = std::move(g);
    }
  }
  const Given& at(std::uint64_t key) const { return given_.at(key); }

 private:
  Boards boards_;
  double low_logit_;
  std::map<std::uint64_t, Given> given_;
};

bool same_coordinates(const Move& a, const Move& b) {
  return a.from_timeline == b.from_timeline && a.from_half_turn == b.from_half_turn && a.from_square == b.from_square &&
         a.to_timeline == b.to_timeline && a.to_half_turn == b.to_half_turn && a.to_square == b.to_square &&
         a.promotes() == b.promotes() && (!a.promotes() || a.promotion == b.promotion);
}

// One playable board's options as §8.2's flat form reads them: its moves (the
// candidates leaving it), the non-branching jumps arriving on it (BothBoards)
// and leaving it, at temperature t - softmaxed together with its leave logit
// where one is given, else leaving it at leave_share and its moves sharing the
// rest. Written from the spec and SearchParams' documentation.
struct BoardOptions {
  std::vector<std::pair<const Move*, double>> own, arriving;  // log-probabilities
  double leave = 0;
  double lowest = 0;
};

BoardOptions board_options(const PerBoard::Given& g, int timeline, double t, const SearchParams& p) {
  BoardOptions b;
  std::vector<double> own_logits, arriving_logits;
  for (std::size_t j = 0; j < g.moves.size(); ++j) {
    if (g.moves[j].from_timeline != timeline) continue;
    b.own.emplace_back(&g.moves[j], 0.0);
    own_logits.push_back(static_cast<double>(g.logits[j]) / t);
  }
  if (p.flat_jumps == FlatJumps::BothBoards) {
    for (std::size_t j = 0; j < g.moves.size(); ++j) {
      const Move& m = g.moves[j];
      if (!m.jump() || m.branching() || m.to_timeline != timeline) continue;
      b.arriving.emplace_back(&m, 0.0);
      arriving_logits.push_back(static_cast<double>(g.logits[j]) / t);
    }
  }
  const int board = g.board_of.at(timeline);
  const bool given = !g.board_logits.empty() && !std::isnan(g.board_logits[static_cast<std::size_t>(board)]);
  const double leave_logit = given ? static_cast<double>(g.board_logits[static_cast<std::size_t>(board)]) / t : 0.0;
  const bool none = own_logits.empty() && arriving_logits.empty();
  // log softmax, the maximum subtracted first
  double top = given ? leave_logit : -std::numeric_limits<double>::infinity();
  for (const double l : own_logits) top = std::max(top, l);
  for (const double l : arriving_logits) top = std::max(top, l);
  double sum = given ? std::exp(leave_logit - top) : 0.0;
  for (const double l : own_logits) sum += std::exp(l - top);
  for (const double l : arriving_logits) sum += std::exp(l - top);
  const double norm = none && !given ? 0.0 : top + std::log(sum);
  const double share = given || none ? 0.0 : std::log1p(-p.leave_share);
  b.leave = given ? leave_logit - norm : none ? 0.0 : std::log(p.leave_share);
  b.lowest = b.leave;
  for (std::size_t i = 0; i < b.own.size(); ++i) {
    b.own[i].second = own_logits[i] - norm + share;
    b.lowest = std::min(b.lowest, b.own[i].second);
  }
  for (std::size_t i = 0; i < b.arriving.size(); ++i) {
    b.arriving[i].second = arriving_logits[i] - norm + share;
    b.lowest = std::min(b.lowest, b.arriving[i].second);
  }
  return b;
}

// A turn's score: over the mover's playable boards in ascending timeline, the
// log-probability of the option it takes there - the move leaving the board,
// else a non-branching jump arriving on it (0 under SourceOnly: the
// destination adds nothing), else leaving it; a move the evaluation did not
// offer scores the board's lowest option's.
double reference_score(const PerBoard::Given& g, const GameState& s, std::span<const Move> turn, double t,
                       const SearchParams& p, int* arrivals = nullptr) {
  double total = 0;
  for (const int tb : s.playable_timelines()) {
    const BoardOptions b = board_options(g, tb, t, p);
    const Move* option = nullptr;
    bool arrival = false;
    for (const Move& m : turn) {
      if (m.from_timeline == tb) option = &m;
    }
    if (option == nullptr) {
      for (const Move& m : turn) {
        if (m.jump() && !m.branching() && m.to_timeline == tb) {
          option = &m;
          arrival = true;
        }
      }
    }
    double v = b.leave;
    if (option != nullptr) {
      if (arrival && arrivals != nullptr) ++*arrivals;
      if (arrival && p.flat_jumps == FlatJumps::SourceOnly) {
        v = 0.0;
      } else {
        v = b.lowest;
        for (const auto& [m, lp] : arrival ? b.arriving : b.own) {
          if (same_coordinates(*m, *option)) {
            v = lp;
            break;
          }
        }
      }
    }
    total += v;
  }
  return total;
}

// The turn distribution's entropy: the boards' entropies summed.
double reference_entropy(const PerBoard::Given& g, const GameState& s, double t, const SearchParams& p) {
  double h = 0;
  const auto add = [&h](double lp) {
    if (lp > -700) h -= std::exp(lp) * lp;
  };
  for (const int tb : s.playable_timelines()) {
    const BoardOptions b = board_options(g, tb, t, p);
    add(b.leave);
    for (const auto& e : b.own) add(e.second);
    for (const auto& e : b.arriving) add(e.second);
  }
  return h;
}

std::vector<double> softmax_of(const std::vector<double>& scores) {
  double top = -std::numeric_limits<double>::infinity();
  for (const double v : scores) top = std::max(top, v);
  std::vector<double> out(scores.size());
  double sum = 0;
  for (std::size_t i = 0; i < scores.size(); ++i) {
    out[i] = std::exp(scores[i] - top);
    sum += out[i];
  }
  for (double& v : out) v /= sum;
  return out;
}

// Two present boards whose rooks can jump between them (a move between two
// present boards resolves both).
GameState rooks_across() { return game({"[k4/5/5/5/K3R:-0:1:w]", "[k4/5/5/5/K3R:+0:1:w]"}, BoardSize{5, 5}); }

// Checks node `id`'s edges against the reference at temperature t: each
// logit (the score, stored as a float) and each prior (FlatPrior::Generated:
// the softmax over the generated turns) exactly. Returns the edges checked.
std::size_t check_flat_node(const Search& search, NodeId id, const PerBoard& ev, double t, const SearchParams& p,
                            bool& exact, int& arrivals) {
  const NodeView n = search.node(id);
  const PerBoard::Given& g = ev.at(n.key);
  std::vector<double> want;
  for (std::size_t i = 0; i < n.edge_count; ++i) {
    want.push_back(reference_score(g, *n.state, search.edge(id, i).action, t, p, &arrivals));
  }
  const std::vector<double> priors = softmax_of(want);
  for (std::size_t i = 0; i < n.edge_count; ++i) {
    const EdgeView e = search.edge(id, i);
    if (static_cast<float>(want[i]) != static_cast<float>(e.logit) || priors[i] != e.prior) {
      if (exact) {
        std::fprintf(stderr, "  edge %zu: logit %.9g, reference %.9g; prior %.17g, reference %.17g\n", i, e.logit,
                     want[i], e.prior, priors[i]);
      }
      exact = false;
    }
  }
  return n.edge_count;
}

// The Q3 position of review finding A-H1 (2026-10-23): reviewer A's probe's,
// test_tiny's seed 6202 at attempt 1482 - two orders of one set of moves reach
// two states under one action key.
GameState q3_two_states_one_key() {
  t5d_test::Rng rng(6202);
  std::vector<std::string> boards;
  std::optional<GameState> s;
  for (int attempt = 0; attempt <= 1482; ++attempt) {
    const int width = attempt % 3 == 1 ? 2 : 1;
    s = t5d_test::tiny_position(rng, width == 1 ? 7 : 4, attempt % 3 == 2, width, boards);
  }
  REQUIRE(s.has_value());
  const std::vector<std::string> want = {"[b:-3:1:w]", "[n:-3:1:b]", "[k:-2:1:b]", "[Q:-2:2:w]", "[1:-1:1:w]",
                                         "[r:-1:1:b]", "[1:-1:2:w]", "[1:0:1:w]",  "[R:0:1:b]",  "[Q:0:2:w]"};
  REQUIRE(boards == want);
  REQUIRE(s->rules().play_activates);
  return *s;
}

}  // namespace

TEST(mcts_flat_scores_are_the_per_board_log_probabilities) {
  // B-H1 (review, 2026-10-23): each turn's score - its edge's logit - is the
  // sum of its options' per-board log-probabilities, recomputed here from its
  // moves and the evaluation alone, and its prior the softmax of the scores:
  // exactly, at the root (the policy temperature times I19's root temperature)
  // and at an evaluated child (the policy temperature), with the board logits
  // distinct board by board, NaN on one board (leave_share there) and none at
  // all, leave_share != 0.5, both FlatJumps readings; and the root's
  // noise-free priors (I15's side table) the reference's softmax without the
  // noise.
  int arrivals = 0;
  int children_checked = 0;
  for (const GameState& s : {rooks_across(), two_timelines_after(2)}) {
    for (const PerBoard::Boards boards : {PerBoard::Boards::All, PerBoard::Boards::SomeNaN, PerBoard::Boards::None}) {
      for (const FlatJumps jumps : {FlatJumps::BothBoards, FlatJumps::SourceOnly}) {
        for (const bool noise : {false, true}) {
          SearchParams p = fast();
          p.split = TurnSplit::Flat;
          p.widening = false;  // every turn generated: all of them checked
          p.flat_jumps = jumps;
          p.policy_temperature = 1.3;
          p.root_policy_temperature = 1.7;
          p.leave_share = 0.3;
          p.root_noise = noise;
          PerBoard ev(boards);
          Search search(s, p);
          search.run(ev, Limits{6});
          bool exact = true;
          const NodeId root = search.root();
          const double t_root = p.policy_temperature * p.root_policy_temperature;
          if (!noise) {
            CHECK(check_flat_node(search, root, ev, t_root, p, exact, arrivals) > 0);
          } else {
            // The noise moves the scores; the side table's priors are the
            // noise-free ones.
            const NodeView n = search.node(root);
            std::vector<double> clean;
            for (std::size_t i = 0; i < n.edge_count; ++i) {
              clean.push_back(reference_score(ev.at(n.key), s, search.edge(root, i).action, t_root, p));
            }
            const std::vector<double> want = softmax_of(clean);
            const std::vector<RootChild> children = search.root_children();
            REQUIRE_EQ(children.size(), want.size());
            for (std::size_t i = 0; i < want.size(); ++i) exact = exact && children[i].prior_noise_free == want[i];
          }
          // An evaluated child: the policy temperature alone.
          for (std::size_t i = 0; i < search.node(root).edge_count; ++i) {
            const NodeId c = search.edge(root, i).child;
            if (c == kNoNode || !search.node(c).evaluated || search.node(c).edge_count == 0) continue;
            check_flat_node(search, c, ev, p.policy_temperature, p, exact, arrivals);
            ++children_checked;
            break;
          }
          CHECK(exact);
          CHECK_NOTHROW(search.check_invariants());
        }
      }
    }
  }
  CHECK(arrivals > 0);  // turns with a jump between two playable boards were scored
  CHECK(children_checked > 0);
}

TEST(mcts_flat_widening_generates_what_it_instantiates) {
  // B-M3 (review, 2026-10-23): k0 is E1's from the turn distribution's entropy
  // (the boards' entropies summed, at the node's temperature) capped at
  // flat_k0_max, and a node visited N times has generated at least
  // ceil(k0 N^alpha) turns while its generator is live (selection widens with
  // the visits before its own: N - 1 + 1).
  int nodes_checked = 0;
  for (const double cap : {16.0, 2.5}) {
    SearchParams p = fast();
    p.split = TurnSplit::Flat;
    p.flat_k0_max = cap;
    p.batch_size = 1;  // selection widens before each visit
    p.policy_temperature = 1.2;
    p.root_policy_temperature = 1.5;
    PerBoard ev(PerBoard::Boards::SomeNaN);
    const GameState s = rooks_across();
    Search search(s, p);
    search.run(ev, Limits{300});
    CHECK_EQ(search.stats().stopped_generators, std::uint64_t{0});
    std::vector<NodeId> todo{search.root()};
    while (!todo.empty()) {
      const NodeId id = todo.back();
      todo.pop_back();
      const NodeView n = search.node(id);
      if (!n.expanded || !n.evaluated || n.terminal != Terminal::None) continue;
      const double t = id == search.root() ? p.policy_temperature * p.root_policy_temperature : p.policy_temperature;
      const double h = reference_entropy(ev.at(n.key), *n.state, t, p);
      const double k0 = std::max(p.widening_min, std::min(p.flat_k0_max, p.widening_scale * std::exp(h)));
      CHECK(std::abs(n.k0 - k0) <= 1e-9 * k0);
      if (cap < 3.0 && id == search.root()) CHECK(n.k0 == cap);  // the cap binds here
      if (!n.children_complete && n.visits > 0) {
        const double want = std::ceil(n.k0 * std::pow(static_cast<double>(n.visits), p.widening_alpha));
        CHECK(static_cast<double>(n.edge_count) >= want);
      }
      CHECK(n.instantiated <= n.edge_count);
      ++nodes_checked;
      for (std::size_t i = 0; i < n.edge_count; ++i) {
        const NodeId c = search.edge(id, i).child;
        if (c != kNoNode && search.node(c).visits > 1) todo.push_back(c);
      }
    }
    CHECK(search.node(search.root()).edge_count >= 30);  // widened well past k0
    CHECK_NOTHROW(search.check_invariants());
  }
  CHECK(nodes_checked > 10);
}

TEST(mcts_flat_the_fallback_scores_and_dedupes_its_turns) {
  // B-M4 (review, 2026-10-23): a node whose generator stopped before its first
  // turn takes E4's listing's turns - each scored as a generated turn would be
  // (the reference: arrivals included), in non-increasing score, each
  // successor once under TurnUnit::Successors - on a position with jumps
  // between two present boards.
  int arrivals = 0;
  for (const GameState& s : {rooks_across(), two_timelines_after(2)}) {
    const ActionList acts = list_legal_actions(s, 100000, Detector::Hypercuboid);
    REQUIRE(acts.stats.exhaustive);
    const ActionCount successors = count_legal_successors(s, 100000, Detector::Hypercuboid);
    REQUIRE(successors.stats.exhaustive);
    for (const TurnUnit unit : {TurnUnit::Successors, TurnUnit::Actions}) {
      SearchParams p = fast();
      p.split = TurnSplit::Flat;
      p.flat_unit = unit;
      p.generator_nodes = 3;          // the generator's set-up alone spends more
      p.flat_fallback = 100000;       // the whole listing
      p.widening = false;
      p.root_policy_temperature = 1.4;
      p.leave_share = 0.35;
      PerBoard ev(PerBoard::Boards::SomeNaN);
      Search search(s, p);
      search.run(ev, Limits{3});
      REQUIRE(search.stats().fallback_listings > 0);
      const NodeId root = search.root();
      const NodeView n = search.node(root);
      CHECK_EQ(n.edge_count, unit == TurnUnit::Successors ? successors.count : acts.actions.size());
      CHECK(n.children_complete);
      std::vector<GameState> states;
      bool exact = true;
      for (std::size_t i = 0; i < n.edge_count; ++i) {
        const EdgeView e = search.edge(root, i);
        const double want =
            reference_score(ev.at(n.key), s, e.action, p.policy_temperature * p.root_policy_temperature, p, &arrivals);
        exact = exact && static_cast<float>(want) == static_cast<float>(e.logit);
        if (i > 0) CHECK(e.logit <= search.edge(root, i - 1).logit);
        GameState t = s;
        for (const Move& m : e.action) t.apply(m);
        t.submit();
        if (unit == TurnUnit::Successors) {
          CHECK(std::none_of(states.begin(), states.end(), [&](const GameState& u) { return same_position(u, t); }));
        }
        states.push_back(t);
      }
      CHECK(exact);
      CHECK_NOTHROW(search.check_invariants());
    }
  }
  CHECK(arrivals > 0);
}

TEST(mcts_flat_under_q3_children_are_complete_only_when_every_successor_is_there) {
  // A-H1 (review, 2026-10-23): under Q3's play activation two orders of one
  // set of moves can reach two states under one action key, and both the
  // generator's Actions unit and E4's listing keep one of them. With the
  // proof channel on (the in-tree solver under test; off by rule, H41), a
  // node's children are complete only when they cover every successor - the
  // generator exhausted under TurnUnit::Successors - and never from the
  // Actions unit or the fallback's listing there. (Before the fix all three
  // were marked complete: 7 successors, 6 reached.)
  const GameState s = q3_two_states_one_key();
  const ActionCount successors = count_legal_successors(s, SIZE_MAX, Detector::Naive);
  REQUIRE(successors.stats.exhaustive);
  CHECK_EQ(successors.count, std::size_t{7});
  struct Arm {
    const char* name;
    TurnUnit unit;
    bool fallback;
    bool complete;
  };
  for (const Arm& arm : {Arm{"successors", TurnUnit::Successors, false, true},
                         Arm{"successors, the fallback", TurnUnit::Successors, true, false},
                         Arm{"actions", TurnUnit::Actions, false, false}}) {
    SearchParams p = fast();
    p.split = TurnSplit::Flat;
    p.flat_unit = arm.unit;
    p.widening = false;
    p.proof_channel = true;
    p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
    if (arm.fallback) p.generator_nodes = 3;
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
    Search search(s, p);
    search.run(*ev, Limits{50});
    std::vector<GameState> states;
    for (const RootChild& c : search.root_children()) {
      GameState t = s;
      for (const Move& m : c.moves) t.apply(m);
      t.submit();
      if (std::none_of(states.begin(), states.end(), [&](const GameState& u) { return same_position(u, t); })) {
        states.push_back(t);
      }
    }
    std::printf("  [%s] %zu children, %zu states, complete %d\n", arm.name, search.root_children().size(),
                states.size(), static_cast<int>(search.node(search.root()).children_complete));
    CHECK_EQ(search.node(search.root()).children_complete, arm.complete);
    if (arm.complete) CHECK_EQ(states.size(), successors.count);
    CHECK_EQ(search.stats().fallback_listings > 0, arm.fallback);
    CHECK_NOTHROW(search.check_invariants());
  }
}

TEST(mcts_flat_root_noise_never_gives_a_non_finite_score) {
  // A-L2 (review, 2026-10-23): an option whose noised probability underflows
  // to 0 - a logit far below the rest with no noise on it (epsilon 0), or
  // every draw of a tiny concentration 0 with epsilon 1 - keeps a finite
  // score; it threw "a non-finite score" from the generator before the fix.
  struct Case {
    double epsilon;
    double concentration;
    double low_logit;
  };
  for (const Case c : {Case{0.0, 10.83, -4000.0}, Case{1.0, 1e-300, 0.0}, Case{0.5, 1e-300, -4000.0}}) {
    SearchParams p = fast();
    p.split = TurnSplit::Flat;
    p.root_noise = true;
    p.dirichlet_epsilon = c.epsilon;
    p.dirichlet_concentration = c.concentration;
    PerBoard ev(PerBoard::Boards::All, c.low_logit);
    Search search(rooks_across(), p);
    CHECK_NOTHROW(search.run(ev, Limits{20}));
    CHECK(!search.root_children().empty());
    for (std::size_t i = 0; i < search.node(search.root()).edge_count; ++i) {
      CHECK(std::isfinite(search.edge(search.root(), i).logit));
    }
    CHECK_NOTHROW(search.check_invariants());
  }
}

TEST(mcts_flat_a_shared_cache_gives_board_logits_only_where_they_were_asked_for) {
  // A-L3 (review, 2026-10-23): a cache shared by a board-move search (whose
  // requests ask for no board logits) and a flat search: the flat search is
  // never served an evaluation stored without them - so it searches as with a
  // cache of its own.
  const GameState s = rooks_across();
  SearchParams flat = fast();
  flat.split = TurnSplit::Flat;
  flat.leave_share = 0.2;
  const auto run_flat = [&](std::shared_ptr<EvalCache> cache) {
    PerBoard ev(PerBoard::Boards::All);
    Search search(s, flat, 0, std::move(cache));
    search.run(ev, Limits{40});
    std::vector<double> priors;
    for (const RootChild& c : search.root_children()) priors.push_back(c.prior);
    return std::make_pair(priors, search.stats().evaluations);
  };
  const auto alone = run_flat(nullptr);
  const auto shared = std::make_shared<EvalCache>();
  {
    PerBoard ev(PerBoard::Boards::All);
    Search ply(s, fast(), 0, shared);
    ply.run(ev, Limits{200});
    REQUIRE(shared->size() > 0);
  }
  const auto after = run_flat(shared);
  CHECK(after.first == alone.first);
  CHECK_EQ(after.second, alone.second);  // the root evaluated again, with its board logits
}

TEST(mcts_flat_a_tying_position_costs_its_generators_little) {
  // B-M5 (review, 2026-10-23): the uniform evaluator gives every option of a
  // board the same probability (every board ties), so the generators' cost
  // depends on how ties are broken and on what an option the evaluation did
  // not offer scores (the board's lowest). Under a ceiling of 3,000 nodes per
  // generator no generator of a 40-playout search stops, on multi-board
  // positions (measured at the review fixes: every generator here within
  // 3,000; scoring an unoffered option 0 - log 1 - or taking the highest of
  // equal values first stopped some at 3,000 and beyond).
  std::vector<std::pair<std::string, GameState>> positions;
  for (const int half : {2, 3}) {
    static const char* const kKings[8] = {"k3/4", "1k2/4", "2k1/4", "3k/4", "4/k3", "4/1k2", "4/2k1", "4/3k"};
    std::vector<std::string> boards;
    for (int p = -half; p <= half; ++p) {
      const std::string label = p == 0 ? "0" : (p > 0 ? "+" : "") + std::to_string(p);
      const std::string black = kKings[(p + 12) % 8];
      boards.push_back("[" + black + "/4/K3:" + label + ":1:w]");
      boards.push_back("[" + black + "/4/K3:" + label + ":1:b]");
      boards.push_back("[" + black + "/4/KR2:" + label + ":2:w]");
    }
    positions.emplace_back(std::to_string(2 * half + 1) + " kings", game(boards, BoardSize{4, 4}));
  }
  positions.emplace_back("three boards",
                         game({"[3k/4/4/KR2:-1:1:w]", "[4/1p2/2P1/4:0:1:w]", "[k3/4/4/2RK:+1:1:w]"}, BoardSize{4, 4}));
  positions.emplace_back("rooks across", rooks_across());
  for (const auto& [name, s] : positions) {
    SearchParams p = fast();
    p.split = TurnSplit::Flat;
    p.generator_nodes = 3000;
    p.flat_fallback = 0;
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
    Search search(s, p);
    search.run(*ev, Limits{40});
    std::printf("  [%s] %llu evaluations, %llu turns generated, %llu generators stopped\n", name.c_str(),
                static_cast<unsigned long long>(search.stats().evaluations),
                static_cast<unsigned long long>(search.stats().generated_turns),
                static_cast<unsigned long long>(search.stats().stopped_generators));
    CHECK_EQ(search.stats().stopped_generators, std::uint64_t{0});
    CHECK(search.node(search.root()).edge_count > 0);
  }
}

TEST(mcts_board_move_dead_ends_are_pruned_not_scored) {
  // The test seam: pseudo-legal children. On one board every move is the whole
  // action, so a move that leaves the king capturable has no legal completion -
  // a dead end, pruned (§8.2), never backed up as a loss.
  SearchParams p = fast();
  p.proof_channel = true;  // the in-tree solver under test (off by rule, H41)
  p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
  p.legal_moves_only = false;
  p.widening = false;
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
  const GameState s = forced_draw();  // only Kxc2 is legal
  Search search(s, p);
  search.run(*ev, Limits{50});
  CHECK(search.stats().dead_ends > 0);
  MoveList legal;
  legal_moves(s, legal);
  REQUIRE_EQ(legal.size(), std::size_t{1});
  for (std::size_t i = 0; i < search.node(search.root()).edge_count; ++i) {
    const EdgeView e = search.edge(search.root(), i);
    const bool is_legal = *e.move == legal[0];
    CHECK_EQ(e.pruned, !is_legal);
    if (e.pruned) CHECK_EQ(e.visits, std::uint32_t{0});
  }
  CHECK(search.root_solved());  // the one legal child decides it: a draw
  CHECK_NOTHROW(search.check_invariants());
}

// ---- D8: submitting is an action (rulebook R8) --------------------------------------------

namespace {

// A position `actions` legal actions into a variant, under `rules`.
GameState played(const char* name, const RuleOptions& rules, int actions, std::uint64_t seed) {
  GameState s = variant(name, rules);
  t5d_test::Rng rng(seed);
  for (int a = 0; a < actions; ++a) {
    const ActionList list = list_legal_actions(s, 32, Detector::Hypercuboid);
    if (list.actions.empty()) break;
    s = list.actions[static_cast<std::size_t>(rng.below(static_cast<int>(list.actions.size())))].result;
  }
  return s;
}

}  // namespace

TEST(mcts_submit_is_an_edge_where_possible_legal_only_when_safe_never_automatic) {
  // Under the board-move split: a submit edge exactly where submitting is
  // possible (the obligations met, T5), pruned exactly where the submission
  // fails C4; only a submit edge changes the acting player, and it reaches a
  // turn start; a move never submits. Under both Q4 readings - R8's (moves may
  // follow the shift) and the Guide-literal one (none may: submit alone) - and
  // with the pseudo-legal test seam, whose children include moves that leave a
  // royal capturable (so submissions that are illegal).
  std::size_t submit_edges = 0;
  std::size_t illegal_submits = 0;
  std::size_t after_shift_moves = 0;
  for (const bool after_shift : {true, false}) {
    RuleOptions rules;
    rules.moves_after_shift = after_shift;
    for (const bool seam : {false, true}) {
      for (const char* name : {"Standard", "Standard - Two Timelines", "Very Small - Open"}) {
        SearchParams p = fast();
        p.widening = false;
        p.legal_moves_only = !seam;
        const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 3);
        Search search(played(name, rules, 3, 7), p);
        search.run(*ev, Limits{150});
        CHECK_NOTHROW(search.check_invariants());
        for (NodeId id = 0; id < search.node_count(); ++id) {
          const NodeView n = search.node(id);
          if (!n.expanded || n.terminal != Terminal::None) continue;
          const GameState& s = *n.state;
          const bool possible = s.obligations_met();
          const bool legal = possible && s.submission_status() == SubmitStatus::Safe;
          CHECK_EQ(n.submit_possible, possible);
          CHECK_EQ(n.submit_legal, legal);
          std::size_t submits = 0;
          std::size_t moves = 0;
          for (std::size_t i = 0; i < n.edge_count; ++i) {
            const EdgeView e = search.edge(id, i);
            if (e.submit) {
              ++submits;
              ++submit_edges;
              CHECK_EQ(e.pruned, !legal);
              if (e.pruned) {
                ++illegal_submits;
                CHECK_EQ(e.visits, std::uint32_t{0});
                CHECK(e.child == kNoNode);
                CHECK_EQ(e.prior, 0.0);
              }
              if (e.child != kNoNode) {
                const NodeView c = search.node(e.child);
                CHECK(c.turn_start);
                CHECK(c.mover != n.mover);
              }
            } else {
              ++moves;
              if (e.child != kNoNode && !search.node(e.child).dead_end) {
                const NodeView c = search.node(e.child);
                CHECK(!c.turn_start);  // never submitted automatically
                CHECK(c.mover == n.mover);
              }
            }
          }
          CHECK_EQ(submits, possible ? std::size_t{1} : std::size_t{0});
          if (possible && !after_shift) CHECK_EQ(moves, std::size_t{0});  // Guide-literal: submit alone
          if (possible && after_shift) after_shift_moves += moves;
        }
      }
    }
  }
  CHECK(submit_edges > 0);
  CHECK(illegal_submits > 0);
  CHECK(after_shift_moves > 0);  // R8: moves offered beside the submit
}

TEST(mcts_node_keys_tell_apart_the_acting_player_and_what_was_played) {
  CHECK(SearchParams{}.node_key == NodeKey::StateAndOrigins);  // C23: lineage
  // After White's first move on the Standard board the obligations are met but
  // White still acts (D8); submitted, the same boards are Black's turn start.
  GameState mid = variant("Standard");
  t5d_test::play(mid, "(0T1)Pe2(0T1)e4");
  REQUIRE(mid.obligations_met());
  GameState submitted = mid;
  submitted.submit();
  for (const NodeKey k : {NodeKey::State, NodeKey::StateAndOrigins}) {
    CHECK(node_key(mid, k) != node_key(submitted, k));
  }
  // Two Timelines: White plays both boards; the two orders reach one state,
  // and one board played differs from the other one played.
  GameState a = variant("Standard - Two Timelines");
  GameState b = a;
  GameState c = a;
  t5d_test::play(a, "(-0T1)Pe2(-0T1)e4");
  t5d_test::play(c, "(+0T1)Pe2(+0T1)e4");
  CHECK(node_key(a, NodeKey::StateAndOrigins) != node_key(c, NodeKey::StateAndOrigins));
  t5d_test::play(a, "(+0T1)Pe2(+0T1)e4");
  t5d_test::play(b, "(+0T1)Pe2(+0T1)e4");
  t5d_test::play(b, "(-0T1)Pe2(-0T1)e4");
  CHECK(a == b);
  CHECK_EQ(node_key(a, NodeKey::StateAndOrigins), node_key(b, NodeKey::StateAndOrigins));
  // In a graph search the submit edge leads to a node of its own.
  SearchParams p = fast();
  p.graph = true;
  p.widening = false;
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
  Search search(variant("Standard"), p);
  search.run(*ev, Limits{80});
  std::size_t checked = 0;
  for (NodeId id = 0; id < search.node_count(); ++id) {
    const NodeView n = search.node(id);
    for (std::size_t i = 0; i < n.edge_count; ++i) {
      const EdgeView e = search.edge(id, i);
      if (!e.submit || e.child == kNoNode) continue;
      ++checked;
      CHECK(e.child != id);
      CHECK(search.node(e.child).key != n.key);
    }
  }
  CHECK(checked > 0);
  CHECK_NOTHROW(search.check_invariants());
}

// ---- E1: widening, FPU, noise -------------------------------------------------------------

TEST(mcts_widening_follows_the_policy_entropy) {
  SearchParams p = fast();
  p.synchronous = true;  // one selection per batch: k(N) at every N
  // Uniform priors over the 20 moves of the Standard start: H = ln 20, so k0 =
  // max(2, 0.5 * 20) = 10.
  {
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
    Search search(variant("Standard"), p);
    search.run(*ev, Limits{1});
    const NodeView root = search.node(search.root());
    CHECK(std::abs(root.k0 - 10.0) < 1e-9);
    CHECK_EQ(root.instantiated, std::size_t{10});  // k(0) = ceil(10 * 1^0.5)
    // Selections at N = 1 and N = 2 widen to ceil(10 sqrt 2) = 15, ceil(10 sqrt 3) = 18.
    search.run(*ev, Limits{2});
    CHECK_EQ(search.node(search.root()).instantiated, std::size_t{18});
  }
  // A sharp policy: H ~ 0, so k0 = the minimum, 2.
  {
    Sharp ev;
    Search search(variant("Standard"), p);
    search.run(ev, Limits{1});
    const NodeView root = search.node(search.root());
    CHECK(std::abs(root.k0 - 2.0) < 1e-6);
    CHECK_EQ(root.instantiated, std::size_t{2});  // ceil(2 * 1^0.5)
    // The children are in prior order: the sharp move first.
    CHECK(search.edge(search.root(), 0).prior > 0.99);
    search.run(ev, Limits{50});
    // Never a child beyond the instantiated ones.
    const NodeView after = search.node(search.root());
    for (std::size_t i = after.instantiated; i < after.edge_count; ++i) {
      CHECK_EQ(search.edge(search.root(), i).visits, std::uint32_t{0});
    }
  }
  // Without widening every child is instantiated at once.
  {
    p.widening = false;
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
    Search search(variant("Standard"), p);
    search.run(*ev, Limits{1});
    CHECK_EQ(search.node(search.root()).instantiated, std::size_t{20});
  }
}

TEST(mcts_root_noise_is_seeded_and_only_at_the_root) {
  SearchParams p = fast();
  p.widening = false;
  p.root_noise = true;
  const auto priors = [&](std::uint64_t seed) {
    p.seed = seed;
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
    Search search(variant("Standard"), p);
    search.run(*ev, Limits{30});
    std::vector<double> out;
    for (std::size_t i = 0; i < search.node(search.root()).edge_count; ++i) {
      out.push_back(search.edge(search.root(), i).prior);
    }
    // Below the root the priors are untouched: uniform.
    for (NodeId id = 1; id < search.node_count(); ++id) {
      const NodeView n = search.node(id);
      if (!n.expanded || n.edge_count == 0) continue;
      for (std::size_t i = 0; i < n.edge_count; ++i) {
        CHECK(std::abs(search.edge(id, i).prior - 1.0 / static_cast<double>(n.edge_count)) < 1e-12);
      }
    }
    return out;
  };
  const std::vector<double> a = priors(1);
  CHECK(a == priors(1));
  CHECK(a != priors(2));
  double sum = 0;
  for (const double x : a) sum += x;
  CHECK(std::abs(sum - 1.0) < 1e-9);
  CHECK(a.front() > a.back());  // sorted by the noised prior
}

TEST(mcts_e1_dirichlet_alphas_split_the_total_concentration) {
  // E1 / I19 (§8.4): the root noise's total concentration split across the
  // open edges - "KataGo's alpha = 0.03 x 361 / legal moves".
  SearchParams p;
  CHECK_EQ(p.dirichlet_concentration, 0.03 * 361);  // the placeholder default
  CHECK(!p.dirichlet_shaping);                       // a prototype, off
  CHECK_EQ(p.root_policy_temperature, 1.0);          // off unless the generator sets it
  const auto sum = [](const std::vector<double>& v) {
    double s = 0;
    for (const double x : v) s += x;
    return s;
  };
  for (const std::size_t n : {std::size_t{1}, std::size_t{20}, std::size_t{1000}}) {
    const std::vector<double> priors(n, 1.0 / static_cast<double>(n));
    const std::vector<double> a = dirichlet_alphas(priors, p);
    REQUIRE_EQ(a.size(), n);
    CHECK(std::abs(sum(a) - p.dirichlet_concentration) < 1e-9);
    for (const double x : a) CHECK_EQ(x, p.dirichlet_concentration / static_cast<double>(n));
  }
  // The arm before CHECKPOINT 7: dirichlet_alpha per edge, exactly.
  SearchParams legacy;
  legacy.dirichlet_concentration = 0;
  for (const double x : dirichlet_alphas(std::vector<double>(7, 1.0 / 7), legacy)) CHECK_EQ(x, legacy.dirichlet_alpha);
  CHECK_THROWS_AS((void)dirichlet_alphas({}, p), std::invalid_argument);
  // Shaping (the prototype): a uniform prior stays uniform; otherwise the
  // edges the prior ranks above the mean (log-prior, capped) take the shaped
  // half, never less than the uniform half's share, and the total holds.
  SearchParams shaped;
  shaped.dirichlet_shaping = true;
  for (const double x : dirichlet_alphas(std::vector<double>(40, 1.0 / 40), shaped)) {
    CHECK(std::abs(x - shaped.dirichlet_concentration / 40) < 1e-12);
  }
  std::vector<double> priors;
  double z = 0;
  for (int i = 0; i < 200; ++i) {
    priors.push_back(std::exp(-0.05 * i));
    z += priors.back();
  }
  for (double& x : priors) x /= z;
  const std::vector<double> a = dirichlet_alphas(priors, shaped);
  CHECK(std::abs(sum(a) - shaped.dirichlet_concentration) < 1e-9);
  const double floor = (1.0 - shaped.dirichlet_shaping_share) * shaped.dirichlet_concentration / 200.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    CHECK(a[i] >= floor - 1e-12);
    if (i > 0) CHECK(a[i] <= a[i - 1] + 1e-12);  // ranked higher: never less
    if (priors[i] >= shaped.dirichlet_shaping_cap && i > 0) CHECK_EQ(a[i], a[i - 1]);  // capped alike
  }
  CHECK(a.front() > 2 * floor);
  CHECK(std::abs(a.back() - floor) < 1e-12);  // below the mean: the uniform half's share only
}

namespace {

// The roots' priors after noise at epsilon 1 (the noise alone), over seeds.
std::vector<std::vector<double>> noise_samples(const GameState& root, double concentration, int seeds) {
  std::vector<std::vector<double>> out;
  for (int seed = 1; seed <= seeds; ++seed) {
    SearchParams p = fast();
    p.root_noise = true;
    p.dirichlet_epsilon = 1.0;
    p.dirichlet_concentration = concentration;
    p.seed = static_cast<std::uint64_t>(seed) * std::uint64_t{0x9E3779B97F4A7C15};
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
    Search search(root, p);
    search.run(*ev, Limits{1});
    std::vector<double> priors;
    for (std::size_t i = 0; i < search.node(search.root()).edge_count; ++i) {
      priors.push_back(search.edge(search.root(), i).prior);
    }
    out.push_back(std::move(priors));
  }
  return out;
}

}  // namespace

TEST(mcts_e1_the_noise_keeps_its_strength_as_the_move_count_changes) {
  // §8.4: the total split across the legal moves "keeps the noise's overall
  // strength constant as the move count changes". A Dirichlet of total C over
  // n moves has Var(x_i) = (1/n)(1 - 1/n)/(C + 1): its relative spread
  // n^2 Var / (n - 1) = 1/(C + 1) whatever n - measured at 20 moves (the
  // Standard start) and at a position with several times as many.
  SearchParams defaults;
  const double c = defaults.dirichlet_concentration;
  GameState wide = two_timelines_after(0);
  {
    // A position with many root moves: Two Timelines a few actions in.
    for (int actions = 2; actions <= 12; actions += 2) {
      const GameState s = two_timelines_after(actions);
      Expansion x;
      ExpandOptions o;
      o.legal_moves = true;
      expand(s, o, x, 0);
      if (x.moves().size() >= 60) {
        wide = s;
        break;
      }
    }
  }
  for (const GameState& root : {variant("Standard"), wide}) {
    const std::vector<std::vector<double>> samples = noise_samples(root, c, 600);
    const std::size_t n = samples.front().size();
    REQUIRE(n >= 20);
    double sq = 0;
    std::size_t count = 0;
    for (const std::vector<double>& s : samples) {
      REQUIRE_EQ(s.size(), n);
      for (const double x : s) {
        const double d = x - 1.0 / static_cast<double>(n);
        sq += d * d;
        ++count;
      }
    }
    const double var = sq / static_cast<double>(count);
    const double relative = var * static_cast<double>(n * n) / static_cast<double>(n - 1);
    std::printf("  root noise over %zu moves: relative spread %.5f, 1/(C + 1) = %.5f\n", n, relative, 1.0 / (c + 1.0));
    CHECK(std::abs(relative * (c + 1.0) - 1.0) < 0.15);
  }
}

namespace {

// A logit from the move alone (so a prior can be checked from the edge's move):
// a quarter per step of (from x 7 + to x 3) mod 11.
float move_logit(const Move& m) {
  return 0.25f * static_cast<float>((m.from_square * 7 + m.to_square * 3 + m.to_timeline * 5) % 11);
}

class ByMove final : public Evaluator {
 public:
  void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
    for (std::size_t i = 0; i < batch.size(); ++i) {
      const MoveList& moves = batch[i].expansion->moves();
      out[i].logits.resize(moves.size());
      for (std::size_t m = 0; m < moves.size(); ++m) out[i].logits[m] = move_logit(moves[m]);
      out[i].wdl = wdl_of(0.0);
    }
  }
};

// Edge i's prior at temperature t: the softmax of the moves' logits (no submit).
std::vector<double> softmax_priors(const Search& search, NodeId id, double t) {
  const NodeView n = search.node(id);
  std::vector<double> z;
  double top = -1e300;
  for (std::size_t i = 0; i < n.edge_count; ++i) {
    z.push_back(static_cast<double>(move_logit(*search.edge(id, i).move)) / t);
    top = std::max(top, z.back());
  }
  double sum = 0;
  for (double& x : z) {
    x = std::exp(x - top);
    sum += x;
  }
  for (double& x : z) x /= sum;
  return z;
}

}  // namespace

TEST(mcts_i19_the_root_policy_temperature_flattens_the_root_only_before_the_noise) {
  // I19 / §8.4: "a root policy softmax temperature slightly above 1 flattens
  // the prior before the noise". At T = 1.25 the root's priors are the softmax
  // of logits / 1.25 and every other node's of the logits; with the noise on,
  // the noise is added to the tempered prior: P' - (1 - eps) P_T is the noise
  // share, non-negative, summing to eps.
  SearchParams p = fast();
  p.widening = false;
  p.root_policy_temperature = 1.25;
  ByMove ev;
  Search search(variant("Standard"), p);
  search.run(ev, Limits{200});
  const std::vector<double> want = softmax_priors(search, search.root(), 1.25);
  for (std::size_t i = 0; i < want.size(); ++i) {
    CHECK(std::abs(search.edge(search.root(), i).prior - want[i]) < 1e-12);
  }
  std::size_t below = 0;
  for (NodeId id = 0; id < search.node_count(); ++id) {
    const NodeView n = search.node(id);
    if (id == search.root() || !n.expanded || n.edge_count == 0 || n.submit_possible) continue;
    const std::vector<double> plain = softmax_priors(search, id, 1.0);
    for (std::size_t i = 0; i < plain.size(); ++i) CHECK(std::abs(search.edge(id, i).prior - plain[i]) < 1e-12);
    ++below;
  }
  CHECK(below > 0);
  // T = 1 is no temperature: the same search as the default's, bit for bit.
  SearchParams one = fast();
  one.root_policy_temperature = 1.0;
  Search a(variant("Standard"), one);
  Search b(variant("Standard"), fast());
  a.run(ev, Limits{60});
  b.run(ev, Limits{60});
  CHECK_EQ(a.digest(), b.digest());
  // With the noise: the tempered prior, then the noise.
  p.root_noise = true;
  Search noised(variant("Standard"), p);
  noised.run(ev, Limits{1});
  const std::vector<double> tempered = softmax_priors(noised, noised.root(), 1.25);
  double share = 0;
  for (std::size_t i = 0; i < tempered.size(); ++i) {
    const double x = noised.edge(noised.root(), i).prior - (1.0 - p.dirichlet_epsilon) * tempered[i];
    CHECK(x >= -1e-12);
    share += x;
  }
  CHECK(std::abs(share - p.dirichlet_epsilon) < 1e-9);
}

TEST(mcts_e1_the_noise_splits_its_concentration_over_the_open_edges_only) {
  // E1 / I19 (§8.4): the root noise's total concentration is split across the
  // edges that may be taken - an illegal submit, kept pruned (D8), is not one
  // of them. The root: a mid-action state whose submission is illegal (the
  // pseudo-legal test seam: the move made left a royal capturable) and that
  // still has a few moves; each child's alpha is checked as drawn, unshaped
  // and shaped.
  SearchParams find = fast();
  find.widening = false;
  find.legal_moves_only = false;
  std::optional<GameState> root;
  int root_moves = 0;
  for (std::uint64_t seed = 1; seed <= 12 && !root; ++seed) {
    for (int actions = 1; actions <= 5 && !root; ++actions) {
      const std::unique_ptr<Evaluator> random = make_evaluator(BuiltinEvaluator::Random, 3);
      Search search(played("Very Small - Open", RuleOptions{}, actions, seed), find);
      search.run(*random, Limits{300});
      for (NodeId id = 0; id < search.node_count() && !root; ++id) {
        const NodeView n = search.node(id);
        if (!n.expanded || n.terminal != Terminal::None || !n.submit_possible || n.submit_legal) continue;
        std::size_t open = 0;
        for (std::size_t i = 0; i < n.edge_count; ++i) open += search.edge(id, i).pruned ? 0u : 1u;
        if (open >= 2 && open <= 8) {
          root = *n.state;
          root_moves = n.moves_made;
        }
      }
    }
  }
  REQUIRE(root.has_value());
  REQUIRE(root_moves > 0);
  ByMove ev;
  for (const bool shaped : {false, true}) {
    SearchParams p = find;
    p.root_noise = true;
    p.dirichlet_shaping = shaped;
    Search search(*root, p, root_moves);
    search.run(ev, Limits{1});
    const NodeView r = search.node(search.root());
    std::size_t pruned = 0;
    for (std::size_t i = 0; i < r.edge_count; ++i) {
      const EdgeView e = search.edge(search.root(), i);
      if (e.pruned) {
        ++pruned;
        CHECK(e.submit);
      }
    }
    REQUIRE_EQ(pruned, std::size_t{1});
    const std::vector<RootChild> children = search.root_children();
    REQUIRE_EQ(children.size(), r.edge_count - 1);
    std::vector<double> priors;
    for (const RootChild& c : children) priors.push_back(c.prior_noise_free);
    const std::vector<double> want = dirichlet_alphas(priors, p);
    double total = 0;
    for (std::size_t i = 0; i < children.size(); ++i) {
      CHECK(std::abs(children[i].noise_alpha - want[i]) < 1e-12);
      total += children[i].noise_alpha;
    }
    CHECK(std::abs(total - p.dirichlet_concentration) < 1e-9);
    if (!shaped) {
      for (const RootChild& c : children) {
        CHECK(std::abs(c.noise_alpha - p.dirichlet_concentration / static_cast<double>(children.size())) < 1e-12);
      }
    }
  }
  // No noise drawn: no alpha.
  Search quiet(*root, find, root_moves);
  quiet.run(ev, Limits{1});
  for (const RootChild& c : quiet.root_children()) CHECK_EQ(c.noise_alpha, 0.0);
}

TEST(mcts_i15_the_root_side_table) {
  // I15 / I2 (engine ABI round 2c): each root child's prior before the noise,
  // its node's key, the variance of its backed-up values, and the steering
  // and forcing counts (none wired: 0), E3's factor (1 with E3 off).
  SearchParams p = fast();
  p.widening = false;
  p.root_noise = true;
  p.root_policy_temperature = 1.25;
  ByMove ev;
  Search search(variant("Standard"), p);
  search.run(ev, Limits{200});
  const std::vector<RootChild> children = search.root_children();
  const std::vector<double> tempered = softmax_priors(search, search.root(), 1.25);
  REQUIRE_EQ(children.size(), tempered.size());
  double free_sum = 0;
  double noise_share = 0;
  for (std::size_t i = 0; i < children.size(); ++i) {
    const RootChild& c = children[i];
    const EdgeView e = search.edge(search.root(), i);  // widening off: every edge a child, in order
    CHECK(std::abs(c.prior_noise_free - tempered[i]) < 1e-12);  // the tempered prior, before the noise
    const double x = c.prior - (1.0 - p.dirichlet_epsilon) * c.prior_noise_free;
    CHECK(x >= -1e-12);
    noise_share += x;
    free_sum += c.prior_noise_free;
    CHECK_EQ(c.child_key, c.child == kNoNode ? std::uint64_t{0} : search.node(c.child).key);
    if (e.weight > 0) {
      const double mean = e.value / e.weight;
      CHECK(std::abs(c.value_variance - std::max(0.0, e.value_sq / e.weight - mean * mean)) < 1e-15);
    } else {
      CHECK_EQ(c.value_variance, 0.0);
    }
    CHECK_EQ(c.boost, 0.0);
    CHECK_EQ(c.forced_visits, std::uint32_t{0});
    CHECK_EQ(c.steered_visits, std::uint32_t{0});
    CHECK_EQ(c.exploration_scale, 1.0);
  }
  CHECK(std::abs(free_sum - 1.0) < 1e-9);
  CHECK(std::abs(noise_share - p.dirichlet_epsilon) < 1e-9);
  // Without noise the two priors are one.
  SearchParams quiet = fast();
  Search plain(variant("Standard"), quiet);
  plain.run(ev, Limits{50});
  for (const RootChild& c : plain.root_children()) CHECK_EQ(c.prior_noise_free, c.prior);
  // A carried root keeps no side table: its prior is already noise-free.
  plain.advance(0);
  for (const RootChild& c : plain.root_children()) CHECK_EQ(c.prior_noise_free, c.prior);
  // E3 on: its factor on each evaluated child's exploration term, in [1, cap].
  SearchParams e3 = fast();
  e3.variance_bonus = true;
  class Spread final : public Evaluator {  // variance about 1: E3's factor above 1
   public:
    void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
      for (std::size_t i = 0; i < batch.size(); ++i) {
        out[i].logits.assign(batch[i].expansion->moves().size(), 0.0f);
        out[i].wdl = {1.0f, 0.0f, 1.0f};
        std::array<float, kValueBins> c{};
        c[0] = c[kValueBins - 1] = 0.5f;
        out[i].value = c;
      }
    }
  } spread;
  Search bonus(variant("Standard"), e3);
  bonus.run(spread, Limits{200});
  std::size_t scaled = 0;
  const NodeView broot = bonus.node(bonus.root());
  for (const RootChild& c : bonus.root_children()) {
    CHECK(c.exploration_scale >= 1.0 && c.exploration_scale <= e3.variance_bonus_cap);
    scaled += c.exploration_scale > 1.0 ? 1u : 0u;
    // Recomputed from this child's own node and edge: clamp(1 + beta (sigma /
    // sigma_ref - 1), 1, cap), sigma^2 the child's signal (weight w0) blended
    // with its edge's backed-up variance (weight n).
    if (c.child == kNoNode || !bonus.node(c.child).evaluated) {
      CHECK_EQ(c.exploration_scale, 1.0);
      continue;
    }
    for (std::size_t i = 0; i < broot.edge_count; ++i) {
      const EdgeView e = bonus.edge(bonus.root(), i);
      if (e.child != c.child) continue;
      double emp = 0;
      if (e.weight > 0) emp = std::max(0.0, e.value_sq / e.weight - (e.value / e.weight) * (e.value / e.weight));
      const double w0 = e3.variance_prior_weight;
      const double n = static_cast<double>(e.visits);
      const double var = (w0 * bonus.node(c.child).eval_variance + n * emp) / (w0 + n);
      const double f = std::clamp(1.0 + e3.variance_bonus_scale * (std::sqrt(var) / e3.variance_reference - 1.0), 1.0,
                                  e3.variance_bonus_cap);
      CHECK(std::abs(c.exploration_scale - f) < 1e-12);
    }
  }
  CHECK(scaled > 0);
  // Pruning renormalises both priors: a root whose fastest classification
  // leaves moves unknown, legal and illegal, every one verified - the illegal
  // ones removed.
  SearchParams v = fast();
  v.widening = false;
  v.root_noise = true;
  v.legality = LegalityOptions::budgeted(0, 0);
  v.verify_unknown = false;
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  Search verified(position_with_unknown_moves(), v);
  verified.run(*uniform, Limits{20});
  const std::size_t before = verified.root_children().size();
  for (std::size_t i = 0; i < verified.root_children().size();) {
    if (verified.verify(i) == MoveLegality::Legal) ++i;
  }
  REQUIRE(verified.root_children().size() < before);
  double prior = 0;
  double noise_free = 0;
  for (const RootChild& c : verified.root_children()) {
    prior += c.prior;
    noise_free += c.prior_noise_free;
  }
  CHECK(std::abs(prior - 1.0) < 1e-9);
  CHECK(std::abs(noise_free - 1.0) < 1e-9);
}

TEST(mcts_i15_root_cpuct_and_the_effort_label) {
  // I2's replica of the root's PUCT needs the root's effective cPUCT; D4's
  // effort label is the root's visits when its most visited child last
  // changed - replayed here one playout at a time.
  SearchParams p = fast();
  p.synchronous = true;
  p.widening = false;
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 11);
  Search search(variant("Standard - Two Timelines"), p);
  CHECK_EQ(search.root_best_since(), std::uint32_t{0});
  CHECK_EQ(search.root_cpuct(), p.cpuct);  // E2 off
  std::vector<std::uint32_t> visits;
  constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();
  std::size_t best = kNone;
  std::uint32_t since = 0;
  std::size_t changes = 0;
  for (int step = 0; step < 400; ++step) {
    search.run(*ev, Limits{1});
    const NodeView root = search.node(search.root());
    visits.resize(root.edge_count, 0);
    for (std::size_t i = 0; i < root.edge_count; ++i) {
      const std::uint32_t now = search.edge(search.root(), i).visits;
      if (now != visits[i]) {
        visits[i] = now;
        if (best == kNone || (i != best && now > visits[best])) {
          best = i;
          since = root.visits;
          ++changes;
        }
      }
    }
    CHECK_EQ(search.root_best_since(), since);
  }
  CHECK(changes > 1);
  CHECK(since > 1);
  // A re-root counts from the re-root.
  search.advance(0);
  bool visited = false;
  for (std::size_t i = 0; i < search.node(search.root()).edge_count; ++i) {
    visited = visited || search.edge(search.root(), i).visits > 0;
  }
  REQUIRE(visited);
  CHECK_EQ(search.root_best_since(), search.node(search.root()).visits);
  // E2 on: the root's scale applies.
  SearchParams e2 = fast();
  e2.variance_scaled_cpuct = true;
  Search scaled(variant("Standard"), e2);
  scaled.run(*ev, Limits{100});
  const double c = scaled.root_cpuct();
  CHECK(c >= e2.cpuct * e2.cpuct_scale_min && c <= e2.cpuct * e2.cpuct_scale_max);
  CHECK(c != e2.cpuct);
}

TEST(mcts_value_distribution_helpers) {
  for (const double v : {-1.0, -0.63, 0.0, 0.25, 0.999, 1.0}) {
    const ValueMoments m = value_moments(two_hot(v));
    CHECK(std::abs(m.mean - v) < 1e-6);
    CHECK(m.variance < 0.0005);
  }
  std::array<float, kValueBins> flat{};
  flat.fill(1.0f);
  const ValueMoments m = value_moments(flat);
  CHECK(std::abs(m.mean) < 1e-12);
  CHECK(m.variance > 0.3);
  flat[3] = -1.0f;
  CHECK_THROWS_AS(value_moments(flat), std::invalid_argument);
  CHECK_EQ(value_bin_centre(0), -1.0);
  CHECK_EQ(value_bin_centre(25), 0.0);
  CHECK_EQ(value_bin_centre(50), 1.0);
}

TEST(mcts_node_keys_see_origins_only_when_asked) {
  // Two states that differ only in a timeline's branch origin: one Zobrist key,
  // two keys under the lineage reading (spec issue 30).
  const GameState start = variant("Standard");
  GameState a = start;
  for (int i = 0; i < 2; ++i) a = list_legal_actions(a, 1, Detector::Hypercuboid).actions.front().result;
  // Find a branching action, and replay it into a multiverse without origins.
  const ActionList acts = list_legal_actions(a, 4096, Detector::Hypercuboid);
  const LegalAction* branching = nullptr;
  for (const LegalAction& x : acts.actions) {
    for (const Move& m : x.moves) {
      if (m.branching()) branching = &x;
    }
  }
  REQUIRE(branching != nullptr);
  const GameState b = branching->result;
  std::vector<std::string> fen;
  for (const TimelineRef& t : b.multiverse().timelines()) {
    int h = t->first_half_turn();
    for (const BoardRef& board : t->boards()) {
      fen.push_back(fen_board_string(*board, t->position(), h, b.multiverse().even()));
      ++h;
    }
  }
  const GameState read = game_from_fen(fen, b.multiverse().board_size(), Parity::Odd, b.rules(), b.to_move());
  REQUIRE(same_position(read, b));
  REQUIRE(!(read == b));  // 5DFEN keeps no origin
  CHECK_EQ(node_key(read, NodeKey::State), node_key(b, NodeKey::State));
  CHECK(node_key(read, NodeKey::StateAndOrigins) != node_key(b, NodeKey::StateAndOrigins));
}

TEST(mcts_parameters_are_validated) {
  SearchParams p = fast();
  p.cpuct = -1;
  CHECK_THROWS_AS(Search(variant("Standard"), p), std::invalid_argument);
  p = fast();
  p.split = TurnSplit::Flat;
  CHECK_THROWS_AS(Search(variant("Standard"), p, 1), std::invalid_argument);  // the flat form: from turn starts
  for (const double share : {0.0, 1.0, -0.5, std::nan("")}) {
    p = fast();
    p.leave_share = share;
    CHECK_THROWS_WITH(Search(variant("Standard"), p), std::invalid_argument, "leave_share");
  }
  for (const double cap : {0.5, std::numeric_limits<double>::infinity(), std::nan("")}) {
    p = fast();
    p.flat_k0_max = cap;
    CHECK_THROWS_WITH(Search(variant("Standard"), p), std::invalid_argument, "flat_k0_max");
  }
  // B11's pin and check are built (engine ABI round 3): a search's leaves may carry them.
  p = fast();
  p.expand.pin = p.expand.check = true;
  CHECK_NOTHROW(Search(variant("Standard"), p));
}

// ---- MCGS identity: a turn start is never a state during an action ------------------------

namespace {

// Steers a search down chosen lines: the `preferred` moves logit 8, every
// other move -8, submitting 8 where it is possible; values 0. `late` is one
// of the preferred moves. Mode 1 plays it EARLY: wherever it is on offer, the
// other choices (preferred moves and submitting) get 6.5, not 8. Mode 2 plays it
// LATE: before turn 2 it gets 6.5. A ratio of e^1.5: both lines are searched,
// the favoured one reached first.
class Steer final : public Evaluator {
 public:
  Steer(std::vector<std::string> preferred, std::string late, int mode)
      : preferred_(std::move(preferred)), late_(std::move(late)), mode_(mode) {}
  void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
    for (std::size_t i = 0; i < batch.size(); ++i) {
      const GameState& s = *batch[i].state;
      const MoveList& moves = batch[i].expansion->moves();
      std::vector<std::string> text;
      bool late_on_offer = false;
      for (const Move& m : moves) {
        text.push_back(to_string(m, s.multiverse().even()));
        late_on_offer = late_on_offer || text.back() == late_;
      }
      const float other = mode_ == 1 && late_on_offer ? 6.5f : 8.0f;
      out[i].logits.resize(moves.size());
      for (std::size_t m = 0; m < moves.size(); ++m) {
        float logit = -8.0f;
        if (text[m] == late_) {
          logit = mode_ == 2 && turn_of(s.present()) < 2 ? 6.5f : 8.0f;
        } else if (std::find(preferred_.begin(), preferred_.end(), text[m]) != preferred_.end()) {
          logit = other;
        }
        out[i].logits[m] = logit;
      }
      out[i].submit_logit = batch[i].expansion->submit_possible() ? other : std::nanf("");
      out[i].wdl = wdl_of(0.0);
      out[i].value = two_hot(0.0);
    }
  }

 private:
  std::vector<std::string> preferred_;
  std::string late_;
  int mode_;
};

struct Meeting {
  GameState root;
  GameState at_turn_start;   // line A: White's turn start
  GameState during_action;   // line B: the same GameState, White's action in progress
  std::vector<Move> line_b;  // B's moves from the root (each followed by a submit but the last)
};

// Timeline 0 at T1 (White's: mandatory) and White's timeline +1 at T2 (ahead of
// the present: optional). Line A plays both of White's boards in one action
// (+1 first, so that it is a line under either Q4 reading) and submits, then
// Black plays 0 and submits: White's turn start. Line B plays 0 and submits,
// Black plays 0 and submits, then White plays +1 - the first move of an action
// whose 0 board is still to play. The lines meet in one GameState (the same
// boards, player and present); only whether an action is in progress tells
// them apart.
Meeting meeting(const char* zero, const char* plus_one, const RuleOptions& rules) {
  const GameState root = game({zero, plus_one}, BoardSize{4, 4}, rules, Colour::White);
  GameState a = root;
  t5d_test::play(a, "(+1T2)Ka1(+1T2)b1");
  t5d_test::play(a, "(0T1)Ka1(0T1)a2");
  a.submit();
  t5d_test::play(a, "(0T1)Kd4(0T1)d3");
  a.submit();
  GameState b = root;
  std::vector<Move> line_b;
  line_b.push_back(t5d_test::play(b, "(0T1)Ka1(0T1)a2"));
  b.submit();
  line_b.push_back(t5d_test::play(b, "(0T1)Kd4(0T1)d3"));
  b.submit();
  line_b.push_back(t5d_test::play(b, "(+1T2)Ka1(+1T2)b1"));
  return Meeting{root, std::move(a), std::move(b), std::move(line_b)};
}

const std::vector<std::string> kMeetingLines = {"(0T1)Ka1(0T1)a2", "(0T1)Kd4(0T1)d3", "(+1T2)Ka1(+1T2)b1"};
const char* const kLate = "(+1T2)Ka1(+1T2)b1";

// The nodes holding `s`: the lowest id as a turn start and during an action
// (kNoNode: none), and how many of each.
struct Holders {
  NodeId start = kNoNode;
  NodeId mid = kNoNode;
  std::size_t starts = 0;
  std::size_t mids = 0;
};

Holders holders(const Search& search, const GameState& s) {
  Holders h;
  for (NodeId id = 0; id < search.node_count(); ++id) {
    const NodeView n = search.node(id);
    if (!(*n.state == s)) continue;
    if (n.turn_start) {
      if (h.starts++ == 0) h.start = id;
    } else {
      if (h.mids++ == 0) h.mid = id;
    }
  }
  return h;
}

}  // namespace

TEST(mcts_graph_keeps_a_turn_start_apart_from_the_same_state_during_an_action) {
  // The review's repro: with I11's cap by boards set at the meeting state's
  // board count, line A's turn start is capped (a terminal) while line B's
  // state - the same GameState, an action in progress - is no turn start and
  // can be neither capped nor ended (C5). Merged into one node, MCGS made the
  // mid-action state terminal, and match play's choose() threw there. Each
  // line reached first in turn (the merged node took the first one's kind).
  for (const bool after_shift : {true, false}) {
    RuleOptions rules;
    rules.moves_after_shift = after_shift;
    const Meeting m = meeting("[3k/4/4/K3:0:1:w]", "[3k/4/4/K3:+1:2:w]", rules);
    REQUIRE(m.at_turn_start == m.during_action);
    REQUIRE(!m.during_action.obligations_met());
    REQUIRE_EQ(node_key(m.at_turn_start, NodeKey::StateAndOrigins),
               node_key(m.during_action, NodeKey::StateAndOrigins));
    const int cap = static_cast<int>(m.at_turn_start.multiverse().board_count());
    for (const bool graph : {false, true}) {
      for (const int order : {1, 2}) {
        SearchParams p = fast();
        p.graph = graph;
        p.legality = LegalityOptions::exact();
        p.turn_cap.boards = cap;
        Search search(m.root, p);
        Steer steer(kMeetingLines, kLate, order);
        search.run(steer, Limits{1500});
        CHECK_NOTHROW(search.check_invariants());  // submit edges into turn starts only, moves into actions
        const Holders h = holders(search, m.at_turn_start);
        REQUIRE(h.start != kNoNode);
        REQUIRE(h.mid != kNoNode);
        CHECK_EQ(order == 1, h.start < h.mid);  // the line reached first
        if (graph) {
          CHECK_EQ(h.starts, std::size_t{1});
          CHECK_EQ(h.mids, std::size_t{1});
        }
        for (NodeId id = 0; id < search.node_count(); ++id) {
          const NodeView n = search.node(id);
          if (!(*n.state == m.at_turn_start)) continue;
          CHECK(n.terminal == (n.turn_start ? Terminal::TurnCap : Terminal::None));
          CHECK(!n.dead_end);  // during the action White can still play 0 and submit
        }
        if (graph) {
          // Match play down line B, line A's turn start in the graph.
          const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
          search.advance_moves(std::span<const Move>(&m.line_b[0], 1));
          search.run(*ev, Limits{50});
          search.advance_moves({});
          search.run(*ev, Limits{50});
          search.advance_moves(std::span<const Move>(&m.line_b[1], 1));
          search.run(*ev, Limits{50});
          search.advance_moves({});
          search.run(*ev, Limits{50});
          search.advance_moves(std::span<const Move>(&m.line_b[2], 1));
          CHECK(search.root_state() == m.during_action);
          CHECK(!search.root_turn_start());
          CHECK(!search.root_terminal());
          search.run(*ev, Limits{100});
          CHECK_NOTHROW((void)search.choose());
          CHECK_NOTHROW(search.check_invariants());
        }
      }
    }
  }
}

TEST(mcts_graph_never_prunes_a_mating_submission_for_a_dead_end_elsewhere) {
  // The review's second repro: a black knight on timeline 0 (d1) attacks +1's
  // b1. Line A's meeting state is White's turn start with every White action
  // leaving the king on +1 capturable: checkmate. Line B's - the same GameState
  // - is a state during White's action from which no legal completion exists:
  // a dead end, pruned. Merged, MCGS pruned Black's mating submission as a dead
  // end, or scored the dead end as checkmate.
  for (const bool after_shift : {true, false}) {
    RuleOptions rules;
    rules.moves_after_shift = after_shift;
    const Meeting m = meeting("[3k/4/4/K2n:0:1:w]", "[3k/4/4/K3:+1:2:w]", rules);
    REQUIRE(m.at_turn_start == m.during_action);
    REQUIRE(verdict_of(m.at_turn_start) == Outcome::Checkmate);
    REQUIRE(can_finish_legally(m.during_action) == std::optional<bool>(false));
    // Black's state with the mating submission to make (line A).
    GameState black_mid = m.root;
    t5d_test::play(black_mid, "(+1T2)Ka1(+1T2)b1");
    t5d_test::play(black_mid, "(0T1)Ka1(0T1)a2");
    black_mid.submit();
    t5d_test::play(black_mid, "(0T1)Kd4(0T1)d3");
    REQUIRE(black_mid.submission_status() == SubmitStatus::Safe);
    for (const bool graph : {false, true}) {
      for (const int order : {1, 2}) {
        SearchParams p = fast();
        p.graph = graph;
        p.proof_channel = true;
        p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
        p.legal_moves_only = false;  // the pseudo-legal seam: B's move is offered, its child a dead end
        Search search(m.root, p);
        Steer steer(kMeetingLines, kLate, order);
        search.run(steer, Limits{1500});
        CHECK_NOTHROW(search.check_invariants());
        const Holders h = holders(search, m.at_turn_start);
        REQUIRE(h.start != kNoNode);
        REQUIRE(h.mid != kNoNode);
        CHECK_EQ(order == 1, h.start < h.mid);
        std::size_t mating_submits = 0;
        for (NodeId id = 0; id < search.node_count(); ++id) {
          const NodeView n = search.node(id);
          if (*n.state == m.at_turn_start) {
            CHECK(n.terminal == (n.turn_start ? Terminal::Checkmate : Terminal::None));
            CHECK_EQ(n.dead_end, !n.turn_start);
          }
          if (*n.state == black_mid && !n.turn_start && n.expanded) {
            for (std::size_t i = 0; i < n.edge_count; ++i) {
              const EdgeView e = search.edge(id, i);
              if (!e.submit) continue;
              ++mating_submits;
              CHECK(!e.pruned);
              if (e.child != kNoNode) {
                CHECK(search.node(e.child).terminal == Terminal::Checkmate);
                CHECK_EQ(n.lo, 1);  // Black's view: a proven win
              }
            }
          }
        }
        CHECK(mating_submits >= 1);
      }
    }
  }
}

// ---- A6: the moves made in the action, in a node's and an evaluation's identity -----------

namespace {

// Prefers the given moves (logit 8, every other move -8) and submitting (8),
// and values a leaf by the moves made in its action alone (register A6: the
// network sees the count) - so an evaluation served for another count than
// the leaf's shows. It records what it is asked, batch by batch.
class CountAware final : public Evaluator {
 public:
  explicit CountAware(std::vector<std::string> preferred) : preferred_(std::move(preferred)) {}
  static double value_of(int moves_made) { return -0.6 + 0.3 * std::min(moves_made, 4); }
  void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
    batches.emplace_back();
    for (std::size_t i = 0; i < batch.size(); ++i) {
      const EvalRequest& r = batch[i];
      if (r.moves_made != r.expansion->moves_made()) ++disagreements;
      batches.back().push_back(Asked{*r.state, r.moves_made});
      const MoveList& moves = r.expansion->moves();
      out[i].logits.resize(moves.size());
      for (std::size_t m = 0; m < moves.size(); ++m) {
        const std::string text = to_string(moves[m], r.state->multiverse().even());
        const bool preferred = std::find(preferred_.begin(), preferred_.end(), text) != preferred_.end();
        out[i].logits[m] = preferred ? 8.0f : -8.0f;
      }
      out[i].submit_logit = r.expansion->submit_possible() ? 8.0f : std::nanf("");
      out[i].wdl = wdl_of(value_of(r.moves_made));
      out[i].value = two_hot(value_of(r.moves_made));
    }
  }
  struct Asked {
    GameState state;
    int moves_made = 0;
  };
  std::vector<std::vector<Asked>> batches;
  int disagreements = 0;

 private:
  std::vector<std::string> preferred_;
};

// Every expanded node's evaluation is its own count's (CountAware).
void check_own_evaluations(const Search& search) {
  for (NodeId id = 0; id < search.node_count(); ++id) {
    const NodeView n = search.node(id);
    if (!n.expanded) continue;
    if (std::abs(n.eval_mean - CountAware::value_of(n.moves_made)) >= 1e-6) {
      std::fprintf(stderr, "  node %u: %d moves made, evaluated %.6f\n", static_cast<unsigned>(id), n.moves_made,
                   n.eval_mean);
      CHECK(false);
    }
  }
}

// The nodes holding `s`, by their moves made.
std::map<int, std::vector<NodeId>> holders_by_count(const Search& search, const GameState& s) {
  std::map<int, std::vector<NodeId>> out;
  for (NodeId id = 0; id < search.node_count(); ++id) {
    const NodeView n = search.node(id);
    if (*n.state == s) out[n.moves_made].push_back(id);
  }
  return out;
}

std::size_t parents_of(const Search& search, NodeId child) {
  std::size_t parents = 0;
  for (NodeId id = 0; id < search.node_count(); ++id) {
    for (std::size_t i = 0; i < search.node(id).edge_count; ++i) parents += search.edge(id, i).child == child ? 1u : 0u;
  }
  return parents;
}

// White's 0 at T1 (mandatory), and +1 and -1 at T2 (White's and Black's first
// timelines, both active): line C plays 0, submits, Black plays 0 and submits,
// then White plays +1 and -1 - two moves into an action whose 0 is still owed;
// line D plays +1 and 0, submits, Black plays 0 and submits, then White plays
// -1 - one move. The same boards, the same player, the same present: one
// GameState, with 2 and 1 moves made in its action (the plan review's example
// of A6's count across turns).
struct Counted {
  GameState root;
  GameState two;   // line C's state
  GameState one;   // line D's
};

Counted counted(const RuleOptions& rules) {
  const GameState root =
      game({"[3k/4/4/K3:0:1:w]", "[3k/4/4/K3:+1:2:w]", "[3k/4/4/K3:-1:2:w]"}, BoardSize{4, 4}, rules, Colour::White);
  GameState c = root;
  t5d_test::play(c, "(0T1)Ka1(0T1)a2");
  c.submit();
  t5d_test::play(c, "(0T1)Kd4(0T1)d3");
  c.submit();
  t5d_test::play(c, "(+1T2)Ka1(+1T2)b1");
  t5d_test::play(c, "(-1T2)Ka1(-1T2)b1");
  GameState d = root;
  t5d_test::play(d, "(+1T2)Ka1(+1T2)b1");
  t5d_test::play(d, "(0T1)Ka1(0T1)a2");
  d.submit();
  t5d_test::play(d, "(0T1)Kd4(0T1)d3");
  d.submit();
  t5d_test::play(d, "(-1T2)Ka1(-1T2)b1");
  return Counted{root, std::move(c), std::move(d)};
}

const std::vector<std::string> kCountedLines = {"(0T1)Ka1(0T1)a2", "(0T1)Kd4(0T1)d3", "(+1T2)Ka1(+1T2)b1",
                                                "(-1T2)Ka1(-1T2)b1"};

}  // namespace

TEST(mcts_the_evaluation_cache_keeps_a_turn_start_apart_from_the_same_state_during_an_action) {
  // EQ-06 under A6 (§15.2: "same state + epoch -> same evaluation"): the
  // network sees the moves made in the action, so line A's turn start (none
  // made) and line B's state during White's action (one made) - one GameState
  // - are two inputs: two evaluations, two cache entries, each its own. Keyed
  // by the state and the epoch alone, the cache served one line's evaluation
  // for the other.
  for (const bool after_shift : {true, false}) {
    RuleOptions rules;
    rules.moves_after_shift = after_shift;
    const Meeting m = meeting("[3k/4/4/K3:0:1:w]", "[3k/4/4/K3:+1:2:w]", rules);
    REQUIRE(m.at_turn_start == m.during_action);
    for (const bool graph : {false, true}) {
      SearchParams p = fast();
      p.graph = graph;
      p.legality = LegalityOptions::exact();
      Search search(m.root, p);
      CountAware ev(kMeetingLines);
      search.run(ev, Limits{1500});
      CHECK_NOTHROW(search.check_invariants());
      CHECK_EQ(ev.disagreements, 0);  // each request's count is its expansion's
      check_own_evaluations(search);
      const Holders h = holders(search, m.at_turn_start);
      REQUIRE(h.start != kNoNode);
      REQUIRE(h.mid != kNoNode);
      CHECK_EQ(search.node(h.start).moves_made, 0);
      CHECK_EQ(search.node(h.mid).moves_made, 1);
      const EvalCache* cache = search.cache();
      REQUIRE(cache != nullptr);
      const std::uint64_t key = search.node(h.start).key;
      const Evaluation* a = cache->find(key, 0, 0, m.at_turn_start, candidates_of(m.at_turn_start, p, 0), true);
      const Evaluation* b = cache->find(key, 1, 0, m.during_action, candidates_of(m.during_action, p, 1), true);
      REQUIRE(a != nullptr);
      REQUIRE(b != nullptr);
      CHECK(std::abs(wdl_value(a->wdl).q - CountAware::value_of(0)) < 1e-6);
      CHECK(std::abs(wdl_value(b->wdl).q - CountAware::value_of(1)) < 1e-6);
      // The evaluator was asked for both inputs.
      std::set<int> asked;
      for (const std::vector<CountAware::Asked>& batch : ev.batches) {
        for (const CountAware::Asked& q : batch) {
          if (q.state == m.at_turn_start) asked.insert(q.moves_made);
        }
      }
      CHECK((asked == std::set<int>{0, 1}));
    }
  }
}

TEST(mcts_graph_keeps_equal_states_with_different_move_counts_apart) {
  // A6's count across turns (the plan review's example; build-log spec issue
  // 302): one GameState during White's action with 2 moves made (line C) and
  // with 1 (line D) - and as a turn start (line E). The network tells them
  // apart, so MCGS keeps them apart - its identity is the state with the moves
  // made in its action - while every ordering of one action's moves from one
  // turn start still merges (line C's +1 then -1, and -1 then +1, reach one
  // node).
  for (const bool after_shift : {true, false}) {
    RuleOptions rules;
    rules.moves_after_shift = after_shift;
    const Counted c = counted(rules);
    REQUIRE(c.two == c.one);
    REQUIRE(!c.two.obligations_met());  // White's 0 still owed: an action in progress
    REQUIRE_EQ(node_key(c.two, NodeKey::StateAndOrigins), node_key(c.one, NodeKey::StateAndOrigins));
    for (const bool graph : {false, true}) {
      SearchParams p = fast();
      p.graph = graph;
      p.legality = LegalityOptions::exact();
      Search search(c.root, p);
      CountAware ev(kCountedLines);
      search.run(ev, Limits{3000});
      CHECK_NOTHROW(search.check_invariants());
      CHECK_EQ(ev.disagreements, 0);
      check_own_evaluations(search);
      // The counts met: 2 (line C), 1 (line D), and 0 - line E, White's first
      // action playing all three boards: after Black's reply, White's turn start
      // holds the same boards (a turn start, as in the meeting tests).
      const std::map<int, std::vector<NodeId>> by_count = holders_by_count(search, c.two);
      std::set<int> counts;
      for (const auto& [count, ids] : by_count) counts.insert(count);
      CHECK((counts == std::set<int>{0, 1, 2}));
      REQUIRE_EQ(by_count.count(1), std::size_t{1});
      REQUIRE_EQ(by_count.count(2), std::size_t{1});
      if (graph) {
        for (const auto& [count, ids] : by_count) CHECK_EQ(ids.size(), std::size_t{1});  // one node per count
        CHECK(by_count.at(1).front() != by_count.at(2).front());
        // Line C's two orders of +1 and -1: one node, two parents.
        CHECK(parents_of(search, by_count.at(2).front()) >= 2);
        CHECK(search.stats().transposition_hits > 0);
      }
      const EvalCache* cache = search.cache();
      REQUIRE(cache != nullptr);
      const std::uint64_t key = search.node(by_count.at(1).front()).key;
      const Evaluation* one = cache->find(key, 1, 0, c.one, candidates_of(c.one, p, 1), true);
      const Evaluation* two = cache->find(key, 2, 0, c.two, candidates_of(c.two, p, 2), true);
      REQUIRE(one != nullptr);
      REQUIRE(two != nullptr);
      CHECK(std::abs(wdl_value(one->wdl).q - CountAware::value_of(1)) < 1e-6);
      CHECK(std::abs(wdl_value(two->wdl).q - CountAware::value_of(2)) < 1e-6);
    }
  }
}

TEST(mcts_a_batch_asks_once_per_state_and_count) {
  // The batch's de-duplication matches the whole network input (A6): in a tree
  // (no merging) the meeting state is held by several nodes - line A's turn
  // start by two orders of White's first action, line B's mid-action state -
  // and a batch asks once per (state, moves made): never twice for one, never
  // once for both counts.
  const Meeting m = meeting("[3k/4/4/K3:0:1:w]", "[3k/4/4/K3:+1:2:w]", RuleOptions{});
  SearchParams p = fast();
  p.graph = false;
  p.legality = LegalityOptions::exact();
  p.batch_size = 32;
  Search search(m.root, p);
  CountAware ev(kMeetingLines);
  search.run(ev, Limits{3000});
  CHECK_NOTHROW(search.check_invariants());
  check_own_evaluations(search);
  std::size_t both_counts = 0;
  for (const std::vector<CountAware::Asked>& batch : ev.batches) {
    std::set<int> meeting_counts;
    for (std::size_t i = 0; i < batch.size(); ++i) {
      for (std::size_t j = i + 1; j < batch.size(); ++j) {
        CHECK(!(batch[i].moves_made == batch[j].moves_made && batch[i].state == batch[j].state));
      }
      if (batch[i].state == m.at_turn_start) meeting_counts.insert(batch[i].moves_made);
    }
    if (meeting_counts.size() == 2) ++both_counts;
  }
  CHECK(search.stats().batch_duplicates > 0);  // equal inputs did share a request
  CHECK(both_counts > 0);                      // equal states with two counts did not
  std::fprintf(stderr, "  %zu batches, %llu duplicates shared, %zu batches asking for both counts\n",
               ev.batches.size(), static_cast<unsigned long long>(search.stats().batch_duplicates), both_counts);
}

TEST(mcts_every_node_counts_the_moves_made_since_its_turn_start) {
  // §15.4's turn structure with A6's count, read from outside the search: from
  // the root's count, 0 below every submit edge (or whole turn), the parent's
  // + 1 below every move - in a tree and in a graph (where every parent agrees),
  // from a turn start and from a root during an action; every request the
  // evaluator gets carries its node's count.
  GameState mid = two_timelines_after(2);
  t5d_test::play(mid, t5d_test::texts(mid).front());
  for (const TurnSplit split : {TurnSplit::BoardMove, TurnSplit::Flat}) {
    for (const bool graph : {false, true}) {
      for (const bool from_mid : {false, true}) {
        if (split == TurnSplit::Flat && from_mid) continue;  // the flat form: from turn starts only
        SearchParams p = fast();
        p.split = split;
        p.graph = graph;
        const GameState root = from_mid ? mid : two_timelines_after(2);
        Search search(root, p, from_mid ? 1 : 0);
        CHECK_EQ(search.root_moves_made(), from_mid ? 1 : 0);
        CountAware ev({});
        search.run(ev, Limits{300});
        CHECK_NOTHROW(search.check_invariants());
        CHECK_EQ(ev.disagreements, 0);
        check_own_evaluations(search);
        std::size_t checked = 0;
        std::size_t above_one = 0;
        for (NodeId id = 0; id < search.node_count(); ++id) {
          const NodeView n = search.node(id);
          CHECK_EQ(n.turn_start, n.moves_made == 0);
          for (std::size_t i = 0; i < n.edge_count; ++i) {
            const EdgeView e = search.edge(id, i);
            if (e.child == kNoNode) continue;
            const int want = split == TurnSplit::Flat || e.submit ? 0 : n.moves_made + 1;
            CHECK_EQ(search.node(e.child).moves_made, want);
            ++checked;
            above_one += want > 1 ? 1u : 0u;
          }
        }
        CHECK(checked > 20);
        if (split == TurnSplit::BoardMove) CHECK(above_one > 0);
      }
    }
  }
}

TEST(mcts_a_root_with_no_move_made_must_be_a_turn_start) {
  // A root's count is the caller's: 0 - a turn start - where the obligations are
  // met is refused (every turn starts with a board owed, T5), and so is a count
  // below 0 or, under the flat form, above 0; a state's count is not guessed.
  GameState s = variant("Standard");
  t5d_test::play(s, "(0T1)Pe2(0T1)e3");
  REQUIRE(s.obligations_met());
  CHECK_THROWS_WITH(Search(s, fast(), 0), std::invalid_argument, "T5");
  CHECK_THROWS_AS(Search(s, fast(), -1), std::invalid_argument);
  CHECK_NOTHROW(Search(s, fast(), 1));
  SearchParams whole = fast();
  whole.split = TurnSplit::Flat;
  CHECK_THROWS_AS(Search(variant("Standard"), whole, 1), std::invalid_argument);
  // advance_to keeps the rule.
  Search search(variant("Standard"), fast());
  CHECK_THROWS_AS(search.advance_to(s, 0), std::invalid_argument);
  search.advance_to(s, 1);
  CHECK_EQ(search.root_moves_made(), 1);
  CHECK(!search.root_turn_start());
}

TEST(mcts_graph_dead_ends_have_no_legal_completion) {
  // The review's third repro (a fast legality budget, so moves stay unknown
  // until verified): every node marked a dead end truly has no legal
  // completion, and no move pruned for a dead-end child is legal.
  const GameState s = game({"[n3/n3/K3/3k:0:1:w]", "[B3/3k/K3/4:+1:2:w]"}, BoardSize{4, 4});
  for (const bool graph : {false, true}) {
    for (const BuiltinEvaluator kind : {BuiltinEvaluator::Uniform, BuiltinEvaluator::Random}) {
      SearchParams p = fast();
      p.graph = graph;
      p.proof_channel = true;
      p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
      p.legality = LegalityOptions::budgeted(0, 0);
      p.verify_legality = LegalityOptions::budgeted(0, 0);
      const std::unique_ptr<Evaluator> ev = make_evaluator(kind, 3);
      Search search(s, p);
      search.run(*ev, Limits{3000});
      CHECK_NOTHROW(search.check_invariants());
      std::size_t checked = 0;
      for (NodeId id = 0; id < search.node_count(); ++id) {
        const NodeView n = search.node(id);
        if (n.dead_end) {
          const t5d_test::Reference ref = t5d_test::reference_actions(*n.state, 200000);
          if (!ref.overflow) {
            ++checked;
            CHECK(ref.successors.empty());
          }
        }
        for (std::size_t i = 0; i < n.edge_count; ++i) {
          const EdgeView e = search.edge(id, i);
          if (e.submit || !e.pruned || e.child == kNoNode || !search.node(e.child).dead_end) continue;
          std::vector<MoveLegality> leg;
          classify_moves(*n.state, std::span<const Move>(e.move, 1), leg, LegalityOptions::exact());
          CHECK(leg[0] == MoveLegality::Illegal);
        }
      }
      CHECK(checked > 0);
    }
  }
}

TEST(mcts_graph_invariants_hold_in_random_searches) {
  // Random two-board positions (intra-turn transpositions everywhere), random
  // evaluators, both Q4 readings, MCGS on: check_invariants holds every edge
  // into the right kind of node (a submit edge into a turn start, a move into a
  // state during an action) and no game end during an action; and no node
  // marked a dead end has a legal completion.
  std::size_t searches = 0;
  std::size_t checked = 0;
  std::size_t transpositions = 0;
  for (const bool after_shift : {true, false}) {
    RuleOptions rules;
    rules.moves_after_shift = after_shift;
    const std::vector<GameState> positions = two_board_positions(rules, 6, after_shift ? 71 : 73);
    for (std::size_t i = 0; i < positions.size(); ++i) {
      for (const bool seam : {false, true}) {
        SearchParams p = fast();
        p.graph = true;
        p.proof_channel = true;
        p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
        p.legal_moves_only = !seam;
        p.legality = i % 2 == 0 ? LegalityOptions::budgeted(0, 0) : LegalityOptions::exact();
        p.turn_cap.boards = static_cast<int>(positions[i].multiverse().board_count()) + 3;
        const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 100 + i);
        Search search(positions[i], p);
        search.run(*ev, Limits{400});
        CHECK_NOTHROW(search.check_invariants());
        ++searches;
        transpositions += search.stats().transposition_hits;
        for (NodeId id = 0; id < search.node_count(); ++id) {
          const NodeView n = search.node(id);
          if (!n.dead_end) continue;
          const t5d_test::Reference ref = t5d_test::reference_actions(*n.state, 200000);
          if (ref.overflow) continue;
          ++checked;
          CHECK(ref.successors.empty());
        }
      }
    }
  }
  CHECK(searches >= 20);
  CHECK(checked > 0);
  CHECK(transpositions > 0);
}

TEST(mcts_flat_form_no_node_with_turns_still_to_generate_is_proven_lost) {
  // §15.4's turn structure under D2's flat form (spec issue 170; the gate
  // lane's done-means audit, 2026-10-24): a node whose turns are not all known
  // - its generator stopped by its budget, or not yet exhausted - is never
  // proven lost, at every node of random flat searches (tree and graph, the
  // in-tree solver on - test-only, H41 - with generator budgets from a few
  // dozen nodes to the default, the fallback listing on and off), on random
  // two-board positions under both Q4 readings and on the constructed forced
  // loss, mate in one and forced draw. The converse is exercised too: nodes
  // whose turns are all known are proven lost. mcts_flat_a_stopped_generator_
  // is_never_proven_lost checks the root of one search; this checks every node.
  std::size_t searches = 0;
  std::size_t open_nodes = 0;
  std::size_t proven_lost = 0;
  std::uint64_t stopped = 0;
  for (const bool after_shift : {true, false}) {
    RuleOptions rules;
    rules.moves_after_shift = after_shift;
    std::vector<GameState> positions = two_board_positions(rules, 5, after_shift ? 171 : 173);
    if (after_shift) {  // the constructed positions are set up under the default rules (R8)
      positions.push_back(forced_loss());
      positions.push_back(mate_in_one());
      positions.push_back(forced_draw());
    }
    for (std::size_t i = 0; i < positions.size(); ++i) {
      for (const bool graph : {false, true}) {
        for (const std::uint64_t budget : {std::uint64_t{48}, std::uint64_t{400}, SearchParams{}.generator_nodes}) {
          SearchParams p = fast();
          p.split = TurnSplit::Flat;
          p.graph = graph;
          p.proof_channel = true;       // the in-tree solver under test (off by rule, H41)
          p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
          p.generator_nodes = budget;
          if (i % 2 == 1) p.flat_fallback = 0;  // the generator alone
          p.turn_cap.boards = static_cast<int>(positions[i].multiverse().board_count()) + 3;
          const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 300 + i);
          Search search(positions[i], p);
          search.run(*ev, Limits{300});
          CHECK_NOTHROW(search.check_invariants());
          ++searches;
          stopped += search.stats().stopped_generators;
          for (NodeId id = 0; id < search.node_count(); ++id) {
            const NodeView n = search.node(id);
            if (!n.expanded || n.terminal != Terminal::None) continue;
            if (!n.children_complete) {
              ++open_nodes;
              CHECK(n.hi > -1);
            } else if (n.hi == -1) {
              ++proven_lost;
            }
          }
        }
      }
    }
  }
  std::printf("  flat searches: %zu, nodes with turns still to generate: %zu, proven lost: %zu, generators stopped: %llu\n",
              searches, open_nodes, proven_lost, static_cast<unsigned long long>(stopped));
  // What the searches met when written (deterministic): 78 searches, 100 nodes
  // with turns still to generate, 42 generators stopped, 6 nodes proven lost;
  // the floors about a third of that.
  CHECK(searches >= 60);
  CHECK(open_nodes > 30);
  CHECK(stopped > 12);
  CHECK(proven_lost > 1);
}

TEST(mcts_tree_form_dead_ends_have_no_legal_completion_in_random_searches) {
  // mcts_graph_invariants_hold_in_random_searches for D2's tree form, in a
  // tree and under MCGS (§8.5, C11: only evaluated nodes are graph nodes -
  // the 2026-11-15 review settling issue 301): random two-board positions
  // under both Q4 readings, the
  // pseudo-legal seam on and off, the interaction gates as built and none, the
  // solver on (test-only, H41) - check_invariants holds, and no node marked a
  // dead end has a legal completion (the brute-force reference). The tree
  // form's own dead-end test checks the structure, not against the reference
  // (the gate lane's done-means audit, 2026-10-24).
  for (const bool graph : {false, true}) {
    std::size_t searches = 0;
    std::size_t checked = 0;
    std::size_t inherited = 0;
    for (const bool after_shift : {true, false}) {
      RuleOptions rules;
      rules.moves_after_shift = after_shift;
      const std::vector<GameState> positions = two_board_positions(rules, 6, after_shift ? 271 : 273);
      for (std::size_t i = 0; i < positions.size(); ++i) {
        for (const bool seam : {false, true}) {
          SearchParams p = fast();
          p.split = TurnSplit::Tree;
          p.graph = graph;
          if (i % 3 == 2) p.tree_gates = 0;  // inheritance throughout the turn
          p.proof_channel = true;
          p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
          p.legal_moves_only = !seam;
          p.legality = i % 2 == 0 ? LegalityOptions::budgeted(0, 0) : LegalityOptions::exact();
          p.turn_cap.boards = static_cast<int>(positions[i].multiverse().board_count()) + 3;
          const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 200 + i);
          Search search(positions[i], p);
          search.run(*ev, Limits{400});
          CHECK_NOTHROW(search.check_invariants());
          ++searches;
          for (NodeId id = 0; id < search.node_count(); ++id) {
            const NodeView n = search.node(id);
            inherited += n.inherited ? 1 : 0;
            if (!n.dead_end) continue;
            const t5d_test::Reference ref = t5d_test::reference_actions(*n.state, 200000);
            if (ref.overflow) continue;
            ++checked;
            CHECK(ref.successors.empty());
          }
        }
      }
    }
    std::printf("  tree-form searches, %s: %zu, dead ends checked: %zu, inherited nodes: %zu\n",
                graph ? "graph" : "tree", searches, checked, inherited);
    // What the searches met when written (deterministic): in a tree 24
    // searches, 1,451 dead ends checked against the reference, 312 inherited
    // nodes; in a graph 24, 1,442 and 292; the floors about a third of that,
    // for each arm.
    CHECK(searches >= 20);
    CHECK(checked > 400);
    CHECK(inherited > 100);
  }
}

// ---- What the mutation runs found unchecked (review C) ------------------------------------

namespace {

// Values by colour: `white` from White's view at every leaf - so +white from
// the acting player's view at White's nodes and -white at Black's - and
// uniform logits.
class ByColour final : public Evaluator {
 public:
  explicit ByColour(double white) : white_(white) {}
  void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
    for (std::size_t i = 0; i < batch.size(); ++i) {
      out[i].logits.assign(batch[i].expansion->moves().size(), 0.0f);
      const bool white = batch[i].expansion->acting_player() == Colour::White;
      out[i].wdl = wdl_of(white ? white_ : -white_);
      out[i].value = two_hot(white ? white_ : -white_);
    }
  }

 private:
  double white_;
};

// Uniform logits and one value distribution for every leaf.
class Fixed final : public Evaluator {
 public:
  explicit Fixed(std::array<float, kValueBins> value) : value_(value) {}
  void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
    for (std::size_t i = 0; i < batch.size(); ++i) {
      out[i].logits.assign(batch[i].expansion->moves().size(), 0.0f);
      out[i].wdl = {1.0f, 0.0f, 1.0f};  // value 0
      out[i].value = value_;
    }
  }

 private:
  std::array<float, kValueBins> value_;
};

}  // namespace

TEST(mcts_values_are_backed_up_from_the_acting_players_view) {
  // Every leaf worth +0.5 to White: every edge's mean, seen from its parent's
  // acting player, is +0.5 out of White's nodes and -0.5 out of Black's - the
  // sign flipping across a submit edge (or a flat-form turn) and nowhere
  // else. Under MCGS the residual corrections (Two Timelines' intra-turn
  // transpositions) must agree too.
  for (const TurnSplit split : {TurnSplit::BoardMove, TurnSplit::Flat}) {
    for (const bool graph : {false, true}) {
      SearchParams p = fast();
      p.split = split;
      p.graph = graph;
      ByColour ev(0.5);
      Search search(variant("Standard - Two Timelines"), p);
      search.run(ev, Limits{400});
      REQUIRE_EQ(search.stats().terminal_visits, std::uint64_t{0});
      CHECK_NOTHROW(search.check_invariants());
      if (graph && split == TurnSplit::BoardMove) CHECK(search.stats().residual_backups > 0);
      std::size_t flips = 0;
      for (NodeId id = 0; id < search.node_count(); ++id) {
        const NodeView n = search.node(id);
        const double mine = n.mover == Colour::White ? 0.5 : -0.5;
        if (n.weight > 0) CHECK(std::abs(n.value / n.weight - mine) < 1e-5);
        for (std::size_t i = 0; i < n.edge_count; ++i) {
          const EdgeView e = search.edge(id, i);
          if (e.visits == 0) continue;
          CHECK(std::abs(e.value / e.weight - mine) < 1e-5);
          if (search.node(e.child).mover != n.mover) ++flips;
        }
      }
      CHECK(flips > 0);
    }
  }
}

namespace {

// D3's heads at every leaf, from White's view: value `white` (W - L) with a
// draw probability `draw`; a categorical whose mean is NOT the value (all its
// mass at `categorical`, from the acting player) and whose variance is
// `spread`'s; an error head `error` (NaN: none) and moves-left `moves_left`.
class Heads final : public Evaluator {
 public:
  Heads(double white, double draw, double categorical, bool spread, float error, float moves_left)
      : white_(white), draw_(draw), categorical_(categorical), spread_(spread), error_(error), moves_left_(moves_left) {}
  void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
    for (std::size_t i = 0; i < batch.size(); ++i) {
      out[i].logits.assign(batch[i].expansion->moves().size(), 0.0f);
      const double v = batch[i].expansion->acting_player() == Colour::White ? white_ : -white_;
      out[i].wdl = {static_cast<float>((1.0 - draw_ + v) * 0.5), static_cast<float>(draw_),
                    static_cast<float>((1.0 - draw_ - v) * 0.5)};
      std::array<float, kValueBins> c = two_hot(categorical_);
      if (spread_) {  // half the mass at each end: variance about 1, the mean unchanged
        c = std::array<float, kValueBins>{};
        c[0] = c[kValueBins - 1] = 0.5f;
      }
      out[i].value = c;
      out[i].error = error_;
      out[i].moves_left = moves_left_;
    }
  }

 private:
  double white_;
  double draw_;
  double categorical_;
  bool spread_;
  float error_;
  float moves_left_;
};

// Every node's and edge's backed-up statistics, without the evaluations' own
// (what selection and the backups made): the trees two runs grew.
std::vector<double> tree_statistics(const Search& search) {
  std::vector<double> out;
  for (NodeId id = 0; id < search.node_count(); ++id) {
    const NodeView n = search.node(id);
    out.insert(out.end(), {static_cast<double>(n.visits), n.weight, n.value, n.value_sq, n.draw});
    for (std::size_t i = 0; i < n.edge_count; ++i) {
      const EdgeView e = search.edge(id, i);
      out.insert(out.end(), {e.prior, static_cast<double>(e.visits), e.value, e.draw});
    }
  }
  return out;
}

}  // namespace

TEST(mcts_d3_the_wdl_is_the_value_and_its_draw_is_backed_up) {
  // D3 (corrected at CHECKPOINT 7): WDL is "the value search uses". Every
  // leaf's W - L is +0.4 to White and its draw probability 0.2, while its
  // categorical says -0.9 from the acting player: every node and edge backs up
  // +-0.4 (the acting player's view, as before) and a draw probability of 0.2
  // (the same from either side), whatever the categorical says - in a tree and
  // a graph (the residual corrections carry the draw too).
  for (const TurnSplit split : {TurnSplit::BoardMove, TurnSplit::Flat}) {
    for (const bool graph : {false, true}) {
      SearchParams p = fast();
      p.split = split;
      p.graph = graph;
      Heads ev(0.4, 0.2, -0.9, false, std::nanf(""), std::nanf(""));
      Search search(variant("Standard - Two Timelines"), p);
      search.run(ev, Limits{400});
      REQUIRE_EQ(search.stats().terminal_visits, std::uint64_t{0});
      CHECK_NOTHROW(search.check_invariants());
      if (graph && split == TurnSplit::BoardMove) CHECK(search.stats().residual_backups > 0);
      for (NodeId id = 0; id < search.node_count(); ++id) {
        const NodeView n = search.node(id);
        const double mine = n.mover == Colour::White ? 0.4 : -0.4;
        if (n.evaluated) {
          CHECK(std::abs(n.eval_mean - mine) < 1e-6);
          CHECK(std::abs(n.eval_draw - 0.2) < 1e-6);
        }
        if (n.weight > 0) {
          CHECK(std::abs(n.value / n.weight - mine) < 1e-5);
          CHECK(std::abs(n.draw / n.weight - 0.2) < 1e-5);
        }
        for (std::size_t i = 0; i < n.edge_count; ++i) {
          const EdgeView e = search.edge(id, i);
          if (e.visits == 0) continue;
          CHECK(std::abs(e.value / e.weight - mine) < 1e-5);
          CHECK(std::abs(e.draw / e.weight - 0.2) < 1e-5);
        }
      }
      // The root children: the search's (q, d) and the network's own WDL, in
      // the root player's (White's) view.
      for (const RootChild& c : search.root_children()) {
        if (c.visits == 0) continue;
        CHECK(std::abs(c.q - 0.4) < 1e-5);
        CHECK(std::abs(c.d - 0.2) < 1e-5);
        REQUIRE(c.evaluated);
        CHECK(std::abs(c.network_wdl[0] - 0.6) < 1e-6);
        CHECK(std::abs(c.network_wdl[1] - 0.2) < 1e-6);
        CHECK(std::abs(c.network_wdl[2] - 0.2) < 1e-6);
        CHECK(std::isnan(c.network_moves_left) && std::isnan(c.network_error));
      }
    }
  }
}

namespace {

// D3: every leaf's value exactly 0 (W = L) and its draw probability 0.1 or 0.9
// by its node key - Q never lags anywhere, only D does.
class KeyedDraw final : public Evaluator {
 public:
  void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
    for (std::size_t i = 0; i < batch.size(); ++i) {
      out[i].logits.assign(batch[i].expansion->moves().size(), 0.0f);
      std::uint64_t x = batch[i].key;
      x ^= x >> 33;
      x *= 0xff51afd7ed558ccdull;
      x ^= x >> 33;
      const float d = (x & 1) != 0 ? 0.9f : 0.1f;
      out[i].wdl = {(1.0f - d) * 0.5f, d, (1.0f - d) * 0.5f};
    }
  }
};

}  // namespace

TEST(mcts_d3_an_mcgs_residual_corrects_a_draw_lag) {
  // D3 under MCGS (C11): the draw probability is part of the value, so an edge
  // whose D lags its shared child's by more than residual_epsilon is corrected
  // as one whose Q lags - here with Q 0 everywhere, so only D can lag. After a
  // warm-up (transpositions are met deeper in), stepped one simulation at a
  // time: every edge descended had no D lag beyond epsilon
  // when it was crossed (else the residual would have fired), and every
  // residual set its edge's D to the child's exactly (or as near as the
  // correction's clamp to [0, 1] allows) - some fired by D alone.
  SearchParams p = fast();
  p.graph = true;
  KeyedDraw ev;
  Search search(variant("Standard - Two Timelines"), p);
  std::size_t descents = 0;
  std::size_t residuals = 0;
  std::size_t by_draw = 0;
  search.run(ev, Limits{2500});
  for (int step = 0; step < 300; ++step) {
    std::vector<NodeView> nodes;
    std::vector<std::vector<EdgeView>> edges;
    for (NodeId id = 0; id < search.node_count(); ++id) {
      nodes.push_back(search.node(id));
      edges.emplace_back();
      for (std::size_t i = 0; i < nodes.back().edge_count; ++i) edges.back().push_back(search.edge(id, i));
    }
    const std::size_t wanted = search.gather(1, 1);
    if (wanted > 0) {
      std::vector<Evaluation> out(wanted);
      ev.evaluate(search.requests(), out);
      search.deliver(out);
    }
    for (NodeId id = 0; id < nodes.size(); ++id) {
      for (std::size_t i = 0; i < edges[id].size(); ++i) {
        const EdgeView& a = edges[id][i];
        const EdgeView b = search.edge(id, i);
        if (b.visits != a.visits + 1 || a.child == kNoNode || a.child != b.child) continue;
        const NodeView& c0 = nodes[a.child];
        if (!c0.expanded || c0.terminal != Terminal::None || c0.stuck || !(c0.weight > 0)) continue;
        const double child_d = c0.draw / c0.weight;
        const double sign = c0.mover == nodes[id].mover ? 1.0 : -1.0;
        if (search.node(a.child).visits == c0.visits) {
          // A residual through this edge: the child untouched, the edge corrected.
          ++residuals;
          if (a.weight > 0 && std::abs(a.value / a.weight - sign * c0.value / c0.weight) <= p.residual_epsilon) {
            ++by_draw;
          }
          const double rd = b.draw - a.draw;
          if (rd > 1e-12 && rd < 1.0 - 1e-12) {
            CHECK(std::abs(b.draw / b.weight - child_d) < 1e-9);
          } else if (a.weight > 0) {
            CHECK(std::abs(b.draw / b.weight - child_d) <= std::abs(a.draw / a.weight - child_d) + 1e-12);
          }
        } else if (a.weight > 0) {
          // Descended: its D (and Q) were within epsilon of the child's.
          ++descents;
          CHECK(std::abs(a.draw / a.weight - child_d) <= p.residual_epsilon + 1e-12);
          CHECK(std::abs(a.value / a.weight - sign * c0.value / c0.weight) <= p.residual_epsilon + 1e-12);
        }
      }
    }
  }
  CHECK_NOTHROW(search.check_invariants());
  REQUIRE_EQ(search.stats().terminal_visits, std::uint64_t{0});
  std::printf("  residual draw lag: %zu residuals (%zu by D alone), %zu checked descents\n", residuals, by_draw,
              descents);
  CHECK(by_draw > 0);
  CHECK(descents > 0);
}

TEST(mcts_d3_the_categorical_changes_only_the_uncertainty) {
  // With E2, E3 and E5's term off, the categorical changes nothing the search
  // does: two runs whose categoricals differ in mean and in variance grow the
  // same tree, value for value. With E2 on, its variance steers (the trees
  // differ) - and under the error-head signal (6m) the categorical is not read
  // at all, while the error head's output is.
  const GameState s = variant("Standard");
  const auto statistics = [&](const SearchParams& p, Heads ev) {
    Search search(s, p);
    search.run(ev, Limits{300});
    CHECK_NOTHROW(search.check_invariants());
    return tree_statistics(search);
  };
  SearchParams off = fast();
  const Heads narrow(0.1, 0.3, 0.7, false, 0.05f, 9.0f);
  const Heads wide(0.1, 0.3, -0.7, true, 0.05f, 9.0f);
  CHECK(statistics(off, narrow) == statistics(off, wide));
  SearchParams e2 = fast();
  e2.variance_scaled_cpuct = true;
  e2.uncertainty_weighted_backup = true;
  CHECK(statistics(e2, narrow) != statistics(e2, wide));
  e2.uncertainty_source = UncertaintySource::ErrorHead;
  CHECK(statistics(e2, narrow) == statistics(e2, wide));
  const Heads unsure(0.1, 0.3, 0.7, false, 0.8f, 9.0f);
  CHECK(statistics(e2, narrow) != statistics(e2, unsure));
}

TEST(mcts_d3_6m_chooses_the_nodes_uncertainty_signal) {
  // Register I10 / ablation 6m: a node's variance is the categorical's
  // (the default) or the error head's output; either absent, 0 - where
  // nothing reads it (mcts_6m_a_signal_that_is_read_must_be_given).
  CHECK(SearchParams{}.uncertainty_source == UncertaintySource::Categorical);
  const GameState s = variant("Standard");
  const double spread = value_moments([] {
    std::array<float, kValueBins> c{};
    c[0] = c[kValueBins - 1] = 0.5f;
    return c;
  }()).variance;
  struct Case {
    UncertaintySource source;
    float error;
    double want;
  };
  for (const Case& c : {Case{UncertaintySource::Categorical, 0.3f, spread},
                        Case{UncertaintySource::ErrorHead, 0.3f, static_cast<double>(0.3f)},
                        Case{UncertaintySource::ErrorHead, std::nanf(""), 0.0}}) {
    SearchParams p = fast();
    p.uncertainty_source = c.source;
    Heads ev(0.0, 0.5, 0.0, true, c.error, 4.0f);
    Search search(s, p);
    search.run(ev, Limits{40});
    for (NodeId id = 0; id < search.node_count(); ++id) {
      const NodeView n = search.node(id);
      if (!n.evaluated) continue;
      CHECK(std::abs(n.eval_variance - c.want) < 1e-12);
      CHECK_EQ(n.eval_moves_left, 4.0f);  // recorded, never backed up
      if (std::isnan(c.error)) CHECK(std::isnan(n.eval_error));
      else CHECK_EQ(n.eval_error, c.error);
    }
  }
  // No categorical under the default: no signal (0).
  class WdlOnly final : public Evaluator {
   public:
    void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
      for (std::size_t i = 0; i < batch.size(); ++i) {
        out[i].logits.assign(batch[i].expansion->moves().size(), 0.0f);
        out[i].wdl = {2.0f, 1.0f, 1.0f};  // unnormalised: the search normalises it
      }
    }
  } wdl_only;
  Search search(s, fast());
  search.run(wdl_only, Limits{40});
  const NodeView root = search.node(search.root());
  CHECK_EQ(root.eval_variance, 0.0);
  CHECK(std::abs(root.eval_mean - 0.25) < 1e-12 && std::abs(root.eval_draw - 0.25) < 1e-12);
}

TEST(mcts_6m_a_signal_that_is_read_must_be_given) {
  // Register I10 / ablation 6m (build-log spec issue 149): while E2, E3 or E5's
  // term reads a node's uncertainty signal, an evaluation without the one
  // uncertainty_source selects is refused (as a malformed one: the batch
  // released, nothing backed up) - never read as variance 0, which would halve
  // E2's cPUCT and give the backup its largest weight. Read by nothing, a
  // missing signal is 0 and counted; E5's term counts as a reader only under
  // the LCB rule.
  class Heads6m final : public Evaluator {
   public:
    Heads6m(bool categorical, float error) : categorical_(categorical), error_(error) {}
    void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
      for (std::size_t i = 0; i < batch.size(); ++i) {
        out[i].logits.assign(batch[i].expansion->moves().size(), 0.0f);
        out[i].wdl = {1.0f, 1.0f, 1.0f};
        if (categorical_) out[i].value = two_hot(0.25);
        out[i].error = error_;
      }
    }

   private:
    bool categorical_;
    float error_;
  };
  Heads6m both(true, 0.25f);
  Heads6m categorical_only(true, std::nanf(""));
  Heads6m error_only(false, 0.25f);
  Heads6m wdl_only(false, std::nanf(""));
  const GameState s = variant("Standard");
  const std::vector<std::function<void(SearchParams&)>> readers = {
      [](SearchParams& p) { p.variance_scaled_cpuct = true; },
      [](SearchParams& p) { p.uncertainty_weighted_backup = true; },
      [](SearchParams& p) { p.variance_bonus = true; },
      [](SearchParams& p) {
        p.final_rule = FinalRule::Lcb;
        p.lcb_categorical_weight = 0.5;
      }};
  for (const UncertaintySource source : {UncertaintySource::Categorical, UncertaintySource::ErrorHead}) {
    Heads6m& lacking = source == UncertaintySource::Categorical ? error_only : categorical_only;
    for (const auto& reader : readers) {
      SearchParams p = fast();
      p.uncertainty_source = source;
      reader(p);
      for (Evaluator* ev : {static_cast<Evaluator*>(&lacking), static_cast<Evaluator*>(&wdl_only)}) {
        Search refused(s, p);
        CHECK_THROWS_AS(refused.run(*ev, Limits{20}), std::invalid_argument);
        CHECK_NOTHROW(refused.check_invariants());  // the batch released
        CHECK_EQ(refused.stats().playouts, std::uint64_t{0});
        CHECK(!refused.node(refused.root()).evaluated);
      }
      Search given(s, p);
      CHECK_NOTHROW(given.run(both, Limits{60}));
      CHECK_EQ(given.stats().uncertainty_missing, std::uint64_t{0});
    }
  }
  // Read by nothing (the LCB term's weight under the visits rule reads
  // nothing either): 0, counted - one per node evaluated.
  SearchParams quiet = fast();
  quiet.uncertainty_source = UncertaintySource::ErrorHead;
  quiet.final_rule = FinalRule::Visits;
  quiet.lcb_categorical_weight = 0.5;
  Search unread(s, quiet);
  unread.run(categorical_only, Limits{60});
  std::uint64_t evaluated = 0;
  for (NodeId id = 0; id < unread.node_count(); ++id) {
    const NodeView n = unread.node(id);
    if (!n.evaluated) continue;
    ++evaluated;
    CHECK_EQ(n.eval_variance, 0.0);
  }
  CHECK(evaluated > 0);
  CHECK_EQ(unread.stats().uncertainty_missing, evaluated);
  // A cache filled by a search that read nothing: a reader's search refuses
  // its cached evaluation too (its evaluator gives the signal, the cache not).
  const auto cache = std::make_shared<EvalCache>();
  Search filler(s, fast(), 0, cache);
  filler.run(wdl_only, Limits{30});
  REQUIRE(cache->size() > 0);
  SearchParams e2 = fast();
  e2.variance_scaled_cpuct = true;
  Search sharing(s, e2, 0, cache);
  CHECK_THROWS_AS(sharing.run(both, Limits{10}), std::invalid_argument);
  CHECK_NOTHROW(sharing.check_invariants());
}

TEST(mcts_d3_game_ends_back_up_their_draw_probability) {
  // A mate backs up D 0, a stalemate D 1 (C10) and the turn cap's convention
  // D 1 (I11: a draw) - as their values -1 and 0.
  for (const bool graph : {false, true}) {
    for (int which = 0; which < 2; ++which) {
      SearchParams p = fast();
      p.graph = graph;
      const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
      Search search(which == 0 ? mate_in_one() : forced_draw(), p);
      search.run(*ev, Limits{600});
      CHECK_NOTHROW(search.check_invariants());
      std::size_t ends = 0;
      for (NodeId id = 0; id < search.node_count(); ++id) {
        const NodeView n = search.node(id);
        if (n.terminal == Terminal::None || n.weight == 0) continue;
        ++ends;
        CHECK_EQ(n.draw, n.terminal == Terminal::Checkmate ? 0.0 : n.weight);
      }
      CHECK(ends > 0);
    }
  }
  SearchParams p = fast();
  p.turn_cap.turns = 1;
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Material);
  GameState s = variant("Standard");
  s = list_legal_actions(s, 1, Detector::Hypercuboid).actions.front().result;
  Search search(s, p);
  search.run(*ev, Limits{100});
  std::size_t capped = 0;
  for (NodeId id = 0; id < search.node_count(); ++id) {
    const NodeView n = search.node(id);
    if (n.terminal != Terminal::TurnCap || n.weight == 0) continue;
    ++capped;
    CHECK_EQ(n.draw, n.weight);
  }
  CHECK(capped > 0);
}

TEST(mcts_d3_the_evaluation_cache_returns_every_head) {
  // §15.2's purity row (C19-C21): a cache hit is the evaluation delivered -
  // the WDL, the categorical, the error and moves-left outputs, bit for bit.
  const GameState a = variant("Standard");
  Evaluation ev;
  ev.logits.assign(20, 0.25f);
  ev.wdl = {0.5f, 0.125f, 0.375f};
  ev.value = two_hot(0.5);
  ev.error = 0.0625f;
  ev.moves_left = 31.5f;
  EvalCache cache(16, std::size_t{1} << 20);
  cache.insert(7, 0, 0, a, 99, ev);
  const Evaluation* hit = cache.find(7, 0, 0, a, 99, true);
  REQUIRE(hit != nullptr);
  CHECK(hit->wdl == ev.wdl);
  CHECK(hit->value.has_value() && *hit->value == *ev.value);
  CHECK_EQ(hit->error, ev.error);
  CHECK_EQ(hit->moves_left, ev.moves_left);
  // A fresh search sharing the cache (C14): its root's evaluation comes from
  // the cache, every head as the first search's root had it.
  const auto shared = std::make_shared<EvalCache>();
  Heads heads(0.3, 0.1, 0.2, false, 0.25f, 17.0f);
  NodeView first;
  {
    Search one(a, fast(), 0, shared);
    one.run(heads, Limits{1});
    first = one.node(one.root());
  }
  Search two(a, fast(), 0, shared);
  two.run(heads, Limits{1});
  CHECK_EQ(two.stats().cache_hits, std::uint64_t{1});
  const NodeView again = two.node(two.root());
  CHECK_EQ(again.eval_mean, first.eval_mean);
  CHECK_EQ(again.eval_draw, first.eval_draw);
  CHECK_EQ(again.eval_variance, first.eval_variance);
  CHECK_EQ(again.eval_error, first.eval_error);
  CHECK_EQ(again.eval_moves_left, first.eval_moves_left);
}

TEST(mcts_d3_the_builtin_evaluators_give_a_wdl) {
  // uniform: W = D = L (value exactly 0, draw 1/3); material: no draw, value
  // tanh(balance / 10) as before; random: a function of the state, a draw
  // share in [0, 0.5].
  const GameState s = variant("Standard");
  for (const BuiltinEvaluator kind : {BuiltinEvaluator::Uniform, BuiltinEvaluator::Random, BuiltinEvaluator::Material}) {
    const std::unique_ptr<Evaluator> ev = make_evaluator(kind, 5);
    Search search(s, fast());
    search.run(*ev, Limits{60});
    CHECK_NOTHROW(search.check_invariants());
    for (NodeId id = 0; id < search.node_count(); ++id) {
      const NodeView n = search.node(id);
      if (!n.evaluated) continue;
      switch (kind) {
        case BuiltinEvaluator::Uniform:
          CHECK_EQ(n.eval_mean, 0.0);
          CHECK_EQ(n.eval_draw, 1.0 / 3.0);
          break;
        case BuiltinEvaluator::Material: CHECK_EQ(n.eval_draw, 0.0); break;
        case BuiltinEvaluator::Random: CHECK(n.eval_draw >= 0.0 && n.eval_draw <= 0.5); break;
      }
      CHECK(std::isnan(n.eval_error) && std::isnan(n.eval_moves_left));
    }
  }
  CHECK(wdl_of(0.5) == (std::array<float, kWdl>{0.75f, 0.0f, 0.25f}));
  CHECK(wdl_of(3.0) == (std::array<float, kWdl>{1.0f, 0.0f, 0.0f}));  // clamped
  CHECK_THROWS_AS((void)wdl_of(std::nan("")), std::invalid_argument);
  const WdlValue w = wdl_value({3.0f, 2.0f, 1.0f});
  CHECK(std::abs(w.q - 2.0 / 6.0) < 1e-15 && std::abs(w.d - 2.0 / 6.0) < 1e-15);
  CHECK_THROWS_AS((void)wdl_value({0.0f, 0.0f, 0.0f}), std::invalid_argument);
  CHECK_THROWS_AS((void)wdl_value({1.0f, -0.5f, 1.0f}), std::invalid_argument);
}

TEST(mcts_the_submit_share_is_the_prior_without_a_submit_logit) {
  // With no submit logit from the evaluator (NaN: the built-ins), submit's
  // prior is submit_share where moves are open beside it (R8: White has played
  // its mandatory board 0, and may still play +1).
  for (const double share : {0.5, 0.3}) {
    SearchParams p = fast();
    p.submit_share = share;
    p.legality = LegalityOptions::exact();
    const Meeting m = meeting("[3k/4/4/K3:0:1:w]", "[3k/4/4/K3:+1:2:w]", RuleOptions{});
    GameState s = m.root;
    t5d_test::play(s, "(0T1)Ka1(0T1)a2");
    REQUIRE(s.obligations_met());
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
    Search search(s, p, 1);  // one move made in the action (A6)
    search.run(*ev, Limits{20});
    const NodeView root = search.node(search.root());
    std::size_t submits = 0;
    double moves = 0;
    for (std::size_t i = 0; i < root.edge_count; ++i) {
      const EdgeView e = search.edge(search.root(), i);
      CHECK(!e.pruned);
      if (e.submit) {
        ++submits;
        CHECK(std::abs(e.prior - share) < 1e-12);
      } else {
        moves += e.prior;
      }
    }
    CHECK_EQ(submits, std::size_t{1});
    CHECK(std::abs(moves - (1 - share)) < 1e-12);
  }
}

TEST(mcts_the_turn_cap_binds_past_its_turn_and_at_its_board_count) {
  // I11's cap: a present PAST `turns` turns (at turn turns + 1), or `boards`
  // boards or more, at a turn start.
  GameState s = variant("Standard");
  for (int a = 0; a < 2; ++a) s = list_legal_actions(s, 1, Detector::Hypercuboid).actions.front().result;
  REQUIRE_EQ(turn_of(s.present()), 2);
  REQUIRE_EQ(s.multiverse().board_count(), std::size_t{3});
  CHECK(!(TurnCap{2, 0}.reached(s)));
  CHECK((TurnCap{1, 0}.reached(s)));
  CHECK((TurnCap{0, 3}.reached(s)));
  CHECK(!(TurnCap{0, 4}.reached(s)));
  CHECK(!(TurnCap{0, 0}.reached(s)));
}

TEST(mcts_the_evaluation_cache_is_per_epoch_and_exact) {
  const GameState a = variant("Standard");
  const GameState b = variant("Standard - Two Timelines");
  Evaluation ev;
  ev.logits.assign(20, 0.25f);
  ev.value = two_hot(0.5);
  EvalCache cache(16, std::size_t{1} << 20);
  cache.insert(7, 0, 0, a, 99, ev);
  CHECK(cache.find(7, 0, 0, a, 99, true) != nullptr);
  CHECK(cache.find(7, 0, 1, a, 99, true) == nullptr);  // another epoch: a miss (§7.9)
  CHECK(cache.find(7, 0, 0, b, 99, true) == nullptr);  // the same key, another state: a miss
  CHECK(cache.find(8, 0, 0, a, 99, true) == nullptr);
  CHECK(cache.find(7, 1, 0, a, 99, true) == nullptr);  // another count of moves made (A6): a miss
  // Another candidate list for the same state - a classification run()'s
  // deadline cut keeps more moves - is another input: a miss, and stored
  // beside the first (the review of 2026-11-09, H1).
  CHECK(cache.find(7, 0, 0, a, 98, true) == nullptr);
  Evaluation longer = ev;
  longer.logits.assign(24, 0.5f);
  cache.insert(7, 0, 0, a, 98, longer);
  REQUIRE(cache.find(7, 0, 0, a, 98, true) != nullptr);
  CHECK_EQ(cache.find(7, 0, 0, a, 98, true)->logits.size(), std::size_t{24});
  CHECK_EQ(cache.find(7, 0, 0, a, 99, true)->logits.size(), std::size_t{20});
  CHECK_EQ(cache.size(), std::size_t{2});
  // In searches sharing a cache: the root evaluated once per epoch.
  const SearchParams p = fast();
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  Recording rec(*uniform);
  const auto shared = std::make_shared<EvalCache>();
  {
    Search first(a, p, 0, shared);
    first.run(rec, Limits{1});
  }
  const std::size_t calls = rec.calls;
  CHECK_EQ(calls, std::size_t{1});
  {
    Search second(a, p, 0, shared);
    second.run(rec, Limits{1});
    CHECK_EQ(rec.calls, calls);  // a cache hit
    CHECK_EQ(second.stats().cache_hits, std::uint64_t{1});
  }
  {
    Search third(a, p, 0, shared);
    third.set_epoch(1);
    third.run(rec, Limits{1});
    CHECK_EQ(rec.calls, calls + 1);  // evaluated again under the new epoch
  }
}

TEST(mcts_graph_keys_that_collide_are_compared_exactly) {
  // Keys cut to 3 bits (the key_bits test seam): collisions everywhere. Every
  // edge still leads to the state its move (or submission) makes.
  for (const TurnSplit split : {TurnSplit::BoardMove, TurnSplit::Flat}) {
    SearchParams p = fast();
    p.split = split;
    p.graph = true;
    p.key_bits = 3;
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 9);
    Search search(two_timelines_after(1), p);
    search.run(*ev, Limits{300});
    CHECK_NOTHROW(search.check_invariants());
    CHECK(search.stats().key_collisions > 0);
    std::size_t checked = 0;
    for (NodeId id = 0; id < search.node_count(); ++id) {
      const NodeView n = search.node(id);
      for (std::size_t i = 0; i < n.edge_count; ++i) {
        const EdgeView e = search.edge(id, i);
        if (e.child == kNoNode) continue;
        GameState t = *n.state;
        if (split == TurnSplit::Flat) {
          for (const Move& m : e.action) t.apply(m);
          t.submit();
        } else if (e.submit) {
          t.submit();
        } else {
          t.apply(*e.move);
        }
        CHECK(*search.node(e.child).state == t);
        ++checked;
      }
    }
    CHECK(checked > 50);
  }
  SearchParams bad = fast();
  bad.key_bits = 0;
  CHECK_THROWS_AS(Search(variant("Standard"), bad), std::invalid_argument);
}

TEST(mcts_uncertainty_weighted_backup_down_weights_uncertain_values) {
  // E2: a leaf's backup weight is sigma_ref^2 / (sigma_ref^2 + var). Every leaf
  // here has variance 1 (half the mass at -1, half at +1): weight 0.16 / 1.16
  // per visit, below 1.
  std::array<float, kValueBins> split{};
  split[0] = 0.5f;
  split[kValueBins - 1] = 0.5f;
  Fixed ev(split);
  SearchParams p = fast();
  p.uncertainty_weighted_backup = true;
  Search search(variant("Standard"), p);
  search.run(ev, Limits{100});
  REQUIRE_EQ(search.stats().terminal_visits, std::uint64_t{0});
  const double r2 = p.variance_reference * p.variance_reference;
  const double w = r2 / (r2 + 1.0);
  const NodeView root = search.node(search.root());
  CHECK(std::abs(root.weight - w * root.visits) < 1e-6 * root.visits);
  for (std::size_t i = 0; i < root.edge_count; ++i) {
    const EdgeView e = search.edge(search.root(), i);
    if (e.visits > 0) CHECK(std::abs(e.weight - w * e.visits) < 1e-6 * e.visits);
  }
}

TEST(mcts_the_variance_bonus_never_falls_below_one) {
  // E3 multiplies U by clamp(1 + beta (sigma / sigma_ref - 1), 1, cap): with
  // every variance 0 (the uniform evaluator's value is one bin) the factor is
  // 1, and the search is the one without E3, bit for bit.
  std::uint64_t digests[2] = {0, 0};
  for (const bool e3 : {false, true}) {
    SearchParams p = fast();
    p.synchronous = true;
    p.variance_bonus = e3;
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
    Search search(variant("Standard"), p);
    search.run(*ev, Limits{300});
    digests[e3 ? 1 : 0] = search.digest();
  }
  CHECK_EQ(digests[0], digests[1]);
}

TEST(mcts_first_play_urgency_is_reduced_not_optimistic) {
  // FPU: an unvisited child scores Q(parent) - fpu_reduction * sqrt(visited
  // prior mass). With one child holding all the prior and every value 0, the
  // others (prior e^-30) score -0.25 and are never tried; an optimistic FPU
  // (+0.25) would try them once U of the first child fell below 0.25.
  SearchParams p = fast();
  p.synchronous = true;
  p.widening = false;
  Sharp ev;
  Search search(variant("Standard"), p);
  search.run(ev, Limits{400});
  const NodeView root = search.node(search.root());
  std::size_t visited = 0;
  for (std::size_t i = 0; i < root.edge_count; ++i) {
    if (search.edge(search.root(), i).visits > 0) ++visited;
  }
  CHECK_EQ(visited, std::size_t{1});
}

TEST(mcts_a_solved_child_is_visited_only_up_to_the_threshold) {
  // E9's visit threshold. White's Qd1-b3 stalemates Black ([k4/5/5/5/3QK]: the
  // queen on b3 takes a4, b4 and b5 from the king on a5 without giving check):
  // a child proven drawn. It is selected only while it has fewer than
  // solved_visit_cap visits, while ordinary children remain.
  const GameState s = game({"[k4/5/5/5/3QK:0:1:w]"}, BoardSize{5, 5});
  GameState t = s;
  const Move qb3 = t5d_test::play(t, "(0T1)Qd1(0T1)b3");
  t.submit();
  REQUIRE(verdict_of(t) == Outcome::Stalemate);
  SearchParams p = fast();
  p.proof_channel = true;
  p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
  p.synchronous = true;
  p.widening = false;
  p.turn_cap.turns = 1;  // nothing past Black's reply proven: the root stays open
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
  Search search(s, p);
  search.run(*ev, Limits{3000});
  REQUIRE(!search.root_solved());
  bool found = false;
  for (const RootChild& c : search.root_children()) {
    if (c.moves.size() != 1 || !(c.moves[0] == qb3)) continue;
    found = true;
    CHECK_EQ(c.lo, 0);
    CHECK_EQ(c.hi, 0);
    CHECK(c.visits <= p.solved_visit_cap);
  }
  CHECK(found);
}

TEST(mcts_d3_proven_stuck_and_dead_end_visits_back_up_their_draw) {
  // D3's draw probability where a visit backs up no evaluation: a root child
  // proven won is (q, d) = (1, 0) and one proven drawn (0, 1) (the solved
  // edge's exact values); a visit ending on a solved drawn node backs up D 1;
  // a stuck node's visits (no child: an Unknown verdict, or every child a dead
  // end under the pseudo-legal seam) back up its own D - the uniform
  // evaluator's 1/3.
  for (const TurnSplit split : {TurnSplit::BoardMove, TurnSplit::Flat}) {
    SearchParams p = fast();
    p.proof_channel = true;  // the in-tree solver under test (off by rule, H41)
    p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
    p.split = split;
    const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
    Search won(mate_in_one(), p);
    won.run(*uniform, Limits{2000});
    REQUIRE(won.root_solved());
    const std::vector<RootChild> children = won.root_children();
    const RootChild& mate = children.at(won.choose().index);
    REQUIRE(mate.lo == 1 && mate.hi == 1);
    CHECK_EQ(mate.q, 1.0);
    CHECK_EQ(mate.d, 0.0);
    Search drawn(forced_draw(), p);
    drawn.run(*uniform, Limits{200});
    REQUIRE(drawn.root_solved());
    std::size_t proven = 0;
    for (const RootChild& c : drawn.root_children()) {
      if (c.lo != 0 || c.hi != 0) continue;
      ++proven;
      CHECK_EQ(c.q, 0.0);
      CHECK_EQ(c.d, 1.0);
    }
    CHECK(proven > 0);
  }
  {
    // Qd1-b3 stalemates (mcts_a_solved_child_is_visited_only_up_to_the_threshold):
    // its node's first visit is its evaluation (D 1/3), its second the
    // stalemate's (D 1) - after which it is solved, and every visit ending on
    // it backs up D 1.
    const GameState s = game({"[k4/5/5/5/3QK:0:1:w]"}, BoardSize{5, 5});
    GameState t = s;
    const Move qb3 = t5d_test::play(t, "(0T1)Qd1(0T1)b3");
    SearchParams p = fast();
    p.proof_channel = true;
    p.hunt = p.settling = false;  // the ladder's proofs (E10) are test_ladder.cpp's
    p.synchronous = true;
    p.widening = false;
    p.turn_cap.turns = 1;
      const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
    Search search(s, p);
    search.run(*uniform, Limits{3000});
    bool found = false;
    const NodeView r = search.node(search.root());
    for (std::size_t i = 0; i < r.edge_count; ++i) {
      const EdgeView e = search.edge(search.root(), i);
      if (e.move == nullptr || !(*e.move == qb3)) continue;
      found = true;
      REQUIRE(e.visits >= 3);
      REQUIRE(search.node(e.child).lo == 0 && search.node(e.child).hi == 0);
      CHECK(std::abs(e.draw - (1.0 / 3.0 + static_cast<double>(e.visits - 1))) < 1e-9);
      CHECK(std::abs(e.value) < 1e-12);
    }
    CHECK(found);
    for (const RootChild& c : search.root_children()) {
      if (c.moves.size() == 1 && c.moves[0] == qb3) CHECK(c.q == 0.0 && c.d == 1.0);
    }
  }
  // Stuck nodes: White's mates in one with a detector that answers Unknown -
  // Black's mated turn start has no legal move (stuck when expanded), or under
  // the seam only moves that are dead ends (stuck once the last is pruned).
  for (const bool seam : {false, true}) {
    SearchParams p = fast();
    p.mate_nodes = 0;
    p.legal_moves_only = !seam;
    const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
    Search search(mate_in_one(), p);
    search.run(*uniform, Limits{300});
    std::size_t stuck = 0;
    for (NodeId id = 0; id < search.node_count(); ++id) {
      const NodeView n = search.node(id);
      if (!n.stuck || n.visits < 2) continue;
      ++stuck;
      CHECK_EQ(n.edge_count > 0, seam);  // the seam's: every child pruned as a dead end
      CHECK(std::abs(n.draw - n.weight / 3.0) < 1e-9);
      CHECK(std::abs(n.value) < 1e-9);
    }
    CHECK(stuck > 0);
    CHECK_NOTHROW(search.check_invariants());
  }
}

// ---- Call sequences (review B) ------------------------------------------------------------

TEST(mcts_advance_action_is_atomic) {
  // A failed advance_action changes nothing: a move that is not one, a
  // submission that is illegal, or an empty action at a turn start - the tree,
  // its statistics and its root are as they were.
  for (const TurnSplit split : {TurnSplit::BoardMove, TurnSplit::Flat}) {
    SearchParams p = fast();
    p.split = split;
    const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Random, 4);
    Search search(variant("Standard - Two Timelines"), p);
    search.run(*ev, Limits{100});
    const std::uint64_t digest = search.digest();
    const std::size_t nodes = search.node_count();
    const GameState root = search.root_state();
    // White's first legal action (two moves: both timelines are White's), and
    // a move of Black's reply.
    const ActionList white = list_legal_actions(root, 1, Detector::Hypercuboid);
    REQUIRE(!white.actions.empty());
    const std::vector<Move>& action = white.actions.front().moves;
    REQUIRE_EQ(action.size(), std::size_t{2});
    const ActionList black = list_legal_actions(white.actions.front().result, 1, Detector::Hypercuboid);
    REQUIRE(!black.actions.empty());
    const std::vector<Move> bad_move = {action[0], black.actions.front().moves[0]};
    CHECK_THROWS_AS(search.advance_action(bad_move), std::invalid_argument);
    // Every move fine, the submission not (a timeline left unplayed: T5).
    const std::vector<Move> unfinished = {action[0]};
    CHECK_THROWS_AS(search.advance_action(unfinished), std::invalid_argument);
    // Nothing at a turn start.
    CHECK_THROWS_AS(search.advance_action({}), std::invalid_argument);
    CHECK_EQ(search.digest(), digest);
    CHECK_EQ(search.node_count(), nodes);
    CHECK(search.root_state() == root);
    CHECK(search.root_turn_start());
    // The whole action goes through.
    search.advance_action(action);
    CHECK(search.root_state() == white.actions.front().result);
    CHECK(search.root_turn_start());
    CHECK_NOTHROW(search.check_invariants());
  }
}

TEST(mcts_the_epoch_does_not_change_under_a_waiting_batch) {
  // set_epoch between gather and deliver would file the batch's evaluations
  // under the new epoch: refused; after the batch, allowed.
  const auto cache = std::make_shared<EvalCache>();
  Search search(variant("Standard"), fast(), 0, cache);
  const std::size_t n = search.gather(1);
  REQUIRE_EQ(n, std::size_t{1});
  CHECK_THROWS_AS(search.set_epoch(5), std::invalid_argument);
  CHECK_EQ(search.epoch(), std::uint64_t{0});
  std::vector<Evaluation> ev(1);
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  uniform->evaluate(search.requests(), ev);
  search.deliver(ev);
  const std::uint64_t candidates = candidates_of(variant("Standard"), fast(), 0);
  CHECK(cache->find(search.node(search.root()).key, 0, 0, variant("Standard"), candidates, true) != nullptr);
  CHECK(cache->find(search.node(search.root()).key, 0, 5, variant("Standard"), candidates, true) == nullptr);
  search.set_epoch(5);
  CHECK_EQ(search.epoch(), std::uint64_t{5});
}

namespace {

// Uniform answers; on its first call only, a submit logit of 25 for leaves
// where submitting is NOT possible (where the search never reads it) - so a
// stale value in a reused buffer would leak into a later leaf that reads it.
class StaleSubmit final : public Evaluator {
 public:
  explicit StaleSubmit(bool stale) : stale_(stale) {}
  void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
    for (std::size_t i = 0; i < batch.size(); ++i) {
      out[i].logits.assign(batch[i].expansion->moves().size(), 0.0f);
      out[i].wdl = wdl_of(0.0);
      out[i].value = two_hot(0.0);
      if (stale_ && calls_ == 0 && !batch[i].expansion->submit_possible()) out[i].submit_logit = 25.0f;
    }
    ++calls_;
  }

 private:
  bool stale_;
  int calls_ = 0;
};

}  // namespace

TEST(mcts_run_hands_the_evaluator_reset_buffers) {
  // Every field of a reused Evaluation buffer is reset before the evaluator
  // sees it - D3's heads included: a WDL, categorical, error or moves-left
  // left from an earlier leaf would otherwise reach a later one that gives none.
  class Checking final : public Evaluator {
   public:
    void evaluate(std::span<const EvalRequest> batch, std::span<Evaluation> out) override {
      for (std::size_t i = 0; i < batch.size(); ++i) {
        const Evaluation& e = out[i];
        const bool reset = e.logits.empty() && std::isnan(e.submit_logit) && e.wdl == std::array<float, kWdl>{} &&
                           !e.value.has_value() && std::isnan(e.error) && std::isnan(e.moves_left);
        if (!reset) ++stale;
        out[i].logits.assign(batch[i].expansion->moves().size(), 0.0f);
        out[i].submit_logit = 0.5f;
        out[i].wdl = {1.0f, 2.0f, 3.0f};
        out[i].value = two_hot(0.25);
        out[i].error = 0.5f;
        out[i].moves_left = 3.0f;
      }
    }
    int stale = 0;
  } ev;
  SearchParams p = fast();
  p.synchronous = true;  // batches of one: the same buffer every time
  Search search(variant("Standard"), p);
  search.run(ev, Limits{50});
  CHECK(search.stats().evaluations > 10);
  CHECK_EQ(ev.stale, 0);
}

TEST(mcts_run_resets_every_field_of_its_evaluation_buffers) {
  // run() reuses its Evaluation buffers between batches: a submit logit left
  // from an earlier leaf must not reach a later one. The meeting position: at
  // White's root no submit is possible; after (0T1)Ka1-a2 it is, beside +1's
  // moves - where a leaked logit of 25 would take submit's share.
  const Meeting m = meeting("[3k/4/4/K3:0:1:w]", "[3k/4/4/K3:+1:2:w]", RuleOptions{});
  std::uint64_t digests[2] = {0, 0};
  for (const bool stale : {false, true}) {
    SearchParams p = fast();
    p.synchronous = true;  // batches of one: the same buffer every time
    StaleSubmit ev(stale);
    Search search(m.root, p);
    search.run(ev, Limits{200});
    digests[stale ? 1 : 0] = search.digest();
  }
  CHECK_EQ(digests[0], digests[1]);
}

// ---- Validation and the C++ API's error kinds (reviews A and B) ---------------------------

TEST(mcts_every_real_parameter_must_be_finite) {
  // NaN and infinity poison selection (review A: virtual_loss = inf and
  // cpuct_variance_scale = NaN were accepted). Each is refused, by name.
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  struct Bad {
    const char* name;
    void (*set)(SearchParams&, double);
    double value;
  };
  const std::vector<Bad> bad = {
      {"virtual_loss", [](SearchParams& p, double v) { p.virtual_loss = v; }, inf},
      {"variance_reference", [](SearchParams& p, double v) { p.variance_reference = v; }, inf},
      {"dirichlet_alpha", [](SearchParams& p, double v) { p.dirichlet_alpha = v; }, inf},
      {"widening_min", [](SearchParams& p, double v) { p.widening_min = v; }, inf},
      {"cpuct_variance_scale", [](SearchParams& p, double v) { p.cpuct_variance_scale = v; }, nan},
      {"cpuct_variance_scale", [](SearchParams& p, double v) { p.cpuct_variance_scale = v; }, inf},
      {"policy_temperature", [](SearchParams& p, double v) { p.policy_temperature = v; }, inf},
      {"cpuct_scale_min/max", [](SearchParams& p, double v) { p.cpuct_scale_max = v; }, inf},
      {"variance_bonus_cap", [](SearchParams& p, double v) { p.variance_bonus_cap = v; }, inf},
      {"cpuct", [](SearchParams& p, double v) { p.cpuct = v; }, nan},
      {"submit_share", [](SearchParams& p, double v) { p.submit_share = v; }, nan},
      {"lcb_floor", [](SearchParams& p, double v) { p.lcb_floor = v; }, nan},
      // E1, I19 (engine ABI round 2b)
      {"dirichlet_concentration", [](SearchParams& p, double v) { p.dirichlet_concentration = v; }, inf},
      {"dirichlet_concentration", [](SearchParams& p, double v) { p.dirichlet_concentration = v; }, -1.0},
      {"dirichlet_shaping_share", [](SearchParams& p, double v) { p.dirichlet_shaping_share = v; }, 1.5},
      {"dirichlet_shaping_cap", [](SearchParams& p, double v) { p.dirichlet_shaping_cap = v; }, 0.0},
      {"dirichlet_shaping_cap", [](SearchParams& p, double v) { p.dirichlet_shaping_cap = v; }, nan},
      {"root_policy_temperature", [](SearchParams& p, double v) { p.root_policy_temperature = v; }, 0.0},
      {"root_policy_temperature", [](SearchParams& p, double v) { p.root_policy_temperature = v; }, inf},
  };
  for (const Bad& b : bad) {
    SearchParams p = fast();
    b.set(p, b.value);
    try {
      Search search(variant("Standard"), p);
      CHECK(false);  // accepted
    } catch (const std::invalid_argument& e) {
      CHECK(std::string(e.what()).find(b.name) != std::string::npos);
    }
  }
  SearchParams p = fast();
  p.turn_cap.turns = -1;
  CHECK_THROWS_AS(Search(variant("Standard"), p), std::invalid_argument);
  CHECK_THROWS_AS((void)two_hot(nan), std::invalid_argument);
  CHECK_NOTHROW((void)two_hot(inf));  // clamped to +1
}

TEST(mcts_the_cpp_api_tells_the_callers_errors_apart) {
  // The caller's errors are std::invalid_argument (the C API's
  // T5D_ERR_ARGUMENT); any other logic_error is the search's own.
  Search search(variant("Standard"), fast());
  CHECK_THROWS_AS((void)search.choose(), std::invalid_argument);  // nothing visited yet
  CHECK_THROWS_AS((void)search.gather(0), std::invalid_argument);
  CHECK_THROWS_AS(search.deliver({}), std::invalid_argument);  // no batch waiting
  REQUIRE(search.gather(4) > 0);
  CHECK_THROWS_AS((void)search.gather(4), std::invalid_argument);  // one is waiting
  CHECK_THROWS_AS(search.advance(0), std::invalid_argument);
  search.abandon();
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
  search.run(*ev, Limits{30});
  CHECK_THROWS_AS(search.advance(9999), std::invalid_argument);
  CHECK_THROWS_AS((void)search.verify(9999), std::invalid_argument);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_AS((void)search.choose_by_visits(nan, 0.5), std::invalid_argument);
  CHECK_THROWS_AS((void)search.choose_by_visits(1.0, nan), std::invalid_argument);
  CHECK_THROWS_AS((void)search.choose_by_visits(1.0, 2.0), std::invalid_argument);
  CHECK_NOTHROW((void)search.choose_by_visits(1.0, 0.25));
  // A huge max_leaves is bounded by the playouts, not overflowed.
  const std::size_t n = search.gather(std::numeric_limits<std::size_t>::max(), 16);
  CHECK(n <= 16);
  search.abandon();
  CHECK_NOTHROW(search.check_invariants());
}

TEST(mcts_a_deadline_stops_a_run) {
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
  Search search(variant("Standard - Two Timelines"), fast());
  Limits l;
  l.playouts = std::uint64_t{1} << 40;
  l.seconds = 0.05;
  CHECK(search.run(*ev, l) == StopReason::Deadline);
  CHECK(search.stats().playouts > 0);
  l.seconds = -1;
  CHECK_THROWS_AS(search.run(*ev, l), std::invalid_argument);
  l.seconds = std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_AS(search.run(*ev, l), std::invalid_argument);
}

// ---- H18 as amended at CHECKPOINT 4: the acting player in every state key ------------------

TEST(mcts_h18_the_acting_player_is_in_every_key) {
  // Register H18 (amended): the ruleset ID and the acting player in every
  // state key - under Q4 a state whose present has shifted but whose action is
  // not yet submitted holds exactly the boards of the opponent's turn start
  // after the submission. The 5D Zobrist key itself, both node keys, the
  // evaluation cache's exact comparison and the MCGS graph keep them apart.
  for (const bool after_shift : {true, false}) {
    RuleOptions rules;
    rules.moves_after_shift = after_shift;
    for (const char* name : {"Standard", "Standard - Two Timelines", "Very Small - Open"}) {
      const GameState start = variant(name, rules);
      // The acting player's first legal action, played and not submitted.
      GameState shifted = start;
      const ActionList acts = list_legal_actions(start, 1, Detector::Hypercuboid);
      REQUIRE(!acts.actions.empty());
      for (const Move& m : acts.actions.front().moves) shifted.apply(m);
      REQUIRE(shifted.obligations_met());
      REQUIRE(shifted.present() != start.present());  // the present has shifted
      GameState opponent = shifted;
      opponent.submit();
      // The same boards ...
      CHECK_EQ(fingerprint(shifted.multiverse()).fingerprint, fingerprint(opponent.multiverse()).fingerprint);
      CHECK(shifted.to_move() != opponent.to_move());
      // ... never the same key, nor the same state.
      CHECK(shifted.multiverse().zobrist() != opponent.multiverse().zobrist());  // t5d/zobrist: H18
      CHECK(shifted.zobrist() != opponent.zobrist());
      for (const NodeKey k : {NodeKey::State, NodeKey::StateAndOrigins}) {
        CHECK(node_key(shifted, k) != node_key(opponent, k));
      }
      CHECK(!(shifted == opponent));
      CHECK(!same_position(shifted, opponent));
      // The evaluation cache tells them apart even filed under one key.
      Evaluation ev;
      ev.logits.assign(4, 0.0f);
      ev.value = two_hot(0.5);
      EvalCache cache;
      const int made = static_cast<int>(acts.actions.front().moves.size());  // A6
      cache.insert(42, made, 0, shifted, 5, ev);
      CHECK(cache.find(42, made, 0, shifted, 5, true) != nullptr);
      CHECK(cache.find(42, made, 0, opponent, 5, true) == nullptr);  // the count equal, the state not
      CHECK(cache.find(42, made, 0, opponent, 5, false) == nullptr);
      CHECK(cache.find(42, 0, 0, opponent, 5, true) == nullptr);
      // MCGS with keys cut to one bit (every key collides): the shifted root's
      // submit edge leads to a node of its own holding the opponent's turn
      // start, never back to the root, and every node's player is its state's.
      SearchParams p = fast();
      p.graph = true;
      p.key_bits = 1;
      p.widening = false;
      const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
      Search search(shifted, p, made);
      search.run(*uniform, Limits{120});
      CHECK_NOTHROW(search.check_invariants());
      std::size_t submits = 0;
      for (NodeId id = 0; id < search.node_count(); ++id) {
        const NodeView n = search.node(id);
        CHECK(n.mover == n.state->to_move());
        for (std::size_t i = 0; i < n.edge_count; ++i) {
          const EdgeView e = search.edge(id, i);
          if (!e.submit || e.child == kNoNode) continue;
          ++submits;
          const NodeView c = search.node(e.child);
          CHECK(e.child != id);
          CHECK(c.mover != n.mover);
          if (id == search.root()) CHECK(*c.state == opponent);
        }
      }
      CHECK(submits > 0);
    }
  }
}

// ---- The review of 2026-11-09, H2: MT-01's checker under Q3 ---------------------------------

TEST(mcts_df_pn_checker_under_q3_holds_the_listing_to_every_successor) {
  // Under Q3's play activation E4's listing keeps one state per action key: the checker's Loss
  // and Draw successor rules decide nothing where its distinct results fall short of
  // count_legal_successors (listing_undecided). Before the fix a false Loss(2) agreed and the true
  // Draw was contradicted at the review's position R; at probe J df-pn's literal class disproved
  // a mate in one the search's solver had proved, and the checker reported the solver.
  RuleOptions q3;
  q3.play_activates = true;
  // A-H1's position: 6 of its 7 successors in E4's listing.
  {
    const GameState s = q3_two_states_one_key();
    for (const SolverClaim::Kind kind : {SolverClaim::Kind::Loss, SolverClaim::Kind::Draw}) {
      DfpnChecker checker;
      DfpnTally tally;
      SolverClaim c;
      c.kind = kind;
      c.distance = kind == SolverClaim::Kind::Loss ? 2 : 0;
      checker.check(s, c, tally);
      CHECK_EQ(tally.listing_undecided, std::size_t{1});
      CHECK_EQ(tally.loss_successors.decided + tally.draw_successors.decided, std::size_t{0});
    }
  }
  // R (White to move): two successors, the listing one; the game tree: neither a Loss within 2.
  {
    const GameState r = game_from_fen({"[1N:0:1:w]", "[2:0:1:b]", "[B1:0:2:w]", "[2:-1:2:w]", "[2:-1:2:b]",
                                       "[2:-2:2:b]", "[K1:-3:2:w]", "[r1:-4:1:b]", "[2:+1:1:b]", "[1N:+1:2:w]",
                                       "[2:+1:2:b]"},
                                      BoardSize{2, 1}, Parity::Odd, q3);
    for (const SolverClaim::Kind kind : {SolverClaim::Kind::Loss, SolverClaim::Kind::Draw}) {
      DfpnChecker checker;
      DfpnTally tally;
      SolverClaim c;
      c.kind = kind;
      c.distance = kind == SolverClaim::Kind::Loss ? 2 : 0;
      checker.check(r, c, tally);
      std::fprintf(stderr, "  R, %s: %zu contradictions, %zu listings undecided, successors decided %zu\n",
                   t5d::tools::claim_kind_name(kind), tally.contradictions.size(), tally.listing_undecided,
                   tally.loss_successors.decided + tally.draw_successors.decided);
      CHECK(tally.contradictions.empty());
      CHECK_EQ(tally.listing_undecided, std::size_t{1});
      CHECK_EQ(tally.loss_successors.decided + tally.draw_successors.decided, std::size_t{0});
    }
  }
  // Probe J: the search's solver proves the mate in one (ply split and flat form; the proof
  // channel on, offline - H41), and the checker finds no contradiction in its claims.
  {
    RuleOptions r;
    r.activation = ActivationRule::Consecutive;
    r.play_activates = true;
    r.mandatory = MandatoryBoards::AllActive;
    r.inactive_history_is_destination = false;
    const GameState j = game_from_fen({"[Q:-0:1:w]", "[1:-0:1:b]", "[R:-0:2:w]", "[q:-0:2:b]", "[K:+0:1:w]",
                                       "[1:+0:1:b]", "[1:+0:2:w]", "[1:+0:2:b]", "[k:+0:3:w]", "[b:+1:1:b]",
                                       "[B:+1:2:w]", "[k:+1:2:b]", "[1:+2:1:w]", "[k:+2:1:b]", "[1:+2:2:w]",
                                       "[k:+2:2:b]", "[1:+3:2:w]", "[1:+3:2:b]", "[1:+4:2:w]", "[K:+4:2:b]",
                                       "[B:+4:3:w]"},
                                      BoardSize{1, 1}, Parity::Even, r);
    const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
    for (const TurnSplit split : {TurnSplit::BoardMove, TurnSplit::Flat}) {
      SearchParams p = fast();
      p.split = split;
      p.proof_channel = true;
      p.hunt = p.settling = false;
      p.asset_map = false;
      Search search(j, p);
      search.run(*uniform, Limits{3000});
      REQUIRE(search.root_solved());
      const SolverClaim claim = t5d::tools::solver_claim(search, search.root());
      std::fprintf(stderr, "  probe J, %s: the solver says %s\n", split == TurnSplit::Flat ? "flat" : "ply",
                   t5d::tools::to_string(claim).c_str());
      CHECK(claim.kind == SolverClaim::Kind::Win);
      CHECK_EQ(claim.distance, 1);
      DfpnChecker checker;
      DfpnTally tally;
      checker.check_search(search, tally);
      for (const std::string& x : tally.contradictions) std::fprintf(stderr, "    %s\n", x.c_str());
      CHECK(tally.contradictions.empty());
      CHECK(tally.certificate_failures.empty());
    }
  }
}

// ---- The review of 2026-11-09, M3: a deadline is its run's alone ----------------------------

TEST(search_deadline_does_not_outlive_its_run) {
  // M3, adopted (review_search_deadline_does_not_outlive_its_run): a run with a deadline long
  // passed, then one without - the second's turn-start checks are exact (the mate in one's
  // checkmate seen), not cut by the first run's deadline (the review's M09: the deadline outlived
  // its run).
  const GameState s = t5d_test::solver::mate_in_one(RuleOptions{});
  SearchParams p = fast();
  p.hunt = p.settling = false;
  p.asset_map = false;
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
  Search search(s, p);
  Limits first;
  first.playouts = std::uint64_t{1} << 40;
  first.seconds = 1e-6;
  search.run(*ev, first);
  search.run(*ev, Limits{200});
  std::fprintf(stderr, "  checkmates %llu, unknown verdicts %llu, mate checks %llu\n",
               static_cast<unsigned long long>(search.stats().checkmates),
               static_cast<unsigned long long>(search.stats().unknown_verdicts),
               static_cast<unsigned long long>(search.stats().mate_checks));
  CHECK(search.stats().checkmates >= 1);
  CHECK_EQ(search.stats().unknown_verdicts, std::uint64_t{0});
}

// ---- The review of 2026-11-09, L1: a solved Win node with winning children at two distances --

TEST(mcts_solver_derives_the_least_win_after_verify) {
  // Search::verify clears an edge's unknown flag without re-deriving its parent, so a solved Win
  // node can hold winning children at two distances: the derivation's least and its first edge at
  // that distance decide (C01 - the greatest - and C14 - the first winning edge, whatever its
  // distance - each pass every other test). The ply split as a tree, the proof channel on
  // (offline, H41), no legality budget (every move unknown), no lazy verification, no widening: the
  // root is solved win 3 through a known edge; verifying its four unknown children, each a mate
  // in one, leaves winners at 1 and 3. The claim must be win 1, and the winning edge's line one
  // action long (C01 said win 3; C14 gave an edge whose line is three moves deep).
  const GameState s = t5d_test::game({"[1K3/B4/1N3/5/1k3:0:1:w]"}, t5d_test::solver::k5x5, RuleOptions{});
  SearchParams p = fast();
  p.proof_channel = true;
  p.hunt = p.settling = false;
  p.asset_map = false;
  p.legality = LegalityOptions::budgeted(0, 0);
  p.verify_unknown = false;
  p.widening = false;
  p.split = TurnSplit::BoardMove;
  const std::unique_ptr<Evaluator> uniform = make_evaluator(BuiltinEvaluator::Uniform);
  Search search(s, p);
  search.run(*uniform, Limits{20000});
  REQUIRE(search.root_solved());
  const std::vector<RootChild> rc = search.root_children();
  std::size_t verified = 0;
  for (std::size_t i = rc.size(); i-- > 0;) {
    if (rc[i].legality != MoveLegality::Unknown) continue;
    if (search.verify(i) == MoveLegality::Legal) ++verified;
  }
  CHECK(verified >= 1);
  CHECK_NOTHROW(search.check_invariants());
  REQUIRE(search.root_solved());
  const NodeId root = search.root();
  const SolverClaim claim = t5d::tools::solver_claim(search, root);
  std::fprintf(stderr, "  %zu unknown root children verified legal; the solver says %s\n", verified,
               t5d::tools::to_string(claim).c_str());
  CHECK(claim.kind == SolverClaim::Kind::Win);
  CHECK_EQ(claim.distance, 1);
  // The winning edge's line as long as its claim: under the ply split its child is the same
  // mover's node, a move into the action - a Win at the root's distance (C14's edge led to a Win(3))
  // - or, across a submit, the opponent's turn start, a Loss one half-turn shorter.
  const std::size_t we = t5d::tools::winning_edge(search, root);
  const NodeId child = search.edge(root, we).child;
  REQUIRE(child != kNoNode);
  const SolverClaim after = t5d::tools::solver_claim(search, child);
  std::fprintf(stderr, "  the winning edge's child: %s\n", t5d::tools::to_string(after).c_str());
  if (search.node(child).mover == search.node(root).mover) {
    CHECK(after.kind == SolverClaim::Kind::Win);
    CHECK_EQ(after.distance, claim.distance);
  } else {
    CHECK(after.kind == SolverClaim::Kind::Loss);
    CHECK_EQ(after.distance, claim.distance - 1);
  }
}

TEST(search_deadline_does_not_reach_a_re_root) {
  // A run's deadline is its own (DeadlineScope; the review of 2026-11-09's M09, re-run 2026-11-23:
  // since run() sets the deadline at its start, a leftover is overwritten before any batch - but
  // a re-root between runs builds the new root's node, and its turn-start check, outside run()).
  // A run whose deadline passes at once, then the mating action played into the search: the new
  // root is the checkmate (E4's verdict), not left Unknown by the passed deadline.
  const GameState s = t5d_test::solver::mate_in_one(RuleOptions{});
  std::vector<Move> mate;
  for (const LegalAction& a : list_legal_actions(s, 1000, Detector::Hypercuboid).actions) {
    if (detect_mate(a.result, Detector::Hypercuboid, SearchBudget::nodes(1'000'000)).verdict == Outcome::Checkmate) {
      mate = a.moves;
      break;
    }
  }
  REQUIRE(!mate.empty());
  SearchParams p = fast();
  p.hunt = p.settling = false;
  p.asset_map = false;
  const std::unique_ptr<Evaluator> ev = make_evaluator(BuiltinEvaluator::Uniform);
  Search search(s, p);
  Limits first;
  first.playouts = std::uint64_t{1} << 40;
  first.seconds = 1e-6;
  search.run(*ev, first);
  search.advance_action(mate);
  std::fprintf(stderr, "  the re-rooted position: terminal %d, unknown verdicts %llu\n",
               static_cast<int>(search.node(search.root()).terminal),
               static_cast<unsigned long long>(search.stats().unknown_verdicts));
  CHECK(search.node(search.root()).terminal == Terminal::Checkmate);
}
