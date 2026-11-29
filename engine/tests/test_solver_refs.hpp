// The references of the solver's cross-check against df-pn (register H41;
// spec §11.1, §15.4; tools/solver_proofs.hpp holds the derivation and the
// comparison, shared with t5d-solver-check and t5d-proof-records): the
// constructed positions, each under a ruleset, and the search's D2 arms the
// check runs under.
//
// Every position is written here from the rulebook (the derivations are in
// test_scanner.cpp and test_mcts.cpp, where the positions were first
// written), or found by the engine's own search and held by df-pn (below) -
// never taken from a game corpus or another implementation's test data.

#ifndef T5D_TEST_SOLVER_REFS_HPP
#define T5D_TEST_SOLVER_REFS_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "solver_proofs.hpp"
#include "t5d/mcts.hpp"
#include "t5d/rules.hpp"
#include "t5d/state.hpp"
#include "test_positions.hpp"

namespace t5d_test::solver {

using t5d::BoardSize;
using t5d::GameState;
using t5d::RuleOptions;

inline constexpr BoardSize k5x5{5, 5};
inline constexpr BoardSize k4x4{4, 4};

// The prover's constructed mates (test_prover.cpp, from test_scanner.cpp).
inline GameState mate_in_one(const RuleOptions& r) { return game({"[k4/4Q/1K3/5/5:0:1:w]"}, k5x5, r); }
inline GameState cross_board_mate(const RuleOptions& r) {
  return game({"[5/Q4/2p2/5/4K:-0:1:w]", "[k4/5/1K3/5/5:+0:1:w]"}, k5x5, r);
}
inline GameState stale_checkmate_in_one(const RuleOptions& r) {
  return game({"[k3K/5/5/5/4R:0:1:w]", "[5/5/5/4P/RR3:+1:1:w]"}, k5x5, r);
}
inline GameState mate_in_two(const RuleOptions& r) { return game({"[5/k4/4R/3R1/4K:0:1:w]"}, k5x5, r); }
inline GameState history_royal_mate(const RuleOptions& r) {
  return game({"[kp1p1/pp2N/5/5/4K:0:1:w]", "[kp1p1/pp2N/5/5/3K1:0:1:b]", "[kp3/pp1pN/5/5/3K1:0:2:w]",
               "[kp3/pp1pN/5/5/4K:0:2:b]", "[kp3/pp2N/3p1/5/4K:0:3:w]"},
              k5x5, r);
}
// The search's solver positions (test_mcts.cpp): every action stalemates;
// every action allows a mate in one.
inline GameState forced_draw(const RuleOptions& r) { return game({"[3k/4/B1qK/4:0:1:w]"}, k4x4, r); }
inline GameState forced_loss(const RuleOptions& r) { return game({"[4/K2b/3n/1k2:0:1:w]"}, k4x4, r); }

// MT-01's review (2026-11-01, M4): positions whose proofs exercise the
// derivation - losses whose defences lose at different speeds (the root's
// Loss(k) the longest defence's, its children at more than one distance) and
// draws other than the forced draw. Found by a seeded random search over 4x4
// set-ups with the search's solver (2026-11-01, issue 409), each claim the
// same under every D2 arm and both Q4 readings, and each held by df-pn in the
// literal class with its proofs certified by E4 - the test re-checks all of it.
inline GameState slow_loss_in_4(const RuleOptions& r) { return game({"[qk2/2K1/p3/4:0:1:w]"}, k4x4, r); }
inline GameState minor_loss_in_4(const RuleOptions& r) { return game({"[4/2N1/2k1/B2K:0:1:b]"}, k4x4, r); }
inline GameState bishop_loss_in_6(const RuleOptions& r) { return game({"[B3/4/k1K1/4:0:1:b]"}, k4x4, r); }
inline GameState knight_loss_in_6(const RuleOptions& r) { return game({"[4/N3/4/1k1K:0:1:b]"}, k4x4, r); }
inline GameState queen_rook_draw(const RuleOptions& r) { return game({"[1q2/2kK/r1B1/4:0:1:b]"}, k4x4, r); }
inline GameState rook_draw(const RuleOptions& r) { return game({"[2k1/1KR1/1r2/4:0:1:b]"}, k4x4, r); }
inline GameState bishop_rook_draw(const RuleOptions& r) { return game({"[4/1B2/KR2/qk2:0:1:b]"}, k4x4, r); }

// The review of 2026-11-29 (the mutation pass's G4): positions whose proofs
// under the tree form with graph search go through PATH-LOCAL nodes - a move
// that fired no gate makes a node of its path's own, inherited, never merged
// (t5d/mcts.hpp) - so that the arm's root is solved only if such a node bounds
// its parent from above. Two mandatory boards: a first move on one board
// shifts no present, captures nothing, gives or answers no check and
// travels nowhere, so its node is path-local; on one board the present gate
// fires at every move, which is why the fourteen constructed positions (one
// board, or a travel that fires the "between" gate) never prove a loss or a
// draw through one. Found by a seeded random search over 4x4 set-ups of two
// mandatory boards (2026-11-29, 1,500 positions: under a mutant that let a
// path-local child prove wins but never bound its parent from above, 196 of
// them lost the arm's root claim), each claim the same under every D2 arm and
// held by df-pn - the test re-checks all of it.
//
// And (the mutation pass's G7) positions whose graph arms prove the root only
// if a TRANSPOSED child - a node another parent reached first, so that the
// edge to it has fewer visits than it has - raises its parent's lower bound
// when it is proven: two mandatory boards, so two move orders meet in one
// node. In the same 1,500 positions, under a mutant whose graph searches let
// no such child raise a lower bound, 89 lost the root claim under the ply
// split's graph and the tree form's (the tree arms, without a graph, kept
// it). The two kings-only wins below decide both: G4 and G7.
inline GameState path_local_loss_in_2(const RuleOptions& r) {
  return game({"[1k2/2K1/3b/4:-0:1:w]", "[4/K3/1p1b/3k:+0:1:w]"}, k4x4, r);
}
inline GameState path_local_loss_in_4(const RuleOptions& r) {
  return game({"[K3/3k/3q/1q2:-0:1:w]", "[4/2Kk/4/4:+0:1:w]"}, k4x4, r);
}
inline GameState kings_win_in_3(const RuleOptions& r) {
  return game({"[4/K3/2k1/4:-0:1:w]", "[1k2/3K/4/4:+0:1:w]"}, k4x4, r);
}
inline GameState kings_win_in_3_apart(const RuleOptions& r) {
  return game({"[1k2/4/3K/4:-0:1:w]", "[2K1/4/4/3k:+0:1:w]"}, k4x4, r);
}

struct Named {
  const char* name;
  GameState state;
  /// The root's claim the solver must derive: "win 1", "loss 4", "draw" -
  /// or empty: not asserted.
  const char* claim = "";
};

/// The positions above whose proofs rest on the tree form's graph features
/// (G4, and G7 below), under `rules`.
inline std::vector<Named> graph_decided(const RuleOptions& rules) {
  return {{"path_local_loss_in_2", path_local_loss_in_2(rules), "loss 2"},
          {"path_local_loss_in_4", path_local_loss_in_4(rules), "loss 4"},
          {"kings_win_in_3", kings_win_in_3(rules), "win 3"},
          {"kings_win_in_3_apart", kings_win_in_3_apart(rules), "win 3"}};
}

/// The fourteen constructed positions under `rules`.
inline std::vector<Named> constructed(const RuleOptions& rules) {
  return {{"mate_in_one", mate_in_one(rules), "win 1"},
          {"cross_board_mate", cross_board_mate(rules), "win 1"},
          {"stale_checkmate_in_one", stale_checkmate_in_one(rules), "win 1"},
          {"mate_in_two", mate_in_two(rules), "win 3"},
          {"history_royal_mate", history_royal_mate(rules), "win 1"},
          {"forced_draw", forced_draw(rules), "draw"},
          {"forced_loss", forced_loss(rules), "loss 2"},
          {"slow_loss_in_4", slow_loss_in_4(rules), "loss 4"},
          {"minor_loss_in_4", minor_loss_in_4(rules), "loss 4"},
          {"bishop_loss_in_6", bishop_loss_in_6(rules), "loss 6"},
          {"knight_loss_in_6", knight_loss_in_6(rules), "loss 6"},
          {"queen_rook_draw", queen_rook_draw(rules), "draw"},
          {"rook_draw", rook_draw(rules), "draw"},
          {"bishop_rook_draw", bishop_rook_draw(rules), "draw"}};
}

/// The search's D2 arms the solver is checked under (SearchParams::split):
/// the ply split, the tree form and the flat form, each as a tree and as
/// MCGS's graph. The tree form runs under graph search since the 2026-11-15
/// review's decision 10 (only evaluated nodes are graph nodes: t5d/mcts.hpp;
/// before it the combination was refused, and these arms had none for it).
struct Arm {
  const char* name;
  t5d::mcts::TurnSplit split;
  bool graph;
};

/// Which graph arms a check runs beside the three trees.
enum class Graphs : std::uint8_t {
  None,      ///< the three trees alone
  TreeForm,  ///< ... and the tree form's graph
  All,       ///< ... and every split's graph
};

/// The tree form under graph search: the arm decision 10 added, which the
/// checks count apart (their baselines are the other arms').
inline bool tree_form_graph(const Arm& arm) noexcept {
  return arm.split == t5d::mcts::TurnSplit::Tree && arm.graph;
}

/// The arms, the trees first and the tree form's graph last - so that on each
/// position the arms before it meet a df-pn memo no question of its own has
/// filled.
inline std::vector<Arm> arms(Graphs graphs) {
  using t5d::mcts::TurnSplit;
  std::vector<Arm> out{{"ply split", TurnSplit::BoardMove, false},
                       {"tree form", TurnSplit::Tree, false},
                       {"flat form", TurnSplit::Flat, false}};
  if (graphs == Graphs::All) {
    out.push_back({"ply split, graph", TurnSplit::BoardMove, true});
    out.push_back({"flat form, graph", TurnSplit::Flat, true});
  }
  if (graphs != Graphs::None) out.push_back({"tree form, graph", TurnSplit::Tree, true});
  return out;
}

}  // namespace t5d_test::solver

#endif  // T5D_TEST_SOLVER_REFS_HPP
