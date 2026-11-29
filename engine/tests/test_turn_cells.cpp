// The arithmetic of design spec 15.3's two turn rows (tools/turn_cells.hpp,
// tools/turngen_time.hpp; t5d-tree-count --by-range, t5d-turngen-time): the
// cells to the boundary (an off-by-one fails here), the median and the 95th
// percentile, which turn starts of a record are taken, the tree form's two
// ratios, a position's figures over its rounds and a cell's over its
// positions - and both tools run on records written here (the engine's tests
// read no corpus): their figures are the arithmetic of the counts and times
// they list. Arithmetic, never a speed: the machine running the tests is
// shared, and a test is not a measurement.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#endif

#include "sixb_roots.hpp"
#include "t5d/movegen.hpp"
#include "t5d/search.hpp"
#include "t5d/turngen.hpp"
#include "t5d/variants.hpp"
#include "test_framework.hpp"
#include "turn_cells.hpp"
#include "turngen_time.hpp"

#ifndef T5D_TEST_SCRATCH
#error "T5D_TEST_SCRATCH: a directory the tests may write"
#endif
#if !defined(T5D_TREE_COUNT_EXE) || !defined(T5D_TURNGEN_TIME_EXE)
#error "T5D_TREE_COUNT_EXE, T5D_TURNGEN_TIME_EXE: the paths of the two tools"
#endif

namespace cells = t5d::tools::cells;
namespace tt = t5d::tools::turngen_time;

namespace {

// Three Standard games, written here. A: six actions; B: four; C plays an
// illegal action third (the king to e3), so it stops after two.
const char* const kRecordA = "1. e3 / e6\n2. Nf3 / Nf6\n3. Nc3 / Nc6\n";
const char* const kRecordB = "1. d3 / d6\n2. Nd2 / Nd7\n";
const char* const kRecordC = "1. e3 / e6\n2. Ke3 / Nf6\n";
// A Standard - Two Timelines game of four actions (the engine's own
// testdata/turn-width/two-timelines.5dpgn): its turn starts 0 to 2 have two
// mandatory boards; its 3 - after White's branch to (+1T1) - one mandatory
// board of three playable.
const char* const kTwoTimelines =
    "[Board \"Standard - Two Timelines\"]\n[Mode \"5D\"]\n\n"
    "1. (-0T1)e3 (+0T1)e3 / (+0T1)Nb8>(-0T1)b6\n"
    "2. (+0T2)Ng1>>(+0T1)g3 (-0T2)d3 / (+1T1)e6 (-0T2)d6\n";

void write(const std::string& path, const std::string& bytes) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) throw std::runtime_error("cannot write " + path);
  std::fwrite(bytes.data(), 1, bytes.size(), f);
  std::fclose(f);
}

std::string read_all(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

std::string quoted(const std::string& s) { return "\"" + s + "\""; }

// Runs `exe` with `args`, standard output and error to files; the exit status.
int run_tool(const std::string& exe, const std::vector<std::string>& args, const std::filesystem::path& out,
             const std::filesystem::path& err) {
  std::string command = quoted(std::filesystem::path(exe).make_preferred().string());
  for (const std::string& a : args) command += " " + quoted(a);
  command += " > " + quoted(out.string()) + " 2> " + quoted(err.string());
#if defined(_WIN32)
  command = "\"" + command + "\"";
#endif
  std::fflush(nullptr);
  const int status = std::system(command.c_str());
#if !defined(_WIN32)
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#else
  return status;
#endif
}

// The number after `key` in `json` at or after `from` and before `end`; NaN
// if there is none.
double number_after(const std::string& json, const std::string& key, std::size_t from, std::size_t end) {
  const std::size_t at = json.find(key, from);
  if (at == std::string::npos || at >= end) return std::nan("");
  return std::strtod(json.c_str() + at + key.size(), nullptr);
}

// The records above in a scratch directory of the test's own: their refs, in
// the order A, B, C.
std::vector<t5d::tools::RecordRef> written_records(const char* directory) {
  const std::string dir = (std::filesystem::path(T5D_TEST_SCRATCH) / directory).string();
  std::filesystem::create_directories(dir);
  write(dir + "/a.5dpgn", kRecordA);
  write(dir + "/b.5dpgn", kRecordB);
  write(dir + "/c.5dpgn", kRecordC);
  return {{"a", dir + "/a.5dpgn"}, {"b", dir + "/b.5dpgn"}, {"c", dir + "/c.5dpgn"}};
}

tt::Sample sample(double t1, double t8, double t32, std::vector<double> steps) {
  tt::Sample s;
  s.first[0] = t1;
  s.first[1] = t8;
  s.first[2] = t32;
  s.steps = std::move(steps);
  s.turns = t32 >= 0 ? std::size_t{32} : t8 >= 0 ? std::size_t{8} : t1 >= 0 ? std::size_t{1} : std::size_t{0};
  return s;
}

bool near(double a, double b, double tolerance = 1e-12) { return std::abs(a - b) <= tolerance; }

}  // namespace

TEST(turn_cells_ranges_classes_and_cells_to_the_boundary) {
  // The ranges are 6b'''s.
  CHECK_EQ(cells::range_of(1), 0);
  CHECK_EQ(cells::range_of(49), 0);
  CHECK_EQ(cells::range_of(50), 1);
  CHECK_EQ(cells::range_of(99), 1);
  CHECK_EQ(cells::range_of(100), 2);
  CHECK_EQ(cells::range_of(199), 2);
  CHECK_EQ(cells::range_of(200), 3);
  CHECK_EQ(cells::range_of(5000), 3);
  CHECK_EQ(std::string(cells::range_name(0)), std::string("< 50 boards"));
  CHECK_EQ(std::string(cells::range_name(3)), std::string("200+"));
  // The mandatory classes: 1, 2, 3, 4 or more; none is no class.
  CHECK_EQ(cells::mandatory_class(0), -1);
  CHECK_EQ(cells::mandatory_class(-3), -1);
  CHECK_EQ(cells::mandatory_class(1), 0);
  CHECK_EQ(cells::mandatory_class(2), 1);
  CHECK_EQ(cells::mandatory_class(3), 2);
  CHECK_EQ(cells::mandatory_class(4), 3);
  CHECK_EQ(cells::mandatory_class(17), 3);
  CHECK_EQ(std::string(cells::mandatory_name(0)), std::string("1"));
  CHECK_EQ(std::string(cells::mandatory_name(3)), std::string("4+"));
  // A cell is a range and a class.
  CHECK_EQ(cells::kCells, 16);
  CHECK_EQ(cells::cell_of(49, 1), 0);
  CHECK_EQ(cells::cell_of(49, 4), 3);
  CHECK_EQ(cells::cell_of(50, 1), 4);
  CHECK_EQ(cells::cell_of(50, 2), 5);
  CHECK_EQ(cells::cell_of(199, 3), 10);
  CHECK_EQ(cells::cell_of(200, 9), 15);
  CHECK_EQ(cells::cell_of(10, 0), -1);
}

TEST(turn_cells_summary_is_the_median_and_the_95th_percentile) {
  // Linear interpolation between the order statistics at q (n - 1).
  const std::vector<double> five{1, 2, 3, 4, 5};
  CHECK(near(cells::quantile(five, 0.5), 3.0));
  CHECK(near(cells::quantile(five, 0.95), 4.8));
  CHECK(near(cells::quantile(five, 0.0), 1.0));
  CHECK(near(cells::quantile(five, 1.0), 5.0));
  CHECK_EQ(cells::quantile({}, 0.5), 0.0);
  std::vector<double> hundred_and_one;
  for (int i = 101; i >= 1; --i) hundred_and_one.push_back(i);  // given unsorted
  const cells::Summary s = cells::summarise(hundred_and_one);
  CHECK_EQ(s.n, std::size_t{101});
  CHECK(near(s.median, 51.0));
  CHECK(near(s.p95, 96.0));
  CHECK(near(s.min, 1.0));
  CHECK(near(s.max, 101.0));
  CHECK(near(s.mean, 51.0));
  const cells::Summary two = cells::summarise({3.0, 1.0});
  CHECK(near(two.median, 2.0));
  CHECK(near(two.p95, 2.9));
  CHECK(near(cells::summarise({1.0, 2.0, 9.0}).mean, 4.0));  // the mean, not the median (2)
  const cells::Summary one = cells::summarise({7.0});
  CHECK(near(one.median, 7.0) && near(one.p95, 7.0) && near(one.min, 7.0) && near(one.max, 7.0));
  const cells::Summary none = cells::summarise({});
  CHECK_EQ(none.n, std::size_t{0});
  CHECK_EQ(none.median, 0.0);
  CHECK_EQ(none.p95, 0.0);
  CHECK_EQ(none.mean, 0.0);
}

TEST(turn_cells_the_tree_forms_two_ratios) {
  // 400 evaluations: the root, 141 complete turns and 258 mid-turn leaves -
  // each complete turn cost (141 + 258) / 141 evaluations; 120 nodes
  // expanded without the network.
  cells::TreeCounts c;
  c.evaluations = 400;
  c.turn_starts_evaluated = 142;
  c.mid_turn_evaluated = 258;
  c.inherited = 120;
  CHECK(cells::has_complete_turn(c));
  CHECK(near(cells::evaluations_per_complete_turn(c), 399.0 / 141.0));
  CHECK(near(cells::inherited_per_evaluation(c), 0.3));
  // No gate: every evaluation is a turn start's - exactly one per complete turn.
  cells::TreeCounts none;
  none.evaluations = 400;
  none.turn_starts_evaluated = 400;
  none.inherited = 700;
  CHECK_EQ(cells::evaluations_per_complete_turn(none), 1.0);
  CHECK(near(cells::inherited_per_evaluation(none), 1.75));
  // Ten complete turns and twenty mid-turn evaluations: 3 a complete turn -
  // what the ply split gives if each of ten two-move turns had its two
  // mid-turn nodes to itself.
  cells::TreeCounts ply;
  ply.evaluations = 31;
  ply.turn_starts_evaluated = 11;
  ply.mid_turn_evaluated = 20;
  CHECK(near(cells::evaluations_per_complete_turn(ply), 3.0));
  CHECK_EQ(cells::inherited_per_evaluation(ply), 0.0);
  // But the figure is an aggregate over the tree, not a count along a path
  // (review finding M3): under the ply split, a two-board turn start S, its
  // move m1 to M1, then m2a to M2a and m2b to M2b, each submitted to a turn
  // start evaluated - two complete turns sharing M1, three mid-turn
  // evaluations: 2.5, not two moves plus one.
  cells::TreeCounts shared;
  shared.evaluations = 6;
  shared.turn_starts_evaluated = 3;
  shared.mid_turn_evaluated = 3;
  CHECK(near(cells::evaluations_per_complete_turn(shared), 2.5));
  // The root alone: no complete turn, no figure; no evaluation, no ratio.
  cells::TreeCounts root;
  root.evaluations = 1;
  root.turn_starts_evaluated = 1;
  CHECK(!cells::has_complete_turn(root));
  CHECK_EQ(cells::evaluations_per_complete_turn(root), 0.0);
  CHECK_EQ(cells::inherited_per_evaluation(cells::TreeCounts{}), 0.0);
}

TEST(turn_cells_takes_the_turn_starts_its_options_say) {
  const std::vector<t5d::tools::RecordRef> refs = written_records("turn-cells-select");
  // Every second turn start, no cap that binds: A's 0, 2, 4; B's 2 - its 0 is
  // the Standard start, A's 0 again; C none - it stops at its third action,
  // and its turn starts 0 and 1 (C opens as A does, 1. e3 / e6) are A's.
  cells::SelectOptions o;
  o.every = 2;
  o.max_per_cell = 10;
  o.per_record = 10;
  const cells::StartSelection every_second = cells::select_turn_starts(refs, o);
  CHECK_EQ(every_second.records, std::size_t{3});
  CHECK_EQ(every_second.stopped_early, std::size_t{1});
  CHECK_EQ(every_second.turn_starts, std::size_t{6 + 4 + 2});  // each record's last position is not one
  CHECK_EQ(every_second.no_mandatory, std::size_t{0});
  CHECK_EQ(every_second.duplicates, std::size_t{2});  // B's 0 and C's 0: the start, met in A
  CHECK_EQ(every_second.eligible[0], std::size_t{4});
  REQUIRE_EQ(every_second.starts.size(), std::size_t{4});
  const char* const records[4] = {"a", "a", "a", "b"};
  const std::size_t actions[4] = {0, 2, 4, 2};
  for (std::size_t i = 0; i < 4; ++i) {
    const cells::TurnStart& s = every_second.starts[i];
    CHECK_EQ(s.record, std::string(records[i]));
    CHECK_EQ(s.action, actions[i]);
    CHECK_EQ(s.boards, static_cast<int>(actions[i]) + 1);  // a board a half-turn on one timeline
    CHECK_EQ(s.mandatory, 1);
    CHECK_EQ(s.playable, std::size_t{1});
    CHECK_EQ(s.cell, 0);
    CHECK_EQ(static_cast<int>(s.state.multiverse().board_count()), s.boards);
  }
  // One of a record in a cell: the middle one of the record's eligible turn
  // starts there - A's 2 (of 0, 2, 4), B's 2 (its only one); C has none.
  o.per_record = 1;
  const cells::StartSelection one_each = cells::select_turn_starts(refs, o);
  REQUIRE_EQ(one_each.starts.size(), std::size_t{2});
  CHECK_EQ(one_each.starts[0].record + one_each.starts[1].record, std::string("ab"));
  CHECK_EQ(one_each.starts[0].action, std::size_t{2});
  CHECK_EQ(one_each.starts[1].action, std::size_t{2});
  CHECK_EQ(one_each.eligible[0], std::size_t{4});  // eligible is not what was taken
  // Two in a cell at most, every turn start: A's six spread over the two -
  // the middles of 0-2 and 3-5, its 1 and 4 - fill it.
  o = cells::SelectOptions{};
  o.every = 1;
  o.max_per_cell = 2;
  o.per_record = 10;
  const cells::StartSelection capped = cells::select_turn_starts(refs, o);
  REQUIRE_EQ(capped.starts.size(), std::size_t{2});
  CHECK_EQ(capped.starts[0].record + capped.starts[1].record, std::string("aa"));
  CHECK_EQ(capped.starts[0].action, std::size_t{1});
  CHECK_EQ(capped.starts[1].action, std::size_t{4});
  CHECK_EQ(capped.eligible[0], std::size_t{6 + 3});  // A's six, B's 1 to 3; B's 0 and C's 0, 1 met before
  CHECK_EQ(capped.duplicates, std::size_t{3});
  // From action 3: A's 3, 4, 5 and B's 3.
  o.max_per_cell = 10;
  o.min_action = 3;
  const cells::StartSelection late = cells::select_turn_starts(refs, o);
  REQUIRE_EQ(late.starts.size(), std::size_t{4});
  CHECK_EQ(late.starts[0].action, std::size_t{3});
  CHECK_EQ(late.starts[3].record, std::string("b"));
  CHECK_EQ(late.duplicates, std::size_t{0});
  // A record that cannot be read is counted and gives nothing.
  const cells::StartSelection missing = cells::select_turn_starts({{"x", "no-such-record.5dpgn"}}, o);
  CHECK_EQ(missing.records, std::size_t{1});
  CHECK_EQ(missing.stopped_early, std::size_t{1});
  CHECK(missing.starts.empty());
  // The options' least values.
  for (int which = 0; which < 4; ++which) {
    cells::SelectOptions bad;
    (which == 0 ? bad.every : which == 1 ? bad.max_per_cell : which == 2 ? bad.per_record : bad.min_action) =
        which == 3 ? -1 : 0;
    CHECK_THROWS_AS(cells::select_turn_starts(refs, bad), std::invalid_argument);
  }
}

TEST(turn_cells_takes_a_position_the_records_share_once) {
  // Review finding H1 (lane/engine's re-audit gaps): four Standard games that
  // open alike - the human games are all one variant, so every record's start
  // is one position, and openings repeat - under the tools' defaults (every
  // 4th action, one of a record in a cell). Before, each record gave its
  // action 0 - the same position - to the cell "< 50 boards, 1 mandatory",
  // which filled with copies of the start. Now a position is taken once,
  // where it is first met; its later occurrences are counted as duplicates.
  const std::string dir = (std::filesystem::path(T5D_TEST_SCRATCH) / "turn-cells-shared").string();
  std::filesystem::create_directories(dir);
  // All four share 1. e3 / e6 2. Nf3 / Nf6 (actions 0 to 4); P and Q share
  // 3. Nc3 / Nc6 as well (to action 6), then go apart at 4.; R and S leave
  // the others at 3.
  const char* const texts[4] = {
      "1. e3 / e6\n2. Nf3 / Nf6\n3. Nc3 / Nc6\n4. Bb5 / Bb4\n5. a3 / a6\n",
      "1. e3 / e6\n2. Nf3 / Nf6\n3. Nc3 / Nc6\n4. Be2 / Be7\n5. h3 / h6\n",
      "1. e3 / e6\n2. Nf3 / Nf6\n3. d3 / d6\n4. Be2 / Be7\n5. h3 / h6\n",
      "1. e3 / e6\n2. Nf3 / Nf6\n3. b3 / b6\n4. Bb2 / Bb7\n5. a3 / a6\n",
  };
  const char* const names[4] = {"p", "q", "r", "s"};
  std::vector<t5d::tools::RecordRef> refs;
  for (int i = 0; i < 4; ++i) {
    write(dir + "/" + names[i] + ".5dpgn", texts[i]);
    refs.push_back({names[i], dir + "/" + names[i] + ".5dpgn"});
  }
  // Every 2nd action, nothing capped: P's 0, 2, 4, 6, 8; Q's 8 (its 0 to 6 are
  // P's); R's 6, 8 and S's 6, 8 (their 0, 2, 4 are P's).
  cells::SelectOptions o;
  o.every = 2;
  o.max_per_cell = 100;
  o.per_record = 100;
  const cells::StartSelection all = cells::select_turn_starts(refs, o);
  CHECK_EQ(all.records, std::size_t{4});
  CHECK_EQ(all.stopped_early, std::size_t{0});
  CHECK_EQ(all.turn_starts, std::size_t{4 * 10});  // 10 actions each: a turn start before each
  CHECK_EQ(all.duplicates, std::size_t{4 + 3 + 3});
  CHECK_EQ(all.eligible[0], std::size_t{5 + 1 + 2 + 2});
  REQUIRE_EQ(all.starts.size(), std::size_t{10});
  const std::string want = "p0 p2 p4 p6 p8 q8 r6 r8 s6 s8";
  std::string got;
  for (const cells::TurnStart& s : all.starts) {
    got += (got.empty() ? "" : " ") + s.record + std::to_string(s.action);
  }
  CHECK_EQ(got, want);
  // No two taken positions alike - by the key and by the states themselves.
  for (std::size_t i = 0; i < all.starts.size(); ++i) {
    for (std::size_t j = i + 1; j < all.starts.size(); ++j) {
      CHECK(!(all.starts[i].state == all.starts[j].state));
      CHECK(all.starts[i].state.zobrist() != all.starts[j].state.zobrist());
    }
  }
  // The tools' defaults (every 4th action, one of a record in a cell, the
  // middle one of its eligible turn starts there): P's 4 (of 0, 4, 8); Q's,
  // R's and S's 0 and 4 are P's, so each gives its 8 - never the start four
  // times.
  o = cells::SelectOptions{};
  const cells::StartSelection defaults = cells::select_turn_starts(refs, o);
  REQUIRE_EQ(defaults.starts.size(), std::size_t{4});
  got.clear();
  for (const cells::TurnStart& s : defaults.starts) {
    got += (got.empty() ? "" : " ") + s.record + std::to_string(s.action);
  }
  CHECK_EQ(got, std::string("p4 q8 r8 s8"));
  CHECK_EQ(defaults.duplicates, std::size_t{2 + 2 + 2});  // Q's, R's and S's 0 and 4 are P's
  CHECK_EQ(defaults.eligible[0], std::size_t{3 + 1 + 1 + 1});
}

TEST(turngen_time_a_positions_figure_is_the_median_over_its_rounds) {
  CHECK_EQ(tt::turns_asked(tt::Options{}), std::size_t{32});  // k0 16 + 16 steps: the greatest k
  tt::Options wide;
  wide.k0 = 30;
  wide.widen = 10;
  CHECK_EQ(tt::turns_asked(wide), std::size_t{40});
  wide.k0 = wide.widen = 0;
  CHECK_EQ(tt::turns_asked(wide), std::size_t{32});

  const std::vector<tt::Sample> rounds{sample(0.001, 0.010, 0.050, {1e-4, 2e-4}),
                                       sample(0.003, 0.012, 0.040, {3e-4, 1e-4}),
                                       sample(0.002, 0.011, 0.045, {2e-4, 6e-4})};
  const tt::PositionFigures f = tt::position_figures(30, 2, rounds);
  CHECK_EQ(f.boards, 30);
  CHECK_EQ(f.mandatory, 2);
  CHECK_EQ(f.turns, std::size_t{32});
  CHECK(near(f.first[0], 0.002));
  CHECK(near(f.first[1], 0.011));
  CHECK(near(f.first[2], 0.045));
  REQUIRE_EQ(f.steps.size(), std::size_t{2});
  CHECK(near(f.steps[0], 2e-4));  // each step's own median - not the rounds' means
  CHECK(near(f.steps[1], 2e-4));
  // Fewer than 32 turns: no time to 32, in any round; the times it has stand.
  std::vector<tt::Sample> few{sample(0.004, 0.02, -1, {}), sample(0.006, 0.03, -1, {})};
  few[0].exhausted = few[1].exhausted = true;
  const tt::PositionFigures g = tt::position_figures(40, 1, few);
  CHECK(near(g.first[0], 0.005));
  CHECK(near(g.first[1], 0.025));
  CHECK(g.first[2] < 0);
  CHECK(g.exhausted && !g.stopped);
  CHECK(g.steps.empty());
  CHECK_EQ(g.turns, std::size_t{8});
  // No round: no figure.
  const tt::PositionFigures empty = tt::position_figures(10, 1, {});
  CHECK(empty.first[0] < 0 && empty.steps.empty());
}

TEST(turngen_time_a_cells_figures_are_over_its_positions_and_their_steps) {
  const auto position = [](int boards, int mandatory, double t1, double t8, double t32, std::vector<double> steps) {
    tt::PositionFigures p;
    p.boards = boards;
    p.mandatory = mandatory;
    p.first[0] = t1;
    p.first[1] = t8;
    p.first[2] = t32;
    p.steps = std::move(steps);
    return p;
  };
  std::vector<tt::PositionFigures> all{
      position(30, 1, 0.002, 0.011, 0.045, {2e-4, 4e-4}),  // < 50, one mandatory board: every turn
      position(40, 1, 0.004, 0.020, -1, {6e-4}),           // ... ran out before turn 32
      position(45, 2, 0.010, -1, -1, {}),                  // < 50, two: stopped before turn 8
      position(120, 1, 0.5, 0.6, 0.7, {1e-3}),             // 100-199
      position(10, 0, 0.1, 0.1, 0.1, {}),                  // no mandatory board: in no cell
  };
  all[1].exhausted = true;
  all[2].stopped = true;

  const tt::CellFigures one = tt::cell_figures(all, 0, 0);
  CHECK_EQ(one.positions, std::size_t{2});
  CHECK_EQ(one.reached[0], std::size_t{2});
  CHECK_EQ(one.reached[1], std::size_t{2});
  CHECK_EQ(one.reached[2], std::size_t{1});
  CHECK_EQ(one.exhausted, std::size_t{1});
  CHECK_EQ(one.stopped, std::size_t{0});
  CHECK(near(one.first[0].median, 0.003));
  CHECK(near(one.first[0].p95, 0.002 + 0.95 * 0.002));
  CHECK(near(one.first[1].median, 0.0155));
  CHECK_EQ(one.first[2].n, std::size_t{1});  // only the positions that reached turn 32
  CHECK(near(one.first[2].median, 0.045));
  // The step time is over every step of every position: 2e-4, 4e-4, 6e-4.
  CHECK_EQ(one.step.n, std::size_t{3});
  CHECK(near(one.step.median, 4e-4));
  CHECK(near(one.step.p95, 4e-4 + 0.9 * 2e-4));
  CHECK(near(one.step.mean, 4e-4));
  CHECK_EQ(one.widening_positions, std::size_t{2});

  const tt::CellFigures two = tt::cell_figures(all, 0, 1);
  CHECK_EQ(two.positions, std::size_t{1});
  CHECK_EQ(two.reached[0], std::size_t{1});
  CHECK_EQ(two.reached[1], std::size_t{0});
  CHECK_EQ(two.first[1].n, std::size_t{0});
  CHECK_EQ(two.stopped, std::size_t{1});
  CHECK_EQ(two.step.n, std::size_t{0});
  CHECK_EQ(two.widening_positions, std::size_t{0});

  // A range over every mandatory count: its three positions, never another range's.
  const tt::CellFigures range = tt::cell_figures(all, 0, -1);
  CHECK_EQ(range.positions, std::size_t{3});
  CHECK_EQ(range.reached[0], std::size_t{3});
  CHECK(near(range.first[0].median, 0.004));
  CHECK_EQ(range.reached[2], std::size_t{1});
  CHECK_EQ(tt::cell_figures(all, 1, -1).positions, std::size_t{0});
  CHECK_EQ(tt::cell_figures(all, 2, -1).positions, std::size_t{1});
  CHECK(near(tt::cell_figures(all, 2, 0).first[2].median, 0.7));
}

TEST(turngen_time_times_a_generator_as_it_runs) {
  // On the Very Small start (one board: every turn one move), with scores of
  // the tool's own: the run emits what a plain generator emits, in the turns
  // asked; its times to turns 1 and 8 are in order; its widening steps are
  // the next()s after the first k0. A node budget of 1 stops it before a turn.
  const t5d::GameState s = t5d::variant_start(*t5d::find_variant("Very Small"));
  const tt::HashScorer scorer(7, 3.0);
  std::size_t legal = 0;
  {
    t5d::TurnGenerator plain(s, scorer, t5d::TurnUnit::Successors);
    while (plain.next()) ++legal;
  }
  REQUIRE(legal >= 4);
  tt::Options o;
  o.k0 = 2;
  o.widen = 3;
  const tt::Sample run = tt::time_generator(s, scorer, o);
  const std::size_t most = tt::turns_asked(o);
  CHECK_EQ(run.turns, std::min(legal, most));
  CHECK_EQ(run.exhausted, legal < most);
  CHECK(!run.stopped);
  CHECK(run.nodes > 0);
  CHECK(run.first[0] > 0);
  for (int i = 1; i < tt::kFirsts; ++i) {
    if (legal >= tt::kFirst[i]) {
      CHECK(run.first[i] >= run.first[i - 1]);
    } else {
      CHECK(run.first[i] < 0);
    }
  }
  const std::size_t steps_wanted = run.turns - 2 < 3 ? run.turns - 2 : std::size_t{3};
  CHECK_EQ(run.steps.size(), steps_wanted);
  double steps = 0;
  for (const double x : run.steps) {
    CHECK(x >= 0);
    steps += x;
  }
  // The steps lie inside the run: turns 3 to 5 are among the first 8, so
  // together they take no longer than turn 8 took from the construction.
  if (run.first[1] >= 0) {
    CHECK(steps <= run.first[1]);
  }
  // The widening steps are the next()s after the first k0 turns, never turn
  // k0 itself (the mutation pass's T13: with k0 = 2, widen = 3 and 20 turns
  // the count was 3 either way): with k0 one short of every legal turn, one
  // step - the last turn - and with k0 at every legal turn, none.
  tt::Options edge = o;
  edge.k0 = legal - 1;
  edge.widen = 8;
  CHECK_EQ(tt::time_generator(s, scorer, edge).steps.size(), std::size_t{1});
  edge.k0 = legal;
  CHECK(tt::time_generator(s, scorer, edge).steps.empty());
  // The clock starts before the generator's construction (issue 419 (b); the
  // mutation pass's T12: started after it, no test saw the difference). A
  // scorer that spins a millisecond on each of the calls the construction
  // makes - counted on a probe first - and on none after: the time to turn 1
  // is at least those milliseconds. A lower bound, so a loaded machine cannot
  // fail it; with the clock started after the construction it reads the
  // next()s alone, which call no spinning score.
  struct Spinning final : t5d::TurnScorer {
    explicit Spinning(int spins) : left(spins) {}
    mutable int calls = 0;
    mutable int left;
    void spin() const {
      ++calls;
      if (left <= 0) return;
      --left;
      const auto t = std::chrono::steady_clock::now();
      while (std::chrono::steady_clock::now() - t < std::chrono::milliseconds(1)) {
      }
    }
    double leave(int) const override {
      spin();
      return 0;
    }
    double move(const t5d::Move&, int) const override {
      spin();
      return 0;
    }
  };
  Spinning probe(0);
  { const t5d::TurnGenerator made(s, probe, o.unit, t5d::SearchBudget::nodes(o.generator_nodes)); }
  REQUIRE(probe.calls > 0);
  Spinning slow(probe.calls);
  const tt::Sample spun = tt::time_generator(s, slow, o);
  REQUIRE(spun.first[0] >= 0);
  CHECK(spun.first[0] >= static_cast<double>(probe.calls) * 1e-3);
  tt::Options starved = o;
  starved.generator_nodes = 1;
  const tt::Sample none = tt::time_generator(s, scorer, starved);
  CHECK(none.stopped && !none.exhausted);
  CHECK(none.turns < run.turns);
  CHECK(none.first[tt::kFirsts - 1] < 0);
  if (none.turns == 0) {
    CHECK(none.first[0] < 0 && none.steps.empty());
  }

  // The scores: a function of the seed and the option alone, within the scale;
  // scale 0 scores every option 0.
  t5d::Move a;
  a.from_timeline = 0;
  a.from_half_turn = 1;
  a.to_timeline = 0;
  a.to_half_turn = 1;
  a.from_square = 4;
  a.to_square = 12;
  t5d::Move b = a;
  b.to_square = 20;
  CHECK_EQ(scorer.move(a, 0), tt::HashScorer(7, 3.0).move(a, 0));
  CHECK(scorer.move(a, 0) != scorer.move(b, 0));
  CHECK(scorer.move(a, 0) != scorer.move(a, 1));  // the board it is scored on
  CHECK(scorer.move(a, 0) != tt::HashScorer(8, 3.0).move(a, 0));
  CHECK(scorer.leave(0) != scorer.leave(1));
  for (int t = -8; t <= 8; ++t) {
    CHECK(std::abs(scorer.leave(t)) <= 3.0);
    CHECK(std::abs(scorer.move(a, t)) <= 3.0);
  }
  const tt::HashScorer flat(7, 0.0);
  CHECK_EQ(flat.move(a, 0), 0.0);
  CHECK_EQ(flat.leave(3), 0.0);
}

TEST(turngen_time_seeds_a_position_by_itself_and_counts_a_refusal) {
  // Review finding L4: a position's scorer is seeded by the printed seed and
  // the position (its 5D Zobrist key) - never by its place in the list - so
  // the same position scores alike in any selection.
  const t5d::GameState start = t5d::variant_start(*t5d::find_variant("Very Small"));
  const t5d::GameState copy = start;
  t5d::GameState other = start;
  {
    t5d::TurnGenerator g(start, tt::HashScorer(1, 0.0), t5d::TurnUnit::Successors);
    const std::optional<t5d::GeneratedTurn> first = g.next();
    REQUIRE(first.has_value());
    other = first->result;
  }
  CHECK_EQ(tt::position_seed(1, start), tt::position_seed(1, copy));
  CHECK(tt::position_seed(1, start) != tt::position_seed(2, start));
  CHECK(tt::position_seed(1, start) != tt::position_seed(1, other));
  // Review finding L5: a state the generator refuses - here, one move made on
  // the only board, so the obligations are met (no turn start) - is a counted
  // refusal with nothing timed, not an exception that ends the run.
  t5d::GameState mid = start;
  t5d::MoveList moves;
  t5d::generate_moves(mid, moves);
  REQUIRE(!moves.empty());
  mid.apply(moves[0]);
  const tt::Sample refused = tt::time_generator(mid, tt::HashScorer(1, 3.0), tt::Options{});
  CHECK(!refused.refused.empty());
  CHECK_EQ(refused.turns, std::size_t{0});
  CHECK(refused.first[0] < 0 && refused.steps.empty());
  CHECK(tt::time_generator(start, tt::HashScorer(1, 3.0), tt::Options{}).refused.empty());
  // A refused position has no figure and is in no cell.
  const tt::PositionFigures f = tt::position_figures(1, 1, {refused});
  CHECK_EQ(f.refused, refused.refused);
  CHECK(f.first[0] < 0);
  CHECK_EQ(tt::cell_figures({f}, 0, 0).positions, std::size_t{0});
  CHECK_EQ(tt::cell_figures({f}, 0, -1).positions, std::size_t{0});
}

TEST(tree_count_exe_by_range_counts_what_it_lists) {
  // t5d-tree-count --by-range on records A and B and a Standard - Two
  // Timelines game: two turn starts of each record in a cell, spread over the
  // record's eligible ones - A's actions 1 and 4 of 0-5 and B's 1 and 3 of 1-3
  // (B's 0 is the start, A's) fill "< 50 boards, 1 mandatory"; the Two
  // Timelines game's turn starts 0 to 2 have two mandatory boards, so its 0
  // and 2 go to "< 50 boards, 2" (its 3, one mandatory board, finds "1" full)
  // - under the ply split and the tree form with no gate, 12 evaluations a
  // search. The JSON's cell figures are the arithmetic of the counts it lists,
  // class by class (the mutation pass's T8: with single-board records only, a
  // cell that took its range's every class went unseen); with no gate no
  // mid-turn node is evaluated, so every complete turn costs exactly one
  // evaluation; and the standard output is the same bytes on one thread and
  // on three.
  namespace fs = std::filesystem;
  const std::vector<t5d::tools::RecordRef> refs = written_records("tree-count-by-range");
  const fs::path dir = fs::path(T5D_TEST_SCRATCH) / "tree-count-by-range";
  const std::string two = (dir / "two-timelines.5dpgn").string();
  write(two, kTwoTimelines);
  const fs::path json_path = dir / "by-range.json";
  const std::vector<std::string> args{"--by-range", "--every",       "1",   "--max-per-cell", "4",
                                      "--per-record", "2",           "--evaluations", "12", "--arms",
                                      "ply,tree-none", "--json",     json_path.string(), refs[0].path, refs[1].path,
                                      two};
  REQUIRE_EQ(run_tool(T5D_TREE_COUNT_EXE, args, dir / "stdout-1.txt", dir / "stderr-1.txt"), 0);
  const std::string out = read_all(dir / "stdout-1.txt");
  const std::string json = read_all(json_path);
  CHECK(contains(out, "t5d-tree-count --by-range"));
  CHECK(contains(out, "counted 6: at most 4 in a cell, 2 of one record in a cell"));
  // A position taken once (review finding H1): B's start is A's, counted and printed.
  CHECK(contains(out, "\n             1 turn starts at those action indices were a position an earlier record had"));
  CHECK(contains(json, "\"duplicates\":1,"));
  // A figure carries the definition it was counted under (build-log issue 418).
  CHECK(contains(out, "a COMPLETE TURN is an evaluated turn start below the root"));
  CHECK(contains(out, "the root's own evaluation is left out on both sides"));
  CHECK(contains(json, "\"definition_complete_turn\":\"an evaluated turn start below the root\""));
  CHECK(contains(json, "\"counted\":6"));

  // The positions' counts, position by position and arm by arm (each position
  // gives its mandatory boards, then lists the arms in order), by class: 0
  // for one mandatory board, 1 for two (no other occurs here).
  const std::size_t positions = json.find("\"positions\":[");
  REQUIRE(positions != std::string::npos);
  std::vector<double> per_turn[2][2];
  std::vector<double> inherited[2][2];
  std::size_t of_class[2] = {0, 0};
  std::size_t listed = 0;
  for (std::size_t p = json.find("{\"record\":", positions); p != std::string::npos;
       p = json.find("{\"record\":", p + 1)) {
    const std::size_t p_end = json.find("]}", p);
    REQUIRE(p_end != std::string::npos);
    const double mandatory = number_after(json, "\"mandatory\":", p, p_end);
    REQUIRE(mandatory == 1.0 || mandatory == 2.0);
    const std::size_t cls = mandatory == 1.0 ? 0 : 1;
    ++of_class[cls];
    for (std::size_t at = json.find("\"arm\":", p); at != std::string::npos && at < p_end;
         at = json.find("\"arm\":", at + 1)) {
      const std::size_t end = json.find('}', at);
      const std::size_t arm = contains(json.substr(at, end - at), "tree-none") ? 1 : 0;
      cells::TreeCounts c;
      c.evaluations = static_cast<std::uint64_t>(number_after(json, "\"evaluations\":", at, end));
      c.turn_starts_evaluated = static_cast<std::uint64_t>(number_after(json, "\"turn_starts_evaluated\":", at, end));
      c.mid_turn_evaluated = static_cast<std::uint64_t>(number_after(json, "\"mid_turn_evaluated\":", at, end));
      c.inherited = static_cast<std::uint64_t>(number_after(json, "\"inherited\":", at, end));
      CHECK(c.evaluations >= 1 && c.evaluations <= 12);
      CHECK_EQ(c.turn_starts_evaluated + c.mid_turn_evaluated, c.evaluations);  // every evaluation is one or the other
      if (arm == 1) CHECK_EQ(c.mid_turn_evaluated, std::uint64_t{0});           // no gate: turn starts only
      if (arm == 0) CHECK_EQ(c.inherited, std::uint64_t{0});                    // the ply split inherits nothing
      if (cells::has_complete_turn(c)) per_turn[arm][cls].push_back(cells::evaluations_per_complete_turn(c));
      inherited[arm][cls].push_back(cells::inherited_per_evaluation(c));
      ++listed;
    }
  }
  CHECK_EQ(listed, std::size_t{12});  // 6 turn starts x 2 arms
  CHECK_EQ(of_class[0], std::size_t{4});
  CHECK_EQ(of_class[1], std::size_t{2});

  // The cells' figures, recomputed from the positions: "< 50 boards" with one
  // and with two mandatory boards, each its own class's turn starts only; the
  // range's "all", every one of them; three and four or more, none.
  const char* const arm_keys[2] = {"\"arm\":\"ply\"", "\"arm\":\"tree-none\""};
  for (std::size_t arm = 0; arm < 2; ++arm) {
    const std::size_t from = json.find(arm_keys[arm]);
    REQUIRE(from != std::string::npos && from < positions);
    struct Want {
      const char* key;
      std::vector<double> per_turn;
      std::vector<double> inherited;
      std::size_t turn_starts;
    };
    std::vector<Want> wants;
    wants.push_back({"\"mandatory\":\"1\"", per_turn[arm][0], inherited[arm][0], of_class[0]});
    wants.push_back({"\"mandatory\":\"2\"", per_turn[arm][1], inherited[arm][1], of_class[1]});
    Want all{"\"mandatory\":\"all\"", per_turn[arm][0], inherited[arm][0], of_class[0] + of_class[1]};
    all.per_turn.insert(all.per_turn.end(), per_turn[arm][1].begin(), per_turn[arm][1].end());
    all.inherited.insert(all.inherited.end(), inherited[arm][1].begin(), inherited[arm][1].end());
    wants.push_back(all);
    wants.push_back({"\"mandatory\":\"3\"", {}, {}, 0});
    wants.push_back({"\"mandatory\":\"4+\"", {}, {}, 0});
    for (const Want& w : wants) {
      const std::size_t cell = json.find(w.key, from);
      REQUIRE(cell != std::string::npos && cell < positions);
      const std::size_t turn = json.find("\"evaluations_per_complete_turn\":", cell);
      const std::size_t turn_end = json.find('}', turn);
      const std::size_t inh = json.find("\"inherited_per_evaluation\":", cell);
      const std::size_t inh_end = json.find('}', inh);
      const cells::Summary want_turn = cells::summarise(w.per_turn);
      const cells::Summary want_inherited = cells::summarise(w.inherited);
      CHECK_EQ(number_after(json, "\"turn_starts\":", cell, turn), static_cast<double>(w.turn_starts));
      CHECK_EQ(number_after(json, "\"n\":", turn, turn_end), static_cast<double>(want_turn.n));
      CHECK(near(number_after(json, "\"median\":", turn, turn_end), want_turn.median, 1e-6));
      CHECK(near(number_after(json, "\"p95\":", turn, turn_end), want_turn.p95, 1e-6));
      CHECK_EQ(number_after(json, "\"n\":", inh, inh_end), static_cast<double>(w.turn_starts));
      CHECK(near(number_after(json, "\"median\":", inh, inh_end), want_inherited.median, 1e-6));
      CHECK(near(number_after(json, "\"p95\":", inh, inh_end), want_inherited.p95, 1e-6));
    }
  }
  REQUIRE(!per_turn[1][0].empty());
  for (const std::vector<double>& v : per_turn[1]) {
    for (const double x : v) CHECK_EQ(x, 1.0);  // no gate: one evaluation a complete turn
  }

  // The counts do not depend on the threads.
  std::vector<std::string> threaded{"--threads", "3"};
  threaded.insert(threaded.end(), args.begin(), args.end());
  REQUIRE_EQ(run_tool(T5D_TREE_COUNT_EXE, threaded, dir / "stdout-3.txt", dir / "stderr-3.txt"), 0);
  CHECK_EQ(read_all(dir / "stdout-3.txt"), out);

  // An unknown arm is refused.
  CHECK_EQ(run_tool(T5D_TREE_COUNT_EXE, {"--by-range", "--arms", "ply,whole", refs[0].path}, dir / "stdout-bad.txt",
                    dir / "stderr-bad.txt"),
           2);
  CHECK(contains(read_all(dir / "stderr-bad.txt"), "no arm \"whole\""));
}

TEST(turngen_time_exe_figures_are_the_arithmetic_of_its_positions) {
  // t5d-turngen-time on a record of one turn, 1. e3 / e6: its two turn starts
  // (the Standard start and the position after 1. e3: 20 legal turns each, no
  // board to travel to - turn 8 reached, turn 32 never), 2 rounds after the
  // warm-up, 3 widening steps after the first 2 turns: the cell's figures are
  // the medians and 95th percentiles of the positions' figures it lists, and
  // a turn no position reached has a count and no time. The arithmetic, not a
  // speed.
  namespace fs = std::filesystem;
  const fs::path dir = fs::path(T5D_TEST_SCRATCH) / "turngen-time";
  fs::create_directories(dir);
  const std::string opening = (dir / "opening.5dpgn").string();
  write(opening, "1. e3 / e6\n");
  const fs::path json_path = dir / "turngen-time.json";
  REQUIRE_EQ(run_tool(T5D_TURNGEN_TIME_EXE,
                      {"--every", "1", "--max-per-cell", "2", "--per-record", "2", "--rounds", "2", "--k0", "2",
                       "--widen", "3", "--per-position", "--json", json_path.string(), opening},
                      dir / "stdout.txt", dir / "stderr.txt"),
             0);
  const std::string out = read_all(dir / "stdout.txt");
  const std::string json = read_all(json_path);
  CHECK(contains(out, "t5d-turngen-time"));
  CHECK(contains(out, "2 interleaved rounds over every position after a warm-up round"));
  CHECK(contains(out, "over the counted rounds together"));  // the load, whole, where a round is under a clock tick
  CHECK(contains(out, "load:"));
  CHECK(contains(out, "build:"));
  // Issue 603's flag is in the build the tool names wherever the compiler
  // check found the option (CMake passes the check's own result; the mutation
  // pass's C1: with the flag never added, only the fault sweep's crash
  // noticed).
  const std::size_t build_line = out.find("\nbuild:");
  REQUIRE(build_line != std::string::npos);
  const std::string build = out.substr(build_line + 1, out.find('\n', build_line + 1) - build_line - 1);
#if T5D_COMPILER_HAS_NO_ASSUME_SANE_OPERATORS_NEW_DELETE
  CHECK(contains(build, "-fno-assume-sane-operators-new-delete"));
#else
  CHECK(!contains(build, "-fno-assume-sane-operators-new-delete"));
#endif
  CHECK(contains(out, "RECORDS: 2 turn starts"));
  CHECK(contains(json, "\"rounds\":2,\"warm_up_rounds\":1"));
  // A figure carries what was timed and what the scores were (build-log issue 419).
  CHECK(contains(out, "runs from just before the generator's construction"));
  CHECK(contains(out, "A WIDENING STEP is one next() after the first 2 turns"));
  CHECK(contains(out, "scores:  NOT A NETWORK'S - a seeded hash of each option's coordinates"));
  CHECK(contains(json, "\"definition_scores\":\"a seeded hash of each option's coordinates, not a network's\""));
  // The seed's rule, and the refusals counted (review findings L4, L5).
  CHECK(contains(out, "seed 1 mixed with each position's 5D Zobrist key"));
  CHECK(contains(json, "\"score_seed_rule\":\"the seed mixed with each position's 5D Zobrist key\""));
  CHECK(contains(out, "\nrefused: 0 positions the generator refused"));
  CHECK(contains(json, "\"refused\":[]"));

  // The positions' figures.
  const std::size_t positions = json.find("\"positions\":[");
  REQUIRE(positions != std::string::npos);
  std::vector<double> first[tt::kFirsts];
  std::vector<double> steps;
  std::size_t listed = 0;
  for (std::size_t at = json.find("\"first_seconds\":[", positions); at != std::string::npos;
       at = json.find("\"first_seconds\":[", at + 1)) {
    const char* p = json.c_str() + at + std::string("\"first_seconds\":[").size();
    for (int i = 0; i < tt::kFirsts; ++i) {
      char* end = nullptr;
      const double v = std::strtod(p, &end);
      REQUIRE(end != p);
      if (v >= 0) first[i].push_back(v);
      p = end + 1;  // past the comma, or the bracket
    }
    const std::size_t s = json.find("\"step_seconds\":[", at);
    REQUIRE(s != std::string::npos);
    const std::size_t s_end = json.find(']', s);
    p = json.c_str() + s + std::string("\"step_seconds\":[").size();
    while (p < json.c_str() + s_end) {
      char* end = nullptr;
      const double v = std::strtod(p, &end);
      REQUIRE(end != p);
      steps.push_back(v);
      p = end + 1;
    }
    ++listed;
  }
  CHECK_EQ(listed, std::size_t{2});
  CHECK_EQ(first[0].size(), std::size_t{2});
  CHECK_EQ(first[1].size(), std::size_t{2});
  CHECK_EQ(first[2].size(), std::size_t{0});  // 20 legal turns: turn 32 is never reached
  CHECK_EQ(steps.size(), std::size_t{6});     // 2 positions x 3 widening steps

  // The cell "< 50 boards", one mandatory board - and the range's "all".
  for (const char* mandatory : {"\"mandatory\":\"all\"", "\"mandatory\":\"1\""}) {
    const std::size_t cell = json.find(mandatory);
    REQUIRE(cell != std::string::npos && cell < positions);
    CHECK_EQ(number_after(json, "\"positions\":", cell, positions), 2.0);
    std::size_t cursor = cell;
    for (int i = 0; i < tt::kFirsts; ++i) {
      const std::size_t k = json.find("{\"k\":", cursor);
      REQUIRE(k != std::string::npos && k < positions);
      const std::size_t end = json.find("}}", k);
      const cells::Summary want = cells::summarise(first[i]);
      CHECK_EQ(number_after(json, "{\"k\":", k, end), static_cast<double>(tt::kFirst[i]));
      CHECK_EQ(number_after(json, "\"reached\":", k, end), static_cast<double>(want.n));
      CHECK_EQ(number_after(json, "\"n\":", k, end), static_cast<double>(want.n));
      // Printed to 9 decimals, positions and cells alike.
      CHECK(near(number_after(json, "\"median\":", k, end), want.median, 2e-9));
      CHECK(near(number_after(json, "\"p95\":", k, end), want.p95, 2e-9));
      cursor = end;
    }
    const std::size_t w = json.find("\"widening_step\":", cursor);
    REQUIRE(w != std::string::npos && w < positions);
    const std::size_t w_end = json.find("}}", w);
    const cells::Summary want = cells::summarise(steps);
    CHECK_EQ(number_after(json, "\"positions\":", w, w_end), 2.0);
    CHECK_EQ(number_after(json, "\"n\":", w, w_end), 6.0);
    CHECK(near(number_after(json, "\"median\":", w, w_end), want.median, 2e-9));
    CHECK(near(number_after(json, "\"p95\":", w, w_end), want.p95, 2e-9));
    CHECK(near(number_after(json, "\"mean\":", w, w_end), want.mean, 2e-9));
  }
  for (const double x : first[0]) CHECK(x > 0);

  // A record's turn start is filed by its MANDATORY boards, not its playable
  // ones (the mutation pass's T9: the records above have one board, so the
  // two never differ). The Two Timelines game, every turn start taken: its
  // 0 to 2 with two mandatory boards, its 3 with one of three playable - each
  // listed with the selection's own count, and the cells counting by it.
  const std::string two = (dir / "two-timelines.5dpgn").string();
  write(two, kTwoTimelines);
  const fs::path json_two = dir / "two-timelines.json";
  REQUIRE_EQ(run_tool(T5D_TURNGEN_TIME_EXE,
                      {"--every", "1", "--max-per-cell", "4", "--per-record", "4", "--rounds", "1", "--k0", "2",
                       "--widen", "2", "--per-position", "--json", json_two.string(), two},
                      dir / "stdout-two.txt", dir / "stderr-two.txt"),
             0);
  const std::string jt = read_all(json_two);
  cells::SelectOptions every_one;
  every_one.every = 1;
  every_one.max_per_cell = 4;
  every_one.per_record = 4;
  const cells::StartSelection two_sel = cells::select_turn_starts({{"two", two}}, every_one);
  REQUIRE_EQ(two_sel.starts.size(), std::size_t{4});
  const std::size_t two_positions = jt.find("\"positions\":[");
  REQUIRE(two_positions != std::string::npos);
  std::size_t at = two_positions;
  std::size_t by_class[cells::kMandatory] = {0, 0, 0, 0};
  bool optional_board = false;
  for (const cells::TurnStart& s : two_sel.starts) {
    at = jt.find("{\"source\":\"records\"", at + 1);
    REQUIRE(at != std::string::npos);
    const std::size_t end = jt.find('}', at);
    CHECK_EQ(number_after(jt, "\"mandatory\":", at, end), static_cast<double>(s.mandatory));
    CHECK_EQ(number_after(jt, "\"playable\":", at, end), static_cast<double>(s.playable));
    optional_board = optional_board || s.playable != static_cast<std::size_t>(s.mandatory);
    ++by_class[cells::mandatory_class(s.mandatory)];
  }
  REQUIRE(optional_board);  // the case the mutant needs: playable boards beyond the mandatory
  CHECK_EQ(by_class[0], std::size_t{1});
  CHECK_EQ(by_class[1], std::size_t{3});
  for (int cls = 0; cls < cells::kMandatory; ++cls) {
    const std::string key = std::string("\"mandatory\":\"") + cells::mandatory_name(cls) + "\",\"positions\":";
    const std::size_t cell = jt.find(key);
    if (by_class[cls] == 0) {
      CHECK(cell == std::string::npos || cell > two_positions);  // a class with no position is not listed
    } else {
      REQUIRE(cell != std::string::npos && cell < two_positions);
      CHECK_EQ(number_after(jt, "\"positions\":", cell, two_positions), static_cast<double>(by_class[cls]));
    }
  }

  // No position: refused.
  CHECK_EQ(run_tool(T5D_TURNGEN_TIME_EXE, {"--rounds", "1"}, dir / "stdout-none.txt", dir / "stderr-none.txt"), 2);
}
