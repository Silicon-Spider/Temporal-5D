// The cells, summaries and ratios of design spec 15.3's turn rows (see
// turn_cells.hpp).

#include "turn_cells.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <unordered_map>

#include "sixbpp.hpp"
#include "t5d/pgn.hpp"
#include "tool_support.hpp"

namespace t5d::tools::cells {

static_assert(kRanges == sixbpp::kRanges, "the ranges are 6b'''s");

int range_of(int boards) noexcept { return sixbpp::range_of(boards); }

const char* range_name(int range) noexcept {
  static const char* const names[kRanges] = {"< 50 boards", "50-99", "100-199", "200+"};
  return range >= 0 && range < kRanges ? names[range] : "?";
}

int mandatory_class(int mandatory) noexcept {
  if (mandatory < 1) return -1;
  return mandatory >= kMandatory ? kMandatory - 1 : mandatory - 1;
}

const char* mandatory_name(int cls) noexcept {
  static const char* const names[kMandatory] = {"1", "2", "3", "4+"};
  return cls >= 0 && cls < kMandatory ? names[cls] : "?";
}

int cell_of(int boards, int mandatory) noexcept {
  const int m = mandatory_class(mandatory);
  return m < 0 ? -1 : range_of(boards) * kMandatory + m;
}

double quantile(const std::vector<double>& sorted, double q) noexcept {
  if (sorted.empty()) return 0;
  const double at = std::clamp(q, 0.0, 1.0) * static_cast<double>(sorted.size() - 1);
  const auto lo = static_cast<std::size_t>(std::floor(at));
  const auto hi = static_cast<std::size_t>(std::ceil(at));
  const double f = at - static_cast<double>(lo);
  return sorted[lo] * (1 - f) + sorted[hi] * f;
}

Summary summarise(std::vector<double> values) {
  Summary s;
  if (values.empty()) return s;
  std::sort(values.begin(), values.end());
  s.n = values.size();
  s.median = quantile(values, 0.5);
  s.p95 = quantile(values, 0.95);
  s.min = values.front();
  s.max = values.back();
  double sum = 0;
  for (const double v : values) sum += v;
  s.mean = sum / static_cast<double>(values.size());
  return s;
}

StartSelection select_turn_starts(const std::vector<RecordRef>& records, const SelectOptions& options) {
  if (options.every < 1 || options.min_action < 0 || options.max_per_cell < 1 || options.per_record < 1) {
    throw std::invalid_argument("select_turn_starts: every, max_per_cell and per_record are 1 or more, min_action 0 or more");
  }
  StartSelection sel;
  std::array<int, kCells> filled{};
  // The positions met so far at an eligible action index, by 5D Zobrist key:
  // a key met again is a position met again only if the states are equal too
  // (the search's graph keys its transpositions so: NodeKey::State). Held for
  // the selection's life: a position holds every board played, so it recurs
  // only in another record that shares the play up to it.
  std::unordered_map<std::uint64_t, std::vector<GameState>> seen;
  const auto met_before = [&seen](const GameState& s) {
    std::vector<GameState>& same_key = seen[s.zobrist()];
    for (const GameState& t : same_key) {
      if (t == s) return true;
    }
    same_key.push_back(s);
    return false;
  };
  for (const RecordRef& ref : records) {
    ++sel.records;
    std::array<std::vector<TurnStart>, kCells> mine;  // the record's eligible turn starts, cell by cell
    try {
      PgnReplay replay(read_pgn(read_file(ref.path)));
      while (!replay.finished()) {
        const GameState before = replay.state();
        const std::size_t action = replay.actions_played();
        replay.play_next();  // the record plays on from `before`: it is no game end
        ++sel.turn_starts;
        if (action < static_cast<std::size_t>(options.min_action) ||
            action % static_cast<std::size_t>(options.every) != 0) {
          continue;
        }
        if (met_before(before)) {
          ++sel.duplicates;  // an opening many records share: considered once, where first met
          continue;
        }
        const int boards = static_cast<int>(before.multiverse().board_count());
        const int cell = cell_of(boards, before.mandatory_count());
        if (cell < 0) {
          ++sel.no_mandatory;
          continue;
        }
        const auto c = static_cast<std::size_t>(cell);
        ++sel.eligible[c];
        mine[c].push_back(TurnStart{ref.id, action, boards, before.mandatory_count(),
                                    before.playable_timelines().size(), cell, before});
      }
    } catch (const std::exception&) {
      ++sel.stopped_early;  // what the record gave before it stopped is kept
    }
    // The record's share of each cell, spread over its eligible turn starts
    // there: of n, k taken - the middle one of each of k equal parts, so the
    // middle one for k = 1 - never simply its first k (which put a whole cell
    // at the records' first eligible index: review finding H1).
    std::vector<TurnStart> taken;
    for (std::size_t c = 0; c < mine.size(); ++c) {
      const std::size_t n = mine[c].size();
      const auto room = static_cast<std::size_t>(options.max_per_cell - filled[c]);
      const std::size_t k = std::min({static_cast<std::size_t>(options.per_record), room, n});
      for (std::size_t i = 0; i < k; ++i) taken.push_back(std::move(mine[c][(2 * i + 1) * n / (2 * k)]));
      filled[c] += static_cast<int>(k);
    }
    std::stable_sort(taken.begin(), taken.end(),
                     [](const TurnStart& a, const TurnStart& b) { return a.action < b.action; });
    for (TurnStart& t : taken) sel.starts.push_back(std::move(t));
  }
  return sel;
}

bool has_complete_turn(const TreeCounts& c) noexcept { return c.turn_starts_evaluated > 1; }

double evaluations_per_complete_turn(const TreeCounts& c) noexcept {
  if (!has_complete_turn(c)) return 0;
  const double turns = static_cast<double>(c.turn_starts_evaluated - 1);
  return (turns + static_cast<double>(c.mid_turn_evaluated)) / turns;
}

double inherited_per_evaluation(const TreeCounts& c) noexcept {
  return c.evaluations == 0 ? 0.0 : static_cast<double>(c.inherited) / static_cast<double>(c.evaluations);
}

}  // namespace t5d::tools::cells
