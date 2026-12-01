# Provenance

What in this repository came from where, under which licence, and in which role.

The decision register requires this file (H27). Its inventory is rendered from
`oracles/oracles.lock.toml` and `oracles/corpus/manifest.toml`;
`python oracles/harness.py verify` fails when the two have drifted apart. The prose
around the inventory is written by hand: keep it true in the same edit that changes
what it describes.

## The short version

- The rules oracles and the notation specification are present only as **pinned
  git submodules** under `oracles/third_party/`. A commit here carries a pointer to
  their commits, not their files.
- **The engine uses none of it.** The submodules exist so that independent
  implementations of the rules can be run against the engine (design spec §11.0,
  decisions H23–H29). `python oracles/harness.py boundary` fails any file outside
  `oracles/` that depends on them.
- Everything else was written for this project, with the exceptions listed under
  "What here did not originate here" below: one part of one test-time driver, and
  the wiring files of a developer tool. Neither is part of the engine.
- No game record of the gate's corpus is copied here. Its third-party records -
  the `.5dpgn` files the pinned projects ship - are read in place from the
  submodules; the golden files hold the oracles' verdicts about them (numbers and a
  few fixed words), not their text, and not the oracles' messages, which quote it.
  One database of real games is copied, for measurement only, never for the gate
  or a rule: `data/t0database/` (MIT; see "What here did not originate here").
- Build tools fetched by `build --bootstrap` are third-party too, and are never
  committed: see "Fetched at build time" below.
- The project's own code is licensed under the **AGPL-3.0** (`LICENSE`): see "The
  project's licence" below.

## The project's licence

The project is licensed under the **GNU Affero General Public License, version
3** - the `LICENSE` file, the AGPL-3.0 text as gnu.org publishes it, since 1
December 2026 (the user's decision; register M11's edit is proposed as edit 438
in `docs/BUILD_LOG.md`). From the repository's initial commit until then it was
the GPL-3.0, and commits from that time remain available under it.

- Its obligations attach when source or binaries are **distributed**, and - the
  AGPL's one addition, its section 13 - when a **modified** version is offered to
  users over a network: they must be offered its source. Private use, and running
  the unmodified engine as a service, are unaffected.
- Code from elsewhere keeps its own licence, listed below. The BSD-2-Clause code
  adapted into the ftxi driver (`oracles/drivers/ftxi/ftxi_driver.cpp`, under
  "What here did not originate here") is AGPL-compatible; its copyright notice and
  licence text are kept at the top of that file, as its licence requires. The
  oracles are pinned submodules under their own licences, used only by the test
  harness, and never part of the engine.
- Stockfish and Lc0 are GPL-3.0, which section 13 of each licence lets be combined
  with AGPL-3.0 code, so copying their code would be licence-compatible - and is
  still refused (H29): it would end sole copyright,
  which is what keeps relicensing or dual-licensing possible. Their ideas enter
  reimplemented, from papers and the Chess Programming Wiki; their code does not.
- **Trained weights** are an open question (register part K, M11): weights are
  data, and whether the licence reaches them is to be decided before any weights
  are distributed. None exist yet.

## Roles

| Role | Meaning |
|---|---|
| oracle | An independent implementation of the rules, run at test time and compared with the engine. Never linked into, imported by or copied into the engine. |
| parse-oracle | An independent reader of the notation, run at test time and compared with the engine and the oracles for the position it reads at every ply and how many actions it reads - never for a rules verdict (decision H26). Never linked into, imported by or copied into the engine. |
| corpus-source | A repository the game-record corpus reads records from, in place, and nothing more: never built, never run. (A pin in either role above may be a source of records too.) |

## Inventory

<!-- BEGIN GENERATED INVENTORY - python oracles/harness.py provenance --write -->

### Pinned repositories

| Id | Upstream | Pinned commit | Licence | Role | CI tier | Lineage |
|---|---|---|---|---|---|---|
| `ftxi` | [ftxi/5dchess_engine](https://github.com/ftxi/5dchess_engine) | `2ea9f1b82880f08faa9400d1ac20b20102604187` (v0.4.10, 2026-09-15) | BSD-2-Clause | oracle | commit | `ftxi` |
| `cwmtt` | [penteract/cwmtt](https://github.com/penteract/cwmtt) | `9632e9969dd455c6e3d6c27c57c1936c251d7e97` (master, 2026-05-18) | GPL-3.0 (LICENSE file); cwmtt.cabal declares BSD3 - treated as GPL-3.0 until upstream resolves the conflict | oracle | nightly | `cwmtt` |
| `chessin5d` | [5d-chess/5d-chess-js](https://gitlab.com/5d-chess/5d-chess-js.git) | `ee403c80e8c132fc4d168f5b99ddd9b8fe5cc17b` (master, 2022-06-15) | AGPL-3.0-or-later | oracle | nightly | `chessin5d` |
| `kairos` | [FirePlank/5d-chess-engine](https://github.com/FirePlank/5d-chess-engine) | `8bfea4a6e8d1cec2cc27cafa387b1bd78c0c94e0` (main, 2026-10-23) | GPL-3.0-only (LICENSE file: GitHub's GPL-3.0 template text; Cargo.toml: GPL-3.0-only); NOTICE: parts derived from ftxi/5dchess_engine under BSD-2-Clause | oracle | nightly | `ftxi` |
| `notation` | [adri326/5dchess-notation](https://github.com/adri326/5dchess-notation) | `99f6163a9c95a6a9740b20fb5f3c7f6503a166a0` (master (v1.4.3-13), 2021-07-25) | X11 (MIT-style, with a no-advertising clause) | parse-oracle | commit | `notation` |

#### `ftxi` - ftxi/5dchess_engine

- **What it is:** C++23 bitboard rules engine: move generation, check detection, hypercuboid and naive action searches
- **How it is used:** Built from an export of the pinned commit. Queried through oracles/drivers/ftxi (links its core library; part of that driver is adapted from its tools/position_tools.cpp and carries its licence notice) and cross-checked against its stock 5dtools CLI.
- **Where:** `oracles/third_party/ftxi` (submodule `oracle-ftxi`)
- **Licence file:** `LICENSE`, SHA-256 `c36ba7d9587abbf62264a9e096f35b9c9c57805e6a4ae169cfe6e03de5b79e5f`
- **Lineage:** `ftxi` - Read at the pin (2026-11-01; corrected 2026-11-02): its LICENSE (BSD-2-Clause, 'Copyright (c) 2024-2026, ftxi'), README and docs, and its code. It has no NOTICE file, and its one credits file (ui/assets/attributions.txt) credits image assets only. Its docs credit cwmtt for the hypercuboid method - 'hc (hypercuboid algorithm), using method from [here](https://github.com/penteract/cwmtt), adapted to c++ with improvements. Some improvements are suggested by the original author.' (docs/index.md; src/core/hypercuboid.h opens 'implementing tessaract's hypercuboid algorithm') - and its HC_info follows cwmtt's literate FastCheckmate.lhs step for step (build_HC, take_point, find_problem, jump_order_consistent, test_present, find_checks: cwmtt's buildHC, takePoint, findProblems, jumpOrderConsistent, testPresent, findChecks), written in C++ over its own bitboards and integer sets. No code of cwmtt's (Haskell) is in its tree, and its board representation, move generation, check test, 5dpgn reader, naive search and engine are its own. A method adapted in another language, by its author's account - not code carried over: its own lineage (the method shared with cwmtt is what the naive searches and Chess in 5D are run for; docs/BUILD_LOG.md issue 573). Its test records taken from cwmtt are data, not code.
- Pinned at the latest release tag rather than main: the eight commits after v0.4.10 rework the hypercuboid hot path and have not been released.
- Its own submodules (extern/pybind11, extern/client) are not needed and are never initialised; extern/client is declared with an SSH URL, so never update submodules recursively.
- Its test/pgn/README.txt lists twelve of its sixteen test records as taken from cwmtt, under the GPL-3.0. A thirteenth (100timelines) is cwmtt's 100_timelines again under another name, and is left out of the corpus; the other three are its own. All are read in place through the corpus manifest, never copied.
- At the pin a coordinate packs into 32 bits: 12 for the timeline, 12 for the turn, 4 each for rank and file (src/misc/vec4.h), so timelines and turns each span -2048..2047. The register's 'its 8-bit coordinate packing' (H24) describes an earlier tree.

#### `cwmtt` - penteract/cwmtt

- **What it is:** Haskell rules implementation and the original hypercuboid mate search, with a naive search beside it
- **How it is used:** Built from an export of the pinned commit with the pinned GHC. Its counts, and how far it replays a record, come from its stock CLI (`cwmtt count`), unmodified. Beside it runs oracles/drivers/cwmtt, a state driver of the harness's own compiled against the same modules with the same flags (it calls them and copies nothing), which replays the record and reports, at every position, the boards cwmtt holds and the side to move - the CLI has no command for either; the adapter pairs the two only where they read and replayed the record alike.
- **Where:** `oracles/third_party/cwmtt` (submodule `oracle-cwmtt`)
- **Licence file:** `LICENSE`, SHA-256 `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986`
- **Lineage:** `cwmtt` - Read at the pin (2026-11-01): its LICENSE (GPL-3.0; cwmtt.cabal says BSD3, author Toby Cathcart Burn), README and code; no NOTICE or credits naming another implementation. The hypercuboid method originates here (Game/Chess/TimeTravel/FastCheckmate.lhs); its 5dpgn reader follows the notation specification (PGNParser.hs: 'notation described by https://github.com/adri326/5dchess-notation'), written in Haskell. Its own lineage.
- No z3 in the program at this commit. Upstream removed the z3-based search in 65e1bf9 (2023-03-26) because it was slower than the plain hypercuboid search; the design spec's 'Haskell and z3' describes the older tree. Its README still mentions z3 and its stack.yaml still lists the z3 package, but cwmtt.cabal depends only on base and containers, so GHC alone builds it.
- Its CLI reports whether a legal action exists, not why none does: it cannot tell checkmate from stalemate, and it has no check verdict.
- A Board header it does not know - or that its parser does not reach - is silently replayed on the Standard layout, 5DFEN boards are skipped and a Promotions header is never read; the adapter refuses such records instead of trusting the answer.
- Its parser stops without failing at the first thing it does not read (an annotation glyph, castling, a variation) and replays what it had. When that leaves the last action half read, the adapter reports the record as unsupported from there instead of passing the fragment's fate off as a verdict.

#### `chessin5d` - 5d-chess/5d-chess-js

- **What it is:** JavaScript rules library behind Chess in 5D (chessin5d.net): the most independent of the three implementations
- **How it is used:** Exported at the pinned commit; its three runtime npm dependencies are installed from its own package-lock.json. Queried through oracles/drivers/chessin5d, in a separate Node process per record.
- **Where:** `oracles/third_party/chessin5d` (submodule `oracle-chessin5d`)
- **Licence file:** `LICENSE`, SHA-256 `6f551a3f45c2c2235ec9b9e2d93c5896babab36caed027781b3e90df90876097`
- **Lineage:** `chessin5d` - Read at the pin (2026-11-01; corrected 2026-11-02): its LICENSE (AGPL-3.0), README and package.json (author Shaun Wu, alexbay218; contributors Shad Amethyst - adri326, the notation specification's author - SnowmanFactory and Neathp: 'in the style of Chess.js'), and its code; no credit to or code from another rules implementation - its move generation, check test and mate search are its own JavaScript. Its own lineage. One shared origin: its 5DFEN board-string reader, src/fen.js, was written by Adrien Burgun (adri326; b8339d4, 2021-01-11) the day he wrote the notation parser's parse_5dfen (parsers/game.js, c09e3ea), and the two share their loop and error messages - so on records set up from 5DFEN boards they can share a bug. They have diverged since: Chess in 5D keeps the unmoved marker and maps even timelines its own way; the notation parser drops the marker and reads '-0' as a signed zero. The notation parser is parse-only and never counts towards the bar.
- Chess in 5D's client (gitlab.com/5d-chess/chess-in-5d, AGPL-3.0) takes its rules from this library (dependency 5d-chess-js ^1.2.1). Only the rules library is pinned; the client adds no rules.
- Runtime npm dependencies, all MIT: module-alias 2.2.2, blueimp-md5 2.18.0, present 1.0.0.
- Defects at the pin, and what the driver does about each without touching rules logic: inCheckmate and inStalemate answer true when their search runs out of time (the driver calls the search itself and reads its timed-out flag); that search can exhaust memory on wide positions (it runs in a worker with its own heap limit); a Board header the library does not know, or that its header reader does not match, is silently replayed on the Standard layout, and 5DFEN boards are ignored unless Board is custom (the driver asks the library which variant it set up and refuses the record when that is not the one declared); a PGN result token at the end of the move text is read as moves (it is dropped); chess.actions() throws in its 'object' and 'json' formats (a ReferenceError) and in '5dpgn' (a TypeError), and in every format passes its promotion pieces where boardFuncs.moves() takes its 'spatial moves only' switch, so it would list no move through time or across timelines (not used: the driver's observe --actions diagnostic calls actionFuncs.actions() itself, with that switch off).
- Its action enumeration yields ordered move sequences under its own options, so it contributes check and mate verdicts and move legality, not action counts.

#### `kairos` - FirePlank/5d-chess-engine

- **What it is:** Kairos: a Rust 5D chess engine - rules up to 8x8 with the variant pieces, a hypercuboid legal-action search with an exhaustive one beside it, 5dpgn/5DFEN input, an alpha-beta player over 5DUCI (decision H52)
- **How it is used:** Built from an export of the pinned commit with the pinned Rust toolchain. Queried through oracles/drivers/kairos, a Rust program of the harness's own linked against the pinned crate as a library (it calls its 5dpgn reader, its replay, its check test, its mate test and its two action searches, and copies none of them), in one replay of the record. Its programs ask the same calls another way: the kairos binary plays over 5DUCI (position, go, print - no verdict or count); its developer tool ktools answers per position (perft: the hypercuboid count; naive: both searches' counts; rules: the boards, the check and the mate type) from position files of its own (G lines), which its pgn2g command writes from a 5dpgn file; and its JSON command interface (web::api) is a library API that only the WebAssembly build of its site calls. Those are the stock tools a driver check would hold the driver to (not built yet).
- **Where:** `oracles/third_party/kairos` (submodule `oracle-kairos`)
- **Licence file:** `LICENSE`, SHA-256 `589ed823e9a84c56feb95ac58e7cf384626b9cbf4fda2a907bc36e103de1bad2`
- **Lineage:** `ftxi` - Read at the pin (2026-11-01; corrected 2026-11-02): its NOTICE - 'Parts of the rules and legal-action code are derived from 5dchess_engine, Copyright (c) 2024-2026, ftxi, used under the BSD 2-Clause License', present since its first commit (ca828ce, 2026-10-15) - its LICENSE (GPL-3.0) and its code. Most of its src/core and src/misc mirror ftxi's modules (check_position, hypercuboid, geometry, integer_set, graph, ordering, vec4; its perft, prof and tactics have no ftxi counterpart, and some of ftxi's modules none in Kairos). Translated from ftxi's code: its 5dpgn reader ('ported from the C++ engine's pgnparser'); its mate test (State::get_mate_type_impl: ftxi's state.cpp, line by line); its exhaustive enumerator (core/naive.rs: ftxi's naive_search_impl, tools/search_tools.cpp); and its check test's pass set (CheckPosition::for_present, for_phantom_in, for_check_symbols - R1's reading), which is ftxi's later code, its commit f66c4ee ('check semantics revisited', 2026-10-15, after ftxi's pin, where for_phantom passes every timeline whose end is the mover's). Its seven hand-coded variant layouts are ftxi's - Standard, Turn Zero, Reversed Royalty and Very Small - Open as at ftxi's pin, Half Reflected, Defended Pawn and Two Timelines as in ftxi's later commit 95751dc - and its 37 others come from the notation repository's table. Its own: wasted-move pruning and its playing engine. Not code, so no lineage: its scripts/rules_check/compare.mjs diffs its moves and checks (and, with --js-mate, its mate status) against 5d-chess-js, added (c8750ef) after its check pass set (ca828ce). In ftxi's lineage (issue 526, ruled at CHECKPOINT 10): it counts with ftxi for the two-oracle bar.
- Pinned at the head of main: the repository has no tags and no releases. It was created on 2026-10-15 and had 354 commits by the pin (2026-10-23), most days several; a pin bump will move answers, and is reviewed as any other.
- Not independent of ftxi in most of what it does. Its NOTICE says parts of its rules and legal-action code are derived from ftxi/5dchess_engine (BSD-2-Clause); most of its src/core and src/misc mirror ftxi's modules (check_position, hypercuboid, geometry, integer_set, graph, ordering, vec4 - coordinates packed 12/12/4/4 bits, as ftxi's), and its 5dpgn reader says it is 'ported from the C++ engine's pgnparser'. Where it departs from ftxi at ftxi's pin it mostly follows ftxi's later code: its check test advances only the active timelines whose last board is in the present (State::has_phantom_check through CheckPosition::for_present) - R1's reading, and ftxi's own since its commit f66c4ee (2026-10-15), where ftxi at its pin advances every timeline whose end is the mover's - and three of its variant layouts are those of ftxi's later commit 95751dc. Its own departure is in its hypercuboid search, which leaves out actions that waste a move (below). Ruled at CHECKPOINT 10 (issue 526): one lineage with ftxi - it counts with ftxi for the two-oracle bar (H47), adding a vouch only where it answers and ftxi does not, and its disagreements still fail the gate.
- Its hypercuboid search does not generate an action that both branches and plays a 'wasted' move - a non-branching move whose boards all stay out of the present, other than boards a branch lands on - because dropping that move leaves an equally legal action (hypercuboid.rs, wasted_problem). Its perft therefore counts those actions out: its own test gives 31406 at depth 3 from the Standard start, 'the 1780 actions that waste a move (33186 with them)' left out. That is not the gate's count, so the hypercuboid source answers no count. Its exhaustive enumerator (core/naive.rs, naive_actions) lists every action - its non-branching moves once, in timeline order, and its branching moves in every order - the gate's definition; source kairos:naive counts with it.
- Its 5dpgn reader is all or nothing: one action of the main line or of any variation that it cannot match, or cannot submit, fails the whole record, with no position read. Such a record is reported unsupported from position 0 (reason parse_failed), never refused at action 0. The reader does not test royal safety; the driver replays the main line through its own referee (web::tree::play_action, which its game loader runs), and an action that leaves a royal capturable is refused there (cannot_submit, as the other oracles report it). That is the only refusal it can give: a move it cannot play, or an action that does not move the present, fails the record in the reader (parse_failed), so its legality answer covers royal safety alone.
- A line that ends in variations is replayed with its last variation as the main line (as ftxi's reader does); the adapter refuses such a record, with ftxi's guard. It reads the Board header (else Variant), Size, Timeline and Promotions; it refuses a Board it does not know rather than set up Standard. It knows 44 named variants: seven laid out by hand as ftxi lays them out (Standard, Standard - Turn Zero, Reversed Royalty and Very Small - Open as at ftxi's pin; Half Reflected, Defended Pawn and Two Timelines as in ftxi's later commit 95751dc), the other 37 taken from adri326/5dchess-notation's table. Its Half Reflected swaps white's king and queen (R*NBK*QBNR*), where the notation's table, Chess in 5D and cwmtt swap black's: that set-up, not the move text, is why it fails cwmtt/test1 at (0T5)Qd1>>(0T3)f3~ (its white queen is not on d1) - given the notation's layout as a custom 5DFEN board, it reads all 20 actions. Boards are 8x8 at most.
- Its .cargo/config.toml builds with -C target-cpu=native. The harness builds the driver outside the exported tree, where that file does not apply, so the build is the same on every x86-64 machine.

#### `notation` - adri326/5dchess-notation

- **What it is:** The 5dpgn / 5dfen notation specification, with sample game records and a parser written beside it
- **How it is used:** The pinned text of the notation the corpus is written in, and a source of corpus records (test/*.5dpgn). Its bundled parser (parsers/pgn.js and parsers/game.js, which need no package) is exported at the pinned commit and run as a parse-only oracle through oracles/drivers/notation, in a separate Node process per record: at every position, the boards it holds and the side it reads as moving next, and how many actions it read - never a rules verdict.
- **Where:** `oracles/third_party/notation` (submodule `corpus-notation`)
- **Licence file:** `LICENSE`, SHA-256 `8d4c0ecb12b11ec195afed72693869a24cea48e8b160d2cc4b8f03d08f42a0ae`
- **Lineage:** `notation` - Read at the pin (2026-11-01; corrected 2026-11-02): its LICENSE (X11, 'Copyright 2020, Adrien Burgun'), README, USAGE and its parser (parsers/pgn.js, parsers/game.js); no credit to or code from another implementation (its README lists 5d-chess-js's older notation as another notation, and parsers/alexbay.js reads that format). Its author wrote Chess in 5D's 5DFEN reader the same day as its parse_5dfen: the two share their loop and error messages, and have diverged since (see chessin5d). Parse-only (H26): its own lineage, which never counts towards the bar.
- Not in the design spec's table of rules oracles: pinned so the corpus has real game records that do not come from an oracle's own test suite, and so that the engine's parser is written from the specification (decision H28). Its bundled parser is a parse-only oracle (H26), and as off limits to the engine as everything else under third_party.
- The parser applies each move as written. It has no check, legality or end-of-game logic, and finds the moving piece with a movement test of its own only where the move text leaves the origin square out. So its acceptance of an action is no verdict - it accepts an action that leaves a king in check - and a move it cannot apply is a soft rejection.
- Defects at the pin, and what the harness does about each without touching the parser: it reports an error by printing it to stdout and calling process.exit(1) (the driver captures what it prints and turns the exit into an exception); a Board name it does not know gives one silently empty board, and a named layout is set up on boards of the Size header's size, or 8x8, never its own (both refused, by the adapter and again by the driver); it reads 5DFEN board strings only under Board "custom" (refused under any other); its tokeniser loops forever on a comment that is never closed (refused before it runs); it stores a 5DFEN "-0" board as a signed zero, which it writes back as "0" (left alone: a set-up that mixes it with "+0" is refused under a reason of its own, signed_zero, so that the recorded outcome names the defect; any other shows in the fingerprints); it drops the unmoved marker "*" (its state events say markers false); it splits a long-algebraic pawn move such as e2e4 into two moves (it then finds no pawn for the first, a soft rejection).
- X11 licence: the export the driver loads is the whole pinned tree, LICENSE included, in the harness cache, never committed or distributed; the project never uses the author's name to promote itself.

### Toolchains

| Tool | Required | Why |
|---|---|---|
| ghc | exactly 9.10.3; checksum-pinned archive for windows-x86_64 | The compiler of Stackage lts-24.40, the resolver cwmtt's stack.yaml names at the pin. cwmtt needs only GHC's boot packages, so no package snapshot is fetched. |
| cmake | 3.20 or newer; `--bootstrap` installs cmake==4.4.3 | Configures ftxi's own CMake project and the harness driver built against it. |
| ninja | any; `--bootstrap` installs ninja==1.13.2 | CMake generator: required on Windows, used elsewhere when present. |
| cxx | g++ 13 or newer | ftxi/5dchess_engine is C++23. Its own CI also builds with Apple Clang and MSVC 14.40; the harness looks only for g++ (set CXX to point at one). |
| rust | exactly 1.99.0; checksum-pinned archive for linux-x86_64, windows-x86_64 | Builds the Kairos oracle's crate (edition 2024: Rust 1.85 or newer) and the harness's driver linked against it; the stable release of 2026-10-01, the newest at the pin. Kairos has no crate dependencies, so nothing is fetched from crates.io (the build runs --locked --offline). On Windows the GNU target, whose self-contained MinGW linker ships with the toolchain (rust-mingw) - no Visual Studio; on Linux rustc links with the system's cc. |
| node | 18 or newer | Runs the Chess in 5D library, whose three pinned runtime dependencies npm installs from its own lockfile, and the notation repository's parser, which needs none. |

### Corpus records

41 records, listed one by one with blob ids and hashes in `oracles/corpus/manifest.toml`.

| Source | Records | Licence they are used under |
|---|---|---|
| `cwmtt` (read in place at the pinned commit, not copied) | 21 | GPL-3.0, as part of penteract/cwmtt |
| `ftxi` (read in place at the pinned commit, not copied) | 5 | BSD-2-Clause, as part of ftxi/5dchess_engine; GPL-3.0: adapted from cwmtt (ftxi test/pgn/README.txt) |
| `notation` (read in place at the pinned commit, not copied) | 11 | X11, as part of adri326/5dchess-notation |
| this repository | 4 | written for this project; no third-party content |

<!-- END GENERATED INVENTORY -->

## Kairos, the fourth oracle: its query surface at the pin (H52)

Decision H52 (CHECKPOINT 9) adds Kairos (FirePlank/5d-chess-engine, Rust,
GPL-3.0) as the fourth rules oracle and fifth submodule: pinned, harness only,
nightly and release tiers, never a rules source. It asks for the query surface to
be confirmed at the pinned commit and recorded here before the driver is written.
This is what reading its README, its documents and its source at `8bfea4a`
(2026-10-23) found - the README's claims checked against the code that makes them.

**The brief's questions, answered at the pin** (CHECKPOINT 9's brief, received
2026-11-01; the detail follows the list):

- *What a perft node is.* An **action**: the moves of one turn, submitted together -
  its non-branching moves as a set, its branching moves in the order they create
  their timelines, so one set with two branching moves is two actions (the gate's
  definition, `oracles/README.md` "What is compared"). Its **hypercuboid perft**
  (`core::perft`) counts the actions its hypercuboid search yields - at depth 1;
  leaves at greater depths - and that search leaves out the actions that waste a
  move and yields one action per allowed promotion piece: **not** the gate's count.
  Its **exhaustive enumerator** (`core::naive`) yields every action, one per
  promoting move: the gate's count. Seen on their own lists at cwmtt/JustKings
  position 3 (`observe --actions 3`, 2026-11-01): the enumerator lists 27 actions -
  25 sets of moves, two of them in both orders of their branching moves, exactly
  cwmtt's list; the hypercuboid search lists 25 - 23 sets, two in both orders - two
  sets left out as wasting a move.
- *Check, mate and stalemate verdicts, and the route.* Check:
  `State::has_phantom_check()`; checkmate and stalemate: `State::get_mate_type()`.
  **The brief's route - "through its JSON command interface or 5DUCI" - is not
  available at the pin.** The JSON command interface (`web::api`) is a library API
  that only the WebAssembly build of its web site calls; no program of the
  repository serves it. 5DUCI (the `kairos` binary) is a playing protocol -
  `position`, `go`, `bestmove`, `print` - with no count, check or mate command. So the
  harness's driver links the pinned crate as a library and calls those functions
  itself (`docs/BUILD_LOG.md`, issue 527).
- *Can a mate verdict come from an exhausted budget?* **Not within any deadline the
  gate sets, from either source** - though neither search is unbounded (corrected
  2026-11-02; this said "no" outright). `kairos`: `get_mate_type()` switches
  interruption off (`interrupt_off()`); the driver passes it no budget and calls
  nothing budgeted (`has_legal_action`, `interrupt_on`); a run cut at the gate's
  deadline gives no verdict at the position it was searching - the protocol's horizon,
  an unknown. But each of the mate test's three sub-searches is a fresh hypercuboid
  cursor with a built-in cap of 2^32-1 hypercuboids (`HcCursor::new`, `budget:
  u32::MAX`), and a spent cap returns "no further action", the value of a finished
  search - which the mate test would read as checkmate or stalemate (from its third
  sub-search, or from its first when the rest of the space holds no action).
  `kairos:naive`: a verdict when its enumeration (`naive_actions_budget`, called with
  a node budget of 2^64-1) returns zero actions, checkmate when in check, else
  stalemate; it stops early at the cap, which needs actions found - but a spent node
  budget returns nothing, which the driver would read as zero actions. **Neither cap
  can be reached:** the corpus's longest sub-searches (cwmtt/many2 position 62,
  cwmtt/100_timelines position 21) run at about 1,100-6,600 hypercuboids a second
  (measured 2026-11-02, by the review of this work, on a loaded machine), so 2^32-1
  would take 180 to over 1,000 hours; even the fastest rate measured, about 2.5
  million a second on a two-hypercuboid search, would need about 1,700 s - beyond
  every per-record deadline (Kairos runs on its tier's own, 300 s nightly and 600 s
  release; the longest any source has is 1,200 s). 2^64-1 nodes is further still.
  Tested in `oracles/tests/test_kairos.py` (the driver's calls, the pinned
  `interrupt_off()` and the cursor's cap, verdicts on the corpus's mates and
  stalemates, and no verdict from runs cut short).
- *A state export to fingerprint.* Yes - **5DFEN**: `Multiverse::get_boards(true)`,
  every board with its timeline, turn, colour and 5DFEN pieces field, unmoved markers
  included; the harness fingerprints it (decision H30), so no fallback to board and
  piece counts is needed.
- *The variants it reads.* Its 44 named variants (`core::variants::VARIANT_NAMES`):
  Standard; Standard - Turn Zero, Reversed Royalty, Half Reflected, Defended Pawn,
  Princess, Two Timelines; Simple - No Bishops, No Knights, No Rooks, No Queens,
  Knights vs. Bishops, Simple Set; Small, Small - Flipped, Centered, Open; Very
  Small, Very Small - Open; Misc - Timeline Invasion, Timeline Formations, Timeline
  Tactician, Timeline Strategos, Timeline Battleground, Timeline Skirmish, Timeline
  Fragments, Timeline Marauders, Excessive, King of Kings, Royal Queen Showdown;
  Focused - Just Knights, Just Bishops, Just Rooks, Just Queens, Just Pawns, Just
  Kings, Just Unicorns, Just Dragons, Just Brawns; Checkmate Practice - Knight,
  Bishop, Rook, Queen, Pawns - and custom 5DFEN set-ups, odd or even, up to 8x8. Seven
  are laid out by hand as ftxi lays them out (Standard, Turn Zero, Reversed Royalty and
  Very Small - Open as at ftxi's pin; Half Reflected, Defended Pawn and Two Timelines as
  in ftxi's later commit 95751dc), the other 37 taken from the notation repository's
  table. Of the corpus's variants it refuses only "Misc - Small" (no oracle knows it). It
  fails to read the only record of four more: three on their move text (Focused - Just
  Brawns, Misc - Timeline Invasion, Misc - Timeline Marauders), and Standard - Half
  Reflected's (cwmtt/test1) on its set-up, not its move text - its Half Reflected swaps
  white's king and queen, where the notation's table, Chess in 5D and cwmtt swap
  black's, so `(0T5)Qd1>>(0T3)f3~` finds no queen on d1; given the notation's layout as
  a custom 5DFEN board, it reads all 20 actions (corrected 2026-11-02;
  `docs/BUILD_LOG.md`, issue 533).
- *Its licence at that commit.* **GPL-3.0**: its `LICENSE` is the GPL version 3 text
  (GitHub's template wording) and its `Cargo.toml` says `GPL-3.0-only`; its `NOTICE`
  says parts of its rules and legal-action code are derived from ftxi/5dchess_engine
  under the BSD 2-Clause licence, whose notice it keeps - GPL-compatible, so the whole
  is GPL-3.0. Not the brief's stop.

The detail, item by item:

- **What a perft count counts.** `core::perft::perft(state, depth, cap)` counts
  legal actions - whole turns, the moves submitted together, branching moves in
  each order counted apart - at `depth` 1, and leaves at greater depths, from the
  hypercuboid search
  (`HcInfo::build_hc` then `search`). That search leaves out every action that
  both branches and plays a *wasted* move (a non-branching move whose boards all
  stay out of the present, other than a board a branch lands on), because
  dropping that move leaves an equally legal action; and it yields one action per
  promotion piece the record allows. Its own test says so: 31406 actions at depth
  3 from the Standard start, "the 1780 actions that waste a move (33186 with
  them)" left out. So its perft is **not** the gate's count (`oracles/README.md`,
  "What is compared"), which counts every action. Its exhaustive enumerator,
  `core::naive::naive_actions`, is: it lists every legal action, its
  non-branching moves once each in timeline order and its branching moves in every
  order, with one action per promoting move (played with the default promotion
  piece). Kairos itself uses it to test the hypercuboid search (`ktools naive`).
- **Check.** `State::has_phantom_check()`: the mover's active timelines whose last
  board is in the present are advanced by a copy of that board, and the opponent's
  royal captures are looked for over every board (`CheckPosition::for_present`).
  That is the rulebook's reading (R1, H36) - active boards in the present - and not
  ftxi's at ftxi's pin, which advances every timeline whose end is the mover's. It is
  ftxi's later code, translated: ftxi's commit f66c4ee ("check semantics revisited",
  2026-10-15, after ftxi's pin) changed ftxi's pass set to this one - `for_present`,
  `for_phantom` and `for_check_symbols`, as Kairos has them (corrected 2026-11-02:
  this called the pass set Kairos's own).
- **Mate and stalemate.** `State::get_mate_type()`: `Checkmate` or `Stalemate`
  when its hypercuboid search, run with interruption switched off, finds no legal
  action (checkmate when `has_phantom_check()` holds); otherwise `None`, or
  `Softmate` - a legal action exists, found only outside the narrower spaces it
  searches first, while in check. Each of its three sub-searches stops at 2^32-1
  hypercuboids, and a spent cap would read as "no legal action"; no deadline of the
  gate's comes near it (above), so within the gate a verdict is an exhaustive search
  that terminated (H37); `Softmate` and `None` are both "a legal action exists". Its
  game status adds an exiled-kings verdict to stalemate, which is a result, not a
  terminal kind the gate compares.
- **A state to fingerprint.** `Multiverse::get_boards(true)` lists every board -
  superseded and head, every timeline, both colours - as (timeline, turn,
  colour, 5DFEN pieces field), with `*` after each king, rook, pawn and brawn that
  has not moved, the only pieces it tracks (`piece::piece_umove_flag`); its
  layout's `pretty_l` names a timeline as the notation does (`-0`/`+0` in an even
  game). That is the harness's state event (decision H30). Its own position hash is
  a Zobrist key, not the notation's MD5, so it hands no hash over.
- **Variants, pieces and boards.** 44 named variants (`core::variants`): seven laid
  out by hand as ftxi lays them out, the other 37 taken from the notation repository's
  table (above); the princess, unicorn,
  dragon, brawn, royal queen and common king; odd and even timeline starts; boards
  of 8x8 at most; coordinates packed 12/12/4/4 bits, so timelines and turns span
  -2048..2047.
- **Its 5dpgn and 5DFEN dialect.** `web::pgn::parse_5dpgn` - "ported from the C++
  engine's `pgnparser`", ftxi's - reads the Board header (else Variant), Size,
  Timeline and Promotions headers and 5DFEN board tags `[pieces:L:T:c]`, and
  refuses a Board name it does not know. It resolves each written move against the
  legal moves, matches a timeline's sign exactly, takes a missing `x` but refuses
  an `x` on a move that captures nothing, and reads `O-O` only as a king from the e
  file. It resolves the whole record, variations included, before it returns: one
  move it cannot match or submit anywhere fails the record, with no position read.
  It does not test royal safety; its game loader replays the main line through
  `web::tree::play_action`, which does. So the one refusal it can give of a record it
  read is an action that leaves a royal capturable: a move it cannot play, or an action
  that does not move the present, fails the record in the reader. A line that ends in variations takes its
  last variation as the main line.
- **Interfaces.** The `kairos` binary speaks 5DUCI - a playing protocol
  (`position`, `go`, `bestmove`, `print`), with no count or verdict. The JSON
  command interface (`web::api`) is a library API, called by the WebAssembly build
  of its web site; no program of the repository serves it. The developer tool
  `ktools` answers per position from position files of its own (G lines: a 5DUCI
  position and its moves), which `ktools pgn2g` writes from a 5dpgn file: `perft`
  (the hypercuboid count), `naive` (both searches' counts) and `rules` (the
  boards, the check and the mate type).
- **Build.** Cargo, edition 2024 (Rust 1.85 or newer), no dependencies (its
  `Cargo.lock` lists only itself); a build script generates slider attack tables;
  `.cargo/config.toml` adds `-C target-cpu=native`, which applies only to a build
  run inside its tree.
- **Its independence.** Its `NOTICE` says parts of its rules and legal-action code
  are derived from ftxi/5dchess_engine (BSD-2-Clause, notice kept), and most of its
  `src/core` and `src/misc` mirror ftxi's modules (its `perft`, `prof` and `tactics`
  have no ftxi counterpart, and some of ftxi's modules none in Kairos). Translated
  from ftxi's code: its mate test (`State::get_mate_type_impl`, line by line from
  ftxi's `state.cpp`, `state::get_mate_type_impl`), so its mate verdicts are not
  independent of ftxi's; its 5dpgn reader (ported); its exhaustive enumerator
  (`core/naive.rs`, from ftxi's `naive_search_impl` in `tools/search_tools.cpp`); its
  check test's pass set - ftxi's later code (commit f66c4ee, after ftxi's pin), not
  ftxi's at its pin; and its seven hand-coded variant layouts. Its own: its
  wasted-move pruning and its playing engine (corrected 2026-11-02: this called its
  check test and its exhaustive enumerator its own). Not code, so no lineage: its
  `scripts/rules_check/compare.mjs` diffs its moves, checks and (with `--js-mate`) mate
  status against 5d-chess-js, added after its check pass set. **Ruled at CHECKPOINT 10** (issue 526): Kairos is in ftxi's lineage, and
  counts with it for the two-oracle bar (H47, H52, reversal 33) - its lineage is
  declared in the lock file and rendered in the inventory above; see "Lineages",
  below.

So the harness asks it through a driver of its own (`oracles/drivers/kairos/`, a
Rust program linked against the pinned crate - not 5DUCI, not the JSON
interface), as two sources, like ftxi and cwmtt: `kairos`, its hypercuboid
search - the check, and the mate verdict from `get_mate_type()`, and **no count**
- and `kairos:naive`, its exhaustive enumerator - the check, the count, and the
verdict where it finds no action. Both say what it set up at every position, and
how it replayed the record.

## Lineages (H47, CHECKPOINT 10)

"An oracle derived from another's code counts with it, and a lineage vouches through
any member that agrees and is not a recorded divergence, at most once" (H47, as ruled
at CHECKPOINT 10). Each oracle's lineage is read from its NOTICE, credits, licence
files and pinned code at every pin bump (`CONTRIBUTING.md`, "Changing a pin") and
declared in one place, its pin in `oracles/oracles.lock.toml` (`lineage`, with the
note of what was read in `lineage_note`); the inventory above renders both, so
`verify` holds this file to the lock file, and the gate counts its two-oracle bar from
the same table (`Lock.lineages()`), which it requires and never defaults: an
implementation the table does not name is an error, not a lineage of its own. What
reading the five pins found (2026-11-01, the local checkouts at their pins; corrected
2026-11-02, after the review of this work re-read them - `docs/BUILD_LOG.md`, issue 577):

- **Kairos is in ftxi's lineage** - its NOTICE credits ftxi; most of its core modules
  mirror ftxi's; its reader is ported, and its mate test, exhaustive enumerator and
  check test's pass set are translated from ftxi's code - the pass set from ftxi's later
  code, after ftxi's pin (above). Its own: wasted-move pruning and its playing engine.
  So Kairos should reproduce ftxi's recorded errors where its code is ftxi's at the pin,
  and not the R1 check entries - because ftxi's own later commit (f66c4ee) changed the
  pass set. A bump of ftxi's pin past that commit brings R1's reading into ftxi's check
  test, and its R1 entries are to be re-read then.
- **ftxi adapts cwmtt's method, not its code.** Its docs credit cwmtt ("using method
  from [penteract/cwmtt], adapted to c++ with improvements"), and its hypercuboid search
  follows cwmtt's literate `FastCheckmate.lhs` step for step - the same decomposition
  and names (`build_HC`, `take_point`, `find_problem`, `jump_order_consistent`,
  `test_present`, `find_checks`) - in C++ over its own data structures; everything else
  of ftxi's is its own, and no code of cwmtt's is in its tree. Counted as two lineages;
  the method they share is why the naive searches and Chess in 5D run beside them. Put
  to the user as a finding, since a step-for-step translation sits near the reuse
  rule's "porting" (`docs/BUILD_LOG.md`, issue 573).
- **Chess in 5D's and the notation parser's 5DFEN board-string readers share an
  origin.** Chess in 5D's `src/fen.js` was written by the notation specification's
  author (Adrien Burgun, a listed contributor of 5d-chess-js) the day he wrote the
  notation parser's `parse_5dfen` (`parsers/game.js`; b8339d4 and c09e3ea, 2021-01-11),
  and the two share their loop and error messages. So on records set up from 5DFEN
  boards a bug in what they share could show in neither. They have diverged since:
  Chess in 5D keeps the unmoved marker and maps even timelines its own way, the
  notation parser drops the marker and reads `-0` as a signed zero (corrected
  2026-11-02: this called them the same code). The notation parser is parse-only and
  never counts towards the bar; they stay two lineages of two roles.
- **cwmtt and Chess in 5D** credit no other implementation, and share no code with the
  other rules oracles.

## Programs of ours that run third-party code

Small programs in the harness load an oracle's code into their own process,
because that oracle offers no other way to ask the question:

| Program | Loads | Why |
|---|---|---|
| `oracles/drivers/ftxi/` (C++) | ftxi's core library, compiled from the pinned export, plus its `tools/search_tools.cpp` | Its stock CLI has no per-position check verdict, and its replay tools do not test a recorded action for royal safety. Where the stock `5dtools` CLI does answer - whether an action exists, the verdict when none does, the action count, the side to move, the number and size of the boards - every gate run holds the driver to it. The check verdict at a position that still has a legal action has no stock counterpart to be held to. |
| `oracles/drivers/cwmtt/Driver.hs` (Haskell) | cwmtt's own modules - its parser, its set-up, its replay and its two searches - compiled from the pinned export with the pinned GHC and the CLI's flags | Its stock CLI prints counts, and draws the boards only as a picture of the last position (`print`): never the boards it holds at each position, nor the side to move. The driver reads and replays the record with the cwmtt code the CLI's `count` runs - its parser, its set-up, and the replay step both replays scan - and prints at every position the boards cwmtt holds and the side to move (and, asked by `observe`, its diagnostics); it answers nothing the CLI answers. The adapter holds the two to each other on every run - same layout, same text left unread, same replay failure, same positions - and pairs a count with a state only then. |
| `oracles/drivers/chessin5d/driver.js` (Node) | the 5d-chess-js library, from the pinned export | The library is an API. It ships a development console (`src/cli.js`), but no command that reports verdicts. |
| `oracles/drivers/notation/driver.js` (Node) | the parser bundled with the notation specification (`parsers/pgn.js` and `parsers/game.js`), from the pinned export | It is a parse-only oracle (H26). The parser's one entry point reads a whole record and ends the process on an error; its command-line program converts records and reports no position. The driver watches the parser through the module objects it reaches its own helpers through, and reports the boards it holds at every position; it changes nothing in it. |
| `oracles/drivers/kairos/` (Rust) | the Kairos crate (`kairos`), compiled from the pinned export with the pinned Rust toolchain as a library of the driver | None of its programs answers the gate's questions about a 5dpgn record: its `kairos` binary plays over 5DUCI, its `ktools` answers per position only from position files of its own, and its JSON interface is a library API of its web build (issue 527 in `docs/BUILD_LOG.md`). The driver reads the record with Kairos's own reader, replays the main line through its own referee and prints, at every position, the boards it holds, the side to move, its check verdict and - by the search asked for - its mate verdict, or its exhaustive count and the verdict where it finds no action; it changes nothing in the crate and copies none of it. No stock tool holds it yet, as `5dtools` holds ftxi's driver (issue 531). |

cwmtt's counts, and how far it replays a record, still come from its own stock
command-line program, unmodified; its state driver adds what cwmtt set up and the
side to move, and nothing else.

These are test-time programs. They are built into `oracles/.cache/` (never
committed) and they are never shipped with or linked into the engine. The oracle
code they load stays in the oracle's repository under the oracle's licence. If the
harness is ever distributed in a form that bundles them with an oracle's code, that
oracle's licence governs the bundle - read it before doing so. The notation
repository's parser is under the X11 licence: its notice goes with any copy, which
the export does (it is the whole pinned tree, `LICENSE` included), and its
no-advertising clause means the project never uses the author's name to promote
itself or anything it makes.

## What here did not originate here

The engine (`engine/`) is written for this project from `docs/rules/README.md`,
the design spec and the notation specification's text. Two pieces follow published
algorithms rather than code: `engine/src/md5.cpp` implements MD5 from RFC 1321
(its algorithm and test vectors), and `engine/src/zobrist.cpp` uses published
numeric constants (SplitMix64, the MurmurHash3 finaliser, xxHash64's primes) to
generate its keys. No code was copied into either.

| Where | From | Licence | What |
|---|---|---|---|
| `oracles/drivers/ftxi/ftxi_driver.cpp`: `apply_action()`, `mainline_action_count()`, and in `main()` the set-up that parses the record and the main-line walk | ftxi/5dchess_engine, `tools/position_tools.cpp` (`apply_action()`, `mainline_action_count()`, `read_position()`), at the pinned commit | BSD-2-Clause; the copyright notice and licence text are kept at the top of the file | About sixty lines that read a record and replay it through the oracle's own API. Adapted: each failure carries a reason, and an action is tested with the oracle's own legality test before it is submitted. |
| `data/t0database/Data.csv` and `data/t0database/LICENSE`, copied byte for byte | [MageOfficial/t0database](https://github.com/MageOfficial/t0database) at commit `d49da4054d02fec577fd3c53368993fe453c586e` (Data.csv: blob `35eb1010d066ebe111428c45ca29bc9fd0ae47d1`, sha256 `37fb7c1c...a4e`, 608,066 bytes) | MIT, "Copyright (c) 2022 MageOChicken"; the licence text is kept beside the data | 761 real games (998 rows, 237 empty), read by the engine's measurements only (the window's \|E\| curve, M7). Not an oracle, not a rules source, not in the gate's corpus. The repository's licence is taken to cover the games it publishes; its author has not been asked where the games came from. Downloaded with the user's approval (CHECKPOINT 3, 2026-10-03). Only these two files were taken: the repository's server code (which uses the Chess in 5D library, a pinned oracle) was not. |
| `docs/rules/README.md`: the quotations in each rule and in its Sources list | public web pages (Wikipedia, the 5D chess fandom wiki and wiki.gg, Steam guides and discussions, TV Tropes, reviews and forums), the game's in-game Guide texts (read as text from the locally installed client, Steam build 7653463) and the 5dpgn specification | each source's own terms; quoted briefly, attributed, for citation | Short verbatim quotations that support each rule statement; the statements, ratings and open questions are written for this project. No rules engine, oracle output or client logic was used. |
| `.claude/helpers/graft-hooks.cjs`, `.claude/helpers/graft-statusline.cjs`, `.claude/skills/graft/SKILL.md`, and the graft entries in `.claude/settings.json`, `.mcp.json`, `.ignore` and `.gitignore` | written by `graft init` of [@nanonets/graft](https://github.com/NanoNets/context-graph-engine) 0.18.0 | MIT | Wiring for a code-navigation tool used by coding agents. Developer tooling: no part of the engine or of the harness, and nothing depends on it. Changed here: in both helpers, the first place they look for graft (`BAKED`), which `graft init` writes as an absolute path into the installing user's profile, is found from node's own install directory instead. |

The harness also *describes* how the oracles read their input, in code of its own,
so that it can tell when an oracle would misread a record: `cwmtt_tags()` in
`oracles/oracle_harness/adapters/cwmtt.py` follows cwmtt's tag grammar;
`would_misread()` in `adapters/chessin5d.py` and the result-token handling in
`oracles/drivers/chessin5d/driver.js` follow how 5d-chess-js splits move text;
`ends_in_a_variation()` in `adapters/ftxi.py` follows which continuation ftxi
replays; and `would_misread()` in `adapters/notation.py` and the set-up checks in
`oracles/drivers/notation/driver.js` follow how the notation repository's parser
reads headers, board names and board sizes. All were written from reading or
probing the oracle, in another language or for another purpose; none copies it.
That is permitted inside `oracles/` and nowhere else.

## Fetched at build time

`python oracles/harness.py build --bootstrap` fetches what a machine lacks, and
`build` installs one oracle's dependencies. All of it lands in `oracles/.cache/`,
which git ignores; none of it is committed, and none of it is used by the engine.

| What | From | How it is pinned |
|---|---|---|
| CMake and Ninja | PyPI wheels, into a private virtualenv (no pip cache) | exact versions, from `[toolchain]` in `oracles/oracles.lock.toml` |
| GHC 9.10.3 (Windows only) | the binary archive on downloads.haskell.org | URL and SHA-256 in the lock file; a mismatch is refused |
| Rust 1.99.0 (Windows: the GNU target; Linux) | the component archives on static.rust-lang.org - rustc, cargo, rust-std, and on Windows rust-mingw (its MinGW linker) - merged into one prefix as rustup would, without rustup; cargo's home is kept inside `oracles/.cache/` | each archive's URL and SHA-256 in the lock file; a mismatch is refused |
| 5d-chess-js's three runtime dependencies (MIT) | npm, from the library's own `package-lock.json`, with install scripts disabled and npm's cache inside `oracles/.cache/` | the library's lockfile, at the pinned commit |

## Where the design spec and the pinned reality differ

The spec was written before the oracles were pinned. What pinning found, and where
the spec stands on each now (this file is authoritative on oracle internals, §11.0):

- **cwmtt no longer uses z3.** Upstream removed the z3 search in March 2023 (it was
  slower than the plain hypercuboid search); at the pinned commit the program
  depends only on GHC's boot packages (its `stack.yaml` still lists the z3 package,
  which nothing uses). cwmtt is still the heavier oracle to build, because it needs
  a Haskell compiler. *Corrected in the spec: register J20 removes the claim.*
- **ftxi no longer packs coordinates into 8 bits.** At the pinned commit a
  coordinate is 32 bits: 12 for the timeline, 12 for the turn, 4 each for rank and
  file. *Corrected: J20 removes it from H24's reasons, and H24 stands on the rest.*
- **A fourth repository is pinned:** the notation specification, as a corpus
  source and the text the engine's parser is written from. It is not a rules
  oracle; its bundled parser code counts as a parse-only oracle, and the harness
  runs it as one (source `notation`, role `parse-oracle`, every tier). *Now in the
  spec: H26 and the §11.0 table.*
- **ftxi is driven through a C++ driver and its stock CLI, not its Python
  bindings.** The bindings expose no query for the check verdict the gate compares.
  *Still differs: §11.0 ("Tiered CI") says "Python bindings"; an edit is proposed
  in `docs/BUILD_LOG.md`.*
- **cwmtt's licence is declared two ways.** Its `LICENSE` file is the GPL-3.0; its
  `cwmtt.cabal` says `BSD3`. It is treated as GPL-3.0 here.
- **"Chess in 5D" means its rules library.** The site's client takes its rules from
  the separate `5d-chess-js` library (AGPL-3.0-or-later); that library is what is
  pinned.
- **Kairos (H52) is asked through a driver, its perft is not the gate's count, and
  parts of it derive from ftxi.** The spec expected its verdicts "through its JSON
  interface or 5DUCI": neither answers them (above, "Kairos, the fourth oracle"). Its
  hypercuboid search leaves out actions that waste a move, so its count comes from its
  exhaustive enumerator. Its NOTICE and its module layout make it a partial derivative
  of ftxi, where H26 counted it as an independent implementation. *Ruled at
  CHECKPOINT 10: in ftxi's lineage (H26, H47, H52, reversal 33); edit 362 for the
  rest.*
- **The oracles disagree with each other** in places. Those are listed, not yet
  adjudicated, in `oracles/DISAGREEMENTS.md`.
- **No oracle answers everything.** The spec asks for a cross-check of move
  counts, check verdicts and mate/stalemate verdicts. cwmtt's CLI gives counts
  only; 5d-chess-js gives verdicts and no counts; only ftxi gives all three, and
  ftxi knows four board variants. What that leaves checked, variant by variant, is
  tabulated in `oracles/DISAGREEMENTS.md`.

## Not here, on purpose

- **The official game client** is not an oracle and is not used: it is believed to
  call some positions checkmate that are not (H25).
- **Stockfish and Lc0** (both GPLv3) are sources of ideas only. No code from either
  is in this repository in any form (H29).
- **No oracle's parser** is used by the engine, and none may be: a parser shared by
  the engine and an oracle corrupts both sides of a comparison identically (H28).

## Keeping this file true

- A pin changes in `oracles/oracles.lock.toml` first (the whole procedure is in
  `CONTRIBUTING.md`); then `python oracles/harness.py provenance --write` refreshes
  the inventory.
- If a pin bump changes a licence file, `verify` fails until the recorded hash is
  updated - which is the prompt to read the new licence.
- Anything new from outside the project gets a row here before it is merged, with
  its licence and its role. Code that the gate checks does not come from outside at
  all.
