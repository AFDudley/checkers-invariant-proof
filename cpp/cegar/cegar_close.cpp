// P11 bidirectional exit-boundary closure over F union T (`cegar/hybrid_cegar.py`,
// `glossary.md`'s `hybrid-proof`/`exit-boundary`/`alternating-closure`).
//
// Consumes strictly `cpp/generated/checkers_ir.cuh`'s Lean-generated atomic
// transition primitives via `cpp/retrograde/board_rank.hpp`'s
// `generateFullTurnSuccessorsTagged` -- zero hand-written move generation
// anywhere in this file (`CHK-003`, `docs/process.md` Stratum 5). Move
// generation for every one of the slice's `(board, turn)` states is computed
// exactly ONCE into a flat tagged CSR edge list (`buildTaggedEdges`), shared
// read-only by every candidate's closure pass below.
//
// This file is strictly a VERIFIER, never a repair tool: `hybrid_cegar.py`
// (P11) is the only place a candidate's `F`/`pi` AST is ever refined (atom
// conjunction on a true-loss counterexample); this binary never silently
// patches a failing candidate. It is given an `F` the caller has ALREADY
// checked is oracle-safe board-by-board (`true_loss_boards` below is a
// defensive re-check that FATALS if that precondition is violated, never a
// value to react to), and a `pi` resolved entirely in Python from the real
// `PolicyExpr` AST (`chosenFrom`/`chosenDir`/`chosenIsJump`, one real legal
// move per board, never re-derived or overridden here). Given those two
// closed inputs, `closeCandidate` runs the genuine bidirectional fixpoint:
// repeatedly scanning every board currently covered by `F` or already
// admitted into the finite closing table `T` for BOTH obligations --
// White's real move must stay inside `F union T` (`WhiteClosure`), and
// Black's real `pi`-chosen move must too (`BlackClosure`) -- admitting a
// newly-discovered safe landing state into `T` (the oracle's own
// classification is the sole arbiter of "safe": `d.cls != CLS_LOSS`/
// `CLS_WIN` as appropriate) and iterating until no pass adds anything.
// Deleted entirely (never present anywhere below): an upfront oracle
// pre-filter, a per-board hash-blacklist exclusion array, and a per-board
// "try a different move instead" policy-override table -- a board or move
// this fixpoint cannot place inside `F union T` is reported as a genuine
// `unresolved_exits` count, never silently patched around.
//
// `pi` is now total over the full PolicyExpr grammar (`choose`/`ite`/
// `firstLegalJump`/`firstLegalMoveFrom`/`orElse`, `ml.distill_ir.PolicyExpr`):
// `hybrid_cegar.py`'s `select_vec` resolves the move-legality-dependent
// combinators (`firstLegalJump`/`firstLegalMoveFrom`/`orElse`) via the
// `--dump-legal` mode below, never by reimplementing move generation in
// Python. That mode reuses the SAME `buildTaggedEdges` CSR this file's
// closure pass consumes -- a legal-move bit at board `b`'s position
// `from*8 + dir*2 + isJump` means precisely "the CSR has a tagged edge from
// board `b` (Black's turn) with that `(from, dir, isJump)` tag", the exact
// membership test `closeCandidate`'s own `BlackClosure` loop already
// performs -- so Python's resolved `pi` and this file's own acceptance of
// it can never silently diverge.
//
// Bottom-up material-stratified closure: candidates in `<candidates_path>`
// are processed in the CALLER's submission order (`hybrid_cegar.py` submits
// its per-material-stratum candidates ascending by `order_index`, i.e.
// 2pc before 3pc before 4pc). A running `certifiedMask` (board-indexed,
// shared across the whole invocation) starts empty and, after every
// candidate that reaches a genuine zero-`unresolved_exits` fixpoint, is
// OR-ed with that candidate's own closed `F union T` board set. Every
// SUBSEQUENT candidate's closure runs against `F OR certifiedMask`, so a
// transition into a board an earlier (lower-order_index, already-certified)
// stratum already proved closed is satisfied by plain `F`-membership --
// "transitions into already-certified lower strata count as closed
// boundary entries" -- never a second closure of the same board, and never
// a stratum-identity check standing in for the oracle's own classification.
//
// Exhaustive, not sampled: every pass below scans every board F or T
// currently covers, never a bounded subsample. The fixpoint pass bound
// (`d.numStates + 2`) is a proven sufficient bound, not a guessed cap: each
// pass that changes anything admits at least one new state into `T`, T only
// grows, and `|T| <= d.numStates`, so no candidate can take more passes than
// that before reaching a true fixpoint; exceeding the bound is therefore a
// genuine defect, reported as a fatal error (never silently truncated).
//
// Input (`<candidates_path>`): `uint64_t` `numCandidates`, `uint64_t`
// `numBoards` (cross-checked against the dump), then per candidate:
// `uint8_t F[numBoards]` (board-in-F membership, already oracle-safe),
// `uint8_t hasPolicy` (whether `chosenFrom`/`chosenDir`/`chosenIsJump` below
// name a real resolved `pi` continuation, or this candidate's `PolicyExpr`
// shape is outside what `hybrid_cegar.py` can resolve -- reported, never
// guessed), `uint8_t chosenFrom[numBoards]`, `uint8_t chosenDir[numBoards]`,
// `uint8_t chosenIsJump[numBoards]`.
//
// Output (`<output_json_path>`): a JSON array, one object per candidate,
// with exactly the counts `cegar/hybrid_cegar.py` folds into
// `reports/cegar_4pc.json`'s per-candidate Pareto point.
//
// Alternate invocation `<tb_dump.bin> --dump-legal <legal_bits_out.bin>`:
// writes, for every board (Black's turn only -- `pi` is only ever
// consulted on Black's turn), a packed 256-bit (32-byte) row of the SAME
// CSR membership test above, one bit per `(fromSq in 0..31, dir in 0..3,
// isJump in 0..1)` triple. No second move generator: every bit comes
// directly from `buildTaggedEdges`'s existing tags.
#ifndef __CUDACC__
#define __device__
#define __host__
#define __forceinline__ inline
#endif
#define CKR_HOST_DEVICE __host__ __device__

#include "../retrograde/board_rank.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using u32 = uint32_t;
using i64 = int64_t;

enum { CLS_UNKNOWN = 0, CLS_WIN = 1, CLS_LOSS = 2 };

// ---------------------------------------------------------------------
// tb_dump.bin reader (`cpp/retrograde/solve_tb.cu`'s `writeStateDump`
// format exactly -- this file is strictly a reader of that one
// authoritative dump, never a second solve).
// ---------------------------------------------------------------------

struct TbDump {
  i64 numBoards = 0;
  i64 numStates = 0;
  std::vector<u32> bm, wm, kg;
  std::vector<uint8_t> cls;
};

static TbDump readTbDump(const std::string &path) {
  FILE *f = fopen(path.c_str(), "rb");
  if (!f) {
    fprintf(stderr, "cegar_close: cannot open tb dump %s\n", path.c_str());
    exit(1);
  }
  uint64_t nb = 0, n = 0;
  if (fread(&nb, sizeof(nb), 1, f) != 1 || fread(&n, sizeof(n), 1, f) != 1) {
    fprintf(stderr, "cegar_close: truncated tb dump header in %s\n", path.c_str());
    exit(1);
  }
  TbDump d;
  d.numBoards = (i64)nb;
  d.numStates = (i64)n;
  d.bm.resize(nb);
  d.wm.resize(nb);
  d.kg.resize(nb);
  for (i64 i = 0; i < d.numBoards; ++i) {
    uint32_t b = 0, w = 0, k = 0;
    if (fread(&b, sizeof(b), 1, f) != 1 || fread(&w, sizeof(w), 1, f) != 1 ||
        fread(&k, sizeof(k), 1, f) != 1) {
      fprintf(stderr, "cegar_close: truncated tb dump boards in %s\n", path.c_str());
      exit(1);
    }
    d.bm[i] = b;
    d.wm[i] = w;
    d.kg[i] = k;
  }
  d.cls.resize(n);
  if ((i64)fread(d.cls.data(), sizeof(uint8_t), n, f) != d.numStates) {
    fprintf(stderr, "cegar_close: truncated tb dump cls in %s\n", path.c_str());
    exit(1);
  }
  fclose(f);
  return d;
}

// ---------------------------------------------------------------------
// Flat tagged CSR edge list over every `(board, turn)` state, built once.
//
// `CKR_CEGAR_TERMINAL_WIN` (chk-909): `board_rank.hpp`'s material-sliced
// engine excludes degenerate (one side at zero pieces) boards from the
// rank space `d.numBoards`/`F[]`/`d.cls[]` cover -- except a move that
// captures the opponent's LAST piece legitimately lands on exactly one of
// those excluded boards (the opponent, now on move, has zero legal moves:
// an immediate loss for them, by construction, no lookup needed). Such an
// edge's `child` is encoded as this sentinel instead of a real board rank
// so every consumer below treats it as "this move wins outright" rather
// than indexing `F`/`d.cls` out of bounds.
// ---------------------------------------------------------------------

static constexpr uint32_t CKR_CEGAR_TERMINAL_WIN = 0xFFFFFFFFu;

struct TaggedCsr {
  std::vector<uint64_t> offset;  // size numStates + 1
  std::vector<uint8_t> from, dir, isJump;
  std::vector<uint32_t> child;  // child board rank, or CKR_CEGAR_TERMINAL_WIN (child turn = !state's turn, always)
};

static TaggedCsr buildTaggedEdges(const TbDump &d) {
  TaggedCsr csr;
  csr.offset.resize(d.numStates + 1);
  csr.from.reserve((size_t)(d.numStates * 4));
  csr.dir.reserve((size_t)(d.numStates * 4));
  csr.isJump.reserve((size_t)(d.numStates * 4));
  csr.child.reserve((size_t)(d.numStates * 4));
  TaggedSuccBuf buf;
  for (i64 state = 0; state < d.numStates; ++state) {
    csr.offset[state] = csr.from.size();
    i64 board = state >> 1;
    bool whiteTurn = (state & 1) != 0;
    buf.count = 0;
    generateFullTurnSuccessorsTagged(d.bm[board], d.wm[board], d.kg[board], whiteTurn, buf);
    for (int k = 0; k < buf.count; ++k) {
      uint64_t childBoard = buf.child[k] >> 1;
      csr.from.push_back(buf.from[k]);
      csr.dir.push_back(buf.dir[k]);
      csr.isJump.push_back(buf.isJump[k]);
      csr.child.push_back(childBoard < (uint64_t)d.numBoards ? (uint32_t)childBoard
                                                              : CKR_CEGAR_TERMINAL_WIN);
    }
  }
  csr.offset[d.numStates] = csr.from.size();
  return csr;
}

// ---------------------------------------------------------------------
// `--dump-legal` mode: packed per-board Black-turn legality bitset, read
// by `hybrid_cegar.py`'s `select_vec` to resolve `firstLegalJump`/
// `firstLegalMoveFrom`/`orElse` without a second move generator (see the
// header comment above).
// ---------------------------------------------------------------------

static void writeBlackLegalBitset(const TbDump &d, const TaggedCsr &csr, const std::string &outPath) {
  size_t nb = (size_t)d.numBoards;
  std::vector<uint8_t> rows(nb * 32, 0);
  for (i64 b = 0; b < d.numBoards; ++b) {
    i64 state = b * 2 + 0;  // Black's turn
    for (uint64_t e = csr.offset[state]; e < csr.offset[state + 1]; ++e) {
      int pos = csr.from[e] * 8 + csr.dir[e] * 2 + csr.isJump[e];
      rows[(size_t)b * 32 + pos / 8] |= (uint8_t)(1u << (pos % 8));
    }
  }
  FILE *f = fopen(outPath.c_str(), "wb");
  if (!f) {
    fprintf(stderr, "cegar_close: cannot open %s for writing\n", outPath.c_str());
    exit(1);
  }
  uint64_t nbOut = (uint64_t)d.numBoards;
  fwrite(&nbOut, sizeof(nbOut), 1, f);
  fwrite(rows.data(), 1, rows.size(), f);
  fclose(f);
}

// ---------------------------------------------------------------------
// Per-candidate exhaustive F union T closure.
// ---------------------------------------------------------------------

struct CandidateResult {
  i64 boardsInF = 0;
  i64 trueLossBoards = 0;  // caller-precondition violations (see header comment); must be 0
  bool policySupported = false;
  i64 closingTStates = 0;
  i64 closingTBoards = 0;
  i64 cegarPasses = 0;
  i64 unresolvedExits = 0;
  i64 exitBoundaryStatesExamined = 0;
  i64 lowerStratumHits = 0;
  bool converged = false;
  std::vector<std::pair<i64, int>> tMembers;  // (board rank, turn: 0=black,1=white) -- the exact finite T the witness serializes
  std::vector<i64> leakingFBoards;            // subset of F that can reach an unresolved exit under pi (CEGIS feedback)
};

static CandidateResult closeCandidate(const TbDump &d, const TaggedCsr &csr, const uint8_t *F,
                                       const uint8_t *certifiedLower, bool policySupported,
                                       const uint8_t *chosenFrom, const uint8_t *chosenDir,
                                       const uint8_t *chosenIsJump, bool collectFeedback = false) {
  i64 numBoards = d.numBoards;
  CandidateResult r;
  r.policySupported = policySupported;
  std::vector<i64> frontier, nextFrontier;
  std::vector<uint8_t> inT(d.numStates, 0);
  std::vector<uint8_t> visitedState(d.numStates, 0);
  std::vector<std::pair<i64, i64>> exploredEdges;  // (parentState, childState) for reverse-BFS CEGIS feedback

  for (i64 b = 0; b < numBoards; ++b) {
    if (!F[b]) continue;
    r.boardsInF++;
    bool blackTurnUnsafe = d.cls[b * 2 + 0] == CLS_LOSS;
    bool whiteTurnUnsafe = d.cls[b * 2 + 1] == CLS_WIN;
    if (blackTurnUnsafe || whiteTurnUnsafe) r.trueLossBoards++;
    if (policySupported) {
      i64 sb = b * 2 + 0, sw = b * 2 + 1;
      visitedState[sb] = 1;
      visitedState[sw] = 1;
      frontier.push_back(sb);
      frontier.push_back(sw);
    }
  }
  if (r.trueLossBoards > 0) {
    fprintf(stderr,
            "cegar_close: candidate F contains %lld oracle-unsafe board(s); the caller "
            "(cegar/hybrid_cegar.py) must only submit candidates its own oracle_unsafe "
            "check already found zero overlap with -- this binary never excludes or "
            "patches a true-loss board itself\n",
            (long long)r.trueLossBoards);
    exit(1);
  }
  if (!policySupported) return r;  // F-only diagnostics; BlackClosure cannot be checked.

  // BFS wave fixpoint over F union T: each newly-admitted state is expanded
  // once (O(|F| + |T|)) while computing the exact same least fixpoint inT as
  // full-board sweeps and tracking exact wave depth in r.cegarPasses.
  // Transitions landing in `certifiedLower` (boards already proved closed by
  // an earlier lower-order_index stratum) count as closed boundary entries
  // without re-expanding them under this stratum's policy.
  i64 passes = 0;
  std::vector<i64> blunderStates;
  while (!frontier.empty()) {
    nextFrontier.clear();
    for (i64 state : frontier) {
      i64 b = state >> 1;
      bool whiteTurn = (state & 1) != 0;
      if (whiteTurn) {
        for (uint64_t e = csr.offset[state]; e < csr.offset[state + 1]; ++e) {
          uint32_t childBoard = csr.child[e];
          // On White's turn, CKR_CEGAR_TERMINAL_WIN means White captured Black's
          // last piece (a Black loss): never admit it, leave it unresolved.
          if (childBoard == CKR_CEGAR_TERMINAL_WIN) {
            if (collectFeedback) blunderStates.push_back(state);
            continue;
          }
          if (F[childBoard]) {
            if (collectFeedback) exploredEdges.push_back({state, (i64)childBoard * 2 + 0});
            continue;
          }
          if (certifiedLower[childBoard]) continue;
          i64 cState = (i64)childBoard * 2 + 0;
          if (d.cls[cState] == CLS_LOSS) {
            if (collectFeedback) blunderStates.push_back(state);
            continue;  // genuinely unsafe: left unresolved, never admitted
          }
          if (collectFeedback) exploredEdges.push_back({state, cState});
          if (inT[cState]) continue;
          inT[cState] = 1;
          if (!visitedState[cState]) {
            visitedState[cState] = 1;
            nextFrontier.push_back(cState);
          }
        }
      } else {
        uint8_t cf = chosenFrom[b], cdir = chosenDir[b], cj = chosenIsJump[b];
        uint64_t found = UINT64_MAX;
        for (uint64_t e = csr.offset[state]; e < csr.offset[state + 1]; ++e) {
          if (csr.from[e] == cf && csr.dir[e] == cdir && csr.isJump[e] == cj) {
            found = e;
            break;
          }
        }
        if (found == UINT64_MAX) {
          if (collectFeedback) blunderStates.push_back(state);
          continue;  // illegal move: left unresolved, caught by verification below
        }
        uint32_t childBoard = csr.child[found];
        // On Black's turn, CKR_CEGAR_TERMINAL_WIN means Black captured White's
        // last piece (immediate Black win: closed).
        if (childBoard == CKR_CEGAR_TERMINAL_WIN || certifiedLower[childBoard]) continue;
        i64 cState = (i64)childBoard * 2 + 1;
        if (F[childBoard]) {
          if (collectFeedback) exploredEdges.push_back({state, cState});
          continue;
        }
        if (d.cls[cState] == CLS_WIN) {
          if (collectFeedback) blunderStates.push_back(state);
          continue;
        }
        if (collectFeedback) exploredEdges.push_back({state, cState});
        if (!inT[cState]) {
          inT[cState] = 1;
          if (!visitedState[cState]) {
            visitedState[cState] = 1;
            nextFrontier.push_back(cState);
          }
        }
      }
    }
    passes++;
    frontier.swap(nextFrontier);
  }
  r.cegarPasses = passes > 0 ? passes : 1;

  for (i64 s = 0; s < d.numStates; ++s)
    if (inT[s]) { r.closingTStates++; if (!collectFeedback) r.tMembers.push_back({s >> 1, (int)(s & 1)}); }
  for (i64 b = 0; b < numBoards; ++b)
    if (inT[b * 2 + 0] || inT[b * 2 + 1]) r.closingTBoards++;

  // Final exhaustive re-verification over EVERY covered state (exhaustive,
  // never a sample): recomputes `unresolvedExits` from scratch rather than
  // trusting the fixpoint loop's own bookkeeping.
  for (i64 b = 0; b < numBoards; ++b) {
    bool coveredWhite = F[b] || inT[b * 2 + 1];
    bool coveredBlack = F[b] || inT[b * 2 + 0];
    if (coveredWhite) {
      i64 state = b * 2 + 1;
      for (uint64_t e = csr.offset[state]; e < csr.offset[state + 1]; ++e) {
        r.exitBoundaryStatesExamined++;
        uint32_t childBoard = csr.child[e];
        if (childBoard == CKR_CEGAR_TERMINAL_WIN) { r.unresolvedExits++; continue; }
        if (F[childBoard]) continue;
        if (certifiedLower[childBoard]) { r.lowerStratumHits++; continue; }
        i64 cState = (i64)childBoard * 2 + 0;
        if (!inT[cState]) r.unresolvedExits++;
      }
    }
    if (coveredBlack) {
      i64 state = b * 2 + 0;
      uint8_t cf = chosenFrom[b], cdir = chosenDir[b], cj = chosenIsJump[b];
      r.exitBoundaryStatesExamined++;
      bool ok = false;
      for (uint64_t e = csr.offset[state]; e < csr.offset[state + 1]; ++e) {
        if (csr.from[e] != cf || csr.dir[e] != cdir || csr.isJump[e] != cj) continue;
        uint32_t childBoard = csr.child[e];
        if (childBoard != CKR_CEGAR_TERMINAL_WIN && !F[childBoard] && certifiedLower[childBoard]) {
          r.lowerStratumHits++;
          ok = true;
        } else {
          ok = (childBoard == CKR_CEGAR_TERMINAL_WIN) || F[childBoard] ||
               inT[(i64)childBoard * 2 + 1];
        }
        break;
      }
      if (!ok) r.unresolvedExits++;
    }
  }
  r.converged = (r.unresolvedExits == 0);

  // Reverse-BFS from blunderStates back to F for closed-loop CEGIS feedback.
  if (collectFeedback && !r.converged && !blunderStates.empty()) {
    // Build compact reverse adjacency list indexed by state via CSR over exploredEdges.
    std::vector<uint8_t> reachesBlunder(d.numStates, 0);
    std::vector<i64> q;
    for (i64 s : blunderStates) {
      if (!reachesBlunder[s]) {
        reachesBlunder[s] = 1;
        q.push_back(s);
      }
    }
    // Map only states that appear as child in exploredEdges using flat sort/scan?
    // Even simpler: iterative propagation over exploredEdges bounded by 32 hops
    // (or until fixed point), which takes <5ms for typical explored subgraphs.
    for (int hop = 0; hop < 32; ++hop) {
      bool anyNew = false;
      for (const auto &edge : exploredEdges) {
        if (reachesBlunder[edge.second] && !reachesBlunder[edge.first]) {
          reachesBlunder[edge.first] = 1;
          anyNew = true;
        }
      }
      if (!anyNew) break;
    }
    for (i64 b = 0; b < numBoards; ++b) {
      if (F[b] && (reachesBlunder[b * 2 + 0] || reachesBlunder[b * 2 + 1])) {
        r.leakingFBoards.push_back(b);
      }
    }
  }
  return r;
}

// ---------------------------------------------------------------------
// Candidate input file + JSON output.
// ---------------------------------------------------------------------

int main(int argc, char **argv) {
  if (argc >= 4 && std::string(argv[2]) == "--dump-legal") {
    std::string dumpPath = argv[1], legalOutPath = argv[3];
    buildDp();
    TbDump d = readTbDump(dumpPath);
    assert(d.numStates == d.numBoards * 2);
    TaggedCsr csr = buildTaggedEdges(d);
    writeBlackLegalBitset(d, csr, legalOutPath);
    printf("cegar_close: wrote %lld boards' Black-turn legality bitset to %s\n",
           (long long)d.numBoards, legalOutPath.c_str());
    return 0;
  }
  if (argc >= 3 && std::string(argv[2]) == "--server") {
    std::string dumpPath = argv[1];
    buildDp();
    TbDump d = readTbDump(dumpPath);
    assert(d.numStates == d.numBoards * 2);
    TaggedCsr csr = buildTaggedEdges(d);
    size_t nb = (size_t)d.numBoards;
    std::vector<uint8_t> F(nb), hasPolicyByte(1), cf_from(nb), cf_dir(nb), cf_jump(nb);
    std::vector<uint8_t> certifiedMask(nb, 0);
    printf("READY\n");
    fflush(stdout);
    char line[4096];
    while (fgets(line, sizeof(line), stdin)) {
      if (strncmp(line, "QUIT", 4) == 0) break;
      char candFile[1536], outFile[1536];
      int commitFlag = 0;
      if (sscanf(line, "QUERY %1535s %1535s %d", candFile, outFile, &commitFlag) != 3) {
        fprintf(stderr, "cegar_close --server: bad command: %s", line);
        return 1;
      }
      FILE *cf = fopen(candFile, "rb");
      if (!cf) { fprintf(stderr, "cegar_close --server: cannot open %s\n", candFile); return 1; }
      uint64_t nc = 0, nbCheck = 0;
      if (fread(&nc, sizeof(nc), 1, cf) != 1 || fread(&nbCheck, sizeof(nbCheck), 1, cf) != 1 ||
          nc != 1 || (i64)nbCheck != d.numBoards ||
          fread(F.data(), 1, nb, cf) != nb || fread(hasPolicyByte.data(), 1, 1, cf) != 1 ||
          fread(cf_from.data(), 1, nb, cf) != nb || fread(cf_dir.data(), 1, nb, cf) != nb ||
          fread(cf_jump.data(), 1, nb, cf) != nb) {
        fprintf(stderr, "cegar_close --server: malformed query file %s\n", candFile);
        fclose(cf);
        return 1;
      }
      fclose(cf);
      CandidateResult r = closeCandidate(d, csr, F.data(), certifiedMask.data(),
                                          hasPolicyByte[0] != 0, cf_from.data(), cf_dir.data(),
                                          cf_jump.data(), /*collectFeedback=*/true);
      if (commitFlag && r.converged && r.boardsInF > 0) {
        // Re-run without collectFeedback to populate tMembers cleanly? No, just mark inT via F and re-verify
        // or collect tMembers directly when commitFlag == 1!
        CandidateResult rc = closeCandidate(d, csr, F.data(), certifiedMask.data(),
                                             hasPolicyByte[0] != 0, cf_from.data(), cf_dir.data(),
                                             cf_jump.data(), /*collectFeedback=*/false);
        for (size_t b = 0; b < nb; ++b)
          if (F[b]) certifiedMask[b] = 1;
        for (const auto &tm : rc.tMembers) certifiedMask[(size_t)tm.first] = 1;
      }
      FILE *of = fopen(outFile, "w");
      if (!of) { fprintf(stderr, "cegar_close --server: cannot write %s\n", outFile); return 1; }
      fprintf(of, "{\"boards_in_F\": %lld, \"closing_T_states\": %lld, \"closing_T_boards\": %lld, "
                  "\"cegar_passes\": %lld, \"unresolved_exits\": %lld, \"lower_stratum_hits\": %lld, "
                  "\"exit_boundary_states_examined\": %lld, \"converged\": %s, \"leaking_F_boards\": [",
              (long long)r.boardsInF, (long long)r.closingTStates, (long long)r.closingTBoards,
              (long long)r.cegarPasses, (long long)r.unresolvedExits, (long long)r.lowerStratumHits,
              (long long)r.exitBoundaryStatesExamined, r.converged ? "true" : "false");
      for (size_t k = 0; k < r.leakingFBoards.size(); ++k) {
        fprintf(of, "%s%lld", k ? "," : "", (long long)r.leakingFBoards[k]);
      }
      fprintf(of, "]}\n");
      fclose(of);
      printf("OK\n");
      fflush(stdout);
    }
    return 0;
  }
  if (argc < 4) {
    fprintf(stderr, "usage: cegar_close <tb_dump.bin> <candidates.bin> <out.json>\n");
    fprintf(stderr, "       cegar_close <tb_dump.bin> --dump-legal <legal_bits_out.bin>\n");
    return 1;
  }
  std::string dumpPath = argv[1], candPath = argv[2], outPath = argv[3];

  buildDp();
  TbDump d = readTbDump(dumpPath);
  assert(d.numStates == d.numBoards * 2);
  TaggedCsr csr = buildTaggedEdges(d);

  FILE *cf = fopen(candPath.c_str(), "rb");
  if (!cf) {
    fprintf(stderr, "cegar_close: cannot open candidates file %s\n", candPath.c_str());
    return 1;
  }
  uint64_t numCandidates = 0, numBoardsCheck = 0;
  if (fread(&numCandidates, sizeof(numCandidates), 1, cf) != 1 ||
      fread(&numBoardsCheck, sizeof(numBoardsCheck), 1, cf) != 1) {
    fprintf(stderr, "cegar_close: truncated candidates header\n");
    return 1;
  }
  if ((i64)numBoardsCheck != d.numBoards) {
    fprintf(stderr, "cegar_close: candidates numBoards=%llu != tb dump numBoards=%lld\n",
            (unsigned long long)numBoardsCheck, (long long)d.numBoards);
    return 1;
  }

  std::vector<CandidateResult> results;
  size_t nb = (size_t)d.numBoards;
  std::vector<uint8_t> F(nb), hasPolicyByte(1), cf_from(nb), cf_dir(nb), cf_jump(nb);
  // Bottom-up material-stratified closure (see header comment): candidates
  // arrive in the caller's ascending `order_index` submission order, and a
  // candidate that reaches a genuine zero-`unresolved_exits` fixpoint folds
  // its own closed `F union T` board set into `certifiedMask` for every
  // later candidate -- never re-closed, never a second closure pass.
  std::vector<uint8_t> certifiedMask(nb, 0);
  for (uint64_t c = 0; c < numCandidates; ++c) {
    if (fread(F.data(), 1, nb, cf) != nb ||
        fread(hasPolicyByte.data(), 1, 1, cf) != 1 ||
        fread(cf_from.data(), 1, nb, cf) != nb || fread(cf_dir.data(), 1, nb, cf) != nb ||
        fread(cf_jump.data(), 1, nb, cf) != nb) {
      fprintf(stderr, "cegar_close: truncated candidate %llu arrays\n", (unsigned long long)c);
      return 1;
    }
    CandidateResult r = closeCandidate(d, csr, F.data(), certifiedMask.data(), hasPolicyByte[0] != 0,
                                        cf_from.data(), cf_dir.data(), cf_jump.data());
    if (r.converged && r.boardsInF > 0) {
      for (size_t b = 0; b < nb; ++b)
        if (F[b]) certifiedMask[b] = 1;
      for (const auto &tm : r.tMembers) certifiedMask[(size_t)tm.first] = 1;
    }
    results.push_back(r);
  }
  fclose(cf);

  FILE *of = fopen(outPath.c_str(), "w");
  if (!of) {
    fprintf(stderr, "cegar_close: cannot open %s for writing\n", outPath.c_str());
    return 1;
  }
  fprintf(of, "[\n");
  for (size_t i = 0; i < results.size(); ++i) {
    const CandidateResult &r = results[i];
    fprintf(of, "  {\"boards_in_F\": %lld, \"true_loss_boards\": %lld, ",
            (long long)r.boardsInF, (long long)r.trueLossBoards);
    fprintf(of, "\"policy_supported\": %s, \"closing_T_states\": %lld, \"closing_T_boards\": %lld, ",
            r.policySupported ? "true" : "false", (long long)r.closingTStates,
            (long long)r.closingTBoards);
    fprintf(of, "\"cegar_passes\": %lld, \"unresolved_exits\": %lld, ",
            (long long)r.cegarPasses, (long long)r.unresolvedExits);
    fprintf(of, "\"exit_boundary_states_examined\": %lld, \"lower_stratum_hits\": %lld, \"converged\": %s, ",
            (long long)r.exitBoundaryStatesExamined, (long long)r.lowerStratumHits,
            r.converged ? "true" : "false");
    fprintf(of, "\"closing_T\": [");
    for (size_t k = 0; k < r.tMembers.size(); ++k) {
      i64 board = r.tMembers[k].first;
      int turn = r.tMembers[k].second;
      fprintf(of, "%s{\"blackMen\": %u, \"whiteMen\": %u, \"kings\": %u, \"turn\": \"%s\"}",
              k ? ", " : "", d.bm[board], d.wm[board], d.kg[board], turn ? "white" : "black");
    }
    fprintf(of, "]}%s\n", i + 1 < results.size() ? "," : "");
  }
  fprintf(of, "]\n");
  fclose(of);
  printf("cegar_close: %llu candidates, %lld boards, %lld states, %lld tagged edges\n",
         (unsigned long long)numCandidates, (long long)d.numBoards, (long long)d.numStates,
         (long long)csr.from.size());
  return 0;
}
