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
  bool converged = false;
  std::vector<std::pair<i64, int>> tMembers;  // (board rank, turn: 0=black,1=white) -- the exact finite T the witness serializes
};

static CandidateResult closeCandidate(const TbDump &d, const TaggedCsr &csr, const uint8_t *F,
                                       bool policySupported, const uint8_t *chosenFrom,
                                       const uint8_t *chosenDir, const uint8_t *chosenIsJump) {
  i64 numBoards = d.numBoards;
  CandidateResult r;
  r.policySupported = policySupported;
  for (i64 b = 0; b < numBoards; ++b) {
    if (!F[b]) continue;
    r.boardsInF++;
    bool blackTurnUnsafe = d.cls[b * 2 + 0] == CLS_LOSS;
    bool whiteTurnUnsafe = d.cls[b * 2 + 1] == CLS_WIN;
    if (blackTurnUnsafe || whiteTurnUnsafe) r.trueLossBoards++;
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

  std::vector<uint8_t> inT(d.numStates, 0);
  i64 maxPasses = d.numStates + 2;
  bool converged = false;
  for (i64 p = 0; p < maxPasses; ++p) {
    bool changed = false;
    for (i64 b = 0; b < numBoards; ++b) {
      bool coveredWhite = F[b] || inT[b * 2 + 1];
      bool coveredBlack = F[b] || inT[b * 2 + 0];

      if (coveredWhite) {
        i64 state = b * 2 + 1;
        for (uint64_t e = csr.offset[state]; e < csr.offset[state + 1]; ++e) {
          uint32_t childBoard = csr.child[e];
          if (childBoard == CKR_CEGAR_TERMINAL_WIN) continue;  // captures Black's last piece: wins outright
          if (F[childBoard]) continue;
          i64 cState = (i64)childBoard * 2 + 0;
          if (inT[cState]) continue;
          if (d.cls[cState] == CLS_LOSS) continue;  // genuinely unsafe: left unresolved, never admitted
          inT[cState] = 1;
          changed = true;
        }
      }

      if (coveredBlack) {
        i64 state = b * 2 + 0;
        uint8_t cf = chosenFrom[b], cdir = chosenDir[b], cj = chosenIsJump[b];
        uint64_t found = UINT64_MAX;
        for (uint64_t e = csr.offset[state]; e < csr.offset[state + 1]; ++e) {
          if (csr.from[e] == cf && csr.dir[e] == cdir && csr.isJump[e] == cj) {
            found = e;
            break;
          }
        }
        if (found == UINT64_MAX) {
          fprintf(stderr,
                  "cegar_close: pi chose an illegal move at board %lld (from=%d dir=%d "
                  "isJump=%d) -- hybrid_cegar.py's policy resolution must only ever name "
                  "a move the real CSR actually contains\n",
                  (long long)b, cf, cdir, cj);
          exit(1);
        }
        uint32_t childBoard = csr.child[found];
        if (childBoard != CKR_CEGAR_TERMINAL_WIN && !F[childBoard]) {
          i64 cState = (i64)childBoard * 2 + 1;
          if (!inT[cState] && d.cls[cState] != CLS_WIN) {
            inT[cState] = 1;
            changed = true;
          }
        }
      }
    }
    if (!changed) {
      converged = true;
      r.cegarPasses = p + 1;
      break;
    }
    r.cegarPasses = p + 1;
  }
  if (!converged) {
    fprintf(stderr, "cegar_close: candidate did not reach a T fixpoint within %lld passes\n",
            (long long)maxPasses);
    exit(1);
  }

  for (i64 s = 0; s < d.numStates; ++s)
    if (inT[s]) { r.closingTStates++; r.tMembers.push_back({s >> 1, (int)(s & 1)}); }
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
        if (childBoard == CKR_CEGAR_TERMINAL_WIN) continue;
        if (F[childBoard]) continue;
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
        ok = (childBoard == CKR_CEGAR_TERMINAL_WIN) || F[childBoard] ||
             inT[(i64)childBoard * 2 + 1];
        break;
      }
      if (!ok) r.unresolvedExits++;
    }
  }
  r.converged = (r.unresolvedExits == 0);
  return r;
}

// ---------------------------------------------------------------------
// Candidate input file + JSON output.
// ---------------------------------------------------------------------

int main(int argc, char **argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: cegar_close <tb_dump.bin> <candidates.bin> <out.json>\n");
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
  for (uint64_t c = 0; c < numCandidates; ++c) {
    if (fread(F.data(), 1, nb, cf) != nb ||
        fread(hasPolicyByte.data(), 1, 1, cf) != 1 ||
        fread(cf_from.data(), 1, nb, cf) != nb || fread(cf_dir.data(), 1, nb, cf) != nb ||
        fread(cf_jump.data(), 1, nb, cf) != nb) {
      fprintf(stderr, "cegar_close: truncated candidate %llu arrays\n", (unsigned long long)c);
      return 1;
    }
    results.push_back(closeCandidate(d, csr, F.data(), hasPolicyByte[0] != 0, cf_from.data(),
                                      cf_dir.data(), cf_jump.data()));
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
    fprintf(of, "\"exit_boundary_states_examined\": %lld, \"converged\": %s, ",
            (long long)r.exitBoundaryStatesExamined, r.converged ? "true" : "false");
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
