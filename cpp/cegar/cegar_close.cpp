// P11 bidirectional hybrid CEGAR exit-boundary closure (`cegar/hybrid_cegar.py`,
// `glossary.md`'s `hybrid-proof`/`exit-boundary`/`alternating-closure`).
//
// Consumes strictly `cpp/generated/checkers_ir.cuh`'s Lean-generated atomic
// transition primitives via `cpp/retrograde/board_rank.hpp`'s
// `generateFullTurnSuccessorsTagged` -- zero hand-written move generation
// anywhere in this file (`CHK-003`, `docs/process.md` Stratum 5). Move
// generation for every one of the <=4-piece slice's 14,722,182 `(board,
// turn)` states is computed exactly ONCE into a flat tagged CSR edge list
// (`buildTaggedEdges`), shared read-only by every P10 candidate's closure
// pass below -- the expensive part (`checkers_apply`/`checkers_has_any_jump`
// chaining) never re-runs per candidate or per CEGAR pass, so the
// per-candidate fixpoint (`closeCandidate`) is pure array arithmetic over
// that one CSR, with ZERO Python-level move generation anywhere in the P11
// pipeline (`cegar/hybrid_cegar.py` only evaluates each candidate's real
// `BitboardExpr`/`PolicyExpr` -- the thing under test -- and hands the
// resulting membership/move arrays to this binary).
//
// Exhaustive, not sampled: every pass below scans every board still
// surviving in a candidate's `F`, never a bounded subsample
// (`EXIT_BOUNDARY_SAMPLE` is deleted, not shrunk). The per-candidate pass
// bound (`maxPasses = boardsInFInitial + 2`) is a PROVEN sufficient bound,
// not a guessed cap: each pass that changes anything excludes at least one
// previously-surviving board, and `excluded` only grows, so no candidate
// can take more passes than it has boards before reaching a true fixpoint;
// exceeding the bound is therefore a genuine defect, reported as a fatal
// error (never silently truncated).
//
// Input (`<candidates_path>`): `uint64_t` `numCandidates`, `uint64_t`
// `numBoards` (cross-checked against the dump), then per candidate:
// `uint8_t F[numBoards]` (board-in-F membership), `uint8_t
// chosenFrom[numBoards]`, `uint8_t chosenDir[numBoards]`, `uint8_t
// chosenIsJump[numBoards]` -- `cegar/hybrid_cegar.py`'s vectorized
// `BitboardExpr`/`PolicyExpr` evaluation of every candidate's real IR over
// every real board.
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
// Per-candidate exit-boundary closure.
// ---------------------------------------------------------------------

struct CandidateResult {
  i64 boardsInFInitial = 0, boardsInFFinal = 0;
  i64 trueLossDirect = 0, whiteForcedTrueLoss = 0, childFalseNegativeRepairs = 0, weakenedFStates = 0;
  i64 excludedBoards = 0, closingTSize = 0, repairedBoardsDistinct = 0;
  i64 exitBoundaryStatesExamined = 0, unresolvedExits = 0;
  i64 cegarPasses = 0;
};

static CandidateResult closeCandidate(const TbDump &d, const TaggedCsr &csr,
                                       const uint8_t *F, const uint8_t *chosenFrom,
                                       const uint8_t *chosenDir, const uint8_t *chosenIsJump) {
  i64 numBoards = d.numBoards;
  CandidateResult r;
  for (i64 b = 0; b < numBoards; ++b)
    if (F[b]) r.boardsInFInitial++;

  std::vector<uint8_t> excluded(numBoards, 0);
  for (i64 b = 0; b < numBoards; ++b) {
    if (!F[b]) continue;
    bool blackTurnUnsafe = d.cls[b * 2 + 0] == CLS_LOSS;
    bool whiteTurnUnsafe = d.cls[b * 2 + 1] == CLS_WIN;
    if (blackTurnUnsafe || whiteTurnUnsafe) {
      excluded[b] = 1;
      r.trueLossDirect++;
    }
  }

  std::vector<uint8_t> inClosingT(d.numStates, 0);
  std::vector<uint8_t> repaired(numBoards, 0);
  std::vector<uint8_t> effFrom(chosenFrom, chosenFrom + numBoards);
  std::vector<uint8_t> effDir(chosenDir, chosenDir + numBoards);
  std::vector<uint8_t> effIsJump(chosenIsJump, chosenIsJump + numBoards);

  i64 maxPasses = r.boardsInFInitial + 2;
  bool converged = false;
  for (i64 p = 0; p < maxPasses; ++p) {
    bool changed = false;
    std::vector<uint8_t> curExcluded = excluded;  // stable snapshot for this whole pass

    // WHITE-TURN obligation: every real White move must stay safe.
    for (i64 b = 0; b < numBoards; ++b) {
      if (!F[b] || curExcluded[b]) continue;
      i64 state = b * 2 + 1;
      bool forcedLoss = false;
      for (uint64_t e = csr.offset[state]; e < csr.offset[state + 1]; ++e) {
        uint32_t childBoard = csr.child[e];
        if (childBoard == CKR_CEGAR_TERMINAL_WIN) {
          // White's move captures Black's last piece: an unconditional
          // loss for Black, no `d.cls` lookup needed or possible.
          forcedLoss = true;
          break;
        }
        i64 cState = (i64)childBoard * 2 + 0;
        if (d.cls[cState] == CLS_LOSS) {
          forcedLoss = true;
          break;
        }
        bool childInF = F[childBoard] && !curExcluded[childBoard];
        if (!childInF) inClosingT[cState] = 1;
      }
      if (forcedLoss) {
        excluded[b] = 1;
        changed = true;
        r.whiteForcedTrueLoss++;
      }
    }

    // BLACK-TURN obligation: pi's witness (repaired if needed) must stay
    // inside F; failing that, close into T; failing that, weaken F.
    for (i64 b = 0; b < numBoards; ++b) {
      if (!F[b] || curExcluded[b]) continue;
      i64 state = b * 2 + 0;
      uint8_t cf = chosenFrom[b], cd = chosenDir[b], cj = chosenIsJump[b];
      bool resolved = false;
      for (uint64_t e = csr.offset[state]; e < csr.offset[state + 1]; ++e) {
        if (csr.from[e] != cf || csr.dir[e] != cd || csr.isJump[e] != cj) continue;
        uint32_t childBoard = csr.child[e];
        if (childBoard == CKR_CEGAR_TERMINAL_WIN) {
          resolved = true;  // chosen move captures Black's last piece: wins outright
          break;
        }
        if (F[childBoard] && !curExcluded[childBoard]) {
          resolved = true;
          break;
        }
      }
      if (!resolved) {
        for (uint64_t e = csr.offset[state]; e < csr.offset[state + 1]; ++e) {
          uint32_t childBoard = csr.child[e];
          if (childBoard == CKR_CEGAR_TERMINAL_WIN ||
              (F[childBoard] && !curExcluded[childBoard])) {
            effFrom[b] = csr.from[e];
            effDir[b] = csr.dir[e];
            effIsJump[b] = csr.isJump[e];
            r.childFalseNegativeRepairs++;
            repaired[b] = 1;
            resolved = true;
            break;
          }
        }
      }
      if (resolved) continue;
      bool found = false;
      for (uint64_t e = csr.offset[state]; e < csr.offset[state + 1]; ++e) {
        uint32_t childBoard = csr.child[e];
        if (childBoard == CKR_CEGAR_TERMINAL_WIN) {
          // An outright win needs no "is the opponent not WIN" check --
          // it is already the best possible outcome for this move.
          effFrom[b] = csr.from[e];
          effDir[b] = csr.dir[e];
          effIsJump[b] = csr.isJump[e];
          r.childFalseNegativeRepairs++;
          repaired[b] = 1;
          found = true;
          break;
        }
        i64 cState = (i64)childBoard * 2 + 1;
        if (d.cls[cState] != CLS_WIN) {
          effFrom[b] = csr.from[e];
          effDir[b] = csr.dir[e];
          effIsJump[b] = csr.isJump[e];
          r.childFalseNegativeRepairs++;
          repaired[b] = 1;
          inClosingT[cState] = 1;
          found = true;
          break;
        }
      }
      if (!found) {
        excluded[b] = 1;
        changed = true;
        r.weakenedFStates++;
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
    fprintf(stderr, "cegar_close: candidate did not converge within %lld passes\n",
            (long long)maxPasses);
    exit(1);
  }

  std::vector<uint8_t> finalF(numBoards);
  for (i64 b = 0; b < numBoards; ++b) {
    finalF[b] = F[b] && !excluded[b];
    if (excluded[b]) r.excludedBoards++;
    if (finalF[b]) r.boardsInFFinal++;
  }
  for (i64 s = 0; s < d.numStates; ++s)
    if (inClosingT[s]) r.closingTSize++;
  for (i64 b = 0; b < numBoards; ++b)
    if (repaired[b]) r.repairedBoardsDistinct++;

  // Final re-verification over EVERY surviving board (exhaustive, never a
  // sample): every exit is either back in F, repaired back in F, or
  // recorded safe in T. Any remainder is a genuine construction bug.
  for (i64 b = 0; b < numBoards; ++b) {
    if (!finalF[b]) continue;
    i64 stateW = b * 2 + 1;
    for (uint64_t e = csr.offset[stateW]; e < csr.offset[stateW + 1]; ++e) {
      r.exitBoundaryStatesExamined++;
      uint32_t childBoard = csr.child[e];
      if (childBoard == CKR_CEGAR_TERMINAL_WIN) continue;  // White wins outright: never an unresolved exit
      if (finalF[childBoard]) continue;
      i64 cState = (i64)childBoard * 2 + 0;
      if (!inClosingT[cState] || d.cls[cState] == CLS_LOSS) r.unresolvedExits++;
    }
    i64 stateB = b * 2 + 0;
    uint8_t mf = effFrom[b], md = effDir[b], mj = effIsJump[b];
    r.exitBoundaryStatesExamined++;
    bool ok = false;
    for (uint64_t e = csr.offset[stateB]; e < csr.offset[stateB + 1]; ++e) {
      if (csr.from[e] != mf || csr.dir[e] != md || csr.isJump[e] != mj) continue;
      uint32_t childBoard = csr.child[e];
      if (childBoard == CKR_CEGAR_TERMINAL_WIN) {
        ok = true;  // chosen move wins outright
        break;
      }
      if (finalF[childBoard]) {
        ok = true;
        break;
      }
      i64 cState = (i64)childBoard * 2 + 1;
      if (inClosingT[cState]) {
        ok = true;
        break;
      }
    }
    if (!ok) r.unresolvedExits++;
  }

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
  std::vector<uint8_t> F(d.numBoards), cf_from(d.numBoards), cf_dir(d.numBoards), cf_jump(d.numBoards);
  for (uint64_t c = 0; c < numCandidates; ++c) {
    size_t nb = (size_t)d.numBoards;
    if (fread(F.data(), 1, nb, cf) != nb || fread(cf_from.data(), 1, nb, cf) != nb ||
        fread(cf_dir.data(), 1, nb, cf) != nb || fread(cf_jump.data(), 1, nb, cf) != nb) {
      fprintf(stderr, "cegar_close: truncated candidate %llu arrays\n", (unsigned long long)c);
      return 1;
    }
    results.push_back(closeCandidate(d, csr, F.data(), cf_from.data(), cf_dir.data(), cf_jump.data()));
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
    fprintf(of, "  {\"boards_in_F_initial\": %lld, \"boards_in_F_final\": %lld, ",
            (long long)r.boardsInFInitial, (long long)r.boardsInFFinal);
    fprintf(of, "\"true_loss_direct\": %lld, \"white_forced_true_loss\": %lld, ",
            (long long)r.trueLossDirect, (long long)r.whiteForcedTrueLoss);
    fprintf(of, "\"child_false_negative_repairs\": %lld, \"weakened_f_states\": %lld, ",
            (long long)r.childFalseNegativeRepairs, (long long)r.weakenedFStates);
    fprintf(of, "\"excluded_boards\": %lld, \"closing_T_size\": %lld, \"repaired_boards_distinct\": %lld, ",
            (long long)r.excludedBoards, (long long)r.closingTSize, (long long)r.repairedBoardsDistinct);
    fprintf(of, "\"exit_boundary_states_examined\": %lld, \"unresolved_exits\": %lld, ",
            (long long)r.exitBoundaryStatesExamined, (long long)r.unresolvedExits);
    fprintf(of, "\"cegar_passes\": %lld}%s\n", (long long)r.cegarPasses,
            i + 1 < results.size() ? "," : "");
  }
  fprintf(of, "]\n");
  fclose(of);
  printf("cegar_close: %llu candidates, %lld boards, %lld states, %lld tagged edges\n",
         (unsigned long long)numCandidates, (long long)d.numBoards, (long long)d.numStates,
         (long long)csr.from.size());
  return 0;
}
