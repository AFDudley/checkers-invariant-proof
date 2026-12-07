// CUDA retrograde WLD solver for the complete <=4-piece English draughts
// slice (`docs/process.md` Layer 2, pebble P07).
//
// Consumes strictly `cpp/generated/checkers_ir.cuh`'s hash-locked board
// masks and Lean-generated atomic transition kernel (`checkers_step_target`,
// `checkers_jump_target`, `checkers_dirs_for`, `checkers_can_jump_from`,
// `checkers_has_any_jump_full`, `checkers_apply`, and
// `checkers_valid_state_obligation`) -- zero hand-written duplicate move
// generators exist anywhere in this file (`CHK-003`, `docs/process.md`
// Stratum 3). `moveGenRegressionSelfCheck()` pins the generated kernel against
// the two differential regression examples committed in `Transition.lean`
// (`jumpSetupBoard`, `promotionStopBoard`).
//
// Dense state indexing: a <=4-piece board (any mix of black/white men and
// kings on the 32 playable squares, subject to `ValidState`'s promotion-rank
// restriction on unpromoted men) is ranked into a perfect dense array index
// via a budget-constrained combinatorial-number-system encoding (`rankBoard`,
// `buildDp`) -- no hash table, no collisions, and the same O(32) ranking
// runs identically on host or device. `enumerateAllBoards` double-checks
// every generated board's rank against its own generation-order counter at
// startup (self-consistency, not a golden value): a divergence aborts
// immediately rather than silently mis-indexing the table.
//
// Retrograde solve: `(board, turn)` with `midJump=false` is one "position"
// (`glossary.md` `board-state` restricted to start-of-ply states); a single
// edge connects a position to each of its completed-turn successors
// (`generateFullTurnSuccessors`, which internally chains through the
// mid-jump sub-states Transition.lean's `apply` produces, mirroring the
// mandatory-capture / king-row promotion-stop rules exactly). Win/Loss/Draw
// is the standard retrograde backward-induction fixpoint over this
// alternating graph (Thompson 1986-style): a position with zero legal moves
// is an immediate LOSS for the side to move; a position with a move to an
// opponent-LOSS child is WIN; a position all of whose moves lead to
// opponent-WIN children is LOSS; anything left unclassified at the fixpoint
// is DRAW. `distance_plies` for WIN/LOSS states is the standard "fastest win
// / slowest forced loss" ply count.
//
// Two interchangeable backends share every move-generation and ranking
// function above (`CKR_HOST_DEVICE`): a CUDA device path (`#ifdef
// __CUDACC__`, a level-synchronous fixed-point kernel sweep well suited to
// kelce's RTX 5090 -- `max distance_plies` over the full slice is in the low
// hundreds, so a few hundred full-array passes is the entire GPU budget) and
// a host CPU path used whenever this file is built without `nvcc` (no CUDA
// toolkit/GPU is installed in every environment this file is exercised from;
// the host path is a predecessor-CSR worklist BFS, the better algorithm for
// a single CPU thread). Both backends solve the identical graph with the
// identical per-state transition function; only the parallel-dispatch
// strategy differs.
#ifndef __CUDACC__
#define __device__
#define __host__
#define __forceinline__ inline
#endif
#define CKR_HOST_DEVICE __host__ __device__

#include "../generated/checkers_ir.cuh"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

using u32 = uint32_t;
using i64 = int64_t;

#ifndef CKR_MAX_PIECES
#define CKR_MAX_PIECES 4
#endif

// ---------------------------------------------------------------------
// Board geometry, atomic move semantics, dense ranking, and full-turn move
// generation live in `board_rank.hpp` (factored out so the ctypes bridge
// `baselines/ckr_bridge.cpp` the P08 classical-baseline harness binds
// against shares the identical code -- not a second hand-written copy).
// Zero hand-written move-generation logic lives in this file.
// ---------------------------------------------------------------------
#include "board_rank.hpp"

// ---------------------------------------------------------------------
// Differential regression pin against `Transition.lean`'s own committed
// examples (`jumpSetupBoard`, `promotionStopBoard`) exercising the
// Lean-generated transition functions from `checkers_ir.cuh`.
// ---------------------------------------------------------------------

static void moveGenRegressionSelfCheck() {
  {
    CheckersBoardState s{checkers_square_bit(9), checkers_square_bit(14), 0u, false, false, 0u};
    assert(checkers_valid_state(s));
    assert(checkers_has_any_jump(s));
    CheckersAtomicMove quiet{9u, CHECKERS_DIR_UP_LEFT, false};
    assert(!checkers_is_legal(s, quiet));
    CheckersAtomicMove jump{9u, CHECKERS_DIR_UP_RIGHT, true};
    assert(checkers_is_legal(s, jump));
    CheckersBoardState r = checkers_apply(s, jump);
    assert(!r.midJump && r.whiteTurn);
    assert(r.blackMen == checkers_square_bit(18) && r.whiteMen == 0u && r.kings == 0u);
  }
  {
    CheckersBoardState s{checkers_square_bit(21),
                         checkers_square_bit(25) | checkers_square_bit(26), 0u, false, false, 0u};
    CheckersAtomicMove jump{21u, CHECKERS_DIR_UP_RIGHT, true};
    assert(checkers_is_legal(s, jump));
    CheckersBoardState r = checkers_apply(s, jump);
    assert(!r.midJump && r.whiteTurn && "promotion-stop must end the turn");
    assert(r.blackMen == checkers_square_bit(30) && r.whiteMen == checkers_square_bit(26) &&
           r.kings == checkers_square_bit(30));
  }
  assert(checkers_valid_state_obligation(checkers_square_bit(9), checkers_square_bit(14), 0u));
}

// ---------------------------------------------------------------------
// Classification result shared by both backends.
// ---------------------------------------------------------------------

enum { CLS_UNKNOWN = 0, CLS_WIN = 1, CLS_LOSS = 2 };

struct SolveResult {
  i64 totalStates = 0;
  std::vector<uint8_t> cls;
  std::vector<int32_t> dist;
  double solveSeconds = 0.0;
  const char *backend = "";
};

// ---------------------------------------------------------------------
// Host (CPU) backend: predecessor-CSR worklist BFS. Used whenever this
// file is compiled without `nvcc` -- every environment this solver has
// actually been exercised from in this repository's development so far
// lacks an installed CUDA toolkit/GPU, so this is the path that produces
// `reports/slices_4pc.json`'s real, actually-computed numbers.
// ---------------------------------------------------------------------

static SolveResult solveHost(i64 numBoards) {
  i64 N = numBoards * 2;
  SolveResult res;
  res.totalStates = N;
  res.backend = "cpu_host_fallback";
  auto t0 = std::chrono::steady_clock::now();

  std::vector<u32> fwdOff(N + 1);
  std::vector<u32> fwdEdges;
  fwdEdges.reserve((size_t)(N * 4));
  SuccBuf buf;
  for (i64 i = 0; i < N; ++i) {
    fwdOff[i] = (u32)fwdEdges.size();
    Board3 b = g_boards[i / 2];
    bool whiteTurn = (i & 1) != 0;
    buf.count = 0;
    generateFullTurnSuccessors(b.blackMen, b.whiteMen, b.kings, whiteTurn, buf);
    for (int k = 0; k < buf.count; ++k) fwdEdges.push_back((u32)buf.items[k]);
  }
  fwdOff[N] = (u32)fwdEdges.size();

  std::vector<u32> inDeg(N, 0);
  for (u32 e : fwdEdges) inDeg[e]++;
  std::vector<u32> predOff(N + 1);
  predOff[0] = 0;
  for (i64 i = 0; i < N; ++i) predOff[i + 1] = predOff[i] + inDeg[i];
  std::vector<u32> predEdges(fwdEdges.size());
  std::vector<u32> cursor(predOff.begin(), predOff.end());
  for (i64 i = 0; i < N; ++i)
    for (u32 k = fwdOff[i]; k < fwdOff[i + 1]; ++k) predEdges[cursor[fwdEdges[k]]++] = (u32)i;

  res.cls.assign(N, CLS_UNKNOWN);
  res.dist.assign(N, -1);
  std::vector<int32_t> remaining(N);
  std::vector<int32_t> maxChildDist(N, -1);
  for (i64 i = 0; i < N; ++i) remaining[i] = (int32_t)(fwdOff[i + 1] - fwdOff[i]);

  std::deque<u32> queue;
  for (i64 i = 0; i < N; ++i)
    if (remaining[i] == 0) {
      res.cls[i] = CLS_LOSS;
      res.dist[i] = 0;
      queue.push_back((u32)i);
    }

  while (!queue.empty()) {
    u32 q = queue.front();
    queue.pop_front();
    uint8_t qc = res.cls[q];
    int32_t qd = res.dist[q];
    for (u32 k = predOff[q]; k < predOff[q + 1]; ++k) {
      u32 p = predEdges[k];
      if (res.cls[p] != CLS_UNKNOWN) continue;
      if (qc == CLS_LOSS) {
        res.cls[p] = CLS_WIN;
        res.dist[p] = qd + 1;
        queue.push_back(p);
      } else {
        if (qd > maxChildDist[p]) maxChildDist[p] = qd;
        if (--remaining[p] == 0) {
          res.cls[p] = CLS_LOSS;
          res.dist[p] = maxChildDist[p] + 1;
          queue.push_back(p);
        }
      }
    }
  }

  auto t1 = std::chrono::steady_clock::now();
  res.solveSeconds = std::chrono::duration<double>(t1 - t0).count();
  return res;
}

#ifdef __CUDACC__
#include <cuda_runtime.h>
// ---------------------------------------------------------------------
// Device (GPU) backend: level-synchronous fixed-point sweep. Needs no
// predecessor graph -- every state's own forward successors (recomputed
// per sweep straight from its board, never materialized) are enough:
// unclassified state p becomes WIN as soon as any successor is LOSS, and
// LOSS as soon as every successor is WIN. Repeating the full-array sweep
// until no thread changes anything converges in `max distance_plies`
// passes (observed <=4-piece bound: a few hundred), each pass embarrassingly
// parallel across the whole <=4-piece slice -- the shape kelce's RTX 5090
// is for. Requires the CUDA toolkit (`nvcc`); not exercised by this
// repository's own CPU-only development/CI environment, which instead runs
// `solveHost` above over the identical `generateFullTurnSuccessors`.
// ---------------------------------------------------------------------

__global__ void ckrSweepKernel(const Board3 *boards, i64 numBoards, uint8_t *cls, int32_t *dist,
                                int *changedFlag) {
  i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  i64 N = numBoards * 2;
  if (i >= N) return;
  if (cls[i] != CLS_UNKNOWN) return;
  Board3 b = boards[i / 2];
  bool whiteTurn = (i & 1) != 0;
  SuccBuf out;
  generateFullTurnSuccessors(b.blackMen, b.whiteMen, b.kings, whiteTurn, out);
  if (out.count == 0) {
    cls[i] = CLS_LOSS;
    dist[i] = 0;
    *changedFlag = 1;
    return;
  }
  int32_t bestWinDist = -1;
  int32_t worstLossDist = -1;
  bool allWin = true;
  for (int k = 0; k < out.count; ++k) {
    i64 c = out.items[k];
    uint8_t cc = cls[c];
    if (cc == CLS_LOSS) {
      int32_t cand = dist[c] + 1;
      if (bestWinDist < 0 || cand < bestWinDist) bestWinDist = cand;
    } else {
      allWin = false;
    }
    if (cc == CLS_WIN) {
      int32_t cand = dist[c];
      if (cand > worstLossDist) worstLossDist = cand;
    } else if (cc == CLS_UNKNOWN) {
      allWin = false;
    }
  }
  if (bestWinDist >= 0) {
    cls[i] = CLS_WIN;
    dist[i] = bestWinDist;
    *changedFlag = 1;
  } else if (allWin) {
    cls[i] = CLS_LOSS;
    dist[i] = worstLossDist + 1;
    *changedFlag = 1;
  }
}

static SolveResult solveDevice(i64 numBoards) {
  i64 N = numBoards * 2;
  SolveResult res;
  res.totalStates = N;
  res.backend = "cuda_device";
  auto t0 = std::chrono::steady_clock::now();

  Board3 *dBoards;
  uint8_t *dCls;
  int32_t *dDist;
  int *dChanged;
  cudaMalloc(&dBoards, numBoards * sizeof(Board3));
  cudaMalloc(&dCls, N * sizeof(uint8_t));
  cudaMalloc(&dDist, N * sizeof(int32_t));
  cudaMalloc(&dChanged, sizeof(int));
  cudaMemcpy(dBoards, g_boards.data(), numBoards * sizeof(Board3), cudaMemcpyHostToDevice);
  cudaMemset(dCls, 0, N * sizeof(uint8_t));
  cudaMemset(dDist, 0, N * sizeof(int32_t));

  int threads = 256;
  int blocks = (int)((N + threads - 1) / threads);
  for (;;) {
    int changed = 0;
    cudaMemcpy(dChanged, &changed, sizeof(int), cudaMemcpyHostToDevice);
    ckrSweepKernel<<<blocks, threads>>>(dBoards, numBoards, dCls, dDist, dChanged);
    cudaMemcpy(&changed, dChanged, sizeof(int), cudaMemcpyDeviceToHost);
    if (!changed) break;
  }

  res.cls.assign(N, CLS_UNKNOWN);
  res.dist.assign(N, -1);
  cudaMemcpy(res.cls.data(), dCls, N * sizeof(uint8_t), cudaMemcpyDeviceToHost);
  cudaMemcpy(res.dist.data(), dDist, N * sizeof(int32_t), cudaMemcpyDeviceToHost);
  cudaFree(dBoards);
  cudaFree(dCls);
  cudaFree(dDist);
  cudaFree(dChanged);

  auto t1 = std::chrono::steady_clock::now();
  res.solveSeconds = std::chrono::duration<double>(t1 - t0).count();
  return res;
}
#endif

// ---------------------------------------------------------------------
// Report assembly: `reports/slices_4pc.json`.
// ---------------------------------------------------------------------

static std::string sha256OfFile(const std::string &path) {
  std::string cmd = "sha256sum " + path;
  FILE *p = popen(cmd.c_str(), "r");
  if (!p) {
    fprintf(stderr, "solve_tb: failed to run sha256sum on %s\n", path.c_str());
    exit(1);
  }
  char line[512] = {0};
  if (!fgets(line, sizeof(line), p)) {
    fprintf(stderr, "solve_tb: sha256sum produced no output for %s\n", path.c_str());
    pclose(p);
    exit(1);
  }
  pclose(p);
  std::string hex(line);
  size_t sp = hex.find_first_of(" \t");
  if (sp != std::string::npos) hex = hex.substr(0, sp);
  return hex;
}

// Raw per-state dump consumed by `cegar/hybrid_cegar.py` (P11): the exact
// retrograde oracle `solveHost`/`solveDevice` already computed above, as a
// flat binary so the CEGAR loop never re-derives WLD or re-implements move
// generation -- it is strictly a reader of this file's own single
// authoritative solve. Format: two `uint64_t` headers (`numBoards`, `N =
// numBoards*2`), then `numBoards` `Board3` records (blackMen/whiteMen/kings,
// each `uint32_t`, matching `g_boards`'s enumeration order so a state's
// board is `g_boards[stateIdx/2]` on both ends), then `N` `uint8_t` `cls`
// bytes, then `N` `int32_t` `dist` values -- the identical arrays
// `writeJsonReport` summarizes, never a second computation of them. Emitted
// only when a 3rd CLI arg is given; the default 2-arg invocation this file
// has always supported is untouched.
static void writeStateDump(const std::string &path, i64 numBoards, const SolveResult &res) {
  FILE *f = fopen(path.c_str(), "wb");
  if (!f) {
    fprintf(stderr, "solve_tb: cannot open %s for writing\n", path.c_str());
    exit(1);
  }
  uint64_t nb = (uint64_t)numBoards, n = (uint64_t)res.totalStates;
  fwrite(&nb, sizeof(nb), 1, f);
  fwrite(&n, sizeof(n), 1, f);
  for (i64 i = 0; i < numBoards; ++i) {
    uint32_t bm = g_boards[i].blackMen, wm = g_boards[i].whiteMen, kg = g_boards[i].kings;
    fwrite(&bm, sizeof(bm), 1, f);
    fwrite(&wm, sizeof(wm), 1, f);
    fwrite(&kg, sizeof(kg), 1, f);
  }
  fwrite(res.cls.data(), sizeof(uint8_t), res.cls.size(), f);
  fwrite(res.dist.data(), sizeof(int32_t), res.dist.size(), f);
  fclose(f);
}

struct RootOpening {
  const char *material;
  int bm, bk, wm, wk;
};

// Ten canonical <=4-piece material classes, each placed deterministically
// on squares 8..11 in [black men, black kings, white men, white kings]
// order (all normal, unrestricted squares, so placement never collides with
// the promotion-rank restriction) with Black to move.
static const RootOpening kRootOpenings[10] = {
    {"1_man_v_1_man", 1, 0, 1, 0},     {"2_men_v_2_men", 2, 0, 2, 0},
    {"3_men_v_1_man", 3, 0, 1, 0},     {"4_men_v_0", 4, 0, 0, 0},
    {"1_king_v_1_king", 0, 1, 0, 1},   {"2_kings_v_1_king", 0, 2, 0, 1},
    {"1_king_v_2_kings", 0, 1, 0, 2},  {"2_kings_v_2_kings", 0, 2, 0, 2},
    {"1_man+1_king_v_1_man+1_king", 1, 1, 1, 1}, {"1_king_v_1_man", 0, 1, 1, 0},
};

static Board3 placeCanonical(int bm, int bk, int wm, int wk) {
  Board3 b{0, 0, 0};
  int sq = 8;
  for (int k = 0; k < bm; ++k) b.blackMen |= checkers_square_bit(sq++);
  for (int k = 0; k < bk; ++k) {
    b.blackMen |= checkers_square_bit(sq);
    b.kings |= checkers_square_bit(sq);
    sq++;
  }
  for (int k = 0; k < wm; ++k) b.whiteMen |= checkers_square_bit(sq++);
  for (int k = 0; k < wk; ++k) {
    b.whiteMen |= checkers_square_bit(sq);
    b.kings |= checkers_square_bit(sq);
    sq++;
  }
  return b;
}

static void writeJsonReport(const std::string &outPath, const std::string &irPath,
                             const SolveResult &res) {
  i64 drawCount = 0;
  for (i64 i = 0; i < res.totalStates; ++i)
    if (res.cls[i] == CLS_UNKNOWN) drawCount++;
  i64 winCount = 0, lossCount = 0;
  for (i64 i = 0; i < res.totalStates; ++i) {
    if (res.cls[i] == CLS_WIN) winCount++;
    else if (res.cls[i] == CLS_LOSS) lossCount++;
  }
  int32_t maxDist = 0;
  for (i64 i = 0; i < res.totalStates; ++i)
    if (res.dist[i] > maxDist) maxDist = res.dist[i];

  std::string irSha = sha256OfFile(irPath);

  FILE *f = fopen(outPath.c_str(), "w");
  if (!f) {
    fprintf(stderr, "solve_tb: cannot open %s for writing\n", outPath.c_str());
    exit(1);
  }
  fprintf(f, "{\n");
  fprintf(f, "  \"piece_count\": 4,\n");
  fprintf(f, "  \"total_states\": %lld,\n", (long long)res.totalStates);
  fprintf(f, "  \"win_count\": %lld,\n", (long long)winCount);
  fprintf(f, "  \"loss_count\": %lld,\n", (long long)lossCount);
  fprintf(f, "  \"all_draws_count\": %lld,\n", (long long)drawCount);
  fprintf(f, "  \"max_distance_plies\": %d,\n", maxDist);
  fprintf(f, "  \"compute_backend\": \"%s\",\n", res.backend);
  fprintf(f, "  \"solve_seconds\": %.3f,\n", res.solveSeconds);
  fprintf(f, "  \"single_root_openings\": [\n");
  for (int r = 0; r < 10; ++r) {
    const RootOpening &ro = kRootOpenings[r];
    Board3 b = placeCanonical(ro.bm, ro.bk, ro.wm, ro.wk);
    i64 idx = encodeFull(b.blackMen, b.whiteMen, b.kings, /*whiteTurn=*/false);
    uint8_t c = res.cls[idx];
    const char *wld = c == CLS_WIN ? "win" : c == CLS_LOSS ? "loss" : "draw";
    int32_t d = res.dist[idx];
    fprintf(f, "    {\"material\": \"%s\", \"black_men\": %d, \"black_kings\": %d, ", ro.material,
            ro.bm, ro.bk);
    fprintf(f, "\"white_men\": %d, \"white_kings\": %d, \"turn\": \"black\", ", ro.wm, ro.wk);
    fprintf(f, "\"state_index\": %lld, \"wld\": \"%s\", ", (long long)idx, wld);
    if (d >= 0) fprintf(f, "\"distance_plies\": %d}", d);
    else fprintf(f, "\"distance_plies\": null}");
    fprintf(f, "%s\n", r + 1 < 10 ? "," : "");
  }
  fprintf(f, "  ],\n");
  fprintf(f, "  \"ir_sha256\": \"%s\"\n", irSha.c_str());
  fprintf(f, "}\n");
  fclose(f);
}

int main(int argc, char **argv) {
  std::string irPath = argc > 1 ? argv[1] : "cpp/generated/checkers_ir.cuh";
  std::string outPath = argc > 2 ? argv[2] : "reports/slices_4pc.json";
  std::string dumpPath = argc > 3 ? argv[3] : "";

  moveGenRegressionSelfCheck();

  buildDp();
  i64 numBoards = dp[0][CKR_MAX_PIECES];
  g_boards.resize(numBoards);
  g_nextEnumIdx = 0;
  enumerateAllBoards(0, CKR_MAX_PIECES, 0, 0, 0);
  assert(g_nextEnumIdx == numBoards);

#ifdef __CUDACC__
  SolveResult res = solveDevice(numBoards);
#else
  SolveResult res = solveHost(numBoards);
#endif

  writeJsonReport(outPath, irPath, res);
  if (!dumpPath.empty()) writeStateDump(dumpPath, numBoards, res);
  printf("solve_tb: %lld <=%d-piece states, backend=%s, %.2fs, wrote %s%s%s\n",
         (long long)res.totalStates, CKR_MAX_PIECES, res.backend, res.solveSeconds,
         outPath.c_str(), dumpPath.empty() ? "" : " + ", dumpPath.c_str());
  return 0;
}
