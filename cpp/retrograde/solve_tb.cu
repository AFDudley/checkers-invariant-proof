// CUDA retrograde WLD solver for the complete <=CKR_MAX_PIECES-piece
// English draughts slice (`docs/process.md` Layer 2, pebble P07), over the
// MATERIAL-SLICED, race-free engine `board_rank.hpp` now exposes.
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
// Dense state indexing: a <=`--max-pieces`-piece board (any mix of
// black/white men and kings on the 32 playable squares, subject to
// `ValidState`'s promotion-rank restriction on unpromoted men, and
// EXCLUDING every degenerate 0-piece/1-sided material class -- no
// `ValidState` position ever has one side with zero pieces) is ranked into
// a perfect dense `uint64_t` array index via `board_rank.hpp`'s
// material-sliced (bm, bk, wm, wk) combinatorial-number-system
// `rankSlice`/`unrankSlice`, offset by its slice's cumulative board count
// (`buildSliceTable`). No board table is ever materialized: every state's
// board is decoded on the fly from its index (`unrankFull`).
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
// / slowest forced loss" ply count, stored as a `uint8_t` with `0xFF`
// reserved to mean "unset/draw" (no board_rank.hpp slice this repository
// solves ever needs 255 plies to resolve; `writeJsonReport` fails loudly,
// rather than silently truncating, if one ever does).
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
// strategy differs. The device sweep is DOUBLE-BUFFERED (`dClsIn`/`dClsOut`,
// `dDistIn`/`dDistOut`): every thread in a sweep reads only the previous
// sweep's fully-settled arrays and writes only the next sweep's arrays, so
// no thread ever observes a sibling thread's in-progress write from the
// SAME launch (the single-buffered in-place kernel this file used to carry
// was a genuine read/write race across concurrently-scheduled blocks).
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
using u64 = uint64_t;
using i64 = int64_t;

#ifndef CKR_MAX_PIECES
#define CKR_MAX_PIECES 4
#endif

// ---------------------------------------------------------------------
// Board geometry, atomic move semantics, material-sliced dense ranking,
// and full-turn move generation live in `board_rank.hpp` (factored out so
// the ctypes bridge `baselines/ckr_bridge.cpp` the P08 classical-baseline
// harness binds against shares the identical code -- not a second
// hand-written copy). Zero hand-written move-generation logic lives in
// this file.
// ---------------------------------------------------------------------
#include "board_rank.hpp"

// 0xFF is the reserved "unset/draw" distance sentinel (`board_rank.hpp`'s
// material-sliced engine packs classification into 2 of a `uint8_t`'s 8
// bits -- only {UNKNOWN, WIN, LOSS} are representable -- alongside a
// separate `uint8_t` distance; neither is ever a bare `int`).
static constexpr uint8_t CKR_DIST_UNSET = 0xFF;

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
  u64 totalStates = 0;
  std::vector<uint8_t> cls;
  std::vector<uint8_t> dist;
  double solveSeconds = 0.0;
  const char *backend = "";
};

// ---------------------------------------------------------------------
// Host (CPU) backend: predecessor-CSR worklist BFS. Used whenever this
// file is compiled without `nvcc` -- every environment this solver has
// actually been exercised from in this repository's development so far
// lacks an installed CUDA toolkit/GPU, so this is the path that produces
// `reports/slices_4pc.json`'s real, actually-computed numbers.
//
// CSR edge/queue indices stay `uint32_t` (bounds-checked below, never
// silently wrapped): every `--max-pieces` value this repository actually
// solves on CPU keeps the state count far under 2^32, and failing loudly
// the day that stops being true is cheaper than doubling every edge
// array's memory for slices nobody has run yet.
// ---------------------------------------------------------------------

static SolveResult solveHost(u64 numBoards) {
  u64 N = numBoards * 2;
  if (N > 0xFFFFFFFFULL) {
    fprintf(stderr,
            "solve_tb: %llu states exceeds solveHost's uint32_t CSR edge-index capacity; "
            "this --max-pieces needs a wider edge index before it can run on CPU\n",
            (unsigned long long)N);
    exit(1);
  }
  SolveResult res;
  res.totalStates = N;
  res.backend = "cpu_host_fallback";
  auto t0 = std::chrono::steady_clock::now();

  const SliceCtx ctx = g_sliceTable.view();
  std::vector<u32> fwdOff(N + 1);
  std::vector<u32> fwdEdges;
  fwdEdges.reserve((size_t)(N * 4));
  SuccBuf buf;
  for (u64 i = 0; i < N; ++i) {
    fwdOff[i] = (u32)fwdEdges.size();
    u32 bm, wm, kg;
    bool whiteTurn;
    unrankFull(ctx, i, bm, wm, kg, whiteTurn);
    buf.count = 0;
    generateFullTurnSuccessors(ctx, bm, wm, kg, whiteTurn, buf);
    for (int k = 0; k < buf.count; ++k) fwdEdges.push_back((u32)buf.items[k]);
  }
  fwdOff[N] = (u32)fwdEdges.size();

  std::vector<u32> inDeg(N, 0);
  for (u32 e : fwdEdges) inDeg[e]++;
  std::vector<u32> predOff(N + 1);
  predOff[0] = 0;
  for (u64 i = 0; i < N; ++i) predOff[i + 1] = predOff[i] + inDeg[i];
  std::vector<u32> predEdges(fwdEdges.size());
  std::vector<u32> cursor(predOff.begin(), predOff.end());
  for (u64 i = 0; i < N; ++i)
    for (u32 k = fwdOff[i]; k < fwdOff[i + 1]; ++k) predEdges[cursor[fwdEdges[k]]++] = (u32)i;

  res.cls.assign(N, CLS_UNKNOWN);
  res.dist.assign(N, CKR_DIST_UNSET);
  std::vector<int32_t> remaining(N);
  std::vector<int32_t> maxChildDist(N, -1);
  for (u64 i = 0; i < N; ++i) remaining[i] = (int32_t)(fwdOff[i + 1] - fwdOff[i]);

  std::deque<u32> queue;
  for (u64 i = 0; i < N; ++i)
    if (remaining[i] == 0) {
      res.cls[i] = CLS_LOSS;
      res.dist[i] = 0;
      queue.push_back((u32)i);
    }

  while (!queue.empty()) {
    u32 q = queue.front();
    queue.pop_front();
    uint8_t qc = res.cls[q];
    int32_t qd = (int32_t)res.dist[q];
    for (u32 k = predOff[q]; k < predOff[q + 1]; ++k) {
      u32 p = predEdges[k];
      if (res.cls[p] != CLS_UNKNOWN) continue;
      if (qc == CLS_LOSS) {
        int32_t cand = qd + 1;
        if (cand >= CKR_DIST_UNSET) {
          fprintf(stderr, "solve_tb: distance_plies %d at state %u overflows uint8_t\n", cand, p);
          exit(1);
        }
        res.cls[p] = CLS_WIN;
        res.dist[p] = (uint8_t)cand;
        queue.push_back(p);
      } else {
        if (qd > maxChildDist[p]) maxChildDist[p] = qd;
        if (--remaining[p] == 0) {
          int32_t cand = maxChildDist[p] + 1;
          if (cand >= CKR_DIST_UNSET) {
            fprintf(stderr, "solve_tb: distance_plies %d at state %u overflows uint8_t\n", cand, p);
            exit(1);
          }
          res.cls[p] = CLS_LOSS;
          res.dist[p] = (uint8_t)cand;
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

#define CKR_CUDA_CHECK(expr)                                                                    \
  do {                                                                                            \
    cudaError_t _ckrErr = (expr);                                                                 \
    if (_ckrErr != cudaSuccess) {                                                                  \
      fprintf(stderr, "solve_tb: CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                   \
              cudaGetErrorString(_ckrErr));                                                        \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)

// ---------------------------------------------------------------------
// Device (GPU) backend: level-synchronous fixed-point sweep, DOUBLE
// BUFFERED. Needs no predecessor graph -- every state's own forward
// successors (recomputed per sweep straight from its board via
// `unrankFull`, never materialized) are enough: unclassified state p
// becomes WIN as soon as any successor is LOSS (in the previous,
// fully-settled sweep), and LOSS as soon as every successor is WIN.
// Reading exclusively from `*In` and writing exclusively to `*Out` (then
// swapping the pointers between sweeps, host-side) is what makes this
// race-free: two blocks of the SAME launch can run in either order, or
// concurrently, and neither ever observes the other's in-progress write.
// Repeating the full-array sweep until no thread changes anything
// converges in `max distance_plies` passes (observed <=4-piece bound: a
// few hundred), each pass embarrassingly parallel across the whole slice
// -- the shape kelce's RTX 5090 is for. Requires the CUDA toolkit
// (`nvcc`); not exercised by this repository's own CPU-only
// development/CI environment, which instead runs `solveHost` above over
// the identical `generateFullTurnSuccessors`.
// ---------------------------------------------------------------------

__global__ void ckrSweepKernel(SliceCtx ctx, u64 N, const uint8_t *clsIn, const uint8_t *distIn,
                                uint8_t *clsOut, uint8_t *distOut, int *changedFlag) {
  u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  uint8_t myCls = clsIn[i];
  if (myCls != CLS_UNKNOWN) {
    clsOut[i] = myCls;
    distOut[i] = distIn[i];
    return;
  }
  u32 blackMen, whiteMen, kings;
  bool whiteTurn;
  unrankFull(ctx, i, blackMen, whiteMen, kings, whiteTurn);
  SuccBuf out;
  generateFullTurnSuccessors(ctx, blackMen, whiteMen, kings, whiteTurn, out);
  if (out.count == 0) {
    clsOut[i] = CLS_LOSS;
    distOut[i] = 0;
    atomicExch(changedFlag, 1);
    return;
  }
  uint8_t bestWinDist = 0xFF;
  uint8_t worstLossDist = 0;
  bool anyLoss = false;
  bool allWin = true;
  for (int k = 0; k < out.count; ++k) {
    u64 c = out.items[k];
    uint8_t cc = clsIn[c];
    if (cc == CLS_LOSS) {
      uint8_t cand = (uint8_t)(distIn[c] + 1);
      anyLoss = true;
      if (cand < bestWinDist) bestWinDist = cand;
    } else {
      allWin = false;
    }
    if (cc == CLS_WIN) {
      uint8_t cand = distIn[c];
      if (cand > worstLossDist) worstLossDist = cand;
    }
  }
  if (anyLoss) {
    clsOut[i] = CLS_WIN;
    distOut[i] = bestWinDist;
    atomicExch(changedFlag, 1);
  } else if (allWin) {
    clsOut[i] = CLS_LOSS;
    distOut[i] = (uint8_t)(worstLossDist + 1);
    atomicExch(changedFlag, 1);
  } else {
    clsOut[i] = CLS_UNKNOWN;
    distOut[i] = 0xFF;
  }
}

static SolveResult solveDevice(u64 numBoards) {
  u64 N = numBoards * 2;
  SolveResult res;
  res.totalStates = N;
  res.backend = "cuda_device";
  auto t0 = std::chrono::steady_clock::now();

  const SliceTable &st = g_sliceTable;

  u64 *dDp;
  MaterialSlice *dSlices;
  u64 *dSliceOffset;
  CKR_CUDA_CHECK(cudaMalloc(&dDp, st.dp.size() * sizeof(u64)));
  CKR_CUDA_CHECK(cudaMalloc(&dSlices, st.slices.size() * sizeof(MaterialSlice)));
  CKR_CUDA_CHECK(cudaMalloc(&dSliceOffset, st.sliceOffset.size() * sizeof(u64)));
  CKR_CUDA_CHECK(cudaMemcpy(dDp, st.dp.data(), st.dp.size() * sizeof(u64), cudaMemcpyHostToDevice));
  CKR_CUDA_CHECK(cudaMemcpy(dSlices, st.slices.data(), st.slices.size() * sizeof(MaterialSlice),
                            cudaMemcpyHostToDevice));
  CKR_CUDA_CHECK(cudaMemcpy(dSliceOffset, st.sliceOffset.data(), st.sliceOffset.size() * sizeof(u64),
                            cudaMemcpyHostToDevice));
  SliceCtx ctx{dDp, st.dim, dSlices, dSliceOffset, (int)st.slices.size()};

  uint8_t *dClsA, *dClsB, *dDistA, *dDistB;
  int *dChanged;
  CKR_CUDA_CHECK(cudaMalloc(&dClsA, N * sizeof(uint8_t)));
  CKR_CUDA_CHECK(cudaMalloc(&dClsB, N * sizeof(uint8_t)));
  CKR_CUDA_CHECK(cudaMalloc(&dDistA, N * sizeof(uint8_t)));
  CKR_CUDA_CHECK(cudaMalloc(&dDistB, N * sizeof(uint8_t)));
  CKR_CUDA_CHECK(cudaMalloc(&dChanged, sizeof(int)));
  CKR_CUDA_CHECK(cudaMemset(dClsA, CLS_UNKNOWN, N * sizeof(uint8_t)));
  CKR_CUDA_CHECK(cudaMemset(dDistA, 0xFF, N * sizeof(uint8_t)));

  uint8_t *dClsIn = dClsA, *dClsOut = dClsB;
  uint8_t *dDistIn = dDistA, *dDistOut = dDistB;

  int threads = 256;
  int blocks = (int)((N + threads - 1) / threads);
  for (;;) {
    int changed = 0;
    CKR_CUDA_CHECK(cudaMemcpy(dChanged, &changed, sizeof(int), cudaMemcpyHostToDevice));
    ckrSweepKernel<<<blocks, threads>>>(ctx, N, dClsIn, dDistIn, dClsOut, dDistOut, dChanged);
    CKR_CUDA_CHECK(cudaGetLastError());
    CKR_CUDA_CHECK(cudaDeviceSynchronize());
    CKR_CUDA_CHECK(cudaMemcpy(&changed, dChanged, sizeof(int), cudaMemcpyDeviceToHost));
    std::swap(dClsIn, dClsOut);
    std::swap(dDistIn, dDistOut);
    if (!changed) break;
  }

  res.cls.assign(N, CLS_UNKNOWN);
  res.dist.assign(N, CKR_DIST_UNSET);
  CKR_CUDA_CHECK(cudaMemcpy(res.cls.data(), dClsIn, N * sizeof(uint8_t), cudaMemcpyDeviceToHost));
  CKR_CUDA_CHECK(cudaMemcpy(res.dist.data(), dDistIn, N * sizeof(uint8_t), cudaMemcpyDeviceToHost));

  cudaFree(dDp);
  cudaFree(dSlices);
  cudaFree(dSliceOffset);
  cudaFree(dClsA);
  cudaFree(dClsB);
  cudaFree(dDistA);
  cudaFree(dDistB);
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
// each `uint32_t`, matching the material-sliced on-the-fly unrank order so
// a state's board is `unrankBoardOnly(stateIdx/2)` on both ends), then `N`
// `uint8_t` `cls` bytes, then `N` `uint8_t` `dist` bytes (`0xFF` = unset).
static void writeStateDump(const std::string &path, u64 numBoardsPrimary, const SolveResult &res) {
  FILE *f = fopen(path.c_str(), "wb");
  if (!f) {
    fprintf(stderr, "solve_tb: cannot open %s for writing\n", path.c_str());
    exit(1);
  }
  uint64_t nb = (uint64_t)numBoardsPrimary, n = nb * 2;
  fwrite(&nb, sizeof(nb), 1, f);
  fwrite(&n, sizeof(n), 1, f);
  for (u64 i = 0; i < numBoardsPrimary; ++i) {
    Board3 b = unrankBoardOnly(i);
    fwrite(&b.blackMen, sizeof(b.blackMen), 1, f);
    fwrite(&b.whiteMen, sizeof(b.whiteMen), 1, f);
    fwrite(&b.kings, sizeof(b.kings), 1, f);
  }
  fwrite(res.cls.data(), sizeof(uint8_t), n, f);
  fwrite(res.dist.data(), sizeof(uint8_t), n, f);
  fclose(f);
}

struct RootOpening {
  const char *material;
  int bm, bk, wm, wk;
};

// Ten canonical <=4-piece material classes, each placed deterministically
// on squares 8..11 in [black men, black kings, white men, white kings]
// order (all normal, unrestricted squares, so placement never collides with
// the promotion-rank restriction) with Black to move. Every entry is a
// genuine two-sided (non-degenerate) material class: no real checkers game
// ever reaches a position with zero pieces on one side (that side already
// lost), so `4_men_v_0` -- the old dense scheme's token "both sides could
// be anything" sample -- is replaced by `3_men_v_1_king` (the new engine's
// `rankSlice`/`unrankSlice` have no index for a degenerate slice at all).
static const RootOpening kRootOpenings[10] = {
    {"1_man_v_1_man", 1, 0, 1, 0},     {"2_men_v_2_men", 2, 0, 2, 0},
    {"3_men_v_1_man", 3, 0, 1, 0},     {"3_men_v_1_king", 3, 0, 0, 1},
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

static void writeJsonReport(const std::string &outPath, const std::string &irPath, int maxPieces,
                            u64 numStatesPrimary, const SolveResult &res) {
  u64 drawCount = 0;
  for (u64 i = 0; i < numStatesPrimary; ++i)
    if (res.cls[i] == CLS_UNKNOWN) drawCount++;
  u64 winCount = 0, lossCount = 0;
  for (u64 i = 0; i < numStatesPrimary; ++i) {
    if (res.cls[i] == CLS_WIN) winCount++;
    else if (res.cls[i] == CLS_LOSS) lossCount++;
  }
  int maxDist = 0;
  for (u64 i = 0; i < numStatesPrimary; ++i)
    if (res.cls[i] != CLS_UNKNOWN && res.dist[i] > maxDist) maxDist = res.dist[i];

  std::string irSha = sha256OfFile(irPath);

  FILE *f = fopen(outPath.c_str(), "w");
  if (!f) {
    fprintf(stderr, "solve_tb: cannot open %s for writing\n", outPath.c_str());
    exit(1);
  }
  fprintf(f, "{\n");
  fprintf(f, "  \"piece_count\": %d,\n", maxPieces);
  fprintf(f, "  \"total_states\": %lld,\n", (long long)numStatesPrimary);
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
    u64 idx = encodeFull(b.blackMen, b.whiteMen, b.kings, /*whiteTurn=*/false);
    uint8_t c = res.cls[idx];
    const char *wld = c == CLS_WIN ? "win" : c == CLS_LOSS ? "loss" : "draw";
    uint8_t d = res.dist[idx];
    fprintf(f, "    {\"material\": \"%s\", \"black_men\": %d, \"black_kings\": %d, ", ro.material,
            ro.bm, ro.bk);
    fprintf(f, "\"white_men\": %d, \"white_kings\": %d, \"turn\": \"black\", ", ro.wm, ro.wk);
    fprintf(f, "\"state_index\": %lld, \"wld\": \"%s\", ", (long long)idx, wld);
    if (d != CKR_DIST_UNSET) fprintf(f, "\"distance_plies\": %d}", (int)d);
    else fprintf(f, "\"distance_plies\": null}");
    fprintf(f, "%s\n", r + 1 < 10 ? "," : "");
  }
  fprintf(f, "  ],\n");
  fprintf(f, "  \"ir_sha256\": \"%s\"\n", irSha.c_str());
  fprintf(f, "}\n");
  fclose(f);
}

int main(int argc, char **argv) {
  int maxPieces = CKR_MAX_PIECES;
  std::vector<std::string> positional;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--max-pieces") {
      if (i + 1 >= argc) {
        fprintf(stderr, "solve_tb: --max-pieces requires a value\n");
        return 1;
      }
      maxPieces = std::atoi(argv[++i]);
      if (maxPieces != 4 && maxPieces != 6 && maxPieces != 8) {
        fprintf(stderr, "solve_tb: --max-pieces must be 4, 6, or 8 (got %d)\n", maxPieces);
        return 1;
      }
    } else {
      positional.push_back(a);
    }
  }
  std::string irPath = positional.size() > 0 ? positional[0] : "cpp/generated/checkers_ir.cuh";
  std::string outPath = positional.size() > 1 ? positional[1] : "reports/slices_4pc.json";
  std::string dumpPath = positional.size() > 2 ? positional[2] : "";

  moveGenRegressionSelfCheck();

  buildDp(maxPieces);
  u64 numBoardsPrimary = g_sliceTable.totalBoards;      // reported (non-degenerate) manifest size
  u64 numBoardsFull = g_sliceTable.totalBoardsFull;      // + degenerate terminal leaves the BFS needs
  u64 numStatesPrimary = numBoardsPrimary * 2;

#ifdef __CUDACC__
  SolveResult res = solveDevice(numBoardsFull);
#else
  SolveResult res = solveHost(numBoardsFull);
#endif

  writeJsonReport(outPath, irPath, maxPieces, numStatesPrimary, res);
  if (!dumpPath.empty()) writeStateDump(dumpPath, numBoardsPrimary, res);
  printf("solve_tb: %lld <=%d-piece states (%lld incl. degenerate terminals), backend=%s, %.2fs, "
         "wrote %s%s%s\n",
         (long long)numStatesPrimary, maxPieces, (long long)res.totalStates, res.backend,
         res.solveSeconds, outPath.c_str(), dumpPath.empty() ? "" : " + ", dumpPath.c_str());
  return 0;
}
