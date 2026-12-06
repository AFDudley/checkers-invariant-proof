// CUDA retrograde WLD solver for the complete <=4-piece English draughts
// slice (`docs/process.md` Layer 2, pebble P07).
//
// Consumes strictly `cpp/generated/checkers_ir.cuh`'s hash-locked board
// masks (`CHECKERS_BLACK_PROMOTION_RANK`, `CHECKERS_WHITE_PROMOTION_RANK`,
// `CHECKERS_EVEN_ROW_MASK`, `CHECKERS_ODD_ROW_MASK`, `CHECKERS_COL0_MASK`,
// `CHECKERS_COL3_MASK`) and its `checkers_valid_state_obligation` sanity
// check -- the generated header carries no move-generation logic (it only
// compiles `CheckersCore.Codegen`'s `validStateObligation`), so the atomic
// step/jump/apply semantics below are this file's own single hand-written
// port of `lean/CheckersCore/Transition.lean`, never duplicated a second
// time anywhere else in the tree (`docs/process.md` Layer 2: "zero
// duplicate hand-written move generators"). `moveGenRegressionSelfCheck()`
// below pins this port against the two differential regression examples
// already committed in `Transition.lean` (`jumpSetupBoard`,
// `promotionStopBoard`), so a future edit that diverges from the Lean
// source aborts at startup instead of silently miscomputing the table.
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
// Board geometry and atomic move semantics -- a direct port of
// `lean/CheckersCore/Transition.lean`, built only from the hash-locked
// masks `checkers_ir.cuh` exports (never a second copy of those constants).
// ---------------------------------------------------------------------

enum { DIR_UP_LEFT = 0, DIR_UP_RIGHT = 1, DIR_DOWN_LEFT = 2, DIR_DOWN_RIGHT = 3 };
enum { TY_EMPTY = 0, TY_BLACK_MAN = 1, TY_BLACK_KING = 2, TY_WHITE_MAN = 3, TY_WHITE_KING = 4 };

CKR_HOST_DEVICE __forceinline__ bool testSquare(u32 board, int sq) {
  return ((board >> sq) & 1u) == 1u;
}
CKR_HOST_DEVICE __forceinline__ u32 bitAt(int sq) { return 1u << sq; }

CKR_HOST_DEVICE __forceinline__ bool colBlockedLeft(int sq) {
  return testSquare(CHECKERS_ODD_ROW_MASK, sq) && testSquare(CHECKERS_COL0_MASK, sq);
}
CKR_HOST_DEVICE __forceinline__ bool colBlockedRight(int sq) {
  return testSquare(CHECKERS_EVEN_ROW_MASK, sq) && testSquare(CHECKERS_COL3_MASK, sq);
}
CKR_HOST_DEVICE __forceinline__ bool rowBlockedForward(int sq) {
  return testSquare(CHECKERS_BLACK_PROMOTION_RANK, sq);
}
CKR_HOST_DEVICE __forceinline__ bool rowBlockedBackward(int sq) {
  return testSquare(CHECKERS_WHITE_PROMOTION_RANK, sq);
}

// Single diagonal step from `sq` in direction `dir`, or -1 when `sq` sits on
// the board edge the direction steps off of (`Transition.lean`'s
// `stepTarget`).
CKR_HOST_DEVICE __forceinline__ int stepTarget(int dir, int sq) {
  bool oddRow = testSquare(CHECKERS_ODD_ROW_MASK, sq);
  bool isFwd = (dir == DIR_UP_LEFT || dir == DIR_UP_RIGHT);
  bool isLeft = (dir == DIR_UP_LEFT || dir == DIR_DOWN_LEFT);
  bool rowBlocked = isFwd ? rowBlockedForward(sq) : rowBlockedBackward(sq);
  bool colBlocked = isLeft ? colBlockedLeft(sq) : colBlockedRight(sq);
  if (rowBlocked || colBlocked) return -1;
  int n = sq;
  if (isFwd) return isLeft ? (oddRow ? n + 3 : n + 4) : (oddRow ? n + 4 : n + 5);
  return isLeft ? (oddRow ? n - 5 : n - 4) : (oddRow ? n - 4 : n - 3);
}

// Two-square jump; false when either leg runs off the board
// (`Transition.lean`'s `jumpTarget`).
CKR_HOST_DEVICE __forceinline__ bool jumpTarget(int dir, int sq, int &mid, int &land) {
  int m = stepTarget(dir, sq);
  if (m < 0) return false;
  int l = stepTarget(dir, m);
  if (l < 0) return false;
  mid = m;
  land = l;
  return true;
}

CKR_HOST_DEVICE __forceinline__ bool isKingAt(u32 kings, int sq) { return testSquare(kings, sq); }

// The diagonal directions a piece of the side to move (king or not) may
// move in (`Transition.lean`'s `dirsFor`); returns the count written to
// `out` (a caller-owned 4-slot buffer).
CKR_HOST_DEVICE __forceinline__ int dirsFor(bool whiteTurn, bool king, int *out) {
  if (king) {
    out[0] = DIR_UP_LEFT;
    out[1] = DIR_UP_RIGHT;
    out[2] = DIR_DOWN_LEFT;
    out[3] = DIR_DOWN_RIGHT;
    return 4;
  }
  if (!whiteTurn) {
    out[0] = DIR_UP_LEFT;
    out[1] = DIR_UP_RIGHT;
    return 2;
  }
  out[0] = DIR_DOWN_LEFT;
  out[1] = DIR_DOWN_RIGHT;
  return 2;
}

CKR_HOST_DEVICE __forceinline__ bool canJumpFrom(u32 blackMen, u32 whiteMen, u32 kings,
                                                  bool whiteTurn, int sq) {
  u32 occ = blackMen | whiteMen;
  u32 opp = whiteTurn ? blackMen : whiteMen;
  int dirs[4];
  int nd = dirsFor(whiteTurn, isKingAt(kings, sq), dirs);
  for (int d = 0; d < nd; ++d) {
    int mid, land;
    if (jumpTarget(dirs[d], sq, mid, land) && testSquare(opp, mid) && !testSquare(occ, land))
      return true;
  }
  return false;
}

// Mandatory-capture check over every square the side to move occupies
// (`Transition.lean`'s `hasAnyJump`, specialized to the start-of-turn case
// this file's position graph only ever stores: `midJump` is always false at
// a node, so `jumperCandidates` is always the full side occupancy).
CKR_HOST_DEVICE __forceinline__ bool hasAnyJumpFull(u32 blackMen, u32 whiteMen, u32 kings,
                                                     bool whiteTurn) {
  u32 side = whiteTurn ? whiteMen : blackMen;
  for (int sq = 0; sq < 32; ++sq)
    if (testSquare(side, sq) && canJumpFrom(blackMen, whiteMen, kings, whiteTurn, sq)) return true;
  return false;
}

struct Board3 {
  u32 blackMen, whiteMen, kings;
};

// Apply one atomic jump; `continues` reports whether the turn stays with
// the same side at `land` (another jump is available and the mover did not
// just promote) or ends here with the turn flipped -- exactly
// `Transition.lean`'s `apply` jump branch, including the king-row
// promotion-stop rule (promoting always ends the turn, even with a further
// capture geometrically available).
CKR_HOST_DEVICE inline Board3 applyJump(u32 blackMen, u32 whiteMen, u32 kings, bool whiteTurn,
                                         int fromSq, int mid, int land, bool &continues) {
  bool wasKing = isKingAt(kings, fromSq);
  bool promotes = whiteTurn ? testSquare(CHECKERS_WHITE_PROMOTION_RANK, land)
                            : testSquare(CHECKERS_BLACK_PROMOTION_RANK, land);
  u32 bm = blackMen, wm = whiteMen;
  if (!whiteTurn) {
    bm = (blackMen & ~bitAt(fromSq)) | bitAt(land);
    wm = whiteMen & ~bitAt(mid);
  } else {
    wm = (whiteMen & ~bitAt(fromSq)) | bitAt(land);
    bm = blackMen & ~bitAt(mid);
  }
  u32 kgCleared = kings & ~bitAt(fromSq) & ~bitAt(mid);
  u32 kg = (wasKing || promotes) ? (kgCleared | bitAt(land)) : kgCleared;
  bool justPromoted = promotes && !wasKing;
  continues = !justPromoted && canJumpFrom(bm, wm, kg, whiteTurn, land);
  return {bm, wm, kg};
}

// Apply one atomic quiet step; the turn always ends (`Transition.lean`'s
// `apply` non-jump branch).
CKR_HOST_DEVICE inline Board3 applyQuiet(u32 blackMen, u32 whiteMen, u32 kings, bool whiteTurn,
                                          int fromSq, int land) {
  bool wasKing = isKingAt(kings, fromSq);
  bool promotes = whiteTurn ? testSquare(CHECKERS_WHITE_PROMOTION_RANK, land)
                            : testSquare(CHECKERS_BLACK_PROMOTION_RANK, land);
  u32 bm = blackMen, wm = whiteMen;
  if (!whiteTurn) bm = (blackMen & ~bitAt(fromSq)) | bitAt(land);
  else wm = (whiteMen & ~bitAt(fromSq)) | bitAt(land);
  u32 kgCleared = kings & ~bitAt(fromSq);
  u32 kg = (wasKing || promotes) ? (kgCleared | bitAt(land)) : kgCleared;
  return {bm, wm, kg};
}

// ---------------------------------------------------------------------
// Dense combinatorial ranking of every <=CKR_MAX_PIECES-piece board.
// ---------------------------------------------------------------------

CKR_HOST_DEVICE __forceinline__ int classifySquare(int i, u32 blackMen, u32 whiteMen, u32 kings) {
  bool occB = testSquare(blackMen, i);
  bool occW = testSquare(whiteMen, i);
  if (!occB && !occW) return TY_EMPTY;
  bool king = testSquare(kings, i);
  if (occB) return king ? TY_BLACK_KING : TY_BLACK_MAN;
  return king ? TY_WHITE_KING : TY_WHITE_MAN;
}

// The nonzero occupancy types square `i` may hold, in the fixed canonical
// order this file's ranking formula and `enumerateAllBoards` both rely on:
// black man (unless `i` is Black's own promotion rank), black king, white
// man (unless `i` is White's own promotion rank), white king.
CKR_HOST_DEVICE __forceinline__ int allowedNonzeroTypes(int i, int *buf) {
  int n = 0;
  bool blackPromo = testSquare(CHECKERS_BLACK_PROMOTION_RANK, i);
  bool whitePromo = testSquare(CHECKERS_WHITE_PROMOTION_RANK, i);
  if (!blackPromo) buf[n++] = TY_BLACK_MAN;
  buf[n++] = TY_BLACK_KING;
  if (!whitePromo) buf[n++] = TY_WHITE_MAN;
  buf[n++] = TY_WHITE_KING;
  return n;
}

CKR_HOST_DEVICE __forceinline__ int numTypesAt(int i) {
  bool blackPromo = testSquare(CHECKERS_BLACK_PROMOTION_RANK, i);
  bool whitePromo = testSquare(CHECKERS_WHITE_PROMOTION_RANK, i);
  return 4 - (blackPromo ? 1 : 0) - (whitePromo ? 1 : 0);
}

// `dp[i][b]` = number of valid occupancy assignments of squares `i..31`
// using at most budget `b` pieces. `dp[32][b] = 1` (no squares left, one way
// -- all-empty); `dp[i][b] = dp[i+1][b]` (leave square `i` empty) `+
// numTypesAt(i) * dp[i+1][b-1]` (place one of square `i`'s allowed types,
// consuming one unit of budget), for `b >= 1`.
static i64 dp[33][CKR_MAX_PIECES + 1];

static void buildDp() {
  for (int b = 0; b <= CKR_MAX_PIECES; ++b) dp[32][b] = 1;
  for (int i = 31; i >= 0; --i) {
    int numT = numTypesAt(i);
    for (int b = 0; b <= CKR_MAX_PIECES; ++b)
      dp[i][b] = dp[i + 1][b] + (b >= 1 ? (i64)numT * dp[i + 1][b - 1] : 0);
  }
}

// Budget-constrained combinatorial-number-system rank of `(blackMen,
// whiteMen, kings)` among every valid <=CKR_MAX_PIECES-piece board: for each
// square in order, add the subtree size of every candidate (in the
// canonical [empty, black-man?, black-king, white-man?, white-king] order)
// that precedes the square's actual occupant, then descend into that
// occupant's own subtree. A perfect (collision-free, dense) hash -- no hash
// table, no table-wide hash collisions to reason about.
static i64 rankBoard(u32 blackMen, u32 whiteMen, u32 kings) {
  i64 rank = 0;
  int budget = CKR_MAX_PIECES;
  for (int i = 0; i < 32; ++i) {
    int ty = classifySquare(i, blackMen, whiteMen, kings);
    if (ty != TY_EMPTY) rank += dp[i + 1][budget];
    if (ty != TY_EMPTY && budget >= 1) {
      int buf[4];
      int n = allowedNonzeroTypes(i, buf);
      for (int k = 0; k < n; ++k) {
        if (buf[k] == ty) break;
        rank += dp[i + 1][budget - 1];
      }
    }
    if (ty != TY_EMPTY) budget -= 1;
  }
  return rank;
}

static inline i64 encodeFull(u32 blackMen, u32 whiteMen, u32 kings, bool whiteTurn) {
  return rankBoard(blackMen, whiteMen, kings) * 2 + (whiteTurn ? 1 : 0);
}

static i64 g_nextEnumIdx = 0;
static std::vector<Board3> g_boards;

// Recursive DFS over every square's [empty, black-man?, black-king,
// white-man?, white-king] canonical choice order, budget-constrained to
// <=CKR_MAX_PIECES total pieces. Because this DFS visits candidates in
// exactly the order `rankBoard` sums subtree sizes over, the running leaf
// counter `g_nextEnumIdx` equals `rankBoard` at every leaf -- asserted
// below, so a future edit that desyncs the two aborts immediately instead
// of silently mis-indexing the table.
static void enumerateAllBoards(int sq, int budget, u32 blackMen, u32 whiteMen, u32 kings) {
  if (sq == 32) {
    i64 r = rankBoard(blackMen, whiteMen, kings);
    assert(r == g_nextEnumIdx && "rankBoard desynced from enumeration order");
    g_boards[g_nextEnumIdx] = {blackMen, whiteMen, kings};
    g_nextEnumIdx++;
    return;
  }
  enumerateAllBoards(sq + 1, budget, blackMen, whiteMen, kings);
  if (budget >= 1) {
    bool blackPromo = testSquare(CHECKERS_BLACK_PROMOTION_RANK, sq);
    bool whitePromo = testSquare(CHECKERS_WHITE_PROMOTION_RANK, sq);
    u32 bit = bitAt(sq);
    if (!blackPromo) enumerateAllBoards(sq + 1, budget - 1, blackMen | bit, whiteMen, kings);
    enumerateAllBoards(sq + 1, budget - 1, blackMen | bit, whiteMen, kings | bit);
    if (!whitePromo) enumerateAllBoards(sq + 1, budget - 1, blackMen, whiteMen | bit, kings);
    enumerateAllBoards(sq + 1, budget - 1, blackMen, whiteMen | bit, kings | bit);
  }
}

// ---------------------------------------------------------------------
// Full-turn move generation: recursively chains atomic jumps through
// mid-jump continuation squares (mirroring `BoardState.midJump`/`jumperSq`)
// until a non-continuing leaf is reached, emitting the dense index of each
// completed-turn successor. Mandatory capture: when any of the side to
// move's pieces has a legal jump, only jump moves are generated
// (`Transition.lean`'s `isLegal`/`hasAnyJump`).
// ---------------------------------------------------------------------

struct SuccBuf {
  i64 items[160];
  int count = 0;
  CKR_HOST_DEVICE __forceinline__ void push(i64 v) { items[count++] = v; }
};

CKR_HOST_DEVICE inline void continueJumpsFrom(u32 blackMen, u32 whiteMen, u32 kings,
                                               bool whiteTurn, int sq, SuccBuf &out) {
  u32 occ = blackMen | whiteMen;
  u32 opp = whiteTurn ? blackMen : whiteMen;
  int dirs[4];
  int nd = dirsFor(whiteTurn, isKingAt(kings, sq), dirs);
  for (int d = 0; d < nd; ++d) {
    int mid, land;
    if (!jumpTarget(dirs[d], sq, mid, land)) continue;
    if (!testSquare(opp, mid) || testSquare(occ, land)) continue;
    bool continues;
    Board3 r = applyJump(blackMen, whiteMen, kings, whiteTurn, sq, mid, land, continues);
    if (continues) continueJumpsFrom(r.blackMen, r.whiteMen, r.kings, whiteTurn, land, out);
    else out.push(encodeFull(r.blackMen, r.whiteMen, r.kings, !whiteTurn));
  }
}

CKR_HOST_DEVICE inline void generateFullTurnSuccessors(u32 blackMen, u32 whiteMen, u32 kings,
                                                        bool whiteTurn, SuccBuf &out) {
  u32 side = whiteTurn ? whiteMen : blackMen;
  bool anyJump = hasAnyJumpFull(blackMen, whiteMen, kings, whiteTurn);
  for (int sq = 0; sq < 32; ++sq) {
    if (!testSquare(side, sq)) continue;
    if (anyJump) {
      if (canJumpFrom(blackMen, whiteMen, kings, whiteTurn, sq))
        continueJumpsFrom(blackMen, whiteMen, kings, whiteTurn, sq, out);
    } else {
      int dirs[4];
      int nd = dirsFor(whiteTurn, isKingAt(kings, sq), dirs);
      for (int d = 0; d < nd; ++d) {
        int t = stepTarget(dirs[d], sq);
        if (t >= 0 && !testSquare(blackMen | whiteMen, t)) {
          Board3 r = applyQuiet(blackMen, whiteMen, kings, whiteTurn, sq, t);
          out.push(encodeFull(r.blackMen, r.whiteMen, r.kings, !whiteTurn));
        }
      }
    }
  }
}

// ---------------------------------------------------------------------
// Differential regression pin against `Transition.lean`'s own committed
// examples (`jumpSetupBoard`, `promotionStopBoard`) -- never a value this
// file invented itself. Aborts the whole program if this port of `apply`
// ever diverges from the Lean source it must match.
// ---------------------------------------------------------------------

static void moveGenRegressionSelfCheck() {
  {
    // jumpSetupBoard: lone Black man @9 jumps lone White man @14, landing on
    // empty 18. Expect blackMen=bit(18), whiteMen=0, kings=0, turn flips (no
    // further jump from 18).
    u32 bm = bitAt(9), wm = bitAt(14), kg = 0;
    assert(hasAnyJumpFull(bm, wm, kg, false));
    int mid, land;
    bool ok = jumpTarget(DIR_UP_RIGHT, 9, mid, land);
    assert(ok && mid == 14 && land == 18);
    bool continues;
    Board3 r = applyJump(bm, wm, kg, false, 9, mid, land, continues);
    assert(!continues);
    assert(r.blackMen == bitAt(18) && r.whiteMen == 0 && r.kings == 0);
  }
  {
    // promotionStopBoard: lone Black man @21, White men @25 and @26. Jump
    // 21->25->30 lands on Black's promotion rank with a further capture of
    // 26 geometrically available from 30 -- the king-row promotion-stop
    // rule ends the turn anyway.
    u32 bm = bitAt(21), wm = bitAt(25) | bitAt(26), kg = 0;
    int mid, land;
    bool ok = jumpTarget(DIR_UP_RIGHT, 21, mid, land);
    assert(ok && mid == 25 && land == 30);
    bool continues;
    Board3 r = applyJump(bm, wm, kg, false, 21, mid, land, continues);
    assert(!continues && "promotion-stop must end the turn");
    assert(r.blackMen == bitAt(30) && r.whiteMen == bitAt(26) && r.kings == bitAt(30));
  }
  // `checkers_valid_state_obligation` itself, reused (never re-derived) as
  // a structural sanity check on a hand-picked valid board.
  assert(checkers_valid_state_obligation(bitAt(9), bitAt(14), 0u));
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
  for (int k = 0; k < bm; ++k) b.blackMen |= bitAt(sq++);
  for (int k = 0; k < bk; ++k) {
    b.blackMen |= bitAt(sq);
    b.kings |= bitAt(sq);
    sq++;
  }
  for (int k = 0; k < wm; ++k) b.whiteMen |= bitAt(sq++);
  for (int k = 0; k < wk; ++k) {
    b.whiteMen |= bitAt(sq);
    b.kings |= bitAt(sq);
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
