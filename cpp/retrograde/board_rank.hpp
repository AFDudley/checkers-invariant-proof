// Dense combinatorial board ranking + full-turn move generation for the
// <=CKR_MAX_PIECES-piece slice, factored out of `solve_tb.cu` (CHK-72a) so a
// second consumer -- the ctypes bridge `baselines/ckr_bridge.cpp` the P08
// classical-baseline harness binds against -- can link the identical,
// single-sourced logic instead of growing a second hand-written copy
// (`docs/process.md` Stratum 5: zero duplicate move generators anywhere
// outside `cpp/generated/`). `solve_tb.cu` includes this header verbatim;
// it is not a parallel reimplementation.
//
// Every function here is strictly a composition of
// `cpp/generated/checkers_ir.cuh`'s Lean-generated atomic transition
// primitives (`checkers_step_target`, `checkers_jump_target`,
// `checkers_dirs_for`, `checkers_can_jump_from`, `checkers_apply`) --
// board geometry and move legality are decided exclusively by the
// generated IR; this header only chains atomic transitions into full
// turns and ranks boards into the dense state-index space `solve_tb.cu`'s
// retrograde solve and `baselines/run_baselines.py`'s feature extraction
// both read from.
#pragma once

#ifndef __CUDACC__
#define __device__
#define __host__
#define __forceinline__ inline
#endif
#define CKR_HOST_DEVICE __host__ __device__

#include "../generated/checkers_ir.cuh"

#include <cassert>
#include <cstdint>
#include <vector>

#ifndef CKR_MAX_PIECES
#define CKR_MAX_PIECES 4
#endif

using u32 = uint32_t;
using i64 = int64_t;

enum { TY_EMPTY = 0, TY_BLACK_MAN = 1, TY_BLACK_KING = 2, TY_WHITE_MAN = 3, TY_WHITE_KING = 4 };

struct Board3 {
  u32 blackMen, whiteMen, kings;
};

// ---------------------------------------------------------------------
// Dense combinatorial ranking of every <=CKR_MAX_PIECES-piece board.
// ---------------------------------------------------------------------

CKR_HOST_DEVICE __forceinline__ int classifySquare(int i, u32 blackMen, u32 whiteMen, u32 kings) {
  bool occB = checkers_test_square(blackMen, i);
  bool occW = checkers_test_square(whiteMen, i);
  if (!occB && !occW) return TY_EMPTY;
  bool king = checkers_test_square(kings, i);
  if (occB) return king ? TY_BLACK_KING : TY_BLACK_MAN;
  return king ? TY_WHITE_KING : TY_WHITE_MAN;
}

CKR_HOST_DEVICE __forceinline__ int allowedNonzeroTypes(int i, int *buf) {
  int n = 0;
  bool blackPromo = checkers_test_square(CHECKERS_BLACK_PROMOTION_RANK, i);
  bool whitePromo = checkers_test_square(CHECKERS_WHITE_PROMOTION_RANK, i);
  if (!blackPromo) buf[n++] = TY_BLACK_MAN;
  buf[n++] = TY_BLACK_KING;
  if (!whitePromo) buf[n++] = TY_WHITE_MAN;
  buf[n++] = TY_WHITE_KING;
  return n;
}

CKR_HOST_DEVICE __forceinline__ int numTypesAt(int i) {
  bool blackPromo = checkers_test_square(CHECKERS_BLACK_PROMOTION_RANK, i);
  bool whitePromo = checkers_test_square(CHECKERS_WHITE_PROMOTION_RANK, i);
  return 4 - (blackPromo ? 1 : 0) - (whitePromo ? 1 : 0);
}

// `dp[i][b]` = number of valid occupancy assignments of squares `i..31`
// using at most budget `b` pieces. `dp[32][b] = 1` (no squares left, one way
// -- all-empty); `dp[i][b] = dp[i+1][b]` (leave square `i` empty) `+
// numTypesAt(i) * dp[i+1][b-1]` (place one of square `i`'s allowed types,
// consuming one unit of budget), for `b >= 1`.
inline i64 dp[33][CKR_MAX_PIECES + 1];

inline void buildDp() {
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
inline i64 rankBoard(u32 blackMen, u32 whiteMen, u32 kings) {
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

inline i64 encodeFull(u32 blackMen, u32 whiteMen, u32 kings, bool whiteTurn) {
  return rankBoard(blackMen, whiteMen, kings) * 2 + (whiteTurn ? 1 : 0);
}

inline i64 g_nextEnumIdx = 0;
inline std::vector<Board3> g_boards;

// Recursive DFS over every square's [empty, black-man?, black-king,
// white-man?, white-king] canonical choice order, budget-constrained to
// <=CKR_MAX_PIECES total pieces. Because this DFS visits candidates in
// exactly the order `rankBoard` sums subtree sizes over, the running leaf
// counter `g_nextEnumIdx` equals `rankBoard` at every leaf -- asserted
// below, so a future edit that desyncs the two aborts immediately instead
// of silently mis-indexing the table.
inline void enumerateAllBoards(int sq, int budget, u32 blackMen, u32 whiteMen, u32 kings) {
  if (sq == 32) {
    i64 r = rankBoard(blackMen, whiteMen, kings);
    assert(r == g_nextEnumIdx && "rankBoard desynced from enumeration order");
    g_boards[g_nextEnumIdx] = {blackMen, whiteMen, kings};
    g_nextEnumIdx++;
    return;
  }
  enumerateAllBoards(sq + 1, budget, blackMen, whiteMen, kings);
  if (budget >= 1) {
    bool blackPromo = checkers_test_square(CHECKERS_BLACK_PROMOTION_RANK, sq);
    bool whitePromo = checkers_test_square(CHECKERS_WHITE_PROMOTION_RANK, sq);
    u32 bit = checkers_square_bit(sq);
    if (!blackPromo) enumerateAllBoards(sq + 1, budget - 1, blackMen | bit, whiteMen, kings);
    enumerateAllBoards(sq + 1, budget - 1, blackMen | bit, whiteMen, kings | bit);
    if (!whitePromo) enumerateAllBoards(sq + 1, budget - 1, blackMen, whiteMen | bit, kings);
    enumerateAllBoards(sq + 1, budget - 1, blackMen, whiteMen | bit, kings | bit);
  }
}

// ---------------------------------------------------------------------
// Full-turn move generation: chains atomic transitions strictly via
// `checkers_apply` / `checkers_jump_target` / `checkers_step_target`
// emitted by `CheckersCore.Codegen`.
// ---------------------------------------------------------------------

struct SuccBuf {
  i64 items[160];
  int count = 0;
  CKR_HOST_DEVICE __forceinline__ void push(i64 v) { items[count++] = v; }
};

CKR_HOST_DEVICE inline void continueJumpsFrom(const CheckersBoardState &s, int sq, SuccBuf &out) {
  u32 occ = s.blackMen | s.whiteMen;
  u32 opp = s.whiteTurn ? s.blackMen : s.whiteMen;
  int dirs[4];
  int nd = checkers_dirs_for(s.whiteTurn, checkers_test_square(s.kings, sq), dirs);
  for (int d = 0; d < nd; ++d) {
    int mid = -1, land = -1;
    if (!checkers_jump_target(dirs[d], sq, mid, land)) continue;
    if (!checkers_test_square(opp, mid) || checkers_test_square(occ, land)) continue;
    CheckersAtomicMove m{static_cast<uint8_t>(sq), static_cast<uint8_t>(dirs[d]), true};
    CheckersBoardState r = checkers_apply(s, m);
    if (r.midJump) continueJumpsFrom(r, static_cast<int>(r.jumperSq), out);
    else out.push(encodeFull(r.blackMen, r.whiteMen, r.kings, r.whiteTurn));
  }
}

CKR_HOST_DEVICE inline void generateFullTurnSuccessors(u32 blackMen, u32 whiteMen, u32 kings,
                                                        bool whiteTurn, SuccBuf &out) {
  CheckersBoardState s{blackMen, whiteMen, kings, whiteTurn, false, 0u};
  u32 side = whiteTurn ? whiteMen : blackMen;
  bool anyJump = checkers_has_any_jump_full(blackMen, whiteMen, kings, whiteTurn);
  for (int sq = 0; sq < 32; ++sq) {
    if (!checkers_test_square(side, sq)) continue;
    if (anyJump) {
      if (checkers_can_jump_from(blackMen, whiteMen, kings, whiteTurn, sq))
        continueJumpsFrom(s, sq, out);
    } else {
      int dirs[4];
      int nd = checkers_dirs_for(whiteTurn, checkers_test_square(kings, sq), dirs);
      for (int d = 0; d < nd; ++d) {
        int t = checkers_step_target(dirs[d], sq);
        if (t >= 0 && !checkers_test_square(blackMen | whiteMen, t)) {
          CheckersAtomicMove m{static_cast<uint8_t>(sq), static_cast<uint8_t>(dirs[d]), false};
          CheckersBoardState r = checkers_apply(s, m);
          out.push(encodeFull(r.blackMen, r.whiteMen, r.kings, r.whiteTurn));
        }
      }
    }
  }
}

// ---------------------------------------------------------------------
// Origin-tagged full-turn move generation: identical traversal to
// `generateFullTurnSuccessors` above (same `checkers_apply`/
// `checkers_jump_target`/`checkers_step_target` primitives, zero new
// legality decisions), but each completed-turn successor also carries the
// `(fromSq, dir, isJump)` of the turn's FIRST atomic move -- the same
// `AtomicMove` a `PolicyExpr.choose` leaf names (`ml/distill_ir.py`,
// `CheckersCore.Invariant`). A forced multi-jump continuation keeps the
// origin of its first jump, never the continuation's own square, so a
// policy's chosen first move identifies the same successor set this file's
// untagged generator produces. Consumed by `cpp/cegar/cegar_close.cpp`
// (P11) to repair/close policy exits without any Python-side move
// generation.
// ---------------------------------------------------------------------

struct TaggedSuccBuf {
  uint8_t from[160];
  uint8_t dir[160];
  uint8_t isJump[160];
  i64 child[160];
  int count = 0;
  CKR_HOST_DEVICE __forceinline__ void push(int f, int d, int j, i64 c) {
    from[count] = static_cast<uint8_t>(f);
    dir[count] = static_cast<uint8_t>(d);
    isJump[count] = static_cast<uint8_t>(j);
    child[count] = c;
    count++;
  }
};

CKR_HOST_DEVICE inline void continueJumpsTagged(const CheckersBoardState &s, int sq,
                                                 int originFrom, int originDir, TaggedSuccBuf &out) {
  u32 occ = s.blackMen | s.whiteMen;
  u32 opp = s.whiteTurn ? s.blackMen : s.whiteMen;
  int dirs[4];
  int nd = checkers_dirs_for(s.whiteTurn, checkers_test_square(s.kings, sq), dirs);
  for (int d = 0; d < nd; ++d) {
    int mid = -1, land = -1;
    if (!checkers_jump_target(dirs[d], sq, mid, land)) continue;
    if (!checkers_test_square(opp, mid) || checkers_test_square(occ, land)) continue;
    CheckersAtomicMove m{static_cast<uint8_t>(sq), static_cast<uint8_t>(dirs[d]), true};
    CheckersBoardState r = checkers_apply(s, m);
    if (r.midJump) continueJumpsTagged(r, static_cast<int>(r.jumperSq), originFrom, originDir, out);
    else out.push(originFrom, originDir, 1, encodeFull(r.blackMen, r.whiteMen, r.kings, r.whiteTurn));
  }
}

CKR_HOST_DEVICE inline void jumpsFromTagged(const CheckersBoardState &s, int sq, TaggedSuccBuf &out) {
  u32 occ = s.blackMen | s.whiteMen;
  u32 opp = s.whiteTurn ? s.blackMen : s.whiteMen;
  int dirs[4];
  int nd = checkers_dirs_for(s.whiteTurn, checkers_test_square(s.kings, sq), dirs);
  for (int d = 0; d < nd; ++d) {
    int mid = -1, land = -1;
    if (!checkers_jump_target(dirs[d], sq, mid, land)) continue;
    if (!checkers_test_square(opp, mid) || checkers_test_square(occ, land)) continue;
    CheckersAtomicMove m{static_cast<uint8_t>(sq), static_cast<uint8_t>(dirs[d]), true};
    CheckersBoardState r = checkers_apply(s, m);
    if (r.midJump) continueJumpsTagged(r, static_cast<int>(r.jumperSq), sq, dirs[d], out);
    else out.push(sq, dirs[d], 1, encodeFull(r.blackMen, r.whiteMen, r.kings, r.whiteTurn));
  }
}

CKR_HOST_DEVICE inline void generateFullTurnSuccessorsTagged(u32 blackMen, u32 whiteMen, u32 kings,
                                                              bool whiteTurn, TaggedSuccBuf &out) {
  CheckersBoardState s{blackMen, whiteMen, kings, whiteTurn, false, 0u};
  u32 side = whiteTurn ? whiteMen : blackMen;
  bool anyJump = checkers_has_any_jump_full(blackMen, whiteMen, kings, whiteTurn);
  for (int sq = 0; sq < 32; ++sq) {
    if (!checkers_test_square(side, sq)) continue;
    if (anyJump) {
      if (checkers_can_jump_from(blackMen, whiteMen, kings, whiteTurn, sq))
        jumpsFromTagged(s, sq, out);
    } else {
      int dirs[4];
      int nd = checkers_dirs_for(whiteTurn, checkers_test_square(kings, sq), dirs);
      for (int d = 0; d < nd; ++d) {
        int t = checkers_step_target(dirs[d], sq);
        if (t >= 0 && !checkers_test_square(blackMen | whiteMen, t)) {
          CheckersAtomicMove m{static_cast<uint8_t>(sq), static_cast<uint8_t>(dirs[d]), false};
          CheckersBoardState r = checkers_apply(s, m);
          out.push(sq, dirs[d], 0, encodeFull(r.blackMen, r.whiteMen, r.kings, r.whiteTurn));
        }
      }
    }
  }
}
