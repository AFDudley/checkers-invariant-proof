// Material-sliced board ranking + full-turn move generation for the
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
//
// Ranking is MATERIAL-SLICED: every (bm, bk, wm, wk) material class
// (black-men, black-king, white-men, white-king counts) owns its own exact
// combinatorial-number-system rank/unrank pair over the 32 playable
// squares (`rankSlice`/`unrankSlice`), built from a single flat
// `buildSliceDpTable` 5-D DP keyed by `(square, bm-left, bk-left, wm-left,
// wk-left)` instead of the single combined piece-budget this header used
// to carry. A degenerate slice (no pieces for one side, or none at all --
// `black_total == 0 || white_total == 0`) is never a reachable game
// position (`ValidState`), and is EXCLUDED from the dense index space
// entirely: `buildSliceTable` never emits an offset for one, so neither
// `encodeFull` nor `unrankFull` can ever produce or consume one.
// `unrankSlice`/`unrankFull` decode a board on the fly from its index --
// no monolithic board table (the old `g_boards`/uint32_t-CSR this header
// used to carry) is ever materialized.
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
using u64 = uint64_t;
using i64 = int64_t;

enum { TY_EMPTY = 0, TY_BLACK_MAN = 1, TY_BLACK_KING = 2, TY_WHITE_MAN = 3, TY_WHITE_KING = 4 };

struct Board3 {
  u32 blackMen, whiteMen, kings;
};

CKR_HOST_DEVICE __forceinline__ int classifySquare(int i, u32 blackMen, u32 whiteMen, u32 kings) {
  bool occB = checkers_test_square(blackMen, i);
  bool occW = checkers_test_square(whiteMen, i);
  if (!occB && !occW) return TY_EMPTY;
  bool king = checkers_test_square(kings, i);
  if (occB) return king ? TY_BLACK_KING : TY_BLACK_MAN;
  return king ? TY_WHITE_KING : TY_WHITE_MAN;
}

CKR_HOST_DEVICE __forceinline__ int popcount32(u32 x) {
#if defined(__CUDA_ARCH__)
  return __popc(x);
#else
  return __builtin_popcount(x);
#endif
}

// ---------------------------------------------------------------------
// Material-sliced combinatorial ranking.
// ---------------------------------------------------------------------

struct MaterialSlice {
  uint8_t bm, bk, wm, wk;
};

// Flat 5-D DP: `dp[i][bm][bk][wm][wk]` (dim = `maxPieces+1` per budget axis,
// flattened as `(((i*dim+bm)*dim+bk)*dim+wm)*dim+wk`) counts the valid
// occupancy assignments of squares `i..31` that place EXACTLY `bm` black
// men, `bk` black kings, `wm` white men, `wk` white kings (each man budget
// honoring its promotion-rank exclusion) and leave every other square of
// `i..31` empty. `dp[32][0][0][0][0] = 1` (no squares left, one way -- all
// consumed); `dp[i][...] = dp[i+1][...]` (leave square `i` empty) plus one
// term per type whose budget is still positive and whose placement is
// allowed at square `i` (consuming one unit of that type's budget). Host
// construction only (`std::vector`); `rankSlice`/`unrankSlice` read it
// through a raw pointer so the identical function runs unmodified over a
// CUDA device's own `cudaMemcpy`d copy of the same flat buffer.
inline std::vector<u64> buildSliceDpTable(int maxPieces) {
  int dim = maxPieces + 1;
  std::vector<u64> dp((size_t)33 * dim * dim * dim * dim, 0);
  auto idx = [dim](int i, int a, int b, int c, int d) -> size_t {
    return (size_t)((((i * dim + a) * dim + b) * dim + c) * dim + d);
  };
  dp[idx(32, 0, 0, 0, 0)] = 1;
  for (int i = 31; i >= 0; --i) {
    bool bpromo = checkers_test_square(CHECKERS_BLACK_PROMOTION_RANK, i);
    bool wpromo = checkers_test_square(CHECKERS_WHITE_PROMOTION_RANK, i);
    for (int bm = 0; bm <= maxPieces; ++bm)
      for (int bk = 0; bk <= maxPieces; ++bk)
        for (int wm = 0; wm <= maxPieces; ++wm)
          for (int wk = 0; wk <= maxPieces; ++wk) {
            u64 total = dp[idx(i + 1, bm, bk, wm, wk)];
            if (bm >= 1 && !bpromo) total += dp[idx(i + 1, bm - 1, bk, wm, wk)];
            if (bk >= 1) total += dp[idx(i + 1, bm, bk - 1, wm, wk)];
            if (wm >= 1 && !wpromo) total += dp[idx(i + 1, bm, bk, wm - 1, wk)];
            if (wk >= 1) total += dp[idx(i + 1, bm, bk, wm, wk - 1)];
            dp[idx(i, bm, bk, wm, wk)] = total;
          }
  }
  return dp;
}

CKR_HOST_DEVICE __forceinline__ u64 ckrDpAt(const u64 *dp, int dim, int i, int a, int b, int c,
                                             int d) {
  return dp[(size_t)((((i * dim + a) * dim + b) * dim + c) * dim + d)];
}

// Exact combinatorial rank of `(blackMen, whiteMen, kings)` WITHIN the
// single material slice `(bm, bk, wm, wk)`: for each occupied square, in
// canonical per-square order [empty, black-man?, black-king, white-man?,
// white-king], add the subtree size of every candidate that precedes the
// square's actual occupant, then descend into that occupant's own subtree
// -- a perfect (collision-free, dense) hash restricted to boards of
// exactly this material, mirroring `buildSliceDpTable`'s recurrence
// exactly so `rankSlice`/`unrankSlice` invert each other.
CKR_HOST_DEVICE inline u64 rankSlice(const u64 *dp, int dim, int bm, int bk, int wm, int wk,
                                     u32 blackMen, u32 whiteMen, u32 kings) {
  u64 rank = 0;
  int rbm = bm, rbk = bk, rwm = wm, rwk = wk;
  for (int i = 0; i < 32; ++i) {
    int ty = classifySquare(i, blackMen, whiteMen, kings);
    if (ty == TY_EMPTY) continue;
    bool bpromo = checkers_test_square(CHECKERS_BLACK_PROMOTION_RANK, i);
    bool wpromo = checkers_test_square(CHECKERS_WHITE_PROMOTION_RANK, i);
    rank += ckrDpAt(dp, dim, i + 1, rbm, rbk, rwm, rwk);  // skip the "leave empty" subtree
    if (ty == TY_BLACK_MAN) { rbm -= 1; continue; }
    if (!bpromo && rbm >= 1) rank += ckrDpAt(dp, dim, i + 1, rbm - 1, rbk, rwm, rwk);
    if (ty == TY_BLACK_KING) { rbk -= 1; continue; }
    if (rbk >= 1) rank += ckrDpAt(dp, dim, i + 1, rbm, rbk - 1, rwm, rwk);
    if (ty == TY_WHITE_MAN) { rwm -= 1; continue; }
    if (!wpromo && rwm >= 1) rank += ckrDpAt(dp, dim, i + 1, rbm, rbk, rwm - 1, rwk);
    // ty == TY_WHITE_KING: last candidate in canonical order, nothing precedes it left to skip.
    rwk -= 1;
  }
  return rank;
}

// On-the-fly inverse of `rankSlice`: decodes `idx` back into the unique
// `(blackMen, whiteMen, kings)` board of slice `(bm, bk, wm, wk)` by
// walking the same per-square candidate order, descending into whichever
// candidate's subtree `idx` falls in. No materialized board table anywhere
// (`docs/process.md` Stratum 6: replaces the monolithic `g_boards` +
// uint32_t CSR this header used to carry).
CKR_HOST_DEVICE inline void unrankSlice(const u64 *dp, int dim, int bm, int bk, int wm, int wk,
                                        u64 idx, u32 &blackMenOut, u32 &whiteMenOut,
                                        u32 &kingsOut) {
  u32 blackMen = 0, whiteMen = 0, kings = 0;
  int rbm = bm, rbk = bk, rwm = wm, rwk = wk;
  for (int i = 0; i < 32; ++i) {
    u64 emptySz = ckrDpAt(dp, dim, i + 1, rbm, rbk, rwm, rwk);
    if (idx < emptySz) continue;  // leave square i empty
    idx -= emptySz;
    bool bpromo = checkers_test_square(CHECKERS_BLACK_PROMOTION_RANK, i);
    bool wpromo = checkers_test_square(CHECKERS_WHITE_PROMOTION_RANK, i);
    u32 bit = checkers_square_bit(i);
    if (!bpromo && rbm >= 1) {
      u64 sz = ckrDpAt(dp, dim, i + 1, rbm - 1, rbk, rwm, rwk);
      if (idx < sz) { blackMen |= bit; rbm -= 1; continue; }
      idx -= sz;
    }
    if (rbk >= 1) {
      u64 sz = ckrDpAt(dp, dim, i + 1, rbm, rbk - 1, rwm, rwk);
      if (idx < sz) { blackMen |= bit; kings |= bit; rbk -= 1; continue; }
      idx -= sz;
    }
    if (!wpromo && rwm >= 1) {
      u64 sz = ckrDpAt(dp, dim, i + 1, rbm, rbk, rwm - 1, rwk);
      if (idx < sz) { whiteMen |= bit; rwm -= 1; continue; }
      idx -= sz;
    }
    // Last candidate: white king.
    whiteMen |= bit;
    kings |= bit;
    rwk -= 1;
  }
  blackMenOut = blackMen;
  whiteMenOut = whiteMen;
  kingsOut = kings;
}

// Raw, pointer-only view into a built slice table: every member is either
// a POD scalar or a pointer, so a `SliceCtx` value can be copied by value
// into a CUDA kernel launch once the host has `cudaMemcpy`d the backing
// buffers into their device-resident twins.
struct SliceCtx {
  const u64 *dp;
  int dim;
  const MaterialSlice *slices;
  const u64 *sliceOffset;  // length numSlices+1; sliceOffset[numSlices] == totalBoards
  int numSlices;
};

CKR_HOST_DEVICE inline int findSliceIndex(const SliceCtx &ctx, int bm, int bk, int wm, int wk) {
  for (int k = 0; k < ctx.numSlices; ++k) {
    const MaterialSlice &s = ctx.slices[k];
    if (s.bm == bm && s.bk == bk && s.wm == wm && s.wk == wk) return k;
  }
  return -1;
}

// Global dense `(board, turn)` state index: the board's material slice's
// cumulative offset (every non-degenerate slice ordered before it) plus
// its rank within that slice, doubled and tagged with the turn bit --
// `rankSlice*2 + turn` generalized across slices instead of one combined
// budget. A degenerate board (`black_total == 0 || white_total == 0`) has
// no slice in `ctx` by construction (`buildSliceTable` never emits one),
// so `findSliceIndex` returning -1 here is a caller defect, not a value to
// paper over -- asserted, never silently coerced into some other slice.
CKR_HOST_DEVICE inline u64 encodeFull(const SliceCtx &ctx, u32 blackMen, u32 whiteMen, u32 kings,
                                      bool whiteTurn) {
  int bm = popcount32(blackMen & ~kings);
  int bk = popcount32(blackMen & kings);
  int wm = popcount32(whiteMen & ~kings);
  int wk = popcount32(whiteMen & kings);
  int k = findSliceIndex(ctx, bm, bk, wm, wk);
  assert(k >= 0 && "encodeFull: degenerate or out-of-budget material slice");
  u64 r = rankSlice(ctx.dp, ctx.dim, bm, bk, wm, wk, blackMen, whiteMen, kings);
  return (ctx.sliceOffset[k] + r) * 2 + (whiteTurn ? 1u : 0u);
}

// Inverse of `encodeFull`: binary-searches `sliceOffset` for the slice
// `index`'s board falls in, then `unrankSlice`s on the fly within it.
CKR_HOST_DEVICE inline void unrankFull(const SliceCtx &ctx, u64 index, u32 &blackMen, u32 &whiteMen,
                                       u32 &kings, bool &whiteTurn) {
  whiteTurn = (index & 1u) != 0;
  u64 boardIdx = index >> 1;
  int lo = 0, hi = ctx.numSlices;  // invariant: sliceOffset[lo] <= boardIdx, searched in [0, numSlices)
  while (lo + 1 < hi) {
    int mid = (lo + hi) / 2;
    if (ctx.sliceOffset[mid] <= boardIdx) lo = mid; else hi = mid;
  }
  u64 within = boardIdx - ctx.sliceOffset[lo];
  const MaterialSlice &s = ctx.slices[lo];
  unrankSlice(ctx.dp, ctx.dim, s.bm, s.bk, s.wm, s.wk, within, blackMen, whiteMen, kings);
}

// Host-only container owning the backing storage `SliceCtx`'s raw
// pointers view into. `buildSliceTable` enumerates every reachable
// (bm, bk, wm, wk) material class with `bm+bk+wm+wk <= maxPieces` in two
// passes: every NON-degenerate class first (`black_total >= 1 &&
// white_total >= 1` -- the only material a `ValidState` START-of-turn
// position is ever in; `totalBoards`/the reported manifest cover exactly
// this prefix), then every degenerate one (`black_total == 0 ||
// white_total == 0`) appended after it. A degenerate board IS still a
// genuine, reachable graph node -- the position immediately after a
// capture takes an opponent's LAST piece, with that opponent now on move
// and zero legal moves (an immediate LOSS, exactly the retrograde BFS's
// existing zero-out-degree base case) -- so `encodeFull`/`unrankFull`
// must still have an index for it; it is simply never a slice the
// reported manifest (`total_states`, `win_count`, ...) or
// `writeStateDump`'s board table enumerate, because `solve_tb.cu` only
// ever reports states `< totalBoards*2`.
struct SliceTable {
  int maxPieces = 0;
  int dim = 0;
  std::vector<u64> dp;
  std::vector<MaterialSlice> slices;
  std::vector<u64> sliceOffset;
  u64 totalBoards = 0;      // non-degenerate prefix: the reported manifest's board count
  u64 totalBoardsFull = 0;  // + appended degenerate terminal slices: the full addressable space

  SliceCtx view() const {
    return SliceCtx{dp.data(), dim, slices.data(), sliceOffset.data(), (int)slices.size()};
  }
};

inline SliceTable buildSliceTable(int maxPieces) {
  SliceTable st;
  st.maxPieces = maxPieces;
  st.dim = maxPieces + 1;
  st.dp = buildSliceDpTable(maxPieces);
  u64 offset = 0;
  for (int pass = 0; pass < 2; ++pass) {  // pass 0: non-degenerate; pass 1: degenerate terminals
    for (int bm = 0; bm <= maxPieces; ++bm)
      for (int bk = 0; bk + bm <= maxPieces; ++bk)
        for (int wm = 0; wm + bk + bm <= maxPieces; ++wm)
          for (int wk = 0; wk + wm + bk + bm <= maxPieces; ++wk) {
            int blackTotal = bm + bk, whiteTotal = wm + wk;
            bool degenerate = (blackTotal == 0 || whiteTotal == 0);
            if (degenerate != (pass == 1)) continue;
            u64 cnt = ckrDpAt(st.dp.data(), st.dim, 0, bm, bk, wm, wk);
            if (cnt == 0) continue;
            st.slices.push_back(MaterialSlice{(uint8_t)bm, (uint8_t)bk, (uint8_t)wm, (uint8_t)wk});
            st.sliceOffset.push_back(offset);
            offset += cnt;
          }
    if (pass == 0) st.totalBoards = offset;
  }
  st.sliceOffset.push_back(offset);
  st.totalBoardsFull = offset;
  return st;
}

// Module-level table (mirrors the old `dp[][]`/`g_boards` global pattern):
// each translation unit that includes this header links into its own
// binary (`solve_tb.cu`, `baselines/ckr_bridge.cpp`, `cpp/cegar/cegar_close.cpp`
// are three separate build artifacts, never linked together), so the
// `inline` global below carries exactly one instance per binary.
inline SliceTable g_sliceTable;

inline void buildDp(int maxPieces = CKR_MAX_PIECES) { g_sliceTable = buildSliceTable(maxPieces); }

// Host-only convenience overloads bound to `g_sliceTable` (built once via
// `buildDp()`): every existing call site in this repository invokes these,
// never the explicit-`SliceCtx` overloads above -- those exist solely so
// the CUDA device sweep kernel in `solve_tb.cu` can pass its own
// device-resident `SliceCtx` instead of a host `std::vector`-backed one.
inline u64 encodeFull(u32 blackMen, u32 whiteMen, u32 kings, bool whiteTurn) {
  return encodeFull(g_sliceTable.view(), blackMen, whiteMen, kings, whiteTurn);
}

inline void unrankFull(u64 index, u32 &blackMen, u32 &whiteMen, u32 &kings, bool &whiteTurn) {
  unrankFull(g_sliceTable.view(), index, blackMen, whiteMen, kings, whiteTurn);
}

inline Board3 unrankBoardOnly(u64 boardIdx) {
  u32 bm, wm, kg;
  bool turn;
  unrankFull(boardIdx * 2, bm, wm, kg, turn);
  return Board3{bm, wm, kg};
}

// ---------------------------------------------------------------------
// Full-turn move generation: chains atomic transitions strictly via
// `checkers_apply` / `checkers_jump_target` / `checkers_step_target`
// emitted by `CheckersCore.Codegen`. Multi-jump continuations are an
// EXPLICIT, bounded, non-recursive stack (`collectJumpSuccessors`) -- a
// CUDA device thread's call stack is a scarce, implementation-defined
// resource recursion would burn unpredictably; the stack depth is bounded
// by the number of pieces capturable in one turn, far below its 32-frame
// capacity for any `--max-pieces` this repository supports (4/6/8).
// ---------------------------------------------------------------------

struct SuccBuf {
  u64 items[256];
  int count = 0;
  CKR_HOST_DEVICE __forceinline__ void push(u64 v) {
    for (int i = 0; i < count; ++i)
      if (items[i] == v) return;  // deduplicate: distinct jump chains can land on the same board
    assert(count < 256 && "SuccBuf overflow: raise capacity for this --max-pieces");
    items[count++] = v;
  }
};

CKR_HOST_DEVICE inline void collectJumpSuccessors(const CheckersBoardState &s0, int sq0,
                                                   const SliceCtx &ctx, SuccBuf &out) {
  CheckersBoardState stack[32];
  int sqStack[32];
  int sp = 0;
  stack[sp] = s0;
  sqStack[sp] = sq0;
  sp++;
  while (sp > 0) {
    --sp;
    CheckersBoardState s = stack[sp];
    int sq = sqStack[sp];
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
      if (r.midJump) {
        assert(sp < 32 && "jump chain deeper than the capture stack's capacity");
        stack[sp] = r;
        sqStack[sp] = static_cast<int>(r.jumperSq);
        sp++;
      } else {
        out.push(encodeFull(ctx, r.blackMen, r.whiteMen, r.kings, r.whiteTurn));
      }
    }
  }
}

CKR_HOST_DEVICE inline void generateFullTurnSuccessors(const SliceCtx &ctx, u32 blackMen,
                                                        u32 whiteMen, u32 kings, bool whiteTurn,
                                                        SuccBuf &out) {
  CheckersBoardState s{blackMen, whiteMen, kings, whiteTurn, false, 0u};
  u32 side = whiteTurn ? whiteMen : blackMen;
  bool anyJump = checkers_has_any_jump_full(blackMen, whiteMen, kings, whiteTurn);
  for (int sq = 0; sq < 32; ++sq) {
    if (!checkers_test_square(side, sq)) continue;
    if (anyJump) {
      if (checkers_can_jump_from(blackMen, whiteMen, kings, whiteTurn, sq))
        collectJumpSuccessors(s, sq, ctx, out);
    } else {
      int dirs[4];
      int nd = checkers_dirs_for(whiteTurn, checkers_test_square(kings, sq), dirs);
      for (int d = 0; d < nd; ++d) {
        int t = checkers_step_target(dirs[d], sq);
        if (t >= 0 && !checkers_test_square(blackMen | whiteMen, t)) {
          CheckersAtomicMove m{static_cast<uint8_t>(sq), static_cast<uint8_t>(dirs[d]), false};
          CheckersBoardState r = checkers_apply(s, m);
          out.push(encodeFull(ctx, r.blackMen, r.whiteMen, r.kings, r.whiteTurn));
        }
      }
    }
  }
}

inline void generateFullTurnSuccessors(u32 blackMen, u32 whiteMen, u32 kings, bool whiteTurn,
                                        SuccBuf &out) {
  generateFullTurnSuccessors(g_sliceTable.view(), blackMen, whiteMen, kings, whiteTurn, out);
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
  uint8_t from[256];
  uint8_t dir[256];
  uint8_t isJump[256];
  u64 child[256];
  int count = 0;
  CKR_HOST_DEVICE __forceinline__ void push(int f, int d, int j, u64 c) {
    assert(count < 256 && "TaggedSuccBuf overflow: raise capacity for this --max-pieces");
    from[count] = static_cast<uint8_t>(f);
    dir[count] = static_cast<uint8_t>(d);
    isJump[count] = static_cast<uint8_t>(j);
    child[count] = c;
    count++;
  }
};

CKR_HOST_DEVICE inline void collectJumpSuccessorsTagged(const CheckersBoardState &s0, int sq0,
                                                         int originFrom, int originDir,
                                                         const SliceCtx &ctx, TaggedSuccBuf &out) {
  CheckersBoardState stack[32];
  int sqStack[32];
  int sp = 0;
  stack[sp] = s0;
  sqStack[sp] = sq0;
  sp++;
  while (sp > 0) {
    --sp;
    CheckersBoardState s = stack[sp];
    int sq = sqStack[sp];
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
      if (r.midJump) {
        assert(sp < 32 && "jump chain deeper than the capture stack's capacity");
        stack[sp] = r;
        sqStack[sp] = static_cast<int>(r.jumperSq);
        sp++;
      } else {
        out.push(originFrom, originDir, 1, encodeFull(ctx, r.blackMen, r.whiteMen, r.kings, r.whiteTurn));
      }
    }
  }
}

CKR_HOST_DEVICE inline void jumpsFromTagged(const CheckersBoardState &s, int sq, const SliceCtx &ctx,
                                            TaggedSuccBuf &out) {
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
    if (r.midJump) collectJumpSuccessorsTagged(r, static_cast<int>(r.jumperSq), sq, dirs[d], ctx, out);
    else out.push(sq, dirs[d], 1, encodeFull(ctx, r.blackMen, r.whiteMen, r.kings, r.whiteTurn));
  }
}

CKR_HOST_DEVICE inline void generateFullTurnSuccessorsTagged(const SliceCtx &ctx, u32 blackMen,
                                                              u32 whiteMen, u32 kings,
                                                              bool whiteTurn, TaggedSuccBuf &out) {
  CheckersBoardState s{blackMen, whiteMen, kings, whiteTurn, false, 0u};
  u32 side = whiteTurn ? whiteMen : blackMen;
  bool anyJump = checkers_has_any_jump_full(blackMen, whiteMen, kings, whiteTurn);
  for (int sq = 0; sq < 32; ++sq) {
    if (!checkers_test_square(side, sq)) continue;
    if (anyJump) {
      if (checkers_can_jump_from(blackMen, whiteMen, kings, whiteTurn, sq))
        jumpsFromTagged(s, sq, ctx, out);
    } else {
      int dirs[4];
      int nd = checkers_dirs_for(whiteTurn, checkers_test_square(kings, sq), dirs);
      for (int d = 0; d < nd; ++d) {
        int t = checkers_step_target(dirs[d], sq);
        if (t >= 0 && !checkers_test_square(blackMen | whiteMen, t)) {
          CheckersAtomicMove m{static_cast<uint8_t>(sq), static_cast<uint8_t>(dirs[d]), false};
          CheckersBoardState r = checkers_apply(s, m);
          out.push(sq, dirs[d], 0, encodeFull(ctx, r.blackMen, r.whiteMen, r.kings, r.whiteTurn));
        }
      }
    }
  }
}

inline void generateFullTurnSuccessorsTagged(u32 blackMen, u32 whiteMen, u32 kings, bool whiteTurn,
                                              TaggedSuccBuf &out) {
  generateFullTurnSuccessorsTagged(g_sliceTable.view(), blackMen, whiteMen, kings, whiteTurn, out);
}
