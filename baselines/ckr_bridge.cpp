// Thin extern-"C" shared-library bridge from `cpp/generated/checkers_ir.cuh`
// (via `cpp/retrograde/board_rank.hpp`, the same material-sliced
// dense-ranking/full-turn move generator `cpp/retrograde/solve_tb.cu` links
// against) to Python `ctypes` consumers. `baselines/run_baselines.py` loads
// this library for every board operation it needs (ranking, encoding,
// legal full-turn successors) instead of maintaining a second, hand-written
// Python move generator (`docs/process.md` Stratum 5).
//
// Carries NO board-state global: every board this file hands back to
// Python is either a caller-supplied argument or decoded on the fly via
// `board_rank.hpp`'s `unrankFull`/`unrankBoardOnly` into a caller-supplied
// output buffer -- the monolithic board-array global this file used to
// leak board state through is gone, replaced by the atomic (`midJump`,
// `jumperSq`)-aware queries below (`ckr_apply`, `ckr_atomic_successors`)
// alongside the existing full-turn (chained, mandatory-capture-aware)
// surface.
//
// Build: see `baselines/ckr_bridge.py`'s `_compile()` -- a plain
// `g++ -O2 -shared -fPIC` invocation, no CUDA toolchain required (this
// repository's CPU-only development/CI environment never has `nvcc`;
// `board_rank.hpp`'s `CKR_HOST_DEVICE` macros collapse to plain host code
// whenever `__CUDACC__` is undefined, identically to `solve_tb.cu`).
#include "../cpp/retrograde/board_rank.hpp"

extern "C" {

// Must be called once before any other function below.
void ckr_build_dp() { buildDp(); }

// Non-degenerate (reported manifest) board/state counts -- the same
// `black_total >= 1 && white_total >= 1` material classes
// `reports/slices_4pc.json` enumerates, never the degenerate terminal
// leaves `board_rank.hpp` still ranks internally for the retrograde BFS.
int64_t ckr_num_boards() { return (int64_t)g_sliceTable.totalBoards; }

int64_t ckr_num_states() { return ckr_num_boards() * 2; }

int64_t ckr_rank_board(uint32_t blackMen, uint32_t whiteMen, uint32_t kings) {
  return (int64_t)(encodeFull(blackMen, whiteMen, kings, false) >> 1);
}

int64_t ckr_encode_full(uint32_t blackMen, uint32_t whiteMen, uint32_t kings, int whiteTurn) {
  return (int64_t)encodeFull(blackMen, whiteMen, kings, whiteTurn != 0);
}

int ckr_valid_state(uint32_t blackMen, uint32_t whiteMen, uint32_t kings, int whiteTurn) {
  CheckersBoardState s{blackMen, whiteMen, kings, whiteTurn != 0, false, 0u};
  return checkers_valid_state(s) ? 1 : 0;
}

int ckr_has_any_jump_full(uint32_t blackMen, uint32_t whiteMen, uint32_t kings, int whiteTurn) {
  return checkers_has_any_jump_full(blackMen, whiteMen, kings, whiteTurn != 0) ? 1 : 0;
}

// Fills `out[0..count)` with the encoded full-turn successor state indices
// of `(blackMen, whiteMen, kings, whiteTurn)`; returns the successor count
// (the "mobility" feature). `out` must have room for at least 160 entries
// (the ctypes-side buffer `ckr_bridge.py` allocates; `SuccBuf`'s own
// capacity is larger, but this entry point never writes past `max_out`).
int ckr_generate_successors(uint32_t blackMen, uint32_t whiteMen, uint32_t kings, int whiteTurn,
                             int64_t *out, int max_out) {
  SuccBuf buf;
  generateFullTurnSuccessors(blackMen, whiteMen, kings, whiteTurn != 0, buf);
  int n = buf.count < max_out ? buf.count : max_out;
  for (int i = 0; i < n; ++i) out[i] = (int64_t)buf.items[i];
  return buf.count;
}

// Pass-through to the Lean-generated `checkers_is_legal` -- the sole atomic
// `(fromSq, dir, isJump)` legality oracle (`cpp/generated/checkers_ir.cuh`);
// zero move-legality decisions on the Python side, only enumeration of the
// finite `(fromSq, dir, isJump)` alphabet by callers. Assumes a
// START-of-turn state (`midJump=false`); `ckr_atomic_successors`/
// `ckr_apply` below carry the full `(midJump, jumperSq)` state a caller
// resuming mid-capture-chain needs.
int ckr_move_legal(uint32_t blackMen, uint32_t whiteMen, uint32_t kings, int whiteTurn,
                    int fromSq, int dir, int isJump) {
  CheckersBoardState s{blackMen, whiteMen, kings, whiteTurn != 0, false, 0u};
  CheckersAtomicMove m{static_cast<uint8_t>(fromSq), static_cast<uint8_t>(dir), isJump != 0};
  return checkers_is_legal(s, m) ? 1 : 0;
}

// Full atomic (`midJump`, `jumperSq`)-aware legality query: unlike
// `ckr_move_legal` above, this accepts a genuine mid-jump-chain state (a
// capture already in progress, `midJump=1`, `jumperSq` the square the
// chain must continue from).
int ckr_move_legal_atomic(uint32_t blackMen, uint32_t whiteMen, uint32_t kings, int whiteTurn,
                           int midJump, int jumperSq, int fromSq, int dir, int isJump) {
  CheckersBoardState s{blackMen, whiteMen, kings, whiteTurn != 0, midJump != 0,
                       static_cast<uint8_t>(jumperSq)};
  CheckersAtomicMove m{static_cast<uint8_t>(fromSq), static_cast<uint8_t>(dir), isJump != 0};
  return checkers_is_legal(s, m) ? 1 : 0;
}

// Applies ONE atomic `(fromSq, dir, isJump)` move to a full atomic state
// `(blackMen, whiteMen, kings, whiteTurn, midJump, jumperSq)` -- the
// Lean-generated `checkers_apply`'s own transition, never a second
// reimplementation -- and writes the resulting atomic state (which may
// itself have `midJump=1`, naming the square a forced continuation must
// jump from) to the `out*` pointers. Returns 0 (outputs left untouched) if
// the move is illegal in the given state; 1 on success.
int ckr_apply(uint32_t blackMen, uint32_t whiteMen, uint32_t kings, int whiteTurn, int midJump,
              int jumperSq, int fromSq, int dir, int isJump, uint32_t *outBlackMen,
              uint32_t *outWhiteMen, uint32_t *outKings, int *outWhiteTurn, int *outMidJump,
              int *outJumperSq) {
  CheckersBoardState s{blackMen, whiteMen, kings, whiteTurn != 0, midJump != 0,
                       static_cast<uint8_t>(jumperSq)};
  CheckersAtomicMove m{static_cast<uint8_t>(fromSq), static_cast<uint8_t>(dir), isJump != 0};
  if (!checkers_is_legal(s, m)) return 0;
  CheckersBoardState r = checkers_apply(s, m);
  *outBlackMen = r.blackMen;
  *outWhiteMen = r.whiteMen;
  *outKings = r.kings;
  *outWhiteTurn = r.whiteTurn ? 1 : 0;
  *outMidJump = r.midJump ? 1 : 0;
  *outJumperSq = static_cast<int>(r.jumperSq);
  return 1;
}

// Enumerates every legal ATOMIC `(fromSq, dir, isJump)` move from a full
// atomic state `(blackMen, whiteMen, kings, whiteTurn, midJump, jumperSq)`
// -- the single-ply alphabet `checkers_is_legal` judges, NOT the chained
// full-turn successor set `ckr_generate_successors` already exposes. Needed
// by a caller that must observe and resume at a genuine mid-jump atomic
// state (`midJump=1`) rather than only completed turns: when `midJump` is
// set, only `jumperSq` may move (mandatory continuation), matching
// `checkers_is_legal`'s own `fromSq == jumperSq` check. Writes up to
// `max_out` entries to `outFromSq`/`outDir`/`outIsJump` (parallel arrays);
// returns the TRUE total count (may exceed `max_out`, mirroring
// `ckr_generate_successors`'s own truncation convention).
int ckr_atomic_successors(uint32_t blackMen, uint32_t whiteMen, uint32_t kings, int whiteTurn,
                           int midJump, int jumperSq, int *outFromSq, int *outDir, int *outIsJump,
                           int max_out) {
  CheckersBoardState s{blackMen, whiteMen, kings, whiteTurn != 0, midJump != 0,
                       static_cast<uint8_t>(jumperSq)};
  int n = 0;
  int fromLo = midJump ? jumperSq : 0;
  int fromHi = midJump ? jumperSq : 31;
  for (int sq = fromLo; sq <= fromHi; ++sq) {
    int dirs[4];
    int nd = checkers_dirs_for(s.whiteTurn, checkers_test_square(s.kings, sq), dirs);
    for (int d = 0; d < nd; ++d) {
      for (int isJump = 0; isJump <= 1; ++isJump) {
        CheckersAtomicMove m{static_cast<uint8_t>(sq), static_cast<uint8_t>(dirs[d]), isJump != 0};
        if (!checkers_is_legal(s, m)) continue;
        if (n < max_out) {
          outFromSq[n] = sq;
          outDir[n] = dirs[d];
          outIsJump[n] = isJump;
        }
        n++;
      }
    }
  }
  return n;
}

// Enumerates every valid non-degenerate `<=CKR_MAX_PIECES`-piece board
// once (dense rank order) into `out_bm`/`out_wm`/`out_kg`, each of length
// >= `ckr_num_boards()`. Decoded on the fly via `unrankBoardOnly` --
// `board_rank.hpp` materializes no board table of its own.
// `ckr_build_dp()` must already have been called.
void ckr_enumerate_boards(uint32_t *out_bm, uint32_t *out_wm, uint32_t *out_kg) {
  int64_t numBoards = ckr_num_boards();
  for (int64_t i = 0; i < numBoards; ++i) {
    Board3 b = unrankBoardOnly((uint64_t)i);
    out_bm[i] = b.blackMen;
    out_wm[i] = b.whiteMen;
    out_kg[i] = b.kings;
  }
}

}  // extern "C"
