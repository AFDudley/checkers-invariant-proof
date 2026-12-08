// Thin extern-"C" shared-library bridge from `cpp/generated/checkers_ir.cuh`
// (via `cpp/retrograde/board_rank.hpp`, the same dense-ranking/full-turn
// move generator `cpp/retrograde/solve_tb.cu` links against) to Python
// `ctypes` consumers. `baselines/run_baselines.py` loads this library for
// every board operation it needs (ranking, encoding, legal full-turn
// successors) instead of maintaining a second, hand-written Python move
// generator (`docs/process.md` Stratum 5).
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

int64_t ckr_num_boards() { return dp[0][CKR_MAX_PIECES]; }

int64_t ckr_num_states() { return ckr_num_boards() * 2; }

int64_t ckr_rank_board(uint32_t blackMen, uint32_t whiteMen, uint32_t kings) {
  return rankBoard(blackMen, whiteMen, kings);
}

int64_t ckr_encode_full(uint32_t blackMen, uint32_t whiteMen, uint32_t kings, int whiteTurn) {
  return encodeFull(blackMen, whiteMen, kings, whiteTurn != 0);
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
// (`SuccBuf::items`'s fixed capacity, shared with `solve_tb.cu`).
int ckr_generate_successors(uint32_t blackMen, uint32_t whiteMen, uint32_t kings, int whiteTurn,
                             int64_t *out, int max_out) {
  SuccBuf buf;
  generateFullTurnSuccessors(blackMen, whiteMen, kings, whiteTurn != 0, buf);
  int n = buf.count < max_out ? buf.count : max_out;
  for (int i = 0; i < n; ++i) out[i] = buf.items[i];
  return buf.count;
}

// Pass-through to the Lean-generated `checkers_is_legal` -- the sole atomic
// `(fromSq, dir, isJump)` legality oracle (`cpp/generated/checkers_ir.cuh`);
// zero move-legality decisions on the Python side, only enumeration of the
// finite `(fromSq, dir, isJump)` alphabet by callers.
int ckr_move_legal(uint32_t blackMen, uint32_t whiteMen, uint32_t kings, int whiteTurn,
                    int fromSq, int dir, int isJump) {
  CheckersBoardState s{blackMen, whiteMen, kings, whiteTurn != 0, false, 0u};
  CheckersAtomicMove m{static_cast<uint8_t>(fromSq), static_cast<uint8_t>(dir), isJump != 0};
  return checkers_is_legal(s, m) ? 1 : 0;
}

// Enumerates every valid <=CKR_MAX_PIECES-piece board once (ranked order)
// into `out_bm`/`out_wm`/`out_kg`, each of length >= `ckr_num_boards()`.
// `ckr_build_dp()` must already have been called.
void ckr_enumerate_boards(uint32_t *out_bm, uint32_t *out_wm, uint32_t *out_kg) {
  i64 numBoards = ckr_num_boards();
  g_boards.assign(static_cast<size_t>(numBoards), Board3{0, 0, 0});
  g_nextEnumIdx = 0;
  enumerateAllBoards(0, CKR_MAX_PIECES, 0, 0, 0);
  for (i64 i = 0; i < numBoards; ++i) {
    out_bm[i] = g_boards[i].blackMen;
    out_wm[i] = g_boards[i].whiteMen;
    out_kg[i] = g_boards[i].kings;
  }
}

}  // extern "C"
