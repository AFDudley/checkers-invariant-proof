// GENERATED FILE -- do not hand-edit.
// Produced deterministically by `lean/CheckersCore/Codegen.lean`'s
// `regenerate` from `CheckersCore.State`/`Transition`/`Invariant`.
// `scripts/gate.sh`'s `ir_hash_lock` check pins the committed SHA-256
// (`checkers_ir.sha256`) against this exact byte sequence.
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define CHECKERS_HOST_DEVICE __host__ __device__
#define CHECKERS_FORCEINLINE __forceinline__
#else
#define CHECKERS_HOST_DEVICE
#define CHECKERS_FORCEINLINE inline
#endif

#define CHECKERS_BLACK_PROMOTION_RANK 0xf0000000u
#define CHECKERS_WHITE_PROMOTION_RANK 0x0000000fu
#define CHECKERS_EVEN_ROW_MASK 0x0f0f0f0fu
#define CHECKERS_ODD_ROW_MASK 0xf0f0f0f0u
#define CHECKERS_COL0_MASK 0x11111111u
#define CHECKERS_COL3_MASK 0x88888888u

#define CHECKERS_DIR_UP_LEFT 0
#define CHECKERS_DIR_UP_RIGHT 1
#define CHECKERS_DIR_DOWN_LEFT 2
#define CHECKERS_DIR_DOWN_RIGHT 3

static constexpr int8_t kCheckersStepTarget[4][32] = {
  {4, 5, 6, 7, -1, 8, 9, 10, 12, 13, 14, 15, -1, 16, 17, 18, 20, 21, 22, 23, -1, 24, 25, 26, 28, 29, 30, 31, -1, -1, -1, -1},
  {5, 6, 7, -1, 8, 9, 10, 11, 13, 14, 15, -1, 16, 17, 18, 19, 21, 22, 23, -1, 24, 25, 26, 27, 29, 30, 31, -1, -1, -1, -1, -1},
  {-1, -1, -1, -1, -1, 0, 1, 2, 4, 5, 6, 7, -1, 8, 9, 10, 12, 13, 14, 15, -1, 16, 17, 18, 20, 21, 22, 23, -1, 24, 25, 26},
  {-1, -1, -1, -1, 0, 1, 2, 3, 5, 6, 7, -1, 8, 9, 10, 11, 13, 14, 15, -1, 16, 17, 18, 19, 21, 22, 23, -1, 24, 25, 26, 27}
};

static constexpr int8_t kCheckersJumpMid[4][32] = {
  {-1, 5, 6, 7, -1, 8, 9, 10, -1, 13, 14, 15, -1, 16, 17, 18, -1, 21, 22, 23, -1, 24, 25, 26, -1, -1, -1, -1, -1, -1, -1, -1},
  {5, 6, 7, -1, 8, 9, 10, -1, 13, 14, 15, -1, 16, 17, 18, -1, 21, 22, 23, -1, 24, 25, 26, -1, -1, -1, -1, -1, -1, -1, -1, -1},
  {-1, -1, -1, -1, -1, -1, -1, -1, -1, 5, 6, 7, -1, 8, 9, 10, -1, 13, 14, 15, -1, 16, 17, 18, -1, 21, 22, 23, -1, 24, 25, 26},
  {-1, -1, -1, -1, -1, -1, -1, -1, 5, 6, 7, -1, 8, 9, 10, -1, 13, 14, 15, -1, 16, 17, 18, -1, 21, 22, 23, -1, 24, 25, 26, -1}
};

static constexpr int8_t kCheckersJumpLand[4][32] = {
  {-1, 8, 9, 10, -1, 12, 13, 14, -1, 16, 17, 18, -1, 20, 21, 22, -1, 24, 25, 26, -1, 28, 29, 30, -1, -1, -1, -1, -1, -1, -1, -1},
  {9, 10, 11, -1, 13, 14, 15, -1, 17, 18, 19, -1, 21, 22, 23, -1, 25, 26, 27, -1, 29, 30, 31, -1, -1, -1, -1, -1, -1, -1, -1, -1},
  {-1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2, -1, 4, 5, 6, -1, 8, 9, 10, -1, 12, 13, 14, -1, 16, 17, 18, -1, 20, 21, 22},
  {-1, -1, -1, -1, -1, -1, -1, -1, 1, 2, 3, -1, 5, 6, 7, -1, 9, 10, 11, -1, 13, 14, 15, -1, 17, 18, 19, -1, 21, 22, 23, -1}
};

struct CheckersBoardState {
  uint32_t blackMen;
  uint32_t whiteMen;
  uint32_t kings;
  bool whiteTurn;
  bool midJump;
  uint8_t jumperSq;
};

struct CheckersAtomicMove {
  uint8_t fromSq;
  uint8_t dir;
  bool isJump;
};

CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE uint32_t checkers_popcount32(uint32_t x) {
#ifdef __CUDA_ARCH__
  return static_cast<uint32_t>(__popc(x));
#else
  return static_cast<uint32_t>(__builtin_popcount(x));
#endif
}

CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_test_square(uint32_t board, int sq) {
  return ((board >> sq) & 1u) == 1u;
}

CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE uint32_t checkers_square_bit(int sq) {
  return 1u << sq;
}

CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE int checkers_step_target(int dir, int sq) {
  return static_cast<int>(kCheckersStepTarget[dir & 3][sq & 31]);
}

CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_jump_target(int dir, int sq, int &mid, int &land) {
  int m = static_cast<int>(kCheckersJumpMid[dir & 3][sq & 31]);
  if (m < 0) return false;
  mid = m;
  land = static_cast<int>(kCheckersJumpLand[dir & 3][sq & 31]);
  return true;
}

CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE int checkers_dirs_for(bool whiteTurn, bool isKing, int *out) {
  if (isKing) {
    out[0] = CHECKERS_DIR_UP_LEFT;
    out[1] = CHECKERS_DIR_UP_RIGHT;
    out[2] = CHECKERS_DIR_DOWN_LEFT;
    out[3] = CHECKERS_DIR_DOWN_RIGHT;
    return 4;
  }
  if (!whiteTurn) {
    out[0] = CHECKERS_DIR_UP_LEFT;
    out[1] = CHECKERS_DIR_UP_RIGHT;
    return 2;
  }
  out[0] = CHECKERS_DIR_DOWN_LEFT;
  out[1] = CHECKERS_DIR_DOWN_RIGHT;
  return 2;
}

CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_dir_allowed(bool whiteTurn, bool isKing, int dir) {
  if (isKing) return (dir >= 0 && dir <= 3);
  if (!whiteTurn) return (dir == CHECKERS_DIR_UP_LEFT || dir == CHECKERS_DIR_UP_RIGHT);
  return (dir == CHECKERS_DIR_DOWN_LEFT || dir == CHECKERS_DIR_DOWN_RIGHT);
}

CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_can_jump_from(
    uint32_t blackMen, uint32_t whiteMen, uint32_t kings, bool whiteTurn, int sq) {
  uint32_t occ = blackMen | whiteMen;
  uint32_t opp = whiteTurn ? blackMen : whiteMen;
  int dirs[4];
  int nd = checkers_dirs_for(whiteTurn, checkers_test_square(kings, sq), dirs);
  for (int i = 0; i < nd; ++i) {
    int mid = -1, land = -1;
    if (checkers_jump_target(dirs[i], sq, mid, land) &&
        checkers_test_square(opp, mid) &&
        !checkers_test_square(occ, land)) {
      return true;
    }
  }
  return false;
}

CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_has_any_jump_full(
    uint32_t blackMen, uint32_t whiteMen, uint32_t kings, bool whiteTurn) {
  uint32_t side = whiteTurn ? whiteMen : blackMen;
  for (int sq = 0; sq < 32; ++sq) {
    if (checkers_test_square(side, sq) &&
        checkers_can_jump_from(blackMen, whiteMen, kings, whiteTurn, sq)) {
      return true;
    }
  }
  return false;
}

CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_has_any_jump(const CheckersBoardState &s) {
  if (s.midJump) {
    return checkers_can_jump_from(s.blackMen, s.whiteMen, s.kings, s.whiteTurn, static_cast<int>(s.jumperSq));
  }
  return checkers_has_any_jump_full(s.blackMen, s.whiteMen, s.kings, s.whiteTurn);
}

CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_valid_state(const CheckersBoardState &s) {
  uint32_t occ = s.blackMen | s.whiteMen;
  uint32_t side = s.whiteTurn ? s.whiteMen : s.blackMen;
  return ((s.blackMen & s.whiteMen) == 0u) &&
         (checkers_popcount32(s.blackMen) <= 12u) &&
         (checkers_popcount32(s.whiteMen) <= 12u) &&
         ((s.kings & ~occ) == 0u) &&
         (((s.blackMen & ~s.kings) & CHECKERS_BLACK_PROMOTION_RANK) == 0u) &&
         (((s.whiteMen & ~s.kings) & CHECKERS_WHITE_PROMOTION_RANK) == 0u) &&
         (!s.midJump || checkers_test_square(side, static_cast<int>(s.jumperSq)));
}

CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_is_legal(
    const CheckersBoardState &s, const CheckersAtomicMove &m) {
  uint32_t side = s.whiteTurn ? s.whiteMen : s.blackMen;
  uint32_t opp = s.whiteTurn ? s.blackMen : s.whiteMen;
  uint32_t occ = s.blackMen | s.whiteMen;
  int fromSq = static_cast<int>(m.fromSq);
  int dir = static_cast<int>(m.dir);
  if (!checkers_test_square(side, fromSq)) return false;
  if (s.midJump) {
    if (m.fromSq != s.jumperSq || !m.isJump) return false;
  } else {
    if (checkers_has_any_jump(s) && !m.isJump) return false;
  }
  if (!checkers_dir_allowed(s.whiteTurn, checkers_test_square(s.kings, fromSq), dir)) return false;
  if (m.isJump) {
    int mid = -1, land = -1;
    if (!checkers_jump_target(dir, fromSq, mid, land)) return false;
    return checkers_test_square(opp, mid) && !checkers_test_square(occ, land);
  } else {
    int land = checkers_step_target(dir, fromSq);
    if (land < 0) return false;
    return !checkers_test_square(occ, land);
  }
}

CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE CheckersBoardState checkers_apply(
    const CheckersBoardState &s, const CheckersAtomicMove &m) {
  int fromSq = static_cast<int>(m.fromSq);
  int dir = static_cast<int>(m.dir);
  bool wasKing = checkers_test_square(s.kings, fromSq);
  if (m.isJump) {
    int mid = -1, land = -1;
    if (!checkers_jump_target(dir, fromSq, mid, land)) return s;
    bool promotes = s.whiteTurn
        ? checkers_test_square(CHECKERS_WHITE_PROMOTION_RANK, land)
        : checkers_test_square(CHECKERS_BLACK_PROMOTION_RANK, land);
    uint32_t bm = s.blackMen, wm = s.whiteMen;
    if (!s.whiteTurn) {
      bm = (s.blackMen & ~checkers_square_bit(fromSq)) | checkers_square_bit(land);
      wm = s.whiteMen & ~checkers_square_bit(mid);
    } else {
      wm = (s.whiteMen & ~checkers_square_bit(fromSq)) | checkers_square_bit(land);
      bm = s.blackMen & ~checkers_square_bit(mid);
    }
    uint32_t kgCleared = (s.kings & ~checkers_square_bit(fromSq)) & ~checkers_square_bit(mid);
    uint32_t kg = (wasKing || promotes) ? (kgCleared | checkers_square_bit(land)) : kgCleared;
    bool justPromoted = promotes && !wasKing;
    if (!justPromoted && checkers_can_jump_from(bm, wm, kg, s.whiteTurn, land)) {
      return {bm, wm, kg, s.whiteTurn, true, static_cast<uint8_t>(land)};
    }
    return {bm, wm, kg, !s.whiteTurn, false, 0u};
  } else {
    int land = checkers_step_target(dir, fromSq);
    if (land < 0) return s;
    bool promotes = s.whiteTurn
        ? checkers_test_square(CHECKERS_WHITE_PROMOTION_RANK, land)
        : checkers_test_square(CHECKERS_BLACK_PROMOTION_RANK, land);
    uint32_t bm = s.blackMen, wm = s.whiteMen;
    if (!s.whiteTurn) {
      bm = (s.blackMen & ~checkers_square_bit(fromSq)) | checkers_square_bit(land);
    } else {
      wm = (s.whiteMen & ~checkers_square_bit(fromSq)) | checkers_square_bit(land);
    }
    uint32_t kgCleared = s.kings & ~checkers_square_bit(fromSq);
    uint32_t kg = (wasKing || promotes) ? (kgCleared | checkers_square_bit(land)) : kgCleared;
    return {bm, wm, kg, !s.whiteTurn, false, 0u};
  }
}

CHECKERS_HOST_DEVICE CHECKERS_FORCEINLINE bool checkers_valid_state_obligation(uint32_t blackMen, uint32_t whiteMen, uint32_t kings, bool isBlackTurn = true, bool midJump = false) {
  (void)isBlackTurn;
  (void)midJump;
  return (((blackMen & whiteMen) == 0u) && ((((blackMen & (~kings)) & 0xf0000000u) == 0u) && (((whiteMen & (~kings)) & 0x0000000fu) == 0u)));
}

// The same `validStateObligation` AST compiled to an SMT-LIB2 QF_BV
// refutation query (one codegen-emitter emits the CUDA kernel above
// and this SMT obligation together, never the kernel alone):
static const char *const kCheckersIrSmtObligation =
    "(set-logic QF_BV)\n(declare-const blackMen (_ BitVec 32))\n(declare-const whiteMen (_ BitVec 32))\n(declare-const kings (_ BitVec 32))\n(declare-const isBlackTurn Bool)\n(declare-const midJump Bool)\n(define-fun popcount32 ((b (_ BitVec 32))) (_ BitVec 32) (bvadd ((_ zero_extend 31) ((_ extract 0 0) b)) (bvadd ((_ zero_extend 31) ((_ extract 1 1) b)) (bvadd ((_ zero_extend 31) ((_ extract 2 2) b)) (bvadd ((_ zero_extend 31) ((_ extract 3 3) b)) (bvadd ((_ zero_extend 31) ((_ extract 4 4) b)) (bvadd ((_ zero_extend 31) ((_ extract 5 5) b)) (bvadd ((_ zero_extend 31) ((_ extract 6 6) b)) (bvadd ((_ zero_extend 31) ((_ extract 7 7) b)) (bvadd ((_ zero_extend 31) ((_ extract 8 8) b)) (bvadd ((_ zero_extend 31) ((_ extract 9 9) b)) (bvadd ((_ zero_extend 31) ((_ extract 10 10) b)) (bvadd ((_ zero_extend 31) ((_ extract 11 11) b)) (bvadd ((_ zero_extend 31) ((_ extract 12 12) b)) (bvadd ((_ zero_extend 31) ((_ extract 13 13) b)) (bvadd ((_ zero_extend 31) ((_ extract 14 14) b)) (bvadd ((_ zero_extend 31) ((_ extract 15 15) b)) (bvadd ((_ zero_extend 31) ((_ extract 16 16) b)) (bvadd ((_ zero_extend 31) ((_ extract 17 17) b)) (bvadd ((_ zero_extend 31) ((_ extract 18 18) b)) (bvadd ((_ zero_extend 31) ((_ extract 19 19) b)) (bvadd ((_ zero_extend 31) ((_ extract 20 20) b)) (bvadd ((_ zero_extend 31) ((_ extract 21 21) b)) (bvadd ((_ zero_extend 31) ((_ extract 22 22) b)) (bvadd ((_ zero_extend 31) ((_ extract 23 23) b)) (bvadd ((_ zero_extend 31) ((_ extract 24 24) b)) (bvadd ((_ zero_extend 31) ((_ extract 25 25) b)) (bvadd ((_ zero_extend 31) ((_ extract 26 26) b)) (bvadd ((_ zero_extend 31) ((_ extract 27 27) b)) (bvadd ((_ zero_extend 31) ((_ extract 28 28) b)) (bvadd ((_ zero_extend 31) ((_ extract 29 29) b)) (bvadd ((_ zero_extend 31) ((_ extract 30 30) b)) ((_ zero_extend 31) ((_ extract 31 31) b))))))))))))))))))))))))))))))))))\n(define-fun valid_state_obligation () Bool (and (= (bvand blackMen whiteMen) #x00000000) (and (= (bvand (bvand blackMen (bvnot kings)) #xf0000000) #x00000000) (= (bvand (bvand whiteMen (bvnot kings)) #x0000000f) #x00000000))))\n(assert (not valid_state_obligation))\n(check-sat)\n";
