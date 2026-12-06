// GENERATED FILE -- do not hand-edit.
// Produced deterministically by `lean/CheckersCore/Codegen.lean`'s
// `regenerate` from `CheckersCore.State`/`Transition`/`Invariant`.
// `scripts/gate.sh`'s `ir_hash_lock` check pins the committed SHA-256
// (`checkers_ir.sha256`) against this exact byte sequence.
#pragma once
#include <cstdint>

#define CHECKERS_BLACK_PROMOTION_RANK 0xf0000000u
#define CHECKERS_WHITE_PROMOTION_RANK 0x0000000fu
#define CHECKERS_EVEN_ROW_MASK 0x0f0f0f0fu
#define CHECKERS_ODD_ROW_MASK 0xf0f0f0f0u
#define CHECKERS_COL0_MASK 0x11111111u
#define CHECKERS_COL3_MASK 0x88888888u

__device__ __forceinline__ bool checkers_valid_state_obligation(uint32_t blackMen, uint32_t whiteMen, uint32_t kings) {
  return (((blackMen & whiteMen) == 0u) && ((((blackMen & (~kings)) & 0xf0000000u) == 0u) && (((whiteMen & (~kings)) & 0x0000000fu) == 0u)));
}

// The same `validStateObligation` AST compiled to an SMT-LIB2 QF_BV
// refutation query (one codegen-emitter emits the CUDA kernel above
// and this SMT obligation together, never the kernel alone):
static const char *const kCheckersIrSmtObligation =
    "(set-logic QF_BV)\n(declare-const blackMen (_ BitVec 32))\n(declare-const whiteMen (_ BitVec 32))\n(declare-const kings (_ BitVec 32))\n(define-fun popcount32 ((b (_ BitVec 32))) (_ BitVec 32) (bvadd ((_ zero_extend 31) ((_ extract 0 0) b)) (bvadd ((_ zero_extend 31) ((_ extract 1 1) b)) (bvadd ((_ zero_extend 31) ((_ extract 2 2) b)) (bvadd ((_ zero_extend 31) ((_ extract 3 3) b)) (bvadd ((_ zero_extend 31) ((_ extract 4 4) b)) (bvadd ((_ zero_extend 31) ((_ extract 5 5) b)) (bvadd ((_ zero_extend 31) ((_ extract 6 6) b)) (bvadd ((_ zero_extend 31) ((_ extract 7 7) b)) (bvadd ((_ zero_extend 31) ((_ extract 8 8) b)) (bvadd ((_ zero_extend 31) ((_ extract 9 9) b)) (bvadd ((_ zero_extend 31) ((_ extract 10 10) b)) (bvadd ((_ zero_extend 31) ((_ extract 11 11) b)) (bvadd ((_ zero_extend 31) ((_ extract 12 12) b)) (bvadd ((_ zero_extend 31) ((_ extract 13 13) b)) (bvadd ((_ zero_extend 31) ((_ extract 14 14) b)) (bvadd ((_ zero_extend 31) ((_ extract 15 15) b)) (bvadd ((_ zero_extend 31) ((_ extract 16 16) b)) (bvadd ((_ zero_extend 31) ((_ extract 17 17) b)) (bvadd ((_ zero_extend 31) ((_ extract 18 18) b)) (bvadd ((_ zero_extend 31) ((_ extract 19 19) b)) (bvadd ((_ zero_extend 31) ((_ extract 20 20) b)) (bvadd ((_ zero_extend 31) ((_ extract 21 21) b)) (bvadd ((_ zero_extend 31) ((_ extract 22 22) b)) (bvadd ((_ zero_extend 31) ((_ extract 23 23) b)) (bvadd ((_ zero_extend 31) ((_ extract 24 24) b)) (bvadd ((_ zero_extend 31) ((_ extract 25 25) b)) (bvadd ((_ zero_extend 31) ((_ extract 26 26) b)) (bvadd ((_ zero_extend 31) ((_ extract 27 27) b)) (bvadd ((_ zero_extend 31) ((_ extract 28 28) b)) (bvadd ((_ zero_extend 31) ((_ extract 29 29) b)) (bvadd ((_ zero_extend 31) ((_ extract 30 30) b)) ((_ zero_extend 31) ((_ extract 31 31) b))))))))))))))))))))))))))))))))))\n(define-fun valid_state_obligation () Bool (and (= (bvand blackMen whiteMen) #x00000000) (and (= (bvand (bvand blackMen (bvnot kings)) #xf0000000) #x00000000) (= (bvand (bvand whiteMen (bvnot kings)) #x0000000f) #x00000000))))\n(assert (not valid_state_obligation))\n(check-sat)\n";
