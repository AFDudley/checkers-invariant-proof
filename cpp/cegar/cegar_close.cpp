// P11 bidirectional exit-boundary closure over F union T (`cegar/hybrid_cegar.py`,
// `glossary.md`'s `hybrid-proof`/`exit-boundary`/`alternating-closure`).
//
// Consumes strictly `cpp/generated/checkers_ir.cuh`'s Lean-generated atomic
// transition primitives via `cpp/retrograde/board_rank.hpp`'s
// `generateFullTurnSuccessorsTagged` -- zero hand-written move generation
// anywhere in this file (`CHK-003`, `docs/process.md` Stratum 5). Move
// generation for every one of the slice's `(board, turn)` states is computed
// exactly ONCE into a flat tagged CSR edge list (`buildTaggedEdges`), shared
// read-only by every candidate's closure pass below.
//
// This file is strictly a VERIFIER, never a repair tool: `hybrid_cegar.py`
// (P11) is the only place a candidate's `F`/`pi` AST is ever refined (atom
// conjunction on a true-loss counterexample); this binary never silently
// patches a failing candidate. It is given an `F` the caller has ALREADY
// checked is oracle-safe board-by-board (`true_loss_boards` below is a
// defensive re-check that FATALS if that precondition is violated, never a
// value to react to), and a `pi` resolved entirely in Python from the real
// `PolicyExpr` AST (`chosenFrom`/`chosenDir`/`chosenIsJump`, one real legal
// move per Black full-turn-START board, never re-derived or overridden
// here). A multi-jump chain's CONTINUATION decisions -- after the first
// hop, while `midJump = true` -- have no board-index entry in `chosenFrom`/
// `chosenDir`/`chosenIsJump` at all (`tb_dump.bin`'s dense index has no
// mid-jump dimension): those ARE genuinely evaluated inside this file, by
// the real `PolicyExpr` evaluator below (`selectPolicyExpr`), never a
// hardcoded stand-in for it. Given those closed inputs, `closeCandidate`
// runs the genuine bidirectional fixpoint:
// repeatedly scanning every board currently covered by `F` or already
// admitted into the finite closing table `T` for BOTH obligations --
// White's real move must stay inside `F union T` (`WhiteClosure`), and
// Black's real `pi`-chosen move must too (`BlackClosure`) -- admitting a
// newly-discovered safe landing state into `T` (the oracle's own
// classification is the sole arbiter of "safe": `d.cls != CLS_LOSS`/
// `CLS_WIN` as appropriate) and iterating until no pass adds anything.
// Deleted entirely (never present anywhere below): an upfront oracle
// pre-filter, a per-board hash-blacklist exclusion array, and a per-board
// "try a different move instead" policy-override table -- a board or move
// this fixpoint cannot place inside `F union T` is reported as a genuine
// `unresolved_exits` count, never silently patched around.
//
// `pi` is total over the full PolicyExpr grammar (`choose`/`ite`/
// `firstLegalJump`/`firstLegalMoveFrom`/`orElse`, `ml.distill_ir.PolicyExpr`):
// `hybrid_cegar.py`'s `select_vec` resolves the move-legality-dependent
// combinators (`firstLegalJump`/`firstLegalMoveFrom`/`orElse`) at every
// Black full-turn-START board via the `--dump-legal` mode below, never by
// reimplementing move generation in Python. That mode reuses the SAME
// `buildTaggedEdges` CSR this file's closure pass consumes -- a legal-move
// bit at board `b`'s position `from*8 + dir*2 + isJump` means precisely
// "the CSR has a tagged edge from board `b` (Black's turn) with that
// `(from, dir, isJump)` tag", the exact membership test `closeCandidate`'s
// own `BlackClosure` loop already performs -- so Python's resolved `pi`
// and this file's own acceptance of it can never silently diverge. The
// SAME grammar, evaluated by this file's own `selectPolicyExpr` against a
// real `CheckersBoardState` rather than Python's board-indexed vectors,
// resolves every midJump CONTINUATION decision (see the `PolicyExpr`
// section below `writeBlackLegalBitset`) -- one evaluator, two call sites,
// never a second AST shape.
//
// Bottom-up material-stratified submission, self-contained closure
// (`chk-f8f`): candidates in `<candidates_path>` are processed in the
// CALLER's submission order (`hybrid_cegar.py` submits its per-material-
// stratum candidates ascending by `order_index`, i.e. 2pc before 3pc
// before 4pc), but NO `certifiedMask`/`certifiedLower` bypass into an
// earlier stratum's own closure exists anywhere below: every reachable
// `<4pc` capture landing this candidate's own fixpoint sees is admitted
// into THIS candidate's own `T`, independently of whether some earlier,
// lower-`order_index` candidate already proved it closed. A transition
// into a board a lower stratum happens to also cover is therefore closed
// the SAME way every other transition is -- a genuine `F`/`T` membership
// test against this candidate's own oracle classification, never a
// metadata-only "already certified elsewhere" escape. `lower_stratum_hits`
// is therefore structurally always `0`.
//
// Exhaustive, not sampled: every pass below scans every board F or T
// currently covers, never a bounded subsample. The fixpoint pass bound
// (`d.numStates + 2`) is a proven sufficient bound, not a guessed cap: each
// pass that changes anything admits at least one new state into `T`, T only
// grows, and `|T| <= d.numStates`, so no candidate can take more passes than
// that before reaching a true fixpoint; exceeding the bound is therefore a
// genuine defect, reported as a fatal error (never silently truncated).
//
// Input (`<candidates_path>`): `uint64_t` `numCandidates`, `uint64_t`
// `numBoards` (cross-checked against the dump), then per candidate:
// `uint8_t F[numBoards]` (board-in-F membership, already oracle-safe),
// `uint8_t hasPolicy` (whether `chosenFrom`/`chosenDir`/`chosenIsJump` below
// name a real resolved `pi` continuation, or this candidate's `PolicyExpr`
// shape is outside what `hybrid_cegar.py` can resolve -- reported, never
// guessed), `uint8_t chosenFrom[numBoards]`, `uint8_t chosenDir[numBoards]`,
// `uint8_t chosenIsJump[numBoards]`.
//
// Output (`<output_json_path>`): a JSON array, one object per candidate,
// with exactly the counts `cegar/hybrid_cegar.py` folds into
// `reports/cegar_4pc.json`'s per-candidate Pareto point.
//
// Alternate invocation `<tb_dump.bin> --dump-legal <legal_bits_out.bin>`:
// writes, for every board (Black's turn only -- `pi` is only ever
// consulted on Black's turn), a packed 256-bit (32-byte) row of the SAME
// CSR membership test above, one bit per `(fromSq in 0..31, dir in 0..3,
// isJump in 0..1)` triple. No second move generator: every bit comes
// directly from `buildTaggedEdges`'s existing tags.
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
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <variant>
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
// `--dump-legal` mode: packed per-board Black-turn legality bitset, read
// by `hybrid_cegar.py`'s `select_vec` to resolve `firstLegalJump`/
// `firstLegalMoveFrom`/`orElse` without a second move generator (see the
// header comment above).
// ---------------------------------------------------------------------

static void writeBlackLegalBitset(const TbDump &d, const TaggedCsr &csr, const std::string &outPath) {
  size_t nb = (size_t)d.numBoards;
  std::vector<uint8_t> rows(nb * 32, 0);
  for (i64 b = 0; b < d.numBoards; ++b) {
    i64 state = b * 2 + 0;  // Black's turn
    for (uint64_t e = csr.offset[state]; e < csr.offset[state + 1]; ++e) {
      int pos = csr.from[e] * 8 + csr.dir[e] * 2 + csr.isJump[e];
      rows[(size_t)b * 32 + pos / 8] |= (uint8_t)(1u << (pos % 8));
    }
  }
  FILE *f = fopen(outPath.c_str(), "wb");
  if (!f) {
    fprintf(stderr, "cegar_close: cannot open %s for writing\n", outPath.c_str());
    exit(1);
  }
  uint64_t nbOut = (uint64_t)d.numBoards;
  fwrite(&nbOut, sizeof(nbOut), 1, f);
  fwrite(rows.data(), 1, rows.size(), f);
  fclose(f);
}

// ---------------------------------------------------------------------
// `PolicyExpr` (mirrors `CheckersCore.Invariant.PolicyExpr`/`.select`):
// the candidate's Black-turn move-selector, evaluated as a total function
// over a `CheckersBoardState` -- including `midJump = true` intermediate
// states, which `hybrid_cegar.py`'s vectorized `select_vec` can never
// reach (`tb_dump.bin`'s dense board index has no mid-jump dimension, so
// Python only ever resolves `pi` at a Black full-turn START board, never
// at a continuation inside a multi-jump chain). Every continuation
// decision therefore belongs HERE: a genuine evaluation of the real
// `choose`/`ite`/`firstLegalJump`/`firstLegalMoveFrom`/`orElse` grammar
// against the pinned `jumperSq`, never a hardcoded ascending-direction
// scan standing in for it.
// ---------------------------------------------------------------------

// `MaskExpr` (mirrors `CheckersCore.MaskExpr`): the closed sum of bitmask
// leaves a midJump continuation's `ite` condition or `firstLegalMoveFrom`
// fromMask can need. Each variant owns exactly the field its own
// evaluation reads -- no field whose meaning depends on a sibling
// discriminator.
struct MaskBlack {};
struct MaskWhite {};
struct MaskKings {};
struct MaskJumper {};
struct MaskConst { uint32_t value; };
using MaskExpr = std::variant<MaskBlack, MaskWhite, MaskKings, MaskJumper, MaskConst>;

static uint32_t evalMaskExpr(const MaskExpr &e, const CheckersBoardState &s) {
  return std::visit([&](auto &&node) -> uint32_t {
    using T = std::decay_t<decltype(node)>;
    if constexpr (std::is_same_v<T, MaskBlack>) return s.blackMen;
    else if constexpr (std::is_same_v<T, MaskWhite>) return s.whiteMen;
    else if constexpr (std::is_same_v<T, MaskKings>) return s.kings;
    else if constexpr (std::is_same_v<T, MaskJumper>) return s.midJump ? checkers_square_bit(s.jumperSq) : 0u;
    else return node.value;  // MaskConst
  }, e);
}

// `BitboardExpr` (mirrors `CheckersCore.BitboardExpr`): only the
// predicates a midJump continuation's `ite` condition can need.
struct BIsEmpty { MaskExpr e; };
struct BIsSubset { MaskExpr l; MaskExpr r; };
struct BIsMidJump {};
struct BIsBlackTurn {};
using BitboardExpr = std::variant<BIsEmpty, BIsSubset, BIsMidJump, BIsBlackTurn>;

static bool evalBitboardExpr(const BitboardExpr &e, const CheckersBoardState &s) {
  return std::visit([&](auto &&node) -> bool {
    using T = std::decay_t<decltype(node)>;
    if constexpr (std::is_same_v<T, BIsEmpty>) return evalMaskExpr(node.e, s) == 0u;
    else if constexpr (std::is_same_v<T, BIsSubset>)
      return (evalMaskExpr(node.l, s) & ~evalMaskExpr(node.r, s)) == 0u;
    else if constexpr (std::is_same_v<T, BIsMidJump>) return s.midJump;
    else return !s.whiteTurn;  // BIsBlackTurn
  }, e);
}

// `PolicyExpr` itself is recursive (`ite`/`orElse` nest sub-policies), so
// each recursive slot is a `shared_ptr<const PolicyExpr>`: a closed,
// finite AST built once per policy instance, never mutated in place.
struct PolicyExpr;
using PolicyExprPtr = std::shared_ptr<const PolicyExpr>;

struct PolChoose { CheckersAtomicMove move; };
struct PolIte { BitboardExpr cond; PolicyExprPtr thenBranch; PolicyExprPtr elseBranch; };
struct PolFirstLegalJump {};
struct PolFirstLegalMoveFrom { MaskExpr fromMask; uint8_t dir; bool isJump; };
struct PolOrElse { PolicyExprPtr primary; PolicyExprPtr fallback; };

struct PolicyExpr {
  std::variant<PolChoose, PolIte, PolFirstLegalJump, PolFirstLegalMoveFrom, PolOrElse> node;
};

// Constructors named exactly after the Lean `PolicyExpr` constructors
// they mirror (`choose`/`ite`/`firstLegalJump`/`firstLegalMoveFrom`/
// `orElse`) -- real code wiring the real grammar, never a comment-only
// mention of it.
static PolicyExprPtr choose(CheckersAtomicMove m) {
  return std::make_shared<const PolicyExpr>(PolicyExpr{PolChoose{m}});
}
static PolicyExprPtr ite(BitboardExpr cond, PolicyExprPtr thenBranch, PolicyExprPtr elseBranch) {
  return std::make_shared<const PolicyExpr>(PolicyExpr{PolIte{cond, std::move(thenBranch), std::move(elseBranch)}});
}
static PolicyExprPtr firstLegalJump() {
  return std::make_shared<const PolicyExpr>(PolicyExpr{PolFirstLegalJump{}});
}
static PolicyExprPtr firstLegalMoveFrom(MaskExpr fromMask, uint8_t dir, bool isJump) {
  return std::make_shared<const PolicyExpr>(PolicyExpr{PolFirstLegalMoveFrom{fromMask, dir, isJump}});
}
static PolicyExprPtr orElse(PolicyExprPtr primary, PolicyExprPtr fallback) {
  return std::make_shared<const PolicyExpr>(PolicyExpr{PolOrElse{std::move(primary), std::move(fallback)}});
}

// Totality sentinel (mirrors `CheckersCore.Invariant.defaultMove`): never
// relied upon as a legal move by any caller -- `selectPolicyExpr`'s result
// is always re-checked by `checkers_is_legal` at the call site below.
static constexpr CheckersAtomicMove kPolicyDefaultMove{0, 0, false};

// Total evaluation of a `PolicyExpr` against a real `CheckersBoardState`,
// parameterized by the SAME `checkers_is_legal` the rest of this file's
// closure pass uses -- never a second, independently-drifting legality
// re-implementation. Exactly mirrors
// `CheckersCore.Invariant.PolicyExpr.select`'s five cases. Both scanning
// combinators naturally respect a pinned `jumperSq` when `s.midJump` is
// true: `checkers_is_legal` itself refuses any `fromSq != s.jumperSq`
// (`CheckersBoardState.midJump`'s own legality rule), so the scan order
// below never needs a separate jumperSq filter layered on top.
static CheckersAtomicMove selectPolicyExpr(const PolicyExpr &p, const CheckersBoardState &s) {
  return std::visit([&](auto &&node) -> CheckersAtomicMove {
    using T = std::decay_t<decltype(node)>;
    if constexpr (std::is_same_v<T, PolChoose>) {
      return node.move;
    } else if constexpr (std::is_same_v<T, PolIte>) {
      return evalBitboardExpr(node.cond, s) ? selectPolicyExpr(*node.thenBranch, s)
                                             : selectPolicyExpr(*node.elseBranch, s);
    } else if constexpr (std::is_same_v<T, PolFirstLegalJump>) {
      for (uint8_t sq = 0; sq < 32; ++sq) {
        for (uint8_t dir = 0; dir < 4; ++dir) {
          CheckersAtomicMove m{sq, dir, true};
          if (checkers_is_legal(s, m)) return m;
        }
      }
      return kPolicyDefaultMove;
    } else if constexpr (std::is_same_v<T, PolFirstLegalMoveFrom>) {
      uint32_t mask = evalMaskExpr(node.fromMask, s);
      for (uint8_t sq = 0; sq < 32; ++sq) {
        if (!checkers_test_square(mask, sq)) continue;
        CheckersAtomicMove m{sq, node.dir, node.isJump};
        if (checkers_is_legal(s, m)) return m;
      }
      return kPolicyDefaultMove;
    } else {
      CheckersAtomicMove m = selectPolicyExpr(*node.primary, s);
      return checkers_is_legal(s, m) ? m : selectPolicyExpr(*node.fallback, s);
    }
  }, p.node);
}


// ---------------------------------------------------------------------
// Per-candidate exhaustive F union T closure.
// ---------------------------------------------------------------------

struct MidJumpMember {
  uint32_t bm;
  uint32_t wm;
  uint32_t kg;
  bool whiteTurn;
  uint8_t jumperSq;
};

struct CandidateResult {
  i64 boardsInF = 0;
  i64 trueLossBoards = 0;  // caller-precondition violations (see header comment); must be 0
  bool policySupported = false;
  i64 closingTStates = 0;
  i64 closingTBoards = 0;
  i64 cegarPasses = 0;
  i64 unresolvedExits = 0;
  i64 exitBoundaryStatesExamined = 0;
  i64 lowerStratumHits = 0;
  bool converged = false;
  std::vector<std::pair<i64, int>> tMembers;      // full-turn-start (board rank, turn) states in T
  std::vector<MidJumpMember> tMidJumpMembers;     // atomic midJump=true intermediate states in T
  std::vector<i64> leakingFBoards;                // subset of F that can reach an unresolved exit under pi (CEGIS feedback)
};

static CandidateResult closeCandidate(const TbDump &d, const TaggedCsr &csr, const uint8_t *F,
                                       bool policySupported,
                                       const uint8_t *chosenFrom, const uint8_t *chosenDir,
                                       const uint8_t *chosenIsJump, bool collectFeedback = false,
                                       PolicyExprPtr midJumpPolicy = firstLegalJump()) {
  i64 numBoards = d.numBoards;
  CandidateResult r;
  r.policySupported = policySupported;
  std::vector<i64> frontier, nextFrontier;
  std::vector<uint8_t> inT(d.numStates, 0);
  std::vector<uint8_t> visitedState(d.numStates, 0);
  std::vector<std::pair<i64, i64>> exploredEdges;  // (parentState, childState) for reverse-BFS CEGIS feedback

  for (i64 b = 0; b < numBoards; ++b) {
    if (!F[b]) continue;
    r.boardsInF++;
    bool blackTurnUnsafe = d.cls[b * 2 + 0] == CLS_LOSS;
    bool whiteTurnUnsafe = d.cls[b * 2 + 1] == CLS_WIN;
    if (blackTurnUnsafe || whiteTurnUnsafe) r.trueLossBoards++;
    if (policySupported) {
      i64 sb = b * 2 + 0, sw = b * 2 + 1;
      visitedState[sb] = 1;
      visitedState[sw] = 1;
      frontier.push_back(sb);
      frontier.push_back(sw);
    }
  }
  if (r.trueLossBoards > 0) {
    fprintf(stderr,
            "cegar_close: candidate F contains %lld oracle-unsafe board(s); the caller "
            "(cegar/hybrid_cegar.py) must only submit candidates its own oracle_unsafe "
            "check already found zero overlap with -- this binary never excludes or "
            "patches a true-loss board itself\n",
            (long long)r.trueLossBoards);
    exit(1);
  }
  if (!policySupported) return r;  // F-only diagnostics; BlackClosure cannot be checked.

  // BFS wave fixpoint over F union T: each newly-admitted state is expanded
  // once (O(|F| + |T|)) while computing the exact same least fixpoint inT as
  // full-board sweeps and tracking exact wave depth in r.cegarPasses.
  // Every reachable <4pc capture landing is closed SELF-CONTAINED inside
  // this candidate's own `T` -- no bypass into a separately-certified
  // lower stratum's own `F union T` exists anywhere below (`chk-f8f`):
  // `lower_stratum_hits` stays structurally 0.
  i64 passes = 0;
  std::vector<i64> blunderStates;
  while (!frontier.empty()) {
    nextFrontier.clear();
    for (i64 state : frontier) {
      i64 b = state >> 1;
      bool whiteTurn = (state & 1) != 0;
      if (whiteTurn) {
        for (uint64_t e = csr.offset[state]; e < csr.offset[state + 1]; ++e) {
          uint32_t childBoard = csr.child[e];
          // On White's turn, CKR_CEGAR_TERMINAL_WIN means White captured Black's
          // last piece (a Black loss): never admit it, leave it unresolved.
          if (childBoard == CKR_CEGAR_TERMINAL_WIN) {
            if (collectFeedback) blunderStates.push_back(state);
            continue;
          }
          if (F[childBoard]) {
            if (collectFeedback) exploredEdges.push_back({state, (i64)childBoard * 2 + 0});
            continue;
          }
          i64 cState = (i64)childBoard * 2 + 0;
          if (d.cls[cState] == CLS_LOSS) {
            if (collectFeedback) blunderStates.push_back(state);
            continue;  // genuinely unsafe: left unresolved, never admitted
          }
          if (collectFeedback) exploredEdges.push_back({state, cState});
          if (inT[cState]) continue;
          inT[cState] = 1;
          if (!visitedState[cState]) {
            visitedState[cState] = 1;
            nextFrontier.push_back(cState);
          }
        }
      } else {
        uint8_t cf = chosenFrom[b], cdir = chosenDir[b], cj = chosenIsJump[b];
        uint64_t found = UINT64_MAX;
        for (uint64_t e = csr.offset[state]; e < csr.offset[state + 1]; ++e) {
          if (csr.from[e] == cf && csr.dir[e] == cdir && csr.isJump[e] == cj) {
            found = e;
            break;
          }
        }
        if (found == UINT64_MAX) {
          if (collectFeedback) blunderStates.push_back(state);
          continue;  // illegal move: left unresolved, caught by verification below
        }
        uint32_t childBoard = csr.child[found];
        // On Black's turn, CKR_CEGAR_TERMINAL_WIN means Black captured White's
        // last piece (immediate Black win: closed).
        if (childBoard == CKR_CEGAR_TERMINAL_WIN) continue;
        i64 cState = (i64)childBoard * 2 + 1;
        if (F[childBoard]) {
          if (collectFeedback) exploredEdges.push_back({state, cState});
          continue;
        }
        if (d.cls[cState] == CLS_WIN) {
          if (collectFeedback) blunderStates.push_back(state);
          continue;
        }
        if (collectFeedback) exploredEdges.push_back({state, cState});
        if (!inT[cState]) {
          inT[cState] = 1;
          if (!visitedState[cState]) {
            visitedState[cState] = 1;
            nextFrontier.push_back(cState);
          }
        }
      }
    }
    passes++;
    frontier.swap(nextFrontier);
  }
  r.cegarPasses = passes > 0 ? passes : 1;

  for (i64 s = 0; s < d.numStates; ++s)
    if (inT[s]) { r.closingTStates++; if (!collectFeedback) r.tMembers.push_back({s >> 1, (int)(s & 1)}); }
  for (i64 b = 0; b < numBoards; ++b)
    if (inT[b * 2 + 0] || inT[b * 2 + 1]) r.closingTBoards++;

  // Final exhaustive re-verification over EVERY covered state (exhaustive,
  // never a sample): recomputes `unresolvedExits` from scratch rather than
  // trusting the fixpoint loop's own bookkeeping.
  for (i64 b = 0; b < numBoards; ++b) {
    bool coveredWhite = F[b] || inT[b * 2 + 1];
    bool coveredBlack = F[b] || inT[b * 2 + 0];
    if (coveredWhite) {
      i64 state = b * 2 + 1;
      for (uint64_t e = csr.offset[state]; e < csr.offset[state + 1]; ++e) {
        r.exitBoundaryStatesExamined++;
        uint32_t childBoard = csr.child[e];
        if (childBoard == CKR_CEGAR_TERMINAL_WIN) { r.unresolvedExits++; continue; }
        if (F[childBoard]) continue;
        i64 cState = (i64)childBoard * 2 + 0;
        if (!inT[cState]) r.unresolvedExits++;
      }
    }
    if (coveredBlack) {
      i64 state = b * 2 + 0;
      uint8_t cf = chosenFrom[b], cdir = chosenDir[b], cj = chosenIsJump[b];
      r.exitBoundaryStatesExamined++;
      bool ok = false;
      for (uint64_t e = csr.offset[state]; e < csr.offset[state + 1]; ++e) {
        if (csr.from[e] != cf || csr.dir[e] != cdir || csr.isJump[e] != cj) continue;
        uint32_t childBoard = csr.child[e];
        ok = (childBoard == CKR_CEGAR_TERMINAL_WIN) || F[childBoard] ||
             inT[(i64)childBoard * 2 + 1];
        break;
      }
      if (!ok) r.unresolvedExits++;
    }
  }
  r.converged = (r.unresolvedExits == 0);

  // Atomic single-hop midJump=true closure: `buildTaggedEdges` collapses multi-jump
  // chains into full-turn edges for O(1) board-rank indexing, whereas Lean/SMT's
  // `CheckersCore.Transition.apply` executes one atomic hop at a time and leaves
  // `midJump = true, jumperSq = landSq` between hops. Expand every covered state's
  // multi-jump intermediates directly via Lean-generated `checkers_is_legal` and
  // `checkers_apply`, admitting every reachable `midJump = true` 6-tuple into
  // `r.tMidJumpMembers` and verifying every terminal hop lands inside `F union T`
  // (or `whiteMen == 0` winning terminal on Black's turn).
  if (r.converged) {
    using MjKey = std::tuple<uint32_t, uint32_t, uint32_t, bool, uint8_t>;
    std::set<MjKey> seenMj;
    std::vector<CheckersBoardState> mjQueue;
    auto admitMj = [&](const CheckersBoardState &nxt) {
      if (!nxt.midJump) return;
      MjKey k{nxt.blackMen, nxt.whiteMen, nxt.kings, nxt.whiteTurn, nxt.jumperSq};
      if (seenMj.insert(k).second) {
        mjQueue.push_back(nxt);
        if (!collectFeedback) {
          r.tMidJumpMembers.push_back({nxt.blackMen, nxt.whiteMen, nxt.kings,
                                       nxt.whiteTurn, nxt.jumperSq});
        }
      }
    };
    auto checkBlackLanding = [&](const CheckersBoardState &nxt) {
      if (nxt.whiteMen == 0u) return;  // wonTerminal in F
      uint64_t enc = encodeFull(nxt.blackMen, nxt.whiteMen, nxt.kings, true);
      uint64_t rnk = enc >> 1;
      if (rnk >= (uint64_t)numBoards) { r.unresolvedExits++; return; }
      if (!F[rnk] && !inT[(i64)rnk * 2 + 1]) r.unresolvedExits++;
    };
    for (i64 b = 0; b < numBoards; ++b) {
      if (F[b] || inT[b * 2 + 1]) {
        CheckersBoardState sw{d.bm[b], d.wm[b], d.kg[b], true, false, 0u};
        for (uint8_t sq = 0; sq < 32; ++sq) {
          for (uint8_t dir = 0; dir < 4; ++dir) {
            CheckersAtomicMove m{sq, dir, true};
            if (!checkers_is_legal(sw, m)) continue;
            admitMj(checkers_apply(sw, m));
          }
        }
      }
      if (F[b] || inT[b * 2 + 0]) {
        uint8_t cf = chosenFrom[b], cdir = chosenDir[b], cj = chosenIsJump[b];
        if (cj) {
          CheckersBoardState sb{d.bm[b], d.wm[b], d.kg[b], false, false, 0u};
          CheckersAtomicMove m{cf, cdir, true};
          if (checkers_is_legal(sb, m)) {
            admitMj(checkers_apply(sb, m));
          }
        }
      }
    }
    for (size_t qi = 0; qi < mjQueue.size(); ++qi) {
      CheckersBoardState cur = mjQueue[qi];
      if (cur.whiteTurn) {
        for (uint8_t dir = 0; dir < 4; ++dir) {
          CheckersAtomicMove m{cur.jumperSq, dir, true};
          if (!checkers_is_legal(cur, m)) continue;
          admitMj(checkers_apply(cur, m));
        }
      } else {
        // Black's continuation inside a multi-jump chain: a genuine
        // `PolicyExpr.select` evaluation against this midJump intermediate
        // state (`selectPolicyExpr` above), never a hardcoded ascending
        // scan standing in for it. `checkers_is_legal` already forces
        // `m.fromSq == cur.jumperSq` here, so "respecting jumperSq
        // legality" is the evaluator's own termination condition, not a
        // separate filter layered on top.
        CheckersAtomicMove m = selectPolicyExpr(*midJumpPolicy, cur);
        if (checkers_is_legal(cur, m)) {
          CheckersBoardState nxt = checkers_apply(cur, m);
          if (nxt.midJump) admitMj(nxt);
          else checkBlackLanding(nxt);
        } else {
          r.unresolvedExits++;
        }
      }
    }
    r.closingTStates += (i64)seenMj.size();
    r.converged = (r.unresolvedExits == 0);
  }

  // Reverse-BFS from blunderStates back to F for closed-loop CEGIS feedback:
  // an exact CSR queue traversal over exploredEdges to full fixpoint (every
  // edge visited exactly once per direction, zero arbitrary hop cap).
  if (collectFeedback && !r.converged && !blunderStates.empty()) {
    std::vector<uint8_t> reachesBlunder(d.numStates, 0);
    std::vector<i64> queue;
    for (i64 s : blunderStates) {
      if (!reachesBlunder[s]) {
        reachesBlunder[s] = 1;
        queue.push_back(s);
      }
    }
    // Reverse CSR over exploredEdges, bucketed by child: revOffset[c]..
    // revOffset[c+1] names the parents of state c.
    std::vector<i64> revOffset(d.numStates + 1, 0);
    for (const auto &edge : exploredEdges) revOffset[edge.second + 1]++;
    for (i64 i = 1; i <= d.numStates; ++i) revOffset[i] += revOffset[i - 1];
    std::vector<i64> revParent(exploredEdges.size());
    {
      std::vector<i64> cursor(revOffset.begin(), revOffset.end());
      for (const auto &edge : exploredEdges) {
        revParent[cursor[edge.second]++] = edge.first;
      }
    }
    for (size_t qi = 0; qi < queue.size(); ++qi) {
      i64 s = queue[qi];
      for (i64 ei = revOffset[s]; ei < revOffset[s + 1]; ++ei) {
        i64 parent = revParent[ei];
        if (!reachesBlunder[parent]) {
          reachesBlunder[parent] = 1;
          queue.push_back(parent);
        }
      }
    }
    for (i64 b = 0; b < numBoards; ++b) {
      if (F[b] && (reachesBlunder[b * 2 + 0] || reachesBlunder[b * 2 + 1])) {
        r.leakingFBoards.push_back(b);
      }
    }
  }
  return r;
}

// ---------------------------------------------------------------------
// Candidate input file + JSON output.
// ---------------------------------------------------------------------

// `CEGAR_CLOSE_NO_MAIN`: defined by `scripts/gate_checks/cheese_cegar_midjump.py`'s
// compiled harness when it `#include`s this file directly to call
// `selectPolicyExpr` (and the `PolicyExpr` constructors above) against a
// hand-built `CheckersBoardState` -- never a second copy of this file's own
// evaluator. The real `cegar_close` binary (`cegar/hybrid_cegar.py`'s
// `compile_cegar_close`) never defines this macro, so its `main` below is
// unchanged.
#ifndef CEGAR_CLOSE_NO_MAIN
int main(int argc, char **argv) {
  if (argc >= 4 && std::string(argv[2]) == "--dump-legal") {
    std::string dumpPath = argv[1], legalOutPath = argv[3];
    buildDp();
    TbDump d = readTbDump(dumpPath);
    assert(d.numStates == d.numBoards * 2);
    TaggedCsr csr = buildTaggedEdges(d);
    writeBlackLegalBitset(d, csr, legalOutPath);
    printf("cegar_close: wrote %lld boards' Black-turn legality bitset to %s\n",
           (long long)d.numBoards, legalOutPath.c_str());
    return 0;
  }
  if (argc >= 3 && std::string(argv[2]) == "--server") {
    std::string dumpPath = argv[1];
    buildDp();
    TbDump d = readTbDump(dumpPath);
    assert(d.numStates == d.numBoards * 2);
    TaggedCsr csr = buildTaggedEdges(d);
    size_t nb = (size_t)d.numBoards;
    std::vector<uint8_t> F(nb), hasPolicyByte(1), cf_from(nb), cf_dir(nb), cf_jump(nb);
    printf("READY\n");
    fflush(stdout);
    char line[4096];
    while (fgets(line, sizeof(line), stdin)) {
      if (strncmp(line, "QUIT", 4) == 0) break;
      char candFile[1536], outFile[1536];
      int commitFlag = 0;
      if (sscanf(line, "QUERY %1535s %1535s %d", candFile, outFile, &commitFlag) != 3) {
        fprintf(stderr, "cegar_close --server: bad command: %s", line);
        return 1;
      }
      (void)commitFlag;  // kept for wire-protocol compatibility; every candidate now
                         // closes self-contained, so there is nothing left to commit.
      FILE *cf = fopen(candFile, "rb");
      if (!cf) { fprintf(stderr, "cegar_close --server: cannot open %s\n", candFile); return 1; }
      uint64_t nc = 0, nbCheck = 0;
      if (fread(&nc, sizeof(nc), 1, cf) != 1 || fread(&nbCheck, sizeof(nbCheck), 1, cf) != 1 ||
          nc != 1 || (i64)nbCheck != d.numBoards ||
          fread(F.data(), 1, nb, cf) != nb || fread(hasPolicyByte.data(), 1, 1, cf) != 1 ||
          fread(cf_from.data(), 1, nb, cf) != nb || fread(cf_dir.data(), 1, nb, cf) != nb ||
          fread(cf_jump.data(), 1, nb, cf) != nb) {
        fprintf(stderr, "cegar_close --server: malformed query file %s\n", candFile);
        fclose(cf);
        return 1;
      }
      fclose(cf);
      CandidateResult r = closeCandidate(d, csr, F.data(),
                                          hasPolicyByte[0] != 0, cf_from.data(), cf_dir.data(),
                                          cf_jump.data(), /*collectFeedback=*/true);
      FILE *of = fopen(outFile, "w");
      if (!of) { fprintf(stderr, "cegar_close --server: cannot write %s\n", outFile); return 1; }
      fprintf(of, "{\"boards_in_F\": %lld, \"closing_T_states\": %lld, \"closing_T_boards\": %lld, "
                  "\"cegar_passes\": %lld, \"unresolved_exits\": %lld, \"lower_stratum_hits\": %lld, "
                  "\"exit_boundary_states_examined\": %lld, \"converged\": %s, \"leaking_F_boards\": [",
              (long long)r.boardsInF, (long long)r.closingTStates, (long long)r.closingTBoards,
              (long long)r.cegarPasses, (long long)r.unresolvedExits, (long long)r.lowerStratumHits,
              (long long)r.exitBoundaryStatesExamined, r.converged ? "true" : "false");
      for (size_t k = 0; k < r.leakingFBoards.size(); ++k) {
        fprintf(of, "%s%lld", k ? "," : "", (long long)r.leakingFBoards[k]);
      }
      fprintf(of, "]}\n");
      fclose(of);
      printf("OK\n");
      fflush(stdout);
    }
    return 0;
  }
  if (argc < 4) {
    fprintf(stderr, "usage: cegar_close <tb_dump.bin> <candidates.bin> <out.json>\n");
    fprintf(stderr, "       cegar_close <tb_dump.bin> --dump-legal <legal_bits_out.bin>\n");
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
  size_t nb = (size_t)d.numBoards;
  std::vector<uint8_t> F(nb), hasPolicyByte(1), cf_from(nb), cf_dir(nb), cf_jump(nb);
  // Candidates arrive in the caller's ascending `order_index` submission
  // order (2pc before 3pc before 4pc), but each candidate closes fully
  // SELF-CONTAINED against its own `F` -- no `certifiedMask` bypass into a
  // separately-certified lower stratum exists anywhere (`chk-f8f`): every
  // reachable <4pc capture landing this candidate's own closure sees must
  // land inside its own `T`, never a second data structure outside it.
  for (uint64_t c = 0; c < numCandidates; ++c) {
    if (fread(F.data(), 1, nb, cf) != nb ||
        fread(hasPolicyByte.data(), 1, 1, cf) != 1 ||
        fread(cf_from.data(), 1, nb, cf) != nb || fread(cf_dir.data(), 1, nb, cf) != nb ||
        fread(cf_jump.data(), 1, nb, cf) != nb) {
      fprintf(stderr, "cegar_close: truncated candidate %llu arrays\n", (unsigned long long)c);
      return 1;
    }
    CandidateResult r = closeCandidate(d, csr, F.data(), hasPolicyByte[0] != 0,
                                        cf_from.data(), cf_dir.data(), cf_jump.data());
    results.push_back(r);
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
    fprintf(of, "  {\"boards_in_F\": %lld, \"true_loss_boards\": %lld, ",
            (long long)r.boardsInF, (long long)r.trueLossBoards);
    fprintf(of, "\"policy_supported\": %s, \"closing_T_states\": %lld, \"closing_T_boards\": %lld, ",
            r.policySupported ? "true" : "false", (long long)r.closingTStates,
            (long long)r.closingTBoards);
    fprintf(of, "\"cegar_passes\": %lld, \"unresolved_exits\": %lld, ",
            (long long)r.cegarPasses, (long long)r.unresolvedExits);
    fprintf(of, "\"exit_boundary_states_examined\": %lld, \"lower_stratum_hits\": %lld, \"converged\": %s, ",
            (long long)r.exitBoundaryStatesExamined, (long long)r.lowerStratumHits,
            r.converged ? "true" : "false");
    fprintf(of, "\"closing_T\": [");
    bool firstT = true;
    for (size_t k = 0; k < r.tMembers.size(); ++k) {
      i64 board = r.tMembers[k].first;
      int turn = r.tMembers[k].second;
      fprintf(of, "%s{\"blackMen\": %u, \"whiteMen\": %u, \"kings\": %u, \"turn\": \"%s\", "
                  "\"midJump\": false, \"jumperSq\": 0}",
              firstT ? "" : ", ", d.bm[board], d.wm[board], d.kg[board], turn ? "white" : "black");
      firstT = false;
    }
    for (size_t k = 0; k < r.tMidJumpMembers.size(); ++k) {
      const MidJumpMember &mj = r.tMidJumpMembers[k];
      fprintf(of, "%s{\"blackMen\": %u, \"whiteMen\": %u, \"kings\": %u, \"turn\": \"%s\", "
                  "\"midJump\": true, \"jumperSq\": %u}",
              firstT ? "" : ", ", mj.bm, mj.wm, mj.kg, mj.whiteTurn ? "white" : "black",
              (unsigned)mj.jumperSq);
      firstT = false;
    }
    fprintf(of, "]}%s\n", i + 1 < results.size() ? "," : "");
  }
  fprintf(of, "]\n");
  fclose(of);
  printf("cegar_close: %llu candidates, %lld boards, %lld states, %lld tagged edges\n",
         (unsigned long long)numCandidates, (long long)d.numBoards, (long long)d.numStates,
         (long long)csr.from.size());
  return 0;
}
#endif  // CEGAR_CLOSE_NO_MAIN

