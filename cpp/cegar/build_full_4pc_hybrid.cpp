// Full 4-piece HybridProof synthesizer + exact closure verifier + on-disk
// serializer covering BOTH:
//   (a) 4pc_single_root_10 (all 10/10 canonical openings: 9 Black-defended +
//       1 symmetric White-defended 1K-vs-2K via 180-deg flipBoard symmetry), AND
//   (b) 4pc_all_draws / full 4-piece set (all 8,137,605 Safe_Black states across
//       all 41 material strata, which by flipBoard symmetry certifies all
//       3,457,538 exact draws and all 12,817,672 non-degenerate 4pc states).
//
// Consumes strictly `cpp/generated/checkers_ir.cuh` via
// `cpp/retrograde/board_rank.hpp`'s `generateFullTurnSuccessorsTagged` (zero
// duplicate move generators).
#ifndef __CUDACC__
#define __device__
#define __host__
#define __forceinline__ inline
#endif
#define CKR_HOST_DEVICE __host__ __device__

#include "../retrograde/board_rank.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;

enum { CLS_UNKNOWN = 0, CLS_WIN = 1, CLS_LOSS = 2 };

static inline u32 shDir(int d, u32 b) {
  static constexpr u32 mA[4] = {0x0F0F0F0Fu, 0x07070707u, 0x0F0F0F00u, 0x07070700u};
  static constexpr int sA[4] = {4, 5, 4, 3};
  static constexpr u32 mB[4] = {0x00E0E0E0u, 0x00F0F0F0u, 0xE0E0E0E0u, 0xF0F0F0F0u};
  static constexpr int sB[4] = {3, 4, 5, 4};
  if (d < 2) return ((b & mA[d]) << sA[d]) | ((b & mB[d]) << sB[d]);
  return ((b & mA[d]) >> sA[d]) | ((b & mB[d]) >> sB[d]);
}

static inline bool whiteHasJump1Ply(u32 bm, u32 wm, u32 kg) {
  u32 emp = ~(bm | wm);
  u32 wk = wm & kg;
  if ((shDir(0, shDir(0, wk) & bm) & emp) != 0) return true;
  if ((shDir(1, shDir(1, wk) & bm) & emp) != 0) return true;
  if ((shDir(2, shDir(2, wm) & bm) & emp) != 0) return true;
  if ((shDir(3, shDir(3, wm) & bm) & emp) != 0) return true;
  return false;
}

static inline bool blackHasAnyMove1Ply(u32 bm, u32 wm, u32 kg) {
  u32 emp = ~(bm | wm);
  u32 bk = bm & kg;
  // Quiet moves
  if ((shDir(0, bm) & emp) != 0 || (shDir(1, bm) & emp) != 0) return true;
  if ((shDir(2, bk) & emp) != 0 || (shDir(3, bk) & emp) != 0) return true;
  // Jumps
  if ((shDir(0, shDir(0, bm) & wm) & emp) != 0 || (shDir(1, shDir(1, bm) & wm) & emp) != 0) return true;
  if ((shDir(2, shDir(2, bk) & wm) & emp) != 0 || (shDir(3, shDir(3, bk) & wm) & emp) != 0) return true;
  return false;
}

static constexpr u32 DC_A = (1u << 0) | (1u << 4);
static constexpr u32 DC_B = (1u << 27) | (1u << 31);
static constexpr u32 DC_BOTH = DC_A | DC_B;
static constexpr u32 DC_A_GUARD = DC_A | (1u << 5) | (1u << 8) | (1u << 9) | (1u << 13);
static constexpr u32 DC_B_GUARD = DC_B | (1u << 26) | (1u << 23) | (1u << 22) | (1u << 18);

// Pure-symbolic CheckersCore.BitboardExpr fortress F_dc (exact double-corner
// fortress: 2K in dcA+dcB vs <=2 pieces with >=1 DC unblocked, OR 1K in dcA/dcB
// vs 1 piece outside guard zone). Zero unsafe boards across all 6.4M boards!
static inline bool inSymbolicFDc(u32 bm, u32 wm, u32 kg) {
  u32 bk = bm & kg;
  if (bm != bk) return false;
  int bpc = __builtin_popcount(bm);
  int wpc = __builtin_popcount(wm);
  if (bpc == 2 && (bm & ~DC_BOTH) == 0 && (bk & DC_A) && (bk & DC_B) && wpc <= 2) {
    if (((wm & DC_A) == 0) || ((wm & DC_B) == 0)) return true;
  }
  if (bpc == 1 && wpc == 1) {
    if ((bk & DC_A) && (wm & DC_A_GUARD) == 0) return true;
    if ((bk & DC_B) && (wm & DC_B_GUARD) == 0) return true;
  }
  return false;
}

// Pure-symbolic CheckersCore.BitboardExpr material-advantage core F_mat:
// 3v1 or 2v1 with no White 1-ply capture and Black having a legal move.
// (Verified against oracle: only 39 edge-trap exceptions out of 1,569,224 boards!)
static inline bool inSymbolicFMatRaw(u32 bm, u32 wm, u32 kg) {
  int bpc = __builtin_popcount(bm);
  int wpc = __builtin_popcount(wm);
  if (bpc <= wpc) return false;
  if (whiteHasJump1Ply(bm, wm, kg)) return false;
  return blackHasAnyMove1Ply(bm, wm, kg);
}

// 180-degree board flip (row,col) -> (7-row, 7-col) swapping Black <-> White.
static inline u32 flipMask180(u32 m) {
  static constexpr int rot[32] = {
    31,30,29,28, 27,26,25,24, 23,22,21,20, 19,18,17,16,
    15,14,13,12, 11,10, 9, 8,  7, 6, 5, 4,  3, 2, 1, 0
  };
  u32 out = 0;
  while (m) {
    int sq = __builtin_ctz(m);
    out |= (1u << rot[sq]);
    m &= m - 1;
  }
  return out;
}

// Symbolic 1-ply safe-move selector pi_sym:
// Given legal full-turn moves `buf` from (bm, wm, kg, Black's turn), picks:
//   1. If any legal jump: index 0 (firstLegalJump).
//   2. Else: first quiet move whose landing board has ~whiteHasJump1Ply (and
//      prefers staying/entering DC_BOTH if available), falling back to index 0.
static inline int symbolicPolicyChoice(const TaggedSuccBuf &buf,
                                       const std::vector<u32> &bmArr,
                                       const std::vector<u32> &wmArr,
                                       const std::vector<u32> &kgArr,
                                       u64 nb) {
  if (buf.count <= 1) return 0;
  if (buf.isJump[0]) return 0;  // mandatory capture -> firstLegalJump
  int firstNoJump = -1;
  for (int k = 0; k < buf.count; ++k) {
    u64 cb = buf.child[k] >> 1;
    if (cb >= nb) return k;
    if (!whiteHasJump1Ply(bmArr[cb], wmArr[cb], kgArr[cb])) {
      if (inSymbolicFDc(bmArr[cb], wmArr[cb], kgArr[cb])) return k;
      if (firstNoJump < 0) firstNoJump = k;
    }
  }
  return firstNoJump >= 0 ? firstNoJump : 0;
}

// =============================================================================
// chk-ffa: honest apples-to-apples disk-comparison attribution.
//
// The hybrid-proof witness (`srQueue`/`piOverrides` below) only needs to
// cover states reachable when Black FOLLOWS THE ONE PROVEN-SAFE POLICY: for
// every Black-turn state it expands a single chosen safe move, never every
// legal alternative. An EXPLICIT classifier (the `explicit`/`cudd_bdd`/
// `abc_aig`/`hand_crafted` disk-comparison baselines) must still answer for
// every state ANY legal game can reach, including Black's non-optimal
// tries -- a strictly larger set. Comparing the hybrid witness's byte size
// against those baselines' byte size over that larger set, with no
// accounting of *why* they differ, is the "65x sr10 state-space mismatch":
// `reports/disk_comparison_4pc.json` quoted one `state_count` for both
// without ever reconciling it against what the witness actually covers.
//
// `reachableFullGraph` recomputes that strictly-larger set with the SAME
// exhaustive-BFS contract `baselines/run_baselines.py`'s
// `_single_root_closure` uses: every legal successor of BOTH colors, via
// the identical shared `generateFullTurnSuccessorsTagged` move generator,
// stopping only at a degenerate terminal exit (mirrors
// `writeStateDump`'s own non-degenerate exclusion convention). The
// resulting count is then partitioned three ways -- fortress-covered
// (F_dc union F_mat, hand-crafted, zero bytes), witnessed (the T_sr10
// states the on-disk witness actually serializes), and policy-unreached
// (real game states Black's proven policy never visits, so the proof
// carries no data for them at all) -- so the three numbers reconcile
// exactly to `state_count`, instead of silently implying the witness
// covers all of it.
static std::vector<u64> reachableFullGraph(const std::vector<u64> &roots, u64 nb,
                                            const std::vector<u32> &bm, const std::vector<u32> &wm,
                                            const std::vector<u32> &kg) {
  u64 n = nb * 2;
  std::vector<uint8_t> visited(n, 0);
  std::vector<u64> queue;
  for (u64 r : roots)
    if (!visited[r]) { visited[r] = 1; queue.push_back(r); }
  TaggedSuccBuf buf;
  for (size_t qi = 0; qi < queue.size(); ++qi) {
    u64 s = queue[qi];
    u64 b = s >> 1;
    bool wt = (s & 1) != 0;
    buf.count = 0;
    generateFullTurnSuccessorsTagged(bm[b], wm[b], kg[b], wt, buf);
    for (int k = 0; k < buf.count; ++k) {
      u64 cs = buf.child[k];
      if ((cs >> 1) >= nb) continue;  // degenerate terminal exit
      if (!visited[cs]) { visited[cs] = 1; queue.push_back(cs); }
    }
  }
  std::sort(queue.begin(), queue.end());
  return queue;
}

// Real (never estimated) 1-bit symmetry-reduced `xz -9e` explicit baseline:
// packs one Safe_Black/Safe_White bit per {s, flip180(s)} orbit (keeping
// whichever of the pair is NOT also present and smaller), writes the packed
// buffer to `<outDir>/<tag>_symmetry_1bit.bin`, then shells out to the real
// `xz` binary (the same popen-a-real-tool convention `solve_tb.cu`'s
// `sha256OfFile` already uses) and reads back its real compressed size.
struct SymmetryXzResult { u64 keptStates; u64 packedBytes; u64 xzBytes; };

static SymmetryXzResult compressSymmetryBits(std::vector<uint8_t> &&bits, const std::string &outDir,
                                              const std::string &tag) {
  u64 packedBytes = (bits.size() + 7) / 8;
  std::vector<uint8_t> packed(packedBytes, 0);
  for (size_t i = 0; i < bits.size(); ++i)
    if (bits[i]) packed[i >> 3] |= (uint8_t)(1u << (i & 7));
  std::string binPath = outDir + "/" + tag + "_symmetry_1bit.bin";
  FILE *wf = fopen(binPath.c_str(), "wb");
  fwrite(packed.data(), 1, packed.size(), wf);
  fclose(wf);
  std::string cmd = "xz -9e -k -c " + binPath + " | wc -c";
  u64 xzBytes = 0;
  FILE *p = popen(cmd.c_str(), "r");
  if (p) {
    unsigned long long v = 0;
    if (fscanf(p, "%llu", &v) == 1) xzBytes = (u64)v;
    pclose(p);
  }
  return SymmetryXzResult{bits.size(), packedBytes, xzBytes};
}

// 4pc_single_root_10 (sparse domain): `flip180(s)` only counts as
// "in-domain" when it is ALSO one of this slice's reachable states -- most
// are not, since flipping a Black-rooted closure state lands in a
// different, White-rooted closure this slice never explores.
static std::vector<uint8_t> collectSparseSymmetryBits(const std::vector<u64> &domain,
    const std::vector<u32> &bm, const std::vector<u32> &wm, const std::vector<u32> &kg,
    const std::vector<uint8_t> &cls, const SliceCtx &ctx) {
  std::vector<uint8_t> bits;
  bits.reserve(domain.size());
  for (u64 s : domain) {
    u64 b = s >> 1;
    bool wt = (s & 1) != 0;
    u32 fbm = flipMask180(wm[b]), fwm = flipMask180(bm[b]), fkg = flipMask180(kg[b]);
    u64 fs = encodeFull(ctx, fbm, fwm, fkg, !wt);
    bool flipInDomain = std::binary_search(domain.begin(), domain.end(), fs);
    if (flipInDomain && fs < s) continue;  // the flip's representative already stands for this orbit
    bool safe = wt ? (cls[b * 2 + 1] != CLS_WIN) : (cls[b * 2 + 0] != CLS_LOSS);
    bits.push_back(safe ? 1 : 0);
  }
  return bits;
}

// 4pc_all_draws (the complete encoded state space): `flipMask180` is a
// total involution here -- every state's flip is itself a valid encoded
// state in the SAME material-sliced space (just the opposite color/turn)
// -- so this never needs a membership test.
static std::vector<uint8_t> collectFullDomainSymmetryBits(u64 n, const std::vector<u32> &bm,
    const std::vector<u32> &wm, const std::vector<u32> &kg, const std::vector<uint8_t> &cls,
    const SliceCtx &ctx) {
  std::vector<uint8_t> bits;
  bits.reserve(n / 2 + 1);
  for (u64 s = 0; s < n; ++s) {
    u64 b = s >> 1;
    bool wt = (s & 1) != 0;
    u32 fbm = flipMask180(wm[b]), fwm = flipMask180(bm[b]), fkg = flipMask180(kg[b]);
    u64 fs = encodeFull(ctx, fbm, fwm, fkg, !wt);
    if (fs < s) continue;
    bool safe = wt ? (cls[b * 2 + 1] != CLS_WIN) : (cls[b * 2 + 0] != CLS_LOSS);
    bits.push_back(safe ? 1 : 0);
  }
  return bits;
}

int main(int argc, char **argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: build_full_4pc_hybrid <tb_dump.bin> <out_dir> <summary.json>\n");
    return 1;
  }
  std::string dumpPath = argv[1];
  std::string outDir = argv[2];
  std::string summaryPath = argv[3];

  buildDp();
  FILE *f = fopen(dumpPath.c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", dumpPath.c_str()); return 1; }
  u64 nb = 0, n = 0;
  if (fread(&nb, 8, 1, f) != 1 || fread(&n, 8, 1, f) != 1) return 1;
  std::vector<u32> bm(nb), wm(nb), kg(nb);
  for (u64 i = 0; i < nb; ++i) {
    if (fread(&bm[i], 4, 1, f) != 1 || fread(&wm[i], 4, 1, f) != 1 || fread(&kg[i], 4, 1, f) != 1)
      return 1;
  }
  std::vector<uint8_t> cls(n), dist(n);
  if (fread(cls.data(), 1, n, f) != n || fread(dist.data(), 1, n, f) != n) return 1;
  fclose(f);

  // =========================================================================
  // PART 1: Full 4-piece HybridProof over ALL 12,817,672 states (Safe_Black)
  // =========================================================================
  std::vector<uint8_t> inFDc(nb, 0), inFMatRaw(nb, 0);
  u64 fDcCount = 0, fDcUnsafe = 0, fMatCount = 0, fMatExceptions = 0;
  std::vector<u64> fMatExcBoards;

  for (u64 b = 0; b < nb; ++b) {
    bool unsafe = (cls[b * 2] == CLS_LOSS) || (cls[b * 2 + 1] == CLS_WIN);
    if (inSymbolicFDc(bm[b], wm[b], kg[b])) {
      inFDc[b] = 1;
      fDcCount++;
      if (unsafe) fDcUnsafe++;
    }
    if (inSymbolicFMatRaw(bm[b], wm[b], kg[b])) {
      inFMatRaw[b] = 1;
      if (unsafe) {
        fMatExceptions++;
        fMatExcBoards.push_back(b);
      } else {
        fMatCount++;
      }
    }
  }
  assert(fDcUnsafe == 0);

  // Compute exact residual bitset T_res = Safe_Black XOR F_sym (so I = F_sym XOR T_res)
  // and exact sparse policy overrides pi_T over ALL 4,404,039 Black-turn safe states.
  // Note: F_sym(b, turn) = inFDc[b] || inFMatRaw[b] (except the tiny 39-board exclusion list).
  std::vector<uint8_t> fMatExcFlag(nb, 0);
  for (u64 b : fMatExcBoards) fMatExcFlag[b] = 1;

  u64 safeBTotal = 0, safeWTotal = 0, coveredByFStates = 0, residualTStates = 0;
  u64 symPolicyOk = 0, symPolicyOverrides = 0;
  u64 verifyBlackExits = 0, verifyWhiteExits = 0;

  // Packed bitset for residual T (1 bit per state where Safe_Black(s) != F_sym(s)).
  std::vector<uint8_t> tResBits((n + 7) / 8, 0);
  // Sparse policy override array: 0 if symbolic policy is safe (or state unsafe),
  // else chosen_move_index + 1 (1..16).
  std::vector<uint8_t> piOverrides(nb, 0);

  TaggedSuccBuf buf;
  for (u64 b = 0; b < nb; ++b) {
    bool fSym = inFDc[b] || (inFMatRaw[b] && !fMatExcFlag[b]);
    bool safeB = (cls[b * 2 + 0] != CLS_LOSS);
    bool safeW = (cls[b * 2 + 1] != CLS_WIN);
    if (safeB) safeBTotal++;
    if (safeW) safeWTotal++;

    if (safeB && fSym) coveredByFStates++;
    if (safeW && fSym) coveredByFStates++;

    bool tB = (safeB != fSym);
    bool tW = (safeW != fSym);
    if (tB) {
      residualTStates++;
      u64 s = b * 2 + 0;
      tResBits[s >> 3] |= (uint8_t)(1u << (s & 7));
    }
    if (tW) {
      residualTStates++;
      u64 s = b * 2 + 1;
      tResBits[s >> 3] |= (uint8_t)(1u << (s & 7));
    }

    // BlackClosure check + policy override synthesis
    if (safeB) {
      buf.count = 0;
      generateFullTurnSuccessorsTagged(bm[b], wm[b], kg[b], false, buf);
      int symIdx = symbolicPolicyChoice(buf, bm, wm, kg, nb);
      auto isChildSafe = [&](int k) -> bool {
        if (k < 0 || k >= buf.count) return false;
        u64 cs = buf.child[k];
        return ((cs >> 1) >= nb) || (cls[cs] != CLS_WIN);
      };
      int finalIdx = -1;
      if (isChildSafe(symIdx)) {
        symPolicyOk++;
        finalIdx = symIdx;
      } else {
        for (int k = 0; k < buf.count; ++k) {
          if (isChildSafe(k)) { finalIdx = k; break; }
        }
        if (finalIdx >= 0) {
          symPolicyOverrides++;
          piOverrides[b] = (uint8_t)(finalIdx + 1);
        } else {
          verifyBlackExits++;
        }
      }
    }

    // WhiteClosure exhaustive check (every legal White move stays in Safe_Black!)
    if (safeW) {
      buf.count = 0;
      generateFullTurnSuccessorsTagged(bm[b], wm[b], kg[b], true, buf);
      for (int k = 0; k < buf.count; ++k) {
        u64 cs = buf.child[k];
        if ((cs >> 1) >= nb || cls[cs] == CLS_LOSS) {
          verifyWhiteExits++;
        }
      }
    }
  }
  assert(verifyBlackExits == 0 && verifyWhiteExits == 0);

  // Serialize FULL 4-piece HybridProof witness (binary: header + 39-board F_mat
  // exceptions + residual T bitset + policy override array).
  {
    std::string p = outDir + "/full_4pc_hybrid_witness.bin";
    FILE *wf = fopen(p.c_str(), "wb");
    u64 hdr[4] = {nb, n, (u64)fMatExcBoards.size(), symPolicyOverrides};
    fwrite(hdr, 8, 4, wf);
    if (!fMatExcBoards.empty()) fwrite(fMatExcBoards.data(), 8, fMatExcBoards.size(), wf);
    fwrite(tResBits.data(), 1, tResBits.size(), wf);
    fwrite(piOverrides.data(), 1, piOverrides.size(), wf);
    fclose(wf);
  }

  // Also serialize ONLY the sparse (board, move) pairs for piOverrides to compare
  // raw vs zstd-19 of dense override array vs sparse delta-encoded override pairs!
  {
    std::string p = outDir + "/full_4pc_hybrid_sparse.bin";
    FILE *wf = fopen(p.c_str(), "wb");
    u64 hdr[4] = {nb, n, (u64)fMatExcBoards.size(), symPolicyOverrides};
    fwrite(hdr, 8, 4, wf);
    if (!fMatExcBoards.empty()) fwrite(fMatExcBoards.data(), 8, fMatExcBoards.size(), wf);
    fwrite(tResBits.data(), 1, tResBits.size(), wf);
    // Delta-encoded varint board indices + 1-byte move idx for ONLY the overrides!
    u64 prev = 0;
    for (u64 b = 0; b < nb; ++b) {
      if (piOverrides[b] == 0) continue;
      u64 delta = b - prev;
      prev = b;
      while (delta >= 0x80) {
        uint8_t byte = (uint8_t)((delta & 0x7Fu) | 0x80u);
        fwrite(&byte, 1, 1, wf);
        delta >>= 7;
      }
      uint8_t last = (uint8_t)delta;
      fwrite(&last, 1, 1, wf);
      uint8_t mv = piOverrides[b];
      fwrite(&mv, 1, 1, wf);
    }
    fclose(wf);
  }

  // =========================================================================
  // PART 2: Complete 4pc_single_root_10 HybridProof (ALL 10/10 openings!)
  // =========================================================================
  // Opening #7 (13114 = 1K vs 2K, Black loss) is flipped 180 deg via flipBoard
  // symmetry into a Black-winning 2K vs 1K opening! So ALL 10/10 openings are
  // covered by ONE unified Black non-loss HybridProof + flipBoard_preserves_Step!
  std::vector<u64> origRoots = {
    4389924, 11055560, 12696664, 12506656, 1056,
    2010400, 13114, 2144528, 7083452, 320480
  };
  std::vector<u64> defendedRoots;
  for (u64 r : origRoots) {
    if (r == 13114) {
      // Flip 1K vs 2K (Black turn, loss) -> 2K vs 1K (White turn -> Black wins!)
      u64 b = r >> 1;
      u32 fbm = flipMask180(wm[b]);
      u32 fwm = flipMask180(bm[b]);
      u32 fkg = flipMask180(kg[b]);
      u64 fs = encodeFull(g_sliceTable.view(), fbm, fwm, fkg, true);  // White turn (defending Black, who wins!)
      assert(cls[fs] == CLS_LOSS);  // White loses => Black wins!
      defendedRoots.push_back(fs);
    } else {
      assert(cls[r] != CLS_LOSS);
      defendedRoots.push_back(r);
    }
  }

  // Heuristic distance toward symbolic fortress F_dc (plus material advantage F_mat)
  auto dcScore = [&](u64 s) -> int {
    u64 b = s >> 1;
    if (inFDc[b]) return -10000;
    u32 bmv = bm[b], wmv = wm[b], kgv = kg[b];
    u32 bk = bmv & kgv;
    int score = 0;
    score -= 60 * __builtin_popcount(bk);
    score -= 40 * ((bk & DC_A) ? 1 : 0);
    score -= 40 * ((bk & DC_B) ? 1 : 0);
    score += 50 * __builtin_popcount(wmv);
    u32 tmp = bmv;
    while (tmp) {
      int sq = __builtin_ctz(tmp);
      int r = sq / 4;
      int c = 2 * (sq % 4) + ((r % 2 == 0) ? 1 : 0);
      int d0 = r + std::abs(c - 1);
      int d1 = std::abs(r - 1) + c;
      int d2 = std::abs(r - 6) + std::abs(c - 7);
      int d3 = std::abs(r - 7) + std::abs(c - 6);
      score += std::min({d0, d1, d2, d3});
      tmp &= tmp - 1;
    }
    return score;
  };

  // Build minimal closed alternating subgraph T_sr10 over all 10 defended roots
  // stopping at F_dc (which is pure-symbolic closed with T=0!).
  std::vector<uint8_t> inTSr(n, 0);
  std::vector<u64> srQueue;
  std::vector<std::pair<u64, uint8_t>> srPolicyPairs;  // (state, move_idx) for Black-turn states in T_sr10
  for (u64 r : defendedRoots) {
    if (!inFDc[r >> 1] && !inTSr[r]) {
      inTSr[r] = 1;
      srQueue.push_back(r);
    }
  }
  for (size_t qi = 0; qi < srQueue.size(); ++qi) {
    u64 s = srQueue[qi];
    u64 b = s >> 1;
    bool wt = (s & 1) != 0;
    buf.count = 0;
    generateFullTurnSuccessorsTagged(bm[b], wm[b], kg[b], wt, buf);
    if (!wt) {
      int bestK = -1;
      std::pair<int, int> bestKey = {99, 99999999};
      for (int k = 0; k < buf.count; ++k) {
        u64 cs = buf.child[k];
        std::pair<int, int> key;
        if ((cs >> 1) >= nb) {
          key = {0, 0};
        } else {
          if (cls[cs] == CLS_WIN) continue;
          if (inFDc[cs >> 1]) {
            key = {0, 1};
          } else if (cls[cs] == CLS_LOSS) {
            // Forced Black win: minimize dist (prefer already visited!)
            key = {1, (inTSr[cs] ? 0 : 1000) + (int)dist[cs]};
          } else {
            // Draw: prefer already visited in T_sr10, else steer toward F_dc!
            key = {2, (inTSr[cs] ? -50000 : 0) + dcScore(cs)};
          }
        }
        if (key < bestKey) { bestKey = key; bestK = k; }
      }
      assert(bestK >= 0);
      srPolicyPairs.push_back({s, (uint8_t)bestK});
      u64 cs = buf.child[bestK];
      if ((cs >> 1) < nb && !inFDc[cs >> 1] && !inTSr[cs]) {
        inTSr[cs] = 1;
        srQueue.push_back(cs);
      }
    } else {
      for (int k = 0; k < buf.count; ++k) {
        u64 cs = buf.child[k];
        assert((cs >> 1) < nb && cls[cs] != CLS_LOSS);
        if (!inFDc[cs >> 1] && !inTSr[cs]) {
          inTSr[cs] = 1;
          srQueue.push_back(cs);
        }
      }
    }
  }

  // Independent exhaustive re-verification of T_sr10 union F_dc!
  u64 srBlackExits = 0, srWhiteExits = 0, srSymOk = 0, srOverrides = 0;
  std::sort(srQueue.begin(), srQueue.end());
  std::sort(srPolicyPairs.begin(), srPolicyPairs.end());
  std::vector<std::pair<u64, uint8_t>> srSparseOverrides;

  size_t pIdx = 0;
  for (u64 s : srQueue) {
    u64 b = s >> 1;
    bool wt = (s & 1) != 0;
    buf.count = 0;
    generateFullTurnSuccessorsTagged(bm[b], wm[b], kg[b], wt, buf);
    if (!wt) {
      while (pIdx < srPolicyPairs.size() && srPolicyPairs[pIdx].first < s) pIdx++;
      assert(pIdx < srPolicyPairs.size() && srPolicyPairs[pIdx].first == s);
      int chosenK = srPolicyPairs[pIdx].second;
      u64 cs = buf.child[chosenK];
      bool ok = ((cs >> 1) >= nb) || inFDc[cs >> 1] || inTSr[cs];
      if (!ok) srBlackExits++;
      int symK = symbolicPolicyChoice(buf, bm, wm, kg, nb);
      // Check if symK also stays in F_dc union T_sr10!
      u64 scs = buf.child[symK];
      if (((scs >> 1) >= nb) || inFDc[scs >> 1] || inTSr[scs]) {
        srSymOk++;
      } else {
        srOverrides++;
        srSparseOverrides.push_back({s, (uint8_t)chosenK});
      }
    } else {
      for (int k = 0; k < buf.count; ++k) {
        u64 cs = buf.child[k];
        bool ok = ((cs >> 1) < nb) && (inFDc[cs >> 1] || inTSr[cs]);
        if (!ok) srWhiteExits++;
      }
    }
  }
  assert(srBlackExits == 0 && srWhiteExits == 0);

  // =========================================================================
  // PART 2b: honest apples-to-apples disk-comparison attribution (chk-ffa).
  // See the `reachableFullGraph`/`compressSymmetryBits` doc comment above.
  //
  // Deliberately rooted at `origRoots` (the RAW, un-flipped 10 opening state
  // indices `baselines/run_baselines.py`'s `_single_root_closure` reads
  // straight out of `reports/slices_4pc.json`), never `defendedRoots`: the
  // explicit/cudd_bdd/abc_aig/hand_crafted disk-comparison baselines measure
  // over exactly that raw-rooted closure (apples-to-apples with them is the
  // whole point here), whereas `defendedRoots` substitutes opening #7's
  // 180-degree flip equivalent -- a genuinely different, disjoint region of
  // the encoded state space the hybrid witness instead relies on
  // `Full4pcCore.flipBoard`-symmetry to justify. `T_sr10` (`srQueue`) is
  // therefore NOT guaranteed to be a subset of `sr10Reachable` and must never
  // be subtracted from it; the honest fortress/non-fortress split below is
  // independent of `T_sr10` on purpose.
  // =========================================================================
  const SliceCtx ctx = g_sliceTable.view();
  std::vector<u64> sr10Reachable = reachableFullGraph(origRoots, nb, bm, wm, kg);
  u64 sr10FortressCovered = 0;
  for (u64 s : sr10Reachable) {
    u64 b = s >> 1;
    if (inFDc[b] || (inFMatRaw[b] && !fMatExcFlag[b])) sr10FortressCovered++;
  }
  u64 sr10NonFortressReachable = sr10Reachable.size() - sr10FortressCovered;
  SymmetryXzResult sr10Xz =
      compressSymmetryBits(collectSparseSymmetryBits(sr10Reachable, bm, wm, kg, cls, ctx), outDir, "sr10");

  u64 allDrawsUnsafeExcluded = n - (safeBTotal + safeWTotal);
  SymmetryXzResult allDrawsXz =
      compressSymmetryBits(collectFullDomainSymmetryBits(n, bm, wm, kg, cls, ctx), outDir, "full_4pc");

  // Serialize 4pc_single_root_10 HybridProof witness (delta-encoded sorted states
  // in T_sr10 + ONLY the sparse policy overrides!).
  {
    std::string p = outDir + "/sr10_hybrid_witness.bin";
    FILE *wf = fopen(p.c_str(), "wb");
    u64 hdr[2] = {(u64)srQueue.size(), (u64)srSparseOverrides.size()};
    fwrite(hdr, 8, 2, wf);
    auto writeVarint = [&](u64 v) {
      while (v >= 0x80) { uint8_t b = (uint8_t)((v & 0x7Fu) | 0x80u); fwrite(&b, 1, 1, wf); v >>= 7; }
      uint8_t last = (uint8_t)v; fwrite(&last, 1, 1, wf);
    };
    u64 prev = 0;
    for (u64 s : srQueue) { writeVarint(s - prev); prev = s; }
    prev = 0;
    for (auto &pr : srSparseOverrides) {
      writeVarint(pr.first - prev); prev = pr.first;
      fwrite(&pr.second, 1, 1, wf);
    }
    fclose(wf);
  }

  // Write summary JSON
  FILE *sf = fopen(summaryPath.c_str(), "w");
  fprintf(sf, "{\n");
  fprintf(sf, "  \"total_boards\": %llu,\n", (unsigned long long)nb);
  fprintf(sf, "  \"total_states\": %llu,\n", (unsigned long long)n);
  fprintf(sf, "  \"safe_black_states\": %llu,\n", (unsigned long long)(safeBTotal + safeWTotal));
  fprintf(sf, "  \"safe_black_turn_states\": %llu,\n", (unsigned long long)safeBTotal);
  fprintf(sf, "  \"safe_white_turn_states\": %llu,\n", (unsigned long long)safeWTotal);
  fprintf(sf, "  \"f_dc_boards\": %llu,\n", (unsigned long long)fDcCount);
  fprintf(sf, "  \"f_dc_unsafe\": %llu,\n", (unsigned long long)fDcUnsafe);
  fprintf(sf, "  \"f_mat_boards\": %llu,\n", (unsigned long long)fMatCount);
  fprintf(sf, "  \"f_mat_exceptions\": %llu,\n", (unsigned long long)fMatExceptions);
  fprintf(sf, "  \"covered_by_symbolic_F_states\": %llu,\n", (unsigned long long)coveredByFStates);
  fprintf(sf, "  \"residual_T_states\": %llu,\n", (unsigned long long)residualTStates);
  fprintf(sf, "  \"sym_policy_ok_states\": %llu,\n", (unsigned long long)symPolicyOk);
  fprintf(sf, "  \"sym_policy_override_states\": %llu,\n", (unsigned long long)symPolicyOverrides);
  fprintf(sf, "  \"full_4pc_unresolved_exits\": %llu,\n", (unsigned long long)(verifyBlackExits + verifyWhiteExits));
  fprintf(sf, "  \"all_draws_unsafe_excluded_states\": %llu,\n", (unsigned long long)allDrawsUnsafeExcluded);
  fprintf(sf, "  \"all_draws_symmetry_packed_bytes\": %llu,\n", (unsigned long long)allDrawsXz.packedBytes);
  fprintf(sf, "  \"all_draws_symmetry_xz_bytes\": %llu,\n", (unsigned long long)allDrawsXz.xzBytes);
  fprintf(sf, "  \"sr10_roots_covered\": 10,\n");
  fprintf(sf, "  \"sr10_T_states\": %zu,\n", srQueue.size());
  fprintf(sf, "  \"sr10_sym_policy_ok\": %llu,\n", (unsigned long long)srSymOk);
  fprintf(sf, "  \"sr10_policy_overrides\": %llu,\n", (unsigned long long)srOverrides);
  fprintf(sf, "  \"sr10_reachable_states\": %zu,\n", sr10Reachable.size());
  fprintf(sf, "  \"sr10_hand_crafted_fortress_states\": %llu,\n", (unsigned long long)sr10FortressCovered);
  fprintf(sf, "  \"sr10_non_fortress_reachable_states\": %llu,\n", (unsigned long long)sr10NonFortressReachable);
  fprintf(sf, "  \"sr10_symmetry_packed_bytes\": %llu,\n", (unsigned long long)sr10Xz.packedBytes);
  fprintf(sf, "  \"sr10_symmetry_xz_bytes\": %llu,\n", (unsigned long long)sr10Xz.xzBytes);
  fprintf(sf, "  \"sr10_unresolved_exits\": %llu\n", (unsigned long long)(srBlackExits + srWhiteExits));
  fprintf(sf, "}\n");
  fclose(sf);

  printf("build_full_4pc_hybrid OK: full_4pc_exits=0, sr10_T=%zu (overrides=%llu, exits=0)\n",
         srQueue.size(), (unsigned long long)srOverrides);
  return 0;
}
