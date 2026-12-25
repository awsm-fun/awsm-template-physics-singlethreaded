// SSE2 → wasm simd128 compatibility header for Box3D on wasm32-unknown-unknown.
//
// Box3D's SIMD math (`src/simd_sse2.h`, `simd.h` and `simd.c`, consumed by the
// contact solver and friends) is written against SSE2. Compiled with `-msimd128
// -DB3_CPU_WASM`, core.h selects that SSE2 path and this header maps the small
// intrinsic surface it actually uses (4-wide float ops, and a few on integers
// for lane masks and indices) onto clang's builtin `wasm_simd128.h`. Every mapped op
// is IEEE-exact, so results are bit-identical to the scalar build (Box3D
// deliberately avoids the one approximate SSE op, `_mm_rsqrt_ps`, for exactly
// this determinism — it is intentionally NOT provided here).
//
// Two argument-order traps, handled below — get these wrong and NaN/-0.0
// edge-case behavior diverges from real SSE:
// - `MINPS(a,b)` is `a < b ? a : b` while wasm `pmin(x,y)` is `y < x ? y : x`,
//   so `_mm_min_ps(a,b)` = `wasm_f32x4_pmin(b,a)` (same swap for max);
// - `ANDNPS(a,b)` is `~a & b` while wasm `andnot(x,y)` is `x & ~y`, so
//   `_mm_andnot_ps(a,b)` = `wasm_v128_andnot(b,a)`.
#pragma once

#include <wasm_simd128.h>

// The real SSE `__m128` is a GCC/clang float vector; using the same shape
// makes brace initializers (`static const b3V32 x = {0,0,0,0}`), the b3128
// union overlay, and `__builtin_shufflevector` all work unchanged.
typedef float __m128 __attribute__((__vector_size__(16), __aligned__(16)));
typedef long long __m128i __attribute__((__vector_size__(16), __aligned__(16)));

// Bit-reinterpret between our float vector and wasm_simd128.h's v128_t.
#define B3DSYS_V128(a) ((v128_t)(a))
#define B3DSYS_M128(a) ((__m128)(a))
#define B3DSYS_M128I(a) ((__m128i)(a))

#define _MM_SHUFFLE(fp3, fp2, fp1, fp0) (((fp3) << 6) | ((fp2) << 4) | ((fp1) << 2) | (fp0))

// ── arithmetic ────────────────────────────────────────────────────────────────

static inline __m128 _mm_add_ps(__m128 a, __m128 b)
{
	return B3DSYS_M128(wasm_f32x4_add(B3DSYS_V128(a), B3DSYS_V128(b)));
}

static inline __m128 _mm_sub_ps(__m128 a, __m128 b)
{
	return B3DSYS_M128(wasm_f32x4_sub(B3DSYS_V128(a), B3DSYS_V128(b)));
}

static inline __m128 _mm_mul_ps(__m128 a, __m128 b)
{
	return B3DSYS_M128(wasm_f32x4_mul(B3DSYS_V128(a), B3DSYS_V128(b)));
}

static inline __m128 _mm_div_ps(__m128 a, __m128 b)
{
	return B3DSYS_M128(wasm_f32x4_div(B3DSYS_V128(a), B3DSYS_V128(b)));
}

static inline __m128 _mm_sqrt_ps(__m128 a)
{
	return B3DSYS_M128(wasm_f32x4_sqrt(B3DSYS_V128(a)));
}

// MINPS(a,b) = a < b ? a : b (NaN/tie → b). wasm pmin(x,y) = y < x ? y : x —
// the argument SWAP below makes the semantics exactly equal. Same for max.
static inline __m128 _mm_min_ps(__m128 a, __m128 b)
{
	return B3DSYS_M128(wasm_f32x4_pmin(B3DSYS_V128(b), B3DSYS_V128(a)));
}

static inline __m128 _mm_max_ps(__m128 a, __m128 b)
{
	return B3DSYS_M128(wasm_f32x4_pmax(B3DSYS_V128(b), B3DSYS_V128(a)));
}

// ── bitwise ───────────────────────────────────────────────────────────────────

static inline __m128 _mm_and_ps(__m128 a, __m128 b)
{
	return B3DSYS_M128(wasm_v128_and(B3DSYS_V128(a), B3DSYS_V128(b)));
}

static inline __m128 _mm_or_ps(__m128 a, __m128 b)
{
	return B3DSYS_M128(wasm_v128_or(B3DSYS_V128(a), B3DSYS_V128(b)));
}

static inline __m128 _mm_xor_ps(__m128 a, __m128 b)
{
	return B3DSYS_M128(wasm_v128_xor(B3DSYS_V128(a), B3DSYS_V128(b)));
}

// ANDNPS(a,b) = ~a & b; wasm andnot(x,y) = x & ~y — hence the swap.
static inline __m128 _mm_andnot_ps(__m128 a, __m128 b)
{
	return B3DSYS_M128(wasm_v128_andnot(B3DSYS_V128(b), B3DSYS_V128(a)));
}

// ── comparisons (all-ones / all-zeros lane masks, same as SSE) ───────────────

static inline __m128 _mm_cmpeq_ps(__m128 a, __m128 b)
{
	return B3DSYS_M128(wasm_f32x4_eq(B3DSYS_V128(a), B3DSYS_V128(b)));
}

static inline __m128 _mm_cmplt_ps(__m128 a, __m128 b)
{
	return B3DSYS_M128(wasm_f32x4_lt(B3DSYS_V128(a), B3DSYS_V128(b)));
}

static inline __m128 _mm_cmple_ps(__m128 a, __m128 b)
{
	return B3DSYS_M128(wasm_f32x4_le(B3DSYS_V128(a), B3DSYS_V128(b)));
}

static inline __m128 _mm_cmpgt_ps(__m128 a, __m128 b)
{
	return B3DSYS_M128(wasm_f32x4_gt(B3DSYS_V128(a), B3DSYS_V128(b)));
}

static inline __m128 _mm_cmpge_ps(__m128 a, __m128 b)
{
	return B3DSYS_M128(wasm_f32x4_ge(B3DSYS_V128(a), B3DSYS_V128(b)));
}

// ── construction / loads / stores ─────────────────────────────────────────────

static inline __m128 _mm_set1_ps(float v)
{
	return B3DSYS_M128(wasm_f32x4_splat(v));
}

#define _mm_set_ps1 _mm_set1_ps

// setr = "reverse" of set = memory order — identical to wasm_f32x4_make.
static inline __m128 _mm_setr_ps(float e0, float e1, float e2, float e3)
{
	return B3DSYS_M128(wasm_f32x4_make(e0, e1, e2, e3));
}

static inline __m128 _mm_setzero_ps(void)
{
	return B3DSYS_M128(wasm_f32x4_const_splat(0.0f));
}

static inline __m128 _mm_loadu_ps(const float* p)
{
	return B3DSYS_M128(wasm_v128_load(p));
}

static inline void _mm_storeu_ps(float* p, __m128 a)
{
	wasm_v128_store(p, B3DSYS_V128(a));
}

// Load one float into lane 0, zero the rest.
static inline __m128 _mm_load_ss(const float* p)
{
	return B3DSYS_M128(wasm_v128_load32_zero(p));
}

// ── integers ──────────────────────────────────────────────────────────────────

static inline __m128 _mm_castsi128_ps(__m128i a)
{
	return (__m128)(a);
}

static inline __m128i _mm_castps_si128(__m128 a)
{
	return (__m128i)(a);
}

static inline __m128i _mm_setzero_si128(void)
{
	return B3DSYS_M128I(wasm_i32x4_const_splat(0));
}

static inline __m128i _mm_set1_epi32(int v)
{
	return B3DSYS_M128I(wasm_i32x4_splat(v));
}

// Memory order, like _mm_setr_ps.
static inline __m128i _mm_setr_epi32(int e0, int e1, int e2, int e3)
{
	return B3DSYS_M128I(wasm_i32x4_make(e0, e1, e2, e3));
}

// set = highest lane first.
static inline __m128i _mm_set_epi32(int e3, int e2, int e1, int e0)
{
	return B3DSYS_M128I(wasm_i32x4_make(e0, e1, e2, e3));
}

static inline __m128i _mm_loadu_si128(const __m128i* p)
{
	return B3DSYS_M128I(wasm_v128_load(p));
}

// Load 8 bytes into the low half, zero the high half. Needs no alignment.
static inline __m128i _mm_loadl_epi64(const __m128i* p)
{
	return B3DSYS_M128I(wasm_v128_load64_zero(p));
}

static inline __m128i _mm_add_epi32(__m128i a, __m128i b)
{
	return B3DSYS_M128I(wasm_i32x4_add(B3DSYS_V128(a), B3DSYS_V128(b)));
}

static inline __m128i _mm_or_si128(__m128i a, __m128i b)
{
	return B3DSYS_M128I(wasm_v128_or(B3DSYS_V128(a), B3DSYS_V128(b)));
}

static inline __m128i _mm_cmpeq_epi32(__m128i a, __m128i b)
{
	return B3DSYS_M128I(wasm_i32x4_eq(B3DSYS_V128(a), B3DSYS_V128(b)));
}

static inline int _mm_cvtsi128_si32(__m128i a)
{
	return wasm_i32x4_extract_lane(B3DSYS_V128(a), 0);
}

// ── lane extraction / movement ────────────────────────────────────────────────

static inline float _mm_cvtss_f32(__m128 a)
{
	return wasm_f32x4_extract_lane(B3DSYS_V128(a), 0);
}

// Sign bit of each lane → 4-bit mask (identical to MOVMSKPS).
static inline int _mm_movemask_ps(__m128 a)
{
	return (int)wasm_i32x4_bitmask(B3DSYS_V128(a));
}

// The shuffle family must stay macros: __builtin_shufflevector requires
// compile-time-constant lane indices (every Box3D call site passes literals).
#define _mm_shuffle_ps(a, b, imm)                                                                                                \
	((__m128)__builtin_shufflevector((__m128)(a), (__m128)(b), ((imm) & 0x3), (((imm) >> 2) & 0x3),                              \
									 ((((imm) >> 4) & 0x3) + 4), ((((imm) >> 6) & 0x3) + 4)))

#define _mm_movelh_ps(a, b) ((__m128)__builtin_shufflevector((__m128)(a), (__m128)(b), 0, 1, 4, 5))

#define _mm_unpacklo_ps(a, b) ((__m128)__builtin_shufflevector((__m128)(a), (__m128)(b), 0, 4, 1, 5))

#define _mm_unpackhi_ps(a, b) ((__m128)__builtin_shufflevector((__m128)(a), (__m128)(b), 2, 6, 3, 7))

// ── misc ──────────────────────────────────────────────────────────────────────

// Spin-wait hint; wasm has no pause instruction.
static inline void _mm_pause(void)
{
}

// A hint to the cache; wasm has none.
#define _MM_HINT_T0 3
#define _mm_prefetch(p, hint) ((void)(p), (void)(hint))
