/* Helpers for the functions that round as the console's paired-single code does (PSMTX*,
   PSVEC*). Every fused step is an explicit fma rounded to double and then to single, as
   fmadds and ps_madd round, so nothing depends on the compiler contracting a*b+c. */
#ifndef AURORA_MTX_PS_H
#define AURORA_MTX_PS_H

#include <dolphin/mtx.h>
#include <dolphin/ppc_math.h> /* frsqrte: the console's reciprocal square root estimate */

#include <math.h>
#include <stdint.h>
#include <string.h>

/* a*b + c, a*b - c and c - a*b, each as one fused step. */
#define PS_MADD(a, b, c) ((float)fma((double)(a), (double)(b), (double)(c)))
#define PS_MSUB(a, b, c) ((float)fma((double)(a), (double)(b), -(double)(c)))
#define PS_NMSUB(a, b, c) ((float)-fma((double)(a), (double)(b), -(double)(c)))

/* The multiplier of a single-precision multiply is rounded to 25 bits of mantissa on
   Gekko. Only a double that is not already single precision changes. */
static inline double ps_round_frc(double d) {
  uint64_t u;
  memcpy(&u, &d, 8);
  u = (u & 0xFFFFFFFFF8000000ull) + (u & 0x8000000ull);
  memcpy(&d, &u, 8);
  return d;
}

/* fres: the console's reciprocal estimate. Not modelled yet: this is the reciprocal rounded to
   single precision, as the port's recompiled build also takes it. PSMTXInverse and PSMTXQuat
   use it; with the console's estimate their last bits can differ. */
static inline double ps_fres(double val) {
  return (double)(float)(1.0 / val);
}

/* 1/sqrt(x) as PSVECNormalize and PSVECDistance compute it: frsqrte, then one Newton step. */
static inline float ps_rsqrt(float x) {
#pragma clang fp contract(off)
  const double e = frsqrte((double)x);
  const float e2 = (float)(e * ps_round_frc(e));
  const float h = (float)(e * 0.5);
  const float t = PS_NMSUB(e2, x, 3.0);
  return t * h;
}

/* PSVECNormalize: x*x + z*z is one fused step, y*y is rounded on its own before the sum
   (ps_sum0). No check for a zero vector. */
static inline void ps_vec_normalize(const Vec* src, Vec* unit) {
#pragma clang fp contract(off)
  const float sq = PS_MADD(src->z, src->z, src->x * src->x);
  const float sum = sq + src->y * src->y;
  const float mag = ps_rsqrt(sum);
  unit->x = src->x * mag;
  unit->y = src->y * mag;
  unit->z = src->z * mag;
}

/* PSVECCrossProduct: each component one rounded product and one fused multiply-subtract. */
static inline void ps_vec_cross(const Vec* a, const Vec* b, Vec* axb) {
#pragma clang fp contract(off)
  const float x = PS_MSUB(a->y, b->z, b->y * a->z);
  const float y = PS_MSUB(a->x, b->z, b->x * a->z);
  const float z = PS_MSUB(a->y, b->x, b->y * a->x);
  axb->x = x;
  axb->y = -y;
  axb->z = -z;
}

#endif
