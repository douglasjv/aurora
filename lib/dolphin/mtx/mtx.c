#include <dolphin/mtx.h>
#include "mtx_ps.h"

#include <assert.h>
#include <math.h>

void C_MTXIdentity(Mtx m) {
  assert(m && "MtxIdentity():  NULL Mtx 'm' ");
  m[0][0] = 1;
  m[0][1] = 0;
  m[0][2] = 0;
  m[0][3] = 0;
  m[1][0] = 0;
  m[1][1] = 1;
  m[1][2] = 0;
  m[1][3] = 0;
  m[2][0] = 0;
  m[2][1] = 0;
  m[2][2] = 1;
  m[2][3] = 0;
}

void C_MTXCopy(const Mtx src, Mtx dst) {
  assert(src && "MTXCopy():  NULL MtxPtr 'src' ");
  assert(dst && "MTXCopy():  NULL MtxPtr 'dst' ");
  if (src != dst) {
    dst[0][0] = src[0][0];
    dst[0][1] = src[0][1];
    dst[0][2] = src[0][2];
    dst[0][3] = src[0][3];
    dst[1][0] = src[1][0];
    dst[1][1] = src[1][1];
    dst[1][2] = src[1][2];
    dst[1][3] = src[1][3];
    dst[2][0] = src[2][0];
    dst[2][1] = src[2][1];
    dst[2][2] = src[2][2];
    dst[2][3] = src[2][3];
  }
}

void C_MTXConcat(const Mtx a, const Mtx b, Mtx ab) {
#pragma clang fp contract(off)
  Mtx mTmp;
  MtxPtr m;

  assert(a && "MTXConcat():  NULL MtxPtr 'a'  ");
  assert(b && "MTXConcat():  NULL MtxPtr 'b'  ");
  assert(ab && "MTXConcat():  NULL MtxPtr 'ab' ");

  if (ab == a || ab == b) {
    m = mTmp;
  } else {
    m = ab;
  }

  /* The console's PSMTXConcat shape. Per element: a[i][0]*b[0][j]
     rounded, then b[1][j]*a[i][1] and b[2][j]*a[i][2] fused in, then a[i][3]*1 (column 3)
     or a[i][3]*0 (column 2) fused in; each fused step rounded to double, then to single. */
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 4; j++) {
      float t = a[i][0] * b[0][j];
      t = PS_MADD(b[1][j], a[i][1], t);
      t = PS_MADD(b[2][j], a[i][2], t);
      if (j >= 2) t = PS_MADD(j == 3 ? 1.0f : 0.0f, a[i][3], t);
      m[i][j] = t;
    }
  }

  if (m == mTmp) {
    C_MTXCopy(mTmp, ab);
  }
}

void C_MTXConcatArray(const Mtx a, const Mtx* srcBase, Mtx* dstBase, u32 count) {
  u32 i;

  assert(a != 0 && "MTXConcatArray(): NULL MtxPtr 'a' ");
  assert(srcBase != 0 && "MTXConcatArray(): NULL MtxPtr 'srcBase' ");
  assert(dstBase != 0 && "MTXConcatArray(): NULL MtxPtr 'dstBase' ");
  assert(count > 1 && "MTXConcatArray(): count must be greater than 1.");

  for (i = 0; i < count; i++) {
    C_MTXConcat(a, *srcBase, *dstBase);
    srcBase++;
    dstBase++;
  }
}

void C_MTXTranspose(const Mtx src, Mtx xPose) {
  Mtx mTmp;
  MtxPtr m;

  assert(src && "MTXTranspose():  NULL MtxPtr 'src' ");
  assert(xPose && "MTXTranspose():  NULL MtxPtr 'xPose' ");

  if (src == xPose) {
    m = mTmp;
  } else {
    m = xPose;
  }

  m[0][0] = src[0][0];
  m[0][1] = src[1][0];
  m[0][2] = src[2][0];
  m[0][3] = 0;
  m[1][0] = src[0][1];
  m[1][1] = src[1][1];
  m[1][2] = src[2][1];
  m[1][3] = 0;
  m[2][0] = src[0][2];
  m[2][1] = src[1][2];
  m[2][2] = src[2][2];
  m[2][3] = 0;
  if (m == mTmp) {
    C_MTXCopy(mTmp, xPose);
  }
}

u32 C_MTXInverse(const Mtx src, Mtx inv) {
#pragma clang fp contract(off)
  Mtx mTmp;
  MtxPtr m;

  assert(src && "MTXInverse():  NULL MtxPtr 'src' ");
  assert(inv && "MTXInverse():  NULL MtxPtr 'inv' ");

  if (src == inv) {
    m = mTmp;
  } else {
    m = inv;
  }
  /* The console's PSMTXInverse shape (cofactors as one rounded product and
     one fused multiply-subtract, the determinant fused along the first column, then the
     console's reciprocal estimate (fres) and one Newton step). */
  {
    float c00 = PS_MSUB(src[1][1], src[2][2], src[2][1] * src[1][2]);
    float c01 = PS_MSUB(src[2][1], src[0][2], src[0][1] * src[2][2]);
    float c02 = PS_MSUB(src[0][1], src[1][2], src[1][1] * src[0][2]);
    float c10 = PS_MSUB(src[1][2], src[2][0], src[2][2] * src[1][0]);
    float c11 = PS_MSUB(src[2][2], src[0][0], src[0][2] * src[2][0]);
    float c12 = PS_MSUB(src[0][2], src[1][0], src[1][2] * src[0][0]);
    float c20 = PS_MSUB(src[1][0], src[2][1], src[1][1] * src[2][0]);
    float c21 = PS_MSUB(src[0][1], src[2][0], src[0][0] * src[2][1]);
    float c22 = PS_MSUB(src[0][0], src[1][1], src[0][1] * src[1][0]);
    float d = PS_MADD(src[2][0], c02, PS_MADD(src[1][0], c01, src[0][0] * c00));
    float r, inv2;
    if (d == 0.0f) {
      return 0;
    }
    r = (float)ps_fres((double)d);
    inv2 = PS_NMSUB(d, r * r, r + r);
    c00 *= inv2; c01 *= inv2; c02 *= inv2;
    c10 *= inv2; c11 *= inv2; c12 *= inv2;
    c20 *= inv2; c21 *= inv2; c22 *= inv2;
    m[0][0] = c00; m[0][1] = c01; m[0][2] = c02;
    m[1][0] = c10; m[1][1] = c11; m[1][2] = c12;
    m[2][0] = c20; m[2][1] = c21; m[2][2] = c22;
    m[0][3] = -PS_MADD(c02, src[2][3], PS_MADD(c01, src[1][3], c00 * src[0][3]));
    m[1][3] = -PS_MADD(c12, src[2][3], PS_MADD(c11, src[1][3], c10 * src[0][3]));
    m[2][3] = -PS_MADD(c22, src[2][3], PS_MADD(c21, src[1][3], c20 * src[0][3]));
  }

  if (m == mTmp) {
    C_MTXCopy(mTmp, inv);
  }
  return 1;
}

u32 C_MTXInvXpose(const Mtx src, Mtx invX) {
  Mtx mTmp;
  MtxPtr m;
  f32 det;

  assert(src && "MTXInvXpose(): NULL MtxPtr 'src' ");
  assert(invX && "MTXInvXpose(): NULL MtxPtr 'invX' ");

  if (src == invX) {
    m = mTmp;
  } else {
    m = invX;
  }
  det = ((((src[2][1] * (src[0][2] * src[1][0]))
        + ((src[2][2] * (src[0][0] * src[1][1]))
        +  (src[2][0] * (src[0][1] * src[1][2]))))
        -  (src[0][2] * (src[2][0] * src[1][1])))
        -  (src[2][2] * (src[1][0] * src[0][1])))
        -  (src[1][2] * (src[0][0] * src[2][1]));
  if (0 == det) {
    return 0;
  }
  det = 1 / det;
  m[0][0] = (det * +((src[1][1] * src[2][2]) - (src[2][1] * src[1][2])));
  m[0][1] = (det * -((src[1][0] * src[2][2]) - (src[2][0] * src[1][2])));
  m[0][2] = (det * +((src[1][0] * src[2][1]) - (src[2][0] * src[1][1])));

  m[1][0] = (det * -((src[0][1] * src[2][2]) - (src[2][1] * src[0][2])));
  m[1][1] = (det * +((src[0][0] * src[2][2]) - (src[2][0] * src[0][2])));
  m[1][2] = (det * -((src[0][0] * src[2][1]) - (src[2][0] * src[0][1])));

  m[2][0] = (det * +((src[0][1] * src[1][2]) - (src[1][1] * src[0][2])));
  m[2][1] = (det * -((src[0][0] * src[1][2]) - (src[1][0] * src[0][2])));
  m[2][2] = (det * +((src[0][0] * src[1][1]) - (src[1][0] * src[0][1])));

  m[0][3] = 0;
  m[1][3] = 0;
  m[2][3] = 0;

  if (m == mTmp) {
    C_MTXCopy(mTmp, invX);
  }
  return 1;
}

void C_MTXTrans(Mtx m, f32 xT, f32 yT, f32 zT) {
  assert(m && "MTXTrans():  NULL MtxPtr 'm' ");
  m[0][0] = 1;
  m[0][1] = 0;
  m[0][2] = 0;
  m[0][3] = xT;
  m[1][0] = 0;
  m[1][1] = 1;
  m[1][2] = 0;
  m[1][3] = yT;
  m[2][0] = 0;
  m[2][1] = 0;
  m[2][2] = 1;
  m[2][3] = zT;
}

void C_MTXFrustum(Mtx44 m, f32 t, f32 b, f32 l, f32 r, f32 n, f32 f) {
  f32 tmp;

  assert(m && "MTXFrustum():  NULL Mtx44Ptr 'm' ");
  assert(t != b && "MTXFrustum():  't' and 'b' clipping planes are equal ");
  assert(l != r && "MTXFrustum():  'l' and 'r' clipping planes are equal ");
  assert(n != f && "MTXFrustum():  'n' and 'f' clipping planes are equal ");
  tmp = 1 / (r - l);
  m[0][0] = (2 * n * tmp);
  m[0][1] = 0;
  m[0][2] = (tmp * (r + l));
  m[0][3] = 0;
  tmp = 1 / (t - b);
  m[1][0] = 0;
  m[1][1] = (2 * n * tmp);
  m[1][2] = (tmp * (t + b));
  m[1][3] = 0;
  m[2][0] = 0;
  m[2][1] = 0;
  tmp = 1 / (f - n);
  m[2][2] = (-n * tmp);
  m[2][3] = (tmp * -(f * n));
  m[3][0] = 0;
  m[3][1] = 0;
  m[3][2] = -1;
  m[3][3] = 0;
}

void C_MTXOrtho(Mtx44 m, f32 t, f32 b, f32 l, f32 r, f32 n, f32 f) {
  f32 tmp;

  assert(m && "MTXOrtho():  NULL Mtx44Ptr 'm' ");
  assert(t != b && "MTXOrtho():  't' and 'b' clipping planes are equal ");
  assert(l != r && "MTXOrtho():  'l' and 'r' clipping planes are equal ");
  assert(n != f && "MTXOrtho():  'n' and 'f' clipping planes are equal ");
  tmp = 1 / (r - l);
  m[0][0] = 2 * tmp;
  m[0][1] = 0;
  m[0][2] = 0;
  m[0][3] = (tmp * -(r + l));
  tmp = 1 / (t - b);
  m[1][0] = 0;
  m[1][1] = 2 * tmp;
  m[1][2] = 0;
  m[1][3] = (tmp * -(t + b));
  m[2][0] = 0;
  m[2][1] = 0;
  tmp = 1 / (f - n);
  m[2][2] = (-1 * tmp);
  m[2][3] = (-f * tmp);
  m[3][0] = 0;
  m[3][1] = 0;
  m[3][2] = 0;
  m[3][3] = 1;
}

void C_MTXQuat(Mtx m, const Quaternion* q) {
#pragma clang fp contract(off)
  f32 xx, yy, zz, zx, zy, xy, norm, r, s, yw, xw, zw, xyp, xym, xzp, yzp, xzm, yzm;

  assert(m && "MTXQuat():  NULL MtxPtr 'm' ");
  assert(q && "MTXQuat():  NULL QuaternionPtr 'q' ");
  assert(q->x || q->y || q->z || q->w && "MTXQuat():  zero-value quaternion ");

  /* The console's PSMTXQuat: s = 2/|q|^2 from the reciprocal estimate (fres) and one Newton
     step, then each element one fused step and one rounded product by s. */
  xx = q->x * q->x;
  yy = q->y * q->y;
  zz = q->z * q->z;
  zx = PS_MADD(q->z, q->z, xx);
  norm = zx + PS_MADD(q->w, q->w, yy);
  r = (f32)ps_fres((double)norm);
  s = (r * PS_NMSUB(norm, r, 2.0f)) * 2.0f;
  zy = zz + yy;
  xy = xx + yy;
  yw = q->y * q->w;
  xw = q->x * q->w;
  zw = q->z * q->w;
  xyp = PS_MADD(q->x, q->y, zw);
  xym = PS_MSUB(q->x, q->y, zw);
  xzp = PS_MADD(q->x, q->z, yw);
  yzp = PS_MADD(q->y, q->z, xw);
  xzm = PS_NMSUB(yw, 2.0f, xzp);
  yzm = PS_NMSUB(xw, 2.0f, yzp);
  m[0][0] = PS_NMSUB(zy, s, 1.0f);
  m[0][1] = xym * s;
  m[0][2] = xzp * s;
  m[0][3] = 0.0f;
  m[1][0] = xyp * s;
  m[1][1] = PS_NMSUB(zx, s, 1.0f);
  m[1][2] = yzm * s;
  m[1][3] = 0.0f;
  m[2][0] = xzm * s;
  m[2][1] = yzp * s;
  m[2][2] = PS_NMSUB(xy, s, 1.0f);
  m[2][3] = 0.0f;
}

void C_MTXReflect(Mtx m, const Vec* p, const Vec* n) {
  f32 vxy;
  f32 vxz;
  f32 vyz;
  f32 pdotn;

  vxy = -2 * n->x * n->y;
  vxz = -2 * n->x * n->z;
  vyz = -2 * n->y * n->z;
  pdotn = 2 * C_VECDotProduct(p, n);
  m[0][0] = (1 - (2 * n->x * n->x));
  m[0][1] = vxy;
  m[0][2] = vxz;
  m[0][3] = (pdotn * n->x);
  m[1][0] = vxy;
  m[1][1] = (1 - (2 * n->y * n->y));
  m[1][2] = vyz;
  m[1][3] = (pdotn * n->y);
  m[2][0] = vxz;
  m[2][1] = vyz;
  m[2][2] = (1 - (2 * n->z * n->z));
  m[2][3] = (pdotn * n->z);
}

void C_MTXTransApply(const Mtx src, Mtx dst, f32 xT, f32 yT, f32 zT) {
  assert(src && "MTXTransApply(): NULL MtxPtr 'src' ");
  assert(dst && "MTXTransApply(): NULL MtxPtr 'src' "); //! wrong assert string

  if (src != dst) {
    dst[0][0] = src[0][0];
    dst[0][1] = src[0][1];
    dst[0][2] = src[0][2];
    dst[1][0] = src[1][0];
    dst[1][1] = src[1][1];
    dst[1][2] = src[1][2];
    dst[2][0] = src[2][0];
    dst[2][1] = src[2][1];
    dst[2][2] = src[2][2];
  }

  dst[0][3] = (src[0][3] + xT);
  dst[1][3] = (src[1][3] + yT);
  dst[2][3] = (src[2][3] + zT);
}

void C_MTXScale(Mtx m, f32 xS, f32 yS, f32 zS) {
  assert(m && "MTXScale():  NULL MtxPtr 'm' ");
  m[0][0] = xS;
  m[0][1] = 0;
  m[0][2] = 0;
  m[0][3] = 0;
  m[1][0] = 0;
  m[1][1] = yS;
  m[1][2] = 0;
  m[1][3] = 0;
  m[2][0] = 0;
  m[2][1] = 0;
  m[2][2] = zS;
  m[2][3] = 0;
}

void C_MTXScaleApply(const Mtx src, Mtx dst, f32 xS, f32 yS, f32 zS) {
  assert(src && "MTXScaleApply(): NULL MtxPtr 'src' ");
  assert(dst && "MTXScaleApply(): NULL MtxPtr 'dst' ");
  dst[0][0] = (src[0][0] * xS);
  dst[0][1] = (src[0][1] * xS);
  dst[0][2] = (src[0][2] * xS);
  dst[0][3] = (src[0][3] * xS);
  dst[1][0] = (src[1][0] * yS);
  dst[1][1] = (src[1][1] * yS);
  dst[1][2] = (src[1][2] * yS);
  dst[1][3] = (src[1][3] * yS);
  dst[2][0] = (src[2][0] * zS);
  dst[2][1] = (src[2][1] * zS);
  dst[2][2] = (src[2][2] * zS);
  dst[2][3] = (src[2][3] * zS);
}

void C_MTXRotRad(Mtx m, char axis, f32 rad) {
  f32 sinA;
  f32 cosA;

  assert(m && "MTXRotRad():  NULL MtxPtr 'm' ");
  /* The console's sinf and cosf (MSL) are sin and cos in double precision, rounded. */
  sinA = (f32)sin((double)rad);
  cosA = (f32)cos((double)rad);
  C_MTXRotTrig(m, axis, sinA, cosA);
}

void C_MTXRotTrig(Mtx m, char axis, f32 sinA, f32 cosA) {
  assert(m && "MTXRotTrig():  NULL MtxPtr 'm' ");
  switch(axis) {
  case 'x':
  case 'X':
    m[0][0] = 1;
    m[0][1] = 0;
    m[0][2] = 0;
    m[0][3] = 0;
    m[1][0] = 0;
    m[1][1] = cosA;
    m[1][2] = -sinA;
    m[1][3] = 0;
    m[2][0] = 0;
    m[2][1] = sinA;
    m[2][2] = cosA;
    m[2][3] = 0;
    break;
  case 'y':
  case 'Y':
    m[0][0] = cosA;
    m[0][1] = 0;
    m[0][2] = sinA;
    m[0][3] = 0;
    m[1][0] = 0;
    m[1][1] = 1;
    m[1][2] = 0;
    m[1][3] = 0;
    m[2][0] = -sinA;
    m[2][1] = 0;
    m[2][2] = cosA;
    m[2][3] = 0;
    break;
  case 'z':
  case 'Z':
    m[0][0] = cosA;
    m[0][1] = -sinA;
    m[0][2] = 0;
    m[0][3] = 0;
    m[1][0] = sinA;
    m[1][1] = cosA;
    m[1][2] = 0;
    m[1][3] = 0;
    m[2][0] = 0;
    m[2][1] = 0;
    m[2][2] = 1;
    m[2][3] = 0;
    break;
  default:
    assert(0 && "MTXRotTrig():  invalid 'axis' value ");
    break;
  }
}

void C_MTXRotAxisRad(Mtx m, const Vec* axis, f32 rad) {
#pragma clang fp contract(off)
  Vec vN;
  f32 s, c, t, tx, ty, tz, txy;

  assert(m && "MTXRotAxisRad():  NULL MtxPtr 'm' ");
  assert(axis && "MTXRotAxisRad():  NULL VecPtr 'axis' ");

  /* The console's PSMTXRotAxisRad: sinf and cosf as sin and cos in double, PSVECNormalize,
     then every product rounded and each element one sum, except the two elements that fuse
     z*s into x*t*y. */
  s = (f32)sin((double)rad);
  c = (f32)cos((double)rad);
  t = 1.0f - c;
  ps_vec_normalize(axis, &vN);
  tx = vN.x * t;
  ty = vN.y * t;
  tz = vN.z * t;
  txy = tx * vN.y;
  m[0][0] = tx * vN.x + c;
  m[0][1] = PS_NMSUB(vN.z, s, txy);
  m[0][2] = tx * vN.z + vN.y * s;
  m[0][3] = 0.0f;
  m[1][0] = PS_MADD(vN.z, s, txy);
  m[1][1] = c + ty * vN.y;
  m[1][2] = -(vN.x * s) + ty * vN.z;
  m[1][3] = 0.0f;
  m[2][0] = tx * vN.z + -(vN.y * s);
  m[2][1] = vN.x * s + ty * vN.z;
  m[2][2] = tz * vN.z + c;
  m[2][3] = 0.0f;
}

void C_MTXReorder(const Mtx src, ROMtx dst)
{
  u32 i;
  u32 j;
  for (i = 0; i < 3; i++) {
    for (j = 0; j < 4; j++) {
      dst[j][i] = src[i][j];
    }
  }
}

/* The console's C_MTXLookAt calls PSVECNormalize and PSVECCrossProduct
   (paired-single) and adds its dot products unfused. */
void C_MTXLookAt(Mtx m, const Point3d* camPos, const Vec* camUp, const Point3d* target) {
#pragma clang fp contract(off)
  Vec vLook;
  Vec vRight;
  Vec vUp;

  assert(m && "MTXLookAt():  NULL MtxPtr 'm' ");
  assert(camPos && "MTXLookAt():  NULL VecPtr 'camPos' ");
  assert(camUp && "MTXLookAt():  NULL VecPtr 'camUp' ");
  assert(target && "MTXLookAt():  NULL Point3dPtr 'target' ");

  vLook.x = camPos->x - target->x;
  vLook.y = camPos->y - target->y;
  vLook.z = camPos->z - target->z;
  ps_vec_normalize(&vLook, &vLook);
  ps_vec_cross(camUp, &vLook, &vRight);
  ps_vec_normalize(&vRight, &vRight);
  ps_vec_cross(&vLook, &vRight, &vUp);
  m[0][0] = vRight.x;
  m[0][1] = vRight.y;
  m[0][2] = vRight.z;
  m[0][3] = -((camPos->z * vRight.z) + ((camPos->x * vRight.x) + (camPos->y * vRight.y)));
  m[1][0] = vUp.x;
  m[1][1] = vUp.y;
  m[1][2] = vUp.z;
  m[1][3] = -((camPos->z * vUp.z) + ((camPos->x * vUp.x) + (camPos->y * vUp.y)));
  m[2][0] = vLook.x;
  m[2][1] = vLook.y;
  m[2][2] = vLook.z;
  m[2][3] = -((camPos->z * vLook.z) + ((camPos->x * vLook.x) + (camPos->y * vLook.y)));
}

void C_MTXLightFrustum(Mtx m, f32 t, f32 b, f32 l, f32 r, f32 n, f32 scaleS, f32 scaleT, f32 transS, f32 transT) {
#pragma clang fp contract(off)
  f32 tmp;

  assert(m && "MTXLightFrustum():  NULL MtxPtr 'm' ");
  assert((t != b) && "MTXLightFrustum():  't' and 'b' clipping planes are equal ");
  assert((l != r) && "MTXLightFrustum():  'l' and 'r' clipping planes are equal ");

  tmp = 1 / (r - l);
  m[0][0] = (scaleS * (2 * n * tmp));
  m[0][1] = 0;
  m[0][2] = (scaleS * (tmp * (r + l))) - transS;
  m[0][3] = 0;
  tmp = 1 / (t - b);
  m[1][0] = 0;
  m[1][1] = (scaleT * (2 * n * tmp));
  m[1][2] = (scaleT * (tmp * (t + b))) - transT;
  m[1][3] = 0;
  m[2][0] = 0;
  m[2][1] = 0;
  m[2][2] = -1;
  m[2][3] = 0;
}

void C_MTXLightPerspective(Mtx m, f32 fovY, f32 aspect, f32 scaleS, f32 scaleT, f32 transS, f32 transT) {
#pragma clang fp contract(off)
  f32 angle;
  f32 cot;

  assert(m && "MTXLightPerspective():  NULL MtxPtr 'm' ");
  assert((fovY > 0.0) && (fovY < 180.0) && "MTXLightPerspective():  'fovY' out of range ");
  assert(0 != aspect && "MTXLightPerspective():  'aspect' is 0 ");

  angle = (0.5f * fovY);
  angle = MTXDegToRad(angle);
  /* The console's tanf (MSL) is tan in double precision, rounded. */
  cot = 1 / (f32)tan((double)angle);
  m[0][0] = (scaleS * (cot / aspect));
  m[0][1] = 0;
  m[0][2] = -transS;
  m[0][3] = 0;
  m[1][0] = 0;
  m[1][1] = (cot * scaleT);
  m[1][2] = -transT;
  m[1][3] = 0;
  m[2][0] = 0;
  m[2][1] = 0;
  m[2][2] = -1;
  m[2][3] = 0;
}

void C_MTXLightOrtho(Mtx m, f32 t, f32 b, f32 l, f32 r, f32 scaleS, f32 scaleT, f32 transS, f32 transT) {
  f32 tmp;

  assert(m && "MTXLightOrtho():  NULL MtxPtr 'm' ");
  assert((t != b) && "MTXLightOrtho():  't' and 'b' clipping planes are equal ");
  assert((l != r) && "MTXLightOrtho():  'l' and 'r' clipping planes are equal ");
  tmp = 1 / (r - l);
  m[0][0] = (2 * tmp * scaleS);
  m[0][1] = 0;
  m[0][2] = 0;
  m[0][3] = (transS + (scaleS * (tmp * -(r + l))));
  tmp = 1/ (t - b);
  m[1][0] = 0;
  m[1][1] = (2 * tmp * scaleT);
  m[1][2] = 0;
  m[1][3] = (transT + (scaleT * (tmp * -(t + b))));
  m[2][0] = 0;
  m[2][1] = 0;
  m[2][2] = 0;
  m[2][3] = 1;
}
