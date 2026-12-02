#include <assert.h>
#include <dolphin/mtx.h>
#include "mtx_ps.h"

void C_MTXMultVec(const Mtx m, const Vec* src, Vec* dst) {
#pragma clang fp contract(off)
  Vec vTmp;

  assert(m && "MTXMultVec():  NULL MtxPtr 'm' ");
  assert(src && "MTXMultVec():  NULL VecPtr 'src' ");
  assert(dst && "MTXMultVec():  NULL VecPtr 'dst' ");

  /* The console's PSMTXMultVec shape: (m0*x, m1*y) rounded, then
     (m2*z, m3*1) fused into them, then the two halves added. */
  {
    float r[3];
    for (int i = 0; i < 3; i++) {
      float e = PS_MADD(m[i][2], src->z, m[i][0] * src->x);
      float o = PS_MADD(m[i][3], 1.0f, m[i][1] * src->y);
      r[i] = e + o;
    }
    vTmp.x = r[0];
    vTmp.y = r[1];
    vTmp.z = r[2];
  }
  dst->x = vTmp.x;
  dst->y = vTmp.y;
  dst->z = vTmp.z;
}

void C_MTXMultVecArray(const Mtx m, const Vec* srcBase, Vec* dstBase, u32 count) {
#pragma clang fp contract(off)
  u32 i;
  Vec vTmp;

  assert(m && "MTXMultVecArray():  NULL MtxPtr 'm' ");
  assert(srcBase && "MTXMultVecArray():  NULL VecPtr 'srcBase' ");
  assert(dstBase && "MTXMultVecArray():  NULL VecPtr 'dstBase' ");
  assert(count > 1 && "MTXMultVecArray():  count must be greater than 1.");

  /* The console's PSMTXMultVecArray: rows 0 and 1 fuse x, y and z in turn into m[i][3]; row 2
     as PSMTXMultVec, (m20*x rounded, z fused in) plus (m21*y rounded, m23 added). */
  for (i = 0; i < count; i++) {
    vTmp.x = PS_MADD(m[0][2], srcBase->z, PS_MADD(m[0][1], srcBase->y, PS_MADD(m[0][0], srcBase->x, m[0][3])));
    vTmp.y = PS_MADD(m[1][2], srcBase->z, PS_MADD(m[1][1], srcBase->y, PS_MADD(m[1][0], srcBase->x, m[1][3])));
    vTmp.z = PS_MADD(m[2][2], srcBase->z, m[2][0] * srcBase->x) + PS_MADD(m[2][3], 1.0f, m[2][1] * srcBase->y);
    dstBase->x = vTmp.x;
    dstBase->y = vTmp.y;
    dstBase->z = vTmp.z;
    srcBase++;
    dstBase++;
  }
}

void C_MTXMultVecSR(const Mtx m, const Vec* src, Vec* dst) {
#pragma clang fp contract(off)
  Vec vTmp;

  assert(m && "MTXMultVecSR():  NULL MtxPtr 'm' ");
  assert(src && "MTXMultVecSR():  NULL VecPtr 'src' ");
  assert(dst && "MTXMultVecSR():  NULL VecPtr 'dst' ");

  /* The console's PSMTXMultVecSR: (m0*x + m1*y), each product rounded, then m2*z fused in. */
  vTmp.x = PS_MADD(m[0][2], src->z, m[0][0] * src->x + m[0][1] * src->y);
  vTmp.y = PS_MADD(m[1][2], src->z, m[1][0] * src->x + m[1][1] * src->y);
  vTmp.z = PS_MADD(m[2][2], src->z, m[2][0] * src->x + m[2][1] * src->y);
  dst->x = vTmp.x;
  dst->y = vTmp.y;
  dst->z = vTmp.z;
}

void C_MTXMultVecArraySR(const Mtx m, const Vec* srcBase, Vec* dstBase, u32 count) {
#pragma clang fp contract(off)
  u32 i;
  Vec vTmp;

  assert(m && "MTXMultVecArraySR():  NULL MtxPtr 'm' ");
  assert(srcBase && "MTXMultVecArraySR():  NULL VecPtr 'srcBase' ");
  assert(dstBase && "MTXMultVecArraySR():  NULL VecPtr 'dstBase' ");
  assert(count > 1 && "MTXMultVecArraySR():  count must be greater than 1.");

  /* The console's PSMTXMultVecArraySR: rows 0 and 1 are m0*x rounded, then y and z fused in;
     row 2 is (m20*x rounded, z fused in) plus m21*y rounded. */
  for (i = 0; i < count; i++) {
    vTmp.x = PS_MADD(m[0][2], srcBase->z, PS_MADD(m[0][1], srcBase->y, m[0][0] * srcBase->x));
    vTmp.y = PS_MADD(m[1][2], srcBase->z, PS_MADD(m[1][1], srcBase->y, m[1][0] * srcBase->x));
    vTmp.z = PS_MADD(m[2][2], srcBase->z, m[2][0] * srcBase->x) + m[2][1] * srcBase->y;
    dstBase->x = vTmp.x;
    dstBase->y = vTmp.y;
    dstBase->z = vTmp.z;
    srcBase++;
    dstBase++;
  }
}

void C_MTXROMultVecArray(const ROMtx m, const Vec *srcBase, Vec *dstBase, u32 count)
{
  u32 i;
  Vec vTmp;

  assert(m && "MTXROMultVecArray():  NULL MtxPtr 'm' ");
  assert(srcBase && "MTXROMultVecArray():  NULL VecPtr 'srcBase' ");
  assert(dstBase && "MTXROMultVecArray():  NULL VecPtr 'dstBase' ");

  for(i = 0; i < count; i++) {
    vTmp.x = (m[0][0] * srcBase->x) + (m[1][0] * srcBase->y) + (m[2][0] * srcBase->z) + m[3][0];
    vTmp.y = (m[0][1] * srcBase->x) + (m[1][1] * srcBase->y) + (m[2][1] * srcBase->z) + m[3][1];
    vTmp.z = (m[0][2] * srcBase->x) + (m[1][2] * srcBase->y) + (m[2][2] * srcBase->z) + m[3][2];
    dstBase->x = vTmp.x;
    dstBase->y = vTmp.y;
    dstBase->z = vTmp.z;
    srcBase++;
    dstBase++;
  }
}
