#include <stdint.h>
#include <string.h>
#include <float.h>
#include <fenv.h>
#include <xmmintrin.h>
#include <windows.h>

_Static_assert(sizeof(double)==8 && FLT_RADIX==2 && DBL_MANT_DIG==53,
               "binary64 required");
static uint64_t counts[10];
static uint64_t bits(const double *v) {
    uint64_t u; memcpy(&u,v,sizeof(u)); return u;
}
static int finite_bits(uint64_t u) {
    return (u & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
}
static int environment_ok(void) {
    unsigned short cw; __asm__ volatile("fnstcw %0" : "=m"(cw));
    unsigned int csr=_mm_getcsr();
    return fegetround()==FE_TONEAREST && (csr&0xe040)==0 &&
           (csr&0x1f80)==0x1f80 && (cw&0xc3f)==0x3f;
}
void native_guard_matrix_(const double *e,const int *le,const int *me,
                          const int *n,int *ok) {
    ++counts[0]; *ok=0;
    if (*n<1 || *me<*n || *le<*me) { ++counts[2]; return; }
    if (!environment_ok()) { ++counts[3]; return; }
    for (int j=0;j<*n;++j) for (int i=0;i<*me;++i) {
        uint64_t u=bits(e+(size_t)j*(*le)+i);
        if (!finite_bits(u) || u==UINT64_C(0x8000000000000000) ||
            (i>j && u!=0)) { ++counts[4]; return; }
    }
    *ok=1; ++counts[1];
}
void native_guard_finite_(const double *v,int *ok) { *ok=finite_bits(bits(v)); }
void native_guard_clean_(const double *v,int *ok) {
    uint64_t u=bits(v); *ok=finite_bits(u) && u!=UINT64_C(0x8000000000000000);
}
void native_guard_skip_(const int *tail,const int *updated) {
    ++counts[5]; counts[7]+=(uint64_t)*tail;
    if (*updated) counts[8]+=(uint64_t)*tail;
}
void native_guard_fallback_(void) { ++counts[6]; }
void native_guard_invalidate_(void) { ++counts[9]; }
__declspec(dllexport) void native_guard_reset(void) { memset(counts,0,sizeof(counts)); }
__declspec(dllexport) void native_guard_read(uint64_t *out) { memcpy(out,counts,sizeof(counts)); }

/* Fixed diagnostic environments, never called by the QR implementation. */
static fenv_t saved_env;
static unsigned int saved_csr;
static int active=0;
__declspec(dllexport) int native_env_begin(int mode) {
    if (active || mode<0 || mode>5) return 1;
    fegetenv(&saved_env); saved_csr=_mm_getcsr(); active=1;
    fesetenv(FE_DFL_ENV);
    if (mode==1) fesetround(FE_DOWNWARD);
    if (mode==2) fesetround(FE_UPWARD);
    if (mode==3) fesetround(FE_TOWARDZERO);
    if (mode==4) _mm_setcsr(_mm_getcsr()|0x8000);
    if (mode==5) _mm_setcsr(_mm_getcsr()|0x0040);
    return 0;
}
__declspec(dllexport) int native_env_end(void) {
    if (!active) return 1;
    fesetenv(&saved_env); _mm_setcsr(saved_csr); active=0; return 0;
}
