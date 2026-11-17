/* Explicit bridge to the already bound SciPy OpenBLAS DLL.
   GNU Fortran character-length arguments are trailing size_t values.
   This source changes no original SLSQP subroutine except the new TRSM call. */
#include <windows.h>
#include <stddef.h>

typedef void (*trsm_fn)(const char*,const char*,const char*,const char*,
    const int*,const int*,const double*,const double*,const int*,double*,const int*);
static trsm_fn bound_trsm = NULL;
static HMODULE bound_module = NULL;

__declspec(dllexport) int native_init_blas(const wchar_t* path) {
    if (bound_module != NULL) return 2;
    bound_module = LoadLibraryExW(path, NULL,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (bound_module == NULL) return 3;
    bound_trsm = (trsm_fn)GetProcAddress(bound_module,"scipy_dtrsm_");
    return bound_trsm == NULL ? 4 : 0;
}

__declspec(dllexport) unsigned long native_blas_path(wchar_t* output, unsigned long count) {
    return GetModuleFileNameW(bound_module,output,count);
}

void native_trsm_(const char* side,const char* uplo,const char* trans,const char* diag,
    const int* m,const int* n,const double* alpha,const double* A,const int* lda,
    double* B,const int* ldb,size_t ls,size_t lu,size_t lt,size_t ld) {
    (void)ls; (void)lu; (void)lt; (void)ld;
    if (bound_trsm == NULL) { ExitProcess(91); }
    bound_trsm(side,uplo,trans,diag,m,n,alpha,A,lda,B,ldb);
}
