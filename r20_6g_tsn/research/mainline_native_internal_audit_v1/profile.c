#include <windows.h>
#include <stdint.h>
#include <string.h>

typedef struct { int id; int64_t start,children; } frame;
static frame frames[32];
static int depth=0, bad=0;
static int64_t inclusive[8],exclusive[8],calls[8];
static int64_t tick(void){ LARGE_INTEGER t; QueryPerformanceCounter(&t);return t.QuadPart; }
void profile_enter_(const int* id){
    if(*id<1||*id>7||depth>=32){bad=1;return;}
    frames[depth++]=(frame){*id,tick(),0};
}
void profile_leave_(const int* id){
    int64_t end=tick();
    if(depth<=0||frames[depth-1].id!=*id){bad=1;return;}
    frame f=frames[--depth];int64_t span=end-f.start;
    if(span<f.children){bad=1;return;}
    inclusive[*id]+=span;exclusive[*id]+=span-f.children;calls[*id]++;
    if(depth)frames[depth-1].children+=span;
}
__declspec(dllexport) int profile_reset(void){
    if(depth||bad)return 1;
    memset(inclusive,0,sizeof(inclusive));memset(exclusive,0,sizeof(exclusive));memset(calls,0,sizeof(calls));return 0;
}
__declspec(dllexport) int profile_read(int id,int64_t* inc,int64_t* exc,int64_t* count,int64_t* frequency){
    LARGE_INTEGER f;
    if(depth||bad||id<1||id>7||!QueryPerformanceFrequency(&f))return 1;
    *inc=inclusive[id];*exc=exclusive[id];*count=calls[id];*frequency=f.QuadPart;return 0;
}
