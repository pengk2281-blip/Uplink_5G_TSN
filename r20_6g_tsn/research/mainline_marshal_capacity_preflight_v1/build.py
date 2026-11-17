"""One build from versioned upstream input; one capacity difference only."""
import subprocess
import urllib.request
from time import monotonic
from .common import ROOT,OUT,PYROOT,TOOLS,read,sha,write,check,seal


def fetch(url,name,cfg,end):
    check(end);request=urllib.request.Request(url,headers={'User-Agent':'bounded-local-binding-preflight/1.0'})
    with urllib.request.urlopen(request,timeout=cfg['network_seconds']) as response:
        raw=response.read(cfg['download_bytes']+1)
    if len(raw)>cfg['download_bytes']:raise ValueError('source size cap')
    path=OUT/name
    with path.open('xb') as f:f.write(raw)
    return dict(url=url,path=path.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=sha(path))


def generate(raw,cfg):
    # The original v2 branch returns before accessing a reference table.
    begin=raw.index('/* High water mark');finish=raw.index('/* version currently has no effect for writing ints. */')
    writer=raw[begin:finish]
    a=writer.index('static int\nw_ref(');b=writer.index('static void\nw_complex_object',a)
    original_ref=writer[a:b]
    assert 'if (p->version < 3 || p->hashtable == NULL)' in original_ref
    writer=writer[:a]+'''static int
w_ref(PyObject *v, char *flag, WFILE *p)
{
    (void)v; (void)flag; (void)p;
    return 0; /* version is fixed to 2 */
}
'''+writer[b:]
    a=writer.index('static void\nw_decref_entry');writer=writer[:a]+'''static int w_init_refs(WFILE *wf, int version)
{
    (void)wf;
    if (version != 2) { PyErr_SetString(PyExc_ValueError, "version 2 only"); return -1; }
    return 0;
}
static void w_clear_refs(WFILE *wf) { (void)wf; }
'''
    start=raw.index('PyObject *\nPyMarshal_WriteObjectToString');stop=raw.index('/* And an interface for Python programs... */',start)
    function=raw[start:stop]
    assert function.count('PyBytes_FromStringAndSize((char *)NULL, 50)')==1
    function=function.replace('PyMarshal_WriteObjectToString(PyObject *x, int version)',
        'binding_write_object(PyObject *x, int version, Py_ssize_t initial_capacity)')
    function=function.replace('PyBytes_FromStringAndSize((char *)NULL, 50)',
        'PyBytes_FromStringAndSize((char *)NULL, initial_capacity)')
    headers='''/* Derived from CPython v3.10.20 Python/marshal.c. See CPYTHON_LICENSE.txt. */
#define PY_SSIZE_T_CLEAN
#include "Python.h"
#include "longintrepr.h"
#include "code.h"
#include "marshal.h"
typedef void _Py_hashtable_t; /* v2 never reads/writes a reference table */
'''
    glue='''
static PyObject *reference(PyObject *self, PyObject *value) {
    (void)self; return binding_write_object(value, 2, 50);
}
static PyObject *candidate(PyObject *self, PyObject *value) {
    (void)self; return binding_write_object(value, 2, CAPACITY_BYTES);
}
static PyMethodDef methods[] = {
    {"reference", reference, METH_O, "Original v2 writer, initial 50 bytes."},
    {"candidate", candidate, METH_O, "Same v2 writer, fixed initial capacity."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_binding_marshal2", "Isolated marshal2 capacity controls", -1, methods
};
PyMODINIT_FUNC PyInit__binding_marshal2(void) { return PyModule_Create(&module); }
'''.replace('CAPACITY_BYTES',str(cfg['capacity_bytes']))
    generated=headers+writer+function+glue
    # The complete type traversal and buffer-growth function are copied verbatim.
    for name,left,right in [('traversal','static void\nw_complex_object(PyObject *v, char flag, WFILE *p)\n{','static void\nw_decref_entry'),
                            ('growth','static int\nw_reserve(WFILE *p)','static void\nw_string')]:
        source=raw[raw.index(left):raw.index(right,raw.index(left))]
        assert source in generated,name
    assert 'Py_BEGIN_ALLOW_THREADS' not in generated and 'Py_END_ALLOW_THREADS' not in generated
    assert function.replace('binding_write_object(PyObject *x, int version, Py_ssize_t initial_capacity)',
        'PyMarshal_WriteObjectToString(PyObject *x, int version)').replace(
        'PyBytes_FromStringAndSize((char *)NULL, initial_capacity)','PyBytes_FromStringAndSize((char *)NULL, 50)')==raw[start:stop]
    return generated,dict(full_type_traversal_verbatim=True,original_growth_verbatim=True,original_output_function_restored=True,
        versions_fixed_to_2=True,reference_table_simplification_unreachable_at_v2=True,
        shared_reference_candidate_code=True,only_control_difference='initial_capacity: 50 vs 134217728',
        one_original_audit_event=True,no_GIL_release_added=True)


def build(cfg,entry,end):
    records=[fetch(cfg['source_url'],'marshal.original.c',cfg,end),fetch(cfg['license_url'],'CPYTHON_LICENSE.txt',cfg,end)]
    raw=(OUT/'marshal.original.c').read_text(encoding='utf-8');generated,proof=generate(raw,cfg)
    with (OUT/'binding_marshal2.c').open('x',encoding='utf-8',newline='\n') as f:f.write(generated)
    write('source_contract.json',proof);write('source_acquisition.json',dict(records=records,downloads=2,retries=0))
    seal(entry,'build_input_manifest.json');check(end)
    command=[str(TOOLS/'bin/gcc.exe'),'-shared','-O2','-DNDEBUG','-fno-fast-math','-ffp-contract=off',
        '-I'+str(PYROOT/'include'),str(OUT/'binding_marshal2.c'),'-L'+str(PYROOT/'libs'),'-lpython310',
        '-Wl,--no-insert-timestamp','-o',str(OUT/'_binding_marshal2.pyd')]
    begin=monotonic();result=subprocess.run(command,cwd=ROOT,capture_output=True,
        timeout=min(cfg['compile_seconds'],max(.1,end-begin)),creationflags=subprocess.CREATE_NO_WINDOW)
    with (OUT/'compiler.out').open('xb') as f:f.write(result.stdout)
    with (OUT/'compiler.err').open('xb') as f:f.write(result.stderr)
    write('build.json',dict(passed=result.returncode==0,arguments=command,returncode=result.returncode,
        seconds=monotonic()-begin,library_sha256=sha(OUT/'_binding_marshal2.pyd') if result.returncode==0 else None,
        compiler_attempts=1,global_installation=False))
    if result.returncode:raise RuntimeError('one native capacity build failed; no retry')
    seal(read(OUT/'build_input_manifest.json'),'build_manifest.json')
