from ..mainline_marshal_capacity_recovery_v1_1.generator import generate as inherited

ABI='''
/* Fail at build time when Python headers silently select the wrong target. */
typedef char binding_pointer_guard[(SIZEOF_VOID_P == 8 && sizeof(void *) == 8) ? 1 : -1];
typedef char binding_ssize_guard[(sizeof(Py_ssize_t) == 8) ? 1 : -1];
typedef char binding_digit_guard[(PyLong_SHIFT == 30 && sizeof(digit) == 4) ? 1 : -1];
static PyObject *abi(PyObject *self, PyObject *ignored) {
    (void)self; (void)ignored;
    return Py_BuildValue("(iiiiiiiiiiiiiiiii)",
        (int)sizeof(void *), (int)SIZEOF_VOID_P, (int)sizeof(Py_ssize_t),
        (int)sizeof(long), (int)SIZEOF_LONG, (int)sizeof(digit), (int)PyLong_SHIFT,
        (int)sizeof(PyObject), (int)sizeof(PyVarObject), (int)offsetof(PyLongObject, ob_digit),
        (int)sizeof(PyFloatObject), (int)sizeof(PyComplexObject), (int)sizeof(PyListObject),
        (int)sizeof(PyDictObject), (int)sizeof(PySetObject), (int)offsetof(PyTupleObject, ob_item),
        (int)sizeof(PyCodeObject));
}
'''


def generate(raw,cfg):
    result,proof=inherited(raw,cfg);original=result
    anchor='static PyMethodDef methods[] = {'
    assert result.count(anchor)==1
    result=result.replace(anchor,ABI+anchor+'\n    {"abi", abi, METH_NOARGS, "Read compiled Python object layout."},',1)
    result=result.replace('#include "Python.h"','#include "Python.h"\n#include <stddef.h>',1)
    restored=result.replace(ABI,'',1).replace('\n    {"abi", abi, METH_NOARGS, "Read compiled Python object layout."},','',1)
    restored=restored.replace('#include "Python.h"\n#include <stddef.h>','#include "Python.h"',1)
    assert restored==original
    proof.update(ABI_getter_only_added=True,writer_restored_after_ABI_removal=True,compile_pointer_ssize_digit_guards=True,
        reference_and_candidate_share_same_64bit_headers=True,ABI_dimensions=17)
    return result,proof
