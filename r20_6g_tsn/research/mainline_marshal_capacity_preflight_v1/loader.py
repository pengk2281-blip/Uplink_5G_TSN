import importlib.util
from .common import OUT,read,sha


def load():
    info=read(OUT/'build.json');path=OUT/'_binding_marshal2.pyd'
    if not info['passed'] or sha(path)!=info['library_sha256']:raise ValueError('native build identity')
    spec=importlib.util.spec_from_file_location('_binding_marshal2',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
