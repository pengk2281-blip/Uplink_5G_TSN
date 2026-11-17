from unittest.mock import patch
from .loader import load
from ..mainline_marshal_capacity_preflight_v1 import hook_probe

if __name__=='__main__':
    with patch.object(hook_probe,'load',load):hook_probe.main()
