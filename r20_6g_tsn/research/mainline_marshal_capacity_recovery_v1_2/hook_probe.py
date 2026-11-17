from unittest.mock import patch
from .common import OUT
from ..mainline_marshal_capacity_preflight_v1 import loader,hook_probe

if __name__=='__main__':
    with patch.object(loader,'OUT',OUT):hook_probe.main()
