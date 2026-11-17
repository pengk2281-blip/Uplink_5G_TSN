from unittest.mock import patch
from .common import OUT
from ..mainline_marshal_capacity_preflight_v1 import hook_probe as prior,loader


if __name__=='__main__':
    with patch.object(loader,'OUT',OUT):prior.main()
