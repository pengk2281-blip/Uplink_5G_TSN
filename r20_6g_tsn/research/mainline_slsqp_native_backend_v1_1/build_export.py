"""Prospective PE export supplement, before the first v1.1 compilation."""
from pathlib import Path
from unittest.mock import patch
from . import build
from .common import PLAN,read


def main():
    record=read(Path(__file__).with_name('export_contract.json'));original_read=build.read
    def with_export(path):
        result=original_read(path)
        if Path(path)==PLAN:
            result=dict(result);result['compiler_flags']=[*result['compiler_flags'],record['additional_link_option']]
        return result
    with patch.object(build,'read',with_export):build.main()


if __name__=='__main__':main()
