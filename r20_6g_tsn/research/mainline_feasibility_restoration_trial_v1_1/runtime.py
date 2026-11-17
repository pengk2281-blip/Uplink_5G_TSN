import sys
from contextlib import contextmanager
from unittest.mock import patch
from .common import *
from ..mainline_full_coverage_trial_v1 import runtime as full
from . import bridge
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_behavior_repair_trial_v1 import worker
from .counters import initial_counts
from .constructor import RestorationConstructor


@contextmanager
def context(out,cell,e,synthetic_only=False):
    holder={}
    try:
        with patch.object(bridge,'RUN',RUN),patch.object(bridge,'JointConstructor',RestorationConstructor),patch.object(worker,'initial_counts',initial_counts),bridge.worker_context(out,cell,e,synthetic_only=synthetic_only) as h:
            holder=h;yield h
    finally:
        obj=holder.get('constructor')
        if obj is not None:
            assert digest(obj.target_record)==obj.target_binding
            assert digest(obj.selection_table)==obj.target_record['selection']['table_hash']
            write_at(out,'selection/'+cell+'.json',dict(plan=obj.target_record,table=obj.selection_table,
                table_hash=obj.target_record['selection']['table_hash'],target_binding=obj.target_binding,
                actual_stored_target_certificate=obj.target_certificate,counts=dict(obj.counts),
                archived_existing_records_only=True,no_new_calculations=True))


def cell_main(cell):
    # Reuse the frozen exact timeout/count classification and runtime archives.
    class Bridge:
        worker_context=staticmethod(context)
    with patch.object(full,'RUN',RUN),patch.object(full,'entry',entry),patch.object(full,'settings',settings),patch.object(full,'bridge',Bridge):
        full.cell_main(cell)


if __name__=='__main__':
    if sys.argv[1]=='review':
        from .review import main
        main()
    else:cell_main(sys.argv[1])
