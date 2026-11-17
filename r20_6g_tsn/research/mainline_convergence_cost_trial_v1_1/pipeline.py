"""Detached persistent pipeline, with no numerical restart or automatic retry."""
import traceback
from .common import BASE,write_at


def main():
    control=BASE/'artifacts/mainline_convergence_cost_control_v1_1'
    stage='execute'
    try:
        from .run import execute,review
        execute()
        stage='review';review()
        stage='finalize'
        from .finalize import main as finalize
        finalize()
        stage='interpretation'
        from ..mainline_convergence_cost_interpretation_v1 import main as interpret
        interpret()
        write_at(control,'pipeline_complete.json',dict(completed=True,stage='closed',scientific_retries=0))
    except BaseException:
        write_at(control,'pipeline_failure.json',dict(stage=stage,error=traceback.format_exc(),automatic_retry=False))
        raise


if __name__=='__main__':main()
