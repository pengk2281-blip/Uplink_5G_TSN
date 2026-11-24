"""Attach the public-information cost policy to the registered interval replay."""

from pathlib import Path

from tools.compare_vibration_service import change


EXTRA_CS = Path(__file__).with_name("VibrationGrantCostPolicy.cs")


def instrument(source):
    hooks = (
        ("OpenInterval(config,box);", "OpenInterval(config,box); OpenGrantCostPolicy(config,box);"),
        ("long wait=long.MaxValue;", "bool filteredCandidate=false; long wait=long.MaxValue;"),
        ("if(estimate==0)continue;", """if(estimate==0)continue;
                if(WaitForCoveredWave(gw,cut,order,estimate)){filteredCandidate=true;continue;}"""),
        ("if(best<0)break;", """if(best<0) {
                if(filteredCandidate)++grantPolicyPhases[IntervalPeriod(cut)].NoReplacement;
                break;
            }"""),
        ("bool canEarly=used0+n<=106", """FitPublicWave(best,cut,order,est,link,ref target,ref n);
            bool canEarly=used0+n<=106"""),
        ("CloseInterval(box);", "CloseInterval(box); CloseGrantCostPolicy(box);"),
    )
    for old, new in hooks:
        source = change(source, old, new)
    return source
