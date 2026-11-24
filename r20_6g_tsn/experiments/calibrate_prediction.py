"""Offline labels on separate traces; labels never enter online VQ state."""
import json
import math
from .stage8_protocol import PACK,CONFIG,CALIBRATION,scenarios
from ..mechanisms.vq_environment import VQEnvironment
from ..model.config import load_model_config
from ..verification.stage7_integrity import sha,write


def calibrate():
    c=load_model_config();settings=json.loads(CONFIG.read_text(encoding='utf-8'))
    settings['calibrated_confidence']='1';cases=[];correct=total=0
    for s in scenarios(CALIBRATION):
        env=VQEnvironment(c,'B',settings);obs,info=env.reset(s)
        while not info['terminated']:
            action=1 if obs.action_mask[1] else 0
            obs,_,done,_,_=env.step(action);info={'terminated':done}
        report=env.report()
        misses={pid for row in report['proxy_settlements'] for pid in row['proxy_miss_ids']}
        for pid,p in report['packets'].items():
            # Evaluation-only true label, unavailable to online mechanism.
            agreement=(pid not in misses)==p['on_time'];correct+=agreement;total+=1
        cases.append({'name':s.name,'total':len(report['packets']),'proxy_misses':len(misses),'real_not_on_time':report['metrics']['not_on_time']})
    z=1.96;v=correct/total
    lower=(v+z*z/(2*total)-z*math.sqrt(v*(1-v)/total+z*z/(4*total*total)))/(1+z*z/total)
    result={'correct':correct,'total':total,'accuracy':v,'confidence':str(round(lower,8)),
        'definition':'Nominal iid Wilson lower agreement bound; fixed constant scale, not per-decision confidence',
        'calibration_sha256':sha(CALIBRATION),'cases':cases,'evaluation_used':False,
        'constant_confidence_is_equivalent_to_beta_rescaling':True,
        'limitation':'Correlated labels and absent hidden-background domain: no certified out-of-distribution confidence guarantee.'}
    path=PACK/'calibration/review.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=result:raise ValueError('calibration changed')
    if not path.exists():write(path,result)
    return result


if __name__=='__main__':print(json.dumps(calibrate(),indent=2))
