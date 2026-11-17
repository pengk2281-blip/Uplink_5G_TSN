"""Independent event/metric/causality checks, performed inside the run budget."""
from fractions import Fraction as F
import json
import numpy as np
from .common import *
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_relation_table_v1_2.run import restore
from ..g8_rl_public_expansion_v1.model import independent_H
from ..g8_rl_real_interface_v1.runtime import validate,accepted
from ..stage8c4n.structure import safety


def audit_trace(tr,tape,model,arm=None):
    assert len(tr['packet_outcomes'])==78 and tr['decisions']==128 and tr['full_FLUSH']
    values=from_packets(tr['packet_outcomes'],tr['metrics'])
    attempts={(a['packet_id'],a['number']):a for a in tr['radio_attempts']}
    assert len(attempts)==len(tr['actual_decodes'])==tr['metrics']['attempts']
    for e in tr['actual_decodes']:
        assert attempts[e['packet_id'],e['attempt']]['success']==e['success']==tape['private_TB_outcomes'][e['packet_id']][e['attempt']-1]
    learns={r['decision']:r for r in tr.get('learning',[])}
    for j,row in enumerate(tr['actions']):
        obs,ctx=restore(row['observation'],row['context']);view=safety(model,obs,ctx,use_dominance=False)
        assert tuple(row['actions'])==tuple(view.actions) and tuple(row['legal'])==tuple(view.h_mask)
        assert row['action'] in [a for a,b in zip(view.actions,view.h_mask) if b]
        assert all(q['generation']<=ctx.tick for q in row['history'])
        assert all(p.generation<=ctx.tick for p in obs.packets)
        assert all(v.watermark<=ctx.tick for v in obs.flows)
        for f in ctx.feedback_history:
            a=attempts[f.packet_id,f.attempt]
            assert f.tick<=ctx.tick and f.tick==a['feedback_tick'] and f.success==a['success']
        if arm is None:continue
        if j not in learns:
            assert not row['intervention'] and row['action']==row['baseline_action'];continue
        assert row['intervention'];r=learns[j];slot=j-tr['intervention_start']
        data={k:row[k] for k in ('tick','observation','context','history','actions','legal')}
        data.update(decision=j,baseline_action=row['baseline_action'],window_slot=slot,public_session_end=tape['horizon_ticks'])
        validate(data);accepted(data,row['action'])
        assert sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()==row['public_request_sha256']
        hh,mask=independent_H(model,obs,ctx);assert hh==view.H and mask==view.h_mask
        x,s=features(obs,ctx,view,row['history'],row['baseline_action'],slot,arm)
        assert np.array_equal(x,r['x']) and np.array_equal(s,r['state']) and list(mask)==r['mask']
        p=np.asarray(r['behavior_probabilities']);assert np.isfinite(p).all() and abs(p.sum()-1)<1e-12
        assert all(p[k]==0 for k,ok in enumerate(mask) if not ok)
        assert view.actions[r['chosen']]==row['action'] and p[r['chosen']]>0
        assert abs(float(np.log(p[r['chosen']]))-r['behavior_logp'])<1e-12
        ev=r['event'];assert ev['current_H']==rational(view.H) and ev['current_mask']==list(mask)
        assert ev['candidate_coverage_complete'] and ev['independent_H_equal'] and not ev['future_templates_in_H']
        x0,s0=features(obs,ctx,view,row['history'],row['baseline_action'],slot,'noVQ')
        x1,s1=features(obs,ctx,view,row['history'],row['baseline_action'],slot,'VQ')
        keep=[k for k in range(50) if k not in (*range(25,33),48,49)]
        assert np.array_equal(x0[:,keep],x1[:,keep]) and np.array_equal(s0[:25],s1[:25])
    if arm is not None:
        assert len(learns)==12
        phi=[-sum(F(v['Z'])+(F(v['Y'])/model.ticks_per_ms if v['Y'] is not None else 0)
            for v in row['observation']['flows'])/100 for row in tr['actions'][tr['intervention_start']:]]+[F(0)]
        assert sum(b-a for a,b in zip(phi,phi[1:]))==-phi[0]
    return values,dict(decisions=128,decodes=len(tr['actual_decodes']),callbacks=len(learns),shaping_identities=int(arm is not None))
