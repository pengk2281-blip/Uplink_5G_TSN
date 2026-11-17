from .common import selection, measurement, aggregate, read, CONFIG

def checks():
    from math import inf
    c=read(CONFIG)
    assert c['variants']==['B4','B5','B6'] and c['seeds']==[42,7,19] and c['checkpoint']==6
    assert c['multipliers']==[1.0,.5,.25] and c['probe_units']==54 and c['retry_count']==0
    assert c['teacher_replays']==3 and c['baseline_units']==9 and c['total_timeout_seconds']==5400
    assert not any(c[k] for k in ('G8','training_permission','V3','Stage8C5','policy_updates','persistent_updates','held_out_semantic_reads'))
    m=dict(config='test',record_index=0,actions=['B','A','idle'],deadlines={'A':10,'B':10},
        target=1,mask=[True,True,False],h_mask=[True,True,False],guidance=['1','1','0'],
        last=True,retry=False,critical=True,region='critical')
    assert selection([2.,2.,-inf],m)==1
    assert selection([2.,2.+1e-14,-inf],m)==1
    assert selection([2.+1e-14,2.,-inf],m)==0
    tie=measurement(m,1,0,1,1)
    assert tie['action_changed'] and tie['regret']=='0' and tie['regret_change']=='unchanged'
    noaction=measurement(m,1,1,1,1)
    assert noaction['margin_decreased'] and not noaction['action_changed']
    q={**m,'guidance':['0','1','0']}
    worse=measurement(q,1,0,1,1);better=measurement(q,0,1,0,1)
    assert worse['zero_to_positive'] and worse['high_regret_enter'] and worse['regret_change']=='increase'
    assert better['positive_to_zero'] and better['high_regret_exit'] and better['regret_change']=='decrease'
    illegal=measurement(q,1,2,0,1)
    assert not illegal['mask_valid'] and not illegal['H_valid'] and illegal['last_error']
    idle={**m,'actions':['idle'],'deadlines':{},'mask':[True],'h_mask':[True],'guidance':['0'],'target':0,'last':False}
    assert selection([0.],idle)==0 and measurement(idle,0,0,0,0)['multiplicity']=='single'
    assert aggregate([])['region:free']['teacher_agreement_rate'] is None
    summary=aggregate([worse,better,noaction,tie])['all']
    assert summary['states']==4 and summary['counts']['regret_increase']==1 and summary['counts']['regret_decrease']==1
    assert sum(summary['cross'].values())==4
    from .review import independent_pick,independent_row,independent_summary
    assert independent_pick([2.,2.,-inf],m)==selection([2.,2.,-inf],m)
    assert independent_row(q,1,0,1,1)==worse and independent_row(q,0,1,0,1)==better
    assert independent_summary([worse,better,noaction,tie])==aggregate([worse,better,noaction,tie])
    return dict(passed=True,checks=['fixed_full_budget_and_stop_locks','exact_EDF_ID_tie',
        'no_near_tie_tolerance','masked_illegal_and_idle_single','teacher_multi_optimal',
        'margin_decrease_without_action_change','action_change_without_regret_change',
        'improvement_and_regression','null_empty_denominator','cross_and_stratum_accounting'])

if __name__=='__main__': print(checks())
