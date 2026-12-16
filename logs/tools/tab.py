import json,sys
for e in json.load(open(sys.argv[1])):
    c=e['cases']; print(e['checkpoint'][-38:],e['score'],{k:e[k] for k in('run_m_s','face_deg','fall_rate','drift_m','rest_asym_rad','slip_per_m','peak_torque','t_over_80_s','hands_dz_m')},{k:(c[k]['v_end'],c[k]['face_deg']) for k in('edge_0','mid_0','in_0','spot_180')},{k:v['falls'] for k,v in c.items() if v['falls']})
