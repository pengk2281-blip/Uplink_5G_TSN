"""Check pkl configuration to understand what metric/track was used."""
import pickle

p = pickle.load(open('artifacts/legacy_5g/results/paper_figures_results.pkl', 'rb'))
f67 = p['fig6_7']

for dist in ['beta', 'poisson']:
    for scen in ['light', 'heavy']:
        d = f67[dist][scen]
        ap = d.get('assumption_profile', 'N/A')
        track = d.get('track', 'N/A')
        raw = d.get('raw', {})
        print(f"{dist}_{scen}:")
        print(f"  assumption_profile: {ap}")
        print(f"  track: {track}")
        if raw:
            print(f"  raw keys: {list(raw.keys())}")
            diag = raw.get('diagnostics', {})
            if diag:
                print(f"  diag: gf_success={diag.get('gf_success')}, gb_attempted={diag.get('gb_attempted')}, gb_success={diag.get('gb_success')}")
            sm = raw.get('success_metric', 'N/A')
            print(f"  success_metric: {sm}")
            # Check for config info
            for k in ['config', 'params', 'metrics', 'success_metric', 'gb_polling', 'gb_interference_model']:
                if k in raw:
                    print(f"  {k}: {raw[k]}")
        print()

# Also check config section
config = p.get('config', {})
print(f"\n=== Package config ===")
print(f"selected_figures: {config.get('selected_figures')}")
print(f"generated_at: {p.get('generated_at')}")
