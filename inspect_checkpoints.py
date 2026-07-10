import os, json, torch
base = r'D:/multi/scalogramv3/checkpoints'
files = ['best_entropy.pth', 'v3_v8_best.pth', 'final.pth']
results = []
for fname in files:
    path = os.path.join(base, fname)
    ck = torch.load(path, map_location='cpu')
    sd = ck.get('model_state_dict', ck)
    keys = list(sd.keys())
    total = len(keys)
    sorted_keys = sorted(keys)
    first20 = sorted_keys[:20]
    last20 = sorted_keys[-20:]
    results.append({
        'checkpoint_name': fname,
        'contains_cosmic_mlp_0_weight': 'cosmic_mlp.0.weight' in sd,
        'contains_cosmic_mlp_0_bias': 'cosmic_mlp.0.bias' in sd,
        'contains_cosmic_mlp_1_bias': 'cosmic_mlp.1.bias' in sd,
        'total_state_dict_key_count': total,
        'first_20_keys': first20,
        'last_20_keys': last20,
        'exact_matching_keys': [k for k in ['cosmic_mlp.0.weight','cosmic_mlp.0.bias','cosmic_mlp.1.bias'] if k in sd]
    })
print(json.dumps(results, indent=2))
