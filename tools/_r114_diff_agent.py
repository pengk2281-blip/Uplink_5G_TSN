import pickle

import torch

d = pickle.load(open(r'results/paper_figures_results.pkl', 'rb'))
b = pickle.load(open(r'results/backup_pre_r114/paper_figures_results.pkl', 'rb'))
a1 = d['fig11_12']['light']['beta']['cmappo_agent']
a2 = b['fig11_12']['light']['beta']['cmappo_agent']
same = True
for i, (n1, n2) in enumerate(zip(a1.actors, a2.actors)):
    s1, s2 = n1.state_dict(), n2.state_dict()
    for k in s1:
        if not torch.equal(s1[k], s2[k]):
            same = False
            print(f'actor {i} {k}: DIFFER')
print('all actor weights identical:', same)
sd1 = a1.actors[0].state_dict()
print('sample key count:', len(sd1))
