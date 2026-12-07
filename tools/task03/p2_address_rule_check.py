# -*- coding: utf-8 -*-
# Task 3: how many labelled address rows per P2 period are NOT reached through any labelled transaction of
# their time step (the released P1 code only reaches addresses through labelled transactions).
import numpy as np
import pandas as pd

OUT = r'D:\BitcoinAML_SGNN\tools\task03\out'
data = np.load(OUT + r'\tree_data.npz')
lab = pd.DataFrame({'step': data['step'], 'address': data['address']})
io = pd.read_csv(r'D:\BitcoinAML_SGNN\baseline\SGNN_work\data\process\address_inOrOut_tx_time_class.csv')
reached = io[(io['tx_class'] != 3)][['address', 'Time step']].drop_duplicates()
reached.columns = ['address', 'step']
reached['reached'] = True
m = lab.merge(reached, on=['address', 'step'], how='left')
m['reached'] = m['reached'].fillna(False).astype(bool)
for name, (a, b) in {'train': (1, 30), 'validation': (31, 34), 'test': (35, 49)}.items():
    g = m[(m['step'] >= a) & (m['step'] <= b)]
    print(f'{name} steps {a}-{b}: labelled address rows {len(g)}, reached through a labelled transaction '
          f'{int(g.reached.sum())}, not reached {int((~g.reached).sum())}')
print(f'all steps: labelled {len(m)}, not reached {int((~m.reached).sum())}')
