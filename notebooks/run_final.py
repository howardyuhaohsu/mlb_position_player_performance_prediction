import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.show=lambda:plt.close('all')
n=json.load(open('milestone3_final.ipynb'))
for i,c in enumerate(n['cells']):
    if c['cell_type']=='code':
        print('RUN',i,flush=True)
        exec(compile(''.join(c['source']),f'cell{i}','exec'),globals())
