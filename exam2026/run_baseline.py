import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run_notebook(file, ns):
    ns['display']=lambda *args,**kwargs: None
    for i,c in enumerate(json.load(open(file))['cells']):
        if c['cell_type']!='code': continue
        lines=[]
        for line in ''.join(c['source']).splitlines():
            if line.startswith('%run '): run_notebook(line.split()[1],ns)
            elif line.startswith('%') or line=='from pandas_datareader.famafrench import FamaFrenchReader': continue
            else: lines.append(line)
        print(f'{file}: cell {i}',flush=True)
        exec(compile('\n'.join(lines),f'{file}:cell{i}','exec'),ns)
        plt.close('all')
    return ns
if __name__=='__main__':
    for f in ['01-data.ipynb','02-descriptive_stats.ipynb','03-optimization.ipynb','04-estimation_uncertainty.ipynb','05-summary_tables.ipynb']:
        run_notebook(f,{})
        print('PASS',f,flush=True)
