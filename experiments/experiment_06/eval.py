# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: experiments/experiment_06/eval.py
# READS: the inputs named below, plus anything passed as an argument or environment variable
# WRITES: the outputs named below, or the paths given as arguments
# INVOKE: python eval.py
#
from pathlib import Path
import pandas as pd, numpy as np

def make_reports(root):
 root=Path(root);df=pd.read_csv(root/'fold_metrics.csv');rows=[]
 for (p,m),g in df.groupby(['protocol','model']):
  rows.append({'Protocol':p,'Model':m,'Balanced accuracy':f"{g.balanced_accuracy.mean():.4f} ± {g.balanced_accuracy.std(ddof=1):.4f}",'Macro-F1':f"{g.macro_f1.mean():.4f} ± {g.macro_f1.std(ddof=1):.4f}",'Recall correct':f"{g.recall_correct.mean():.4f} ± {g.recall_correct.std(ddof=1):.4f}",'Recall incorrect':f"{g.recall_incorrect.mean():.4f} ± {g.recall_incorrect.std(ddof=1):.4f}",'Params':int(g.params.iloc[0])})
 pd.DataFrame(rows).to_markdown(root/'summary_table.md',index=False)
 if any(df.model.str.contains('no_')):
  a=df[df.model.str.contains('no_')|df.model.eq('CM-SICNet')];a.groupby(['protocol','model'])[['balanced_accuracy','macro_f1','recall_correct','recall_incorrect']].agg(['mean','std']).to_csv(root/'ablation_table.csv')
if __name__=='__main__':make_reports(__import__('sys').argv[1])
