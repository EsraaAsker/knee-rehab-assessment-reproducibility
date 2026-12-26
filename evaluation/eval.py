# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: evaluation/eval.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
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
