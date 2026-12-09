# AI-assisted offline figure generation using saved evidence. Requires matplotlib.
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1];E=P/'experiments/evidence';F=P/'docs/figures';F.mkdir(exist_ok=True,parents=True)
def read(n):return json.loads((E/n).read_text())
r49=read('v49_results.json');q=read('v34a_results.json');live=read('v51_live_metrics.json');stages=[x['stage'] for x in live['stage_usage']];completion=read('reasoning_completion.json');ratings=read('v481_human_summary.json')['groups'];training={p.name.removesuffix('_training.json'):json.loads(p.read_text()) for p in sorted(E.glob('*_training.json'))}
# figures, actual values; one chart per figure
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
def finish(fig,name):fig.tight_layout();fig.savefig(F/(name+'.png'),bbox_inches='tight',dpi=160);plt.close(fig)
def bars(labels,vals,title,ylabel,name,ylim=None,fmt='.3f'):
 fig,ax=plt.subplots(figsize=(7.6,4));b=ax.bar(labels,vals);ax.set_title(title,pad=14);ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.bar_label(b,labels=[format(x,fmt) for x in vals],padding=4); 
 if ylim:ax.set_ylim(*ylim)
 finish(fig,name)
bars(['Direct','Recombined'],[r49['metrics']['groups'][k]['mean_within_genre_distance'] for k in ('direct','recombined')],'V4.9 | Within-genre semantic diversity','Mean cosine distance','v49_diversity',(0,.6))
bars(['Direct','Recombined'],[r49['counts'][k] for k in ('direct','recombined')],'V4.9 | Paired human preferences (n=6)','Preferred candidates','v49_preference',(0,6.5),'.0f')
bars(['Ratings','Semantic','Combined','Legacy critic'],[q['metrics'][k]['roc_auc'] for k in ['ratings','semantic','combined','critic']],'V3.4A | Leave-one-genre-out prediction','Pooled ROC AUC','v34a_auc',(0,1))
fig,ax=plt.subplots(figsize=(7.6,4.4))
for k,t in training.items():
 hst={0:t['initial_validation']['eval_loss']};
 for x in t['history']:
  if 'eval_loss' in x: hst.setdefault(x['epoch'],x['eval_loss'])
 ax.plot(list(hst),list(hst.values()),marker='o',label=k.replace('v43_','1.5B ').replace('v441_','7B '))
ax.set_title('Validation loss during adapter training');ax.set_xlabel('Epoch');ax.set_ylabel('Cross-entropy loss');ax.set_xticks([0,1,2,3]);ax.legend();ax.grid(alpha=.2);finish(fig,'training_loss')
bars(list(completion),[x['completed'] for x in completion.values()],'V4.5–V4.6 | Completion under 4,096 output tokens','Completed / 24 attempts','reasoning_completion',(0,27),'.0f')
bars(['Mini','Full','Full + reasoning'],[ratings[k]['mean_human_rating'] for k in ('mini','full','full_reasoning')],'V4.8.1 | Human creative potential (12 per arm)','Mean rating / 5','v481_quality',(0,5),'.2f')
bars(['Mini','Full','Full + reasoning'],[ratings[k]['mean_seconds'] for k in ('mini','full','full_reasoning')],'V4.8.1 | Latency trade-off','Mean API seconds / idea','v481_latency',(0,45),'.2f')
fig,ax=plt.subplots(figsize=(8,4.6));b=ax.barh(stages,[x['tokens'] for x in live['stage_usage']]);ax.invert_yaxis();ax.set_title('V5.1 | Live workflow token consumption');ax.set_xlabel('API tokens (including embeddings)');ax.bar_label(b,padding=3);ax.set_xlim(0,4600);ax.grid(axis='x',alpha=.2);finish(fig,'v51_tokens')
