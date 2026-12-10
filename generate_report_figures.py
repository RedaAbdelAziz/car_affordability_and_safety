from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'report_figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.titleweight': 'bold',
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'svg.fonttype': 'none', 'axes.axisbelow': True})
RATE = 'Driver deaths per million registered vehicle-years'
BLUE, ORANGE = '#245780', '#C77B35'
COLORS = {'car':'#245780','suv':'#168477','pickup':'#C77B35',
          'luxury car':'#7956A0','luxury suv':'#A34F68',
          'wagon/minivan':'#687D39','sports car':'#777777','large van':'#A0A0A0'}
MODELS = {'dummy':'Mean baseline','linear':'Weakly regularized linear',
          'ridge':'Ridge','random_forest':'Random forest','gradient_boosting':'Gradient boosting'}

def read(name):
    return pd.read_csv(ROOT / name)

def label(s):
    return str(s).replace('_',' ').capitalize()

def save(fig, name):
    fig.tight_layout()
    for ext in ['png','svg']:
        fig.savefig(OUT / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(name)

def bars(names, vals, title, xlabel, name, zero=True):
    fig, ax = plt.subplots(figsize=(8, max(3.2, .48*len(names)+1.4)))
    y = np.arange(len(names))
    ax.barh(y, vals, color=[BLUE if v>=0 else ORANGE for v in vals])
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set(title=title, xlabel=xlabel)
    if zero: ax.axvline(0,color='.4',lw=.8)
    ax.grid(axis='x',alpha=.2)
    ax.margins(x=.15)
    for i,v in enumerate(vals):
        ax.annotate(f'{v:.2f}', (v,i), xytext=(5 if v>=0 else -5,0),
                    textcoords='offset points', va='center', ha='left' if v>=0 else 'right',fontsize=9)
    save(fig,name)

def forest(names, val, lo, hi, title, xlabel, name, ref=0):
    val,lo,hi = map(lambda x: np.asarray(x,dtype=float),(val,lo,hi))
    fig,ax=plt.subplots(figsize=(9,max(3.2,.55*len(names)+1.4)))
    y=np.arange(len(names))
    ax.errorbar(val,y,xerr=[val-lo,hi-val],fmt='o',color=BLUE,capsize=4)
    ax.axvline(ref,color='.45',ls='--')
    ax.set_yticks(y,names); ax.invert_yaxis()
    ax.set(title=title,xlabel=xlabel); ax.grid(axis='x',alpha=.2)
    save(fig,name)

# Dataset composition
master=read('vehicle_research/vehicles_master.csv')
g=pd.crosstab(master.model_year,master.vehicle_class)
fig,ax=plt.subplots(figsize=(9,5))
g.plot.bar(stacked=True,ax=ax,color=[COLORS.get(c,'#999999') for c in g.columns],width=.7)
ax.set(title='Dataset composition by model year',xlabel='Model year',ylabel='Vehicle observations')
ax.tick_params(axis='x',rotation=0); ax.legend(title='Vehicle class',bbox_to_anchor=(1.02,1),loc='upper left',frameon=False)
save(fig,'01_dataset_composition')

# Q1: adjusted linear slopes, not spline estimates
q=read('q1_results.csv'); x=np.arange(len(q)); fig,ax=plt.subplots(figsize=(8,4.5))
ax.bar(x-.19,q.multi_slope_per_1000lb,.38,label='Multi-vehicle',color=BLUE)
ax.bar(x+.19,q.single_slope_per_1000lb,.38,label='Single-vehicle',color=ORANGE)
ax.set_xticks(x,[label(c) for c in q['class']]); ax.axhline(0,color='.4',lw=.8)
ax.set(title='Q1 | Adjusted weight slopes by collision type',ylabel='Death-rate change per 1,000 lb')
ax.legend(frameon=False); ax.grid(axis='y',alpha=.2)
save(fig,'02_q1_weight_slopes')

# Q2: adjusted and unadjusted rate ratios
q=read('q2_poisson.csv')
forest(q.model.tolist(),q['rate_ratio_per_0.1_SSF'],q.ci_low,q.ci_high,
       'Q2 | Static stability and rollover death rates','Rate ratio per 0.1 increase in SSF (95% CI)', '03_q2_ssf_rate_ratios',1)

# Q3: mean grouped CV classification metrics
q=read('q3_results.csv'); x=np.arange(len(q)); fig,ax=plt.subplots(figsize=(8,4.6))
for i,(col,lab,c) in enumerate([('accuracy','Accuracy',BLUE),('balanced_accuracy','Balanced accuracy',ORANGE),('roc_auc','ROC-AUC','#168477')]):
    ax.bar(x+(i-1)*.24,q[col],.24,label=lab,color=c)
ax.set_xticks(x,q.model); ax.set_ylim(0,1); ax.set(title='Q3 | Five-star rating prediction',ylabel='Mean cross-validation score')
ax.legend(frameon=False,bbox_to_anchor=(1.02,1),loc='upper left'); ax.grid(axis='y',alpha=.2)
save(fig,'04_q3_classification')

# Q4: within-class correlations, not pooled across classes
q=read('q4_correlations.csv'); y=np.arange(len(q)); fig,ax=plt.subplots(figsize=(8,5))
for i,(col,lab,c) in enumerate([('pearson_r','Pearson',BLUE),('weighted_pearson_r','Exposure-weighted',ORANGE),('year_adjusted_r','Year-adjusted','#168477')]):
    ax.barh(y+(i-1)*.24,q[col],.24,label=lab,color=c)
ax.set_yticks(y,[f'{label(c)} (n={n})' for c,n in zip(q['class'],q.n)]); ax.invert_yaxis(); ax.axvline(0,color='.4',lw=.8)
ax.set(title='Q4 | Fuel efficiency and death rates',xlabel='Within-class correlation',xlim=(-1,1)); ax.legend(frameon=False,bbox_to_anchor=(1.02,1),loc='upper left'); ax.grid(axis='x',alpha=.2)
save(fig,'05_q4_mpg_correlations')

# Q5: pooled exposure-weighted errors
q=read('q5_pooled_results.csv')
bars(q.model.tolist(),q.weighted_rmse.tolist(),'Q5 | Incremental value of crash-test ratings','Exposure-weighted RMSE (lower is better)','06_q5_rating_prediction')

# Q6: compare grouped and temporal RMSE
q=read('q6_model_comparison.csv'); t=read('q6_temporal_results.csv'); t=t[t.subset=='all_newer']
g=q.merge(t[['model','rmse']],on='model',suffixes=('_cv','_temporal')); x=np.arange(len(g)); fig,ax=plt.subplots(figsize=(9,5))
ax.bar(x-.19,g.rmse_cv,.38,label='Grouped CV',color=BLUE); ax.bar(x+.19,g.rmse_temporal,.38,label='Newer cohorts',color=ORANGE)
ax.set_xticks(x,[MODELS[m] for m in g.model],rotation=15,ha='right'); ax.set(title='Q6 | Predictive performance and temporal generalization',ylabel='RMSE (lower is better)'); ax.legend(frameon=False); ax.grid(axis='y',alpha=.2)
save(fig,'07_q6_model_comparison')

q=read('q6_predictions.csv'); fig,ax=plt.subplots(figsize=(6.5,6))
a=q.overall_death_rate; p=q.random_forest; lim=max(a.max(),p.max())*1.04
ax.scatter(a,p,s=18,alpha=.35,color=BLUE,edgecolors='none'); ax.plot([0,lim],[0,lim],ls='--',color='.4',label='Perfect prediction')
ax.set(xlim=(0,lim),ylim=(0,lim),aspect='equal',title='Q6 | Random forest out-of-fold predictions',xlabel='Observed driver death rate',ylabel='Predicted driver death rate'); ax.legend(frameon=False); ax.grid(alpha=.15)
save(fig,'08_q6_actual_vs_predicted')

q=read('q6_ablation_results.csv'); q=q[q.feature_set!='all_features'].sort_values('rmse_change',ascending=False)
bars([label(c) for c in q.feature_set],q.rmse_change.tolist(),'Q6 | Feature-group ablation','RMSE change versus full model (positive = worse)','09_q6_ablation')

# Supplementary figures
q=read('q6_feature_importance.csv'); q=q[q.model=='random_forest'].nlargest(10,'mean')
bars([label(c) for c in q.feature],q['mean'].tolist(),'Q6 | Random forest permutation importance','Mean held-out RMSE increase after shuffling','S01_q6_importance')
q=read('q3_feature_importance.csv'); q=q[q.model=='Random Forest'].sort_values('importance',ascending=False)
if not q.empty:
    bars([label(c) for c in q.feature],q.importance.tolist(),'Q3 | Random forest permutation importance','Mean held-out ROC-AUC decrease','S02_q3_importance')

# Preserve original fitted curves and ROC/Pareto plots; no vector source available.
for name in ['q1_splines.png','q2_scatter.png','q3_roc.png','q4_car.png','q4_luxury_car.png','q4_luxury_suv.png','q4_pickup.png','q4_suv.png','q4_wagon_minivan.png']:
    shutil.copy2(ROOT/name,OUT/('original_'+name))
print(f'Finished: {OUT}')
