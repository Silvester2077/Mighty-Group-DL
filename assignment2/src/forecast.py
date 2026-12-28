"""Part 3.2. Transfer average precision only to a comparable population."""
import math
import pandas as pd
from .handover import ART, require


def project(prevalence, recall, fpr):
    if not all(0<=x<=1 for x in (prevalence, recall, fpr)):
        raise ValueError('Rates must belong to [0, 1]')
    false = 10000*(1-prevalence)*fpr
    return 10000*prevalence*recall + false, false


def forecasts():
    rows = pd.concat([pd.read_csv(ART/f'{k}_metrics.csv') for k in ['url','log']])
    expected = {(m,s) for m in ('url_baseline','url_cnn','log_baseline','log_rnn')
                for s in (['all'] if m.startswith('url') else ['all','unseen'])}
    require(len(rows)==6 and set(zip(rows.model,rows.subset))==expected,'Missing or duplicate metrics')
    results = []
    for r in rows.itertuples():
        require(min(r.tp,r.fp,r.tn,r.fn)>=0 and r.tp+r.fp+r.tn+r.fn==r.n,'Bad matrix')
        require(0<=r.pr_auc<=1 and 0<=r.threshold<=1,'Bad AP or threshold')
        p = (r.tp+r.fn)/r.n
        require(math.isclose(r.recall,r.tp/(r.tp+r.fn)) and
                math.isclose(r.fpr,r.fp/(r.fp+r.tn)), 'Rate mismatch')
        alerts, false = project(p,r.recall,r.fpr)
        require(math.isclose(alerts,10000*(r.tp+r.fp)/r.n) and
                math.isclose(false,10000*r.fp/r.n),'Denominator mismatch')
        results.append(dict(model=r.model,subset=r.subset,n=r.n,prevalence=p,
            expected_ap=r.pr_auc,alerts_10k=alerts,false_10k=false,
            recall=r.recall,fpr=r.fpr,threshold=r.threshold))
    return pd.DataFrame(results)


def scenarios(frame):
    url = frame.loc[frame.model=='url_cnn'].iloc[0]
    return pd.DataFrame([dict(prevalence=p, alerts_10k=a, false_10k=f)
        for p in (.001,.01,.05,url.prevalence)
        for a,f in [project(p,url.recall,url.fpr)]])


def plot(frame):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    for ax,field,title in zip(axes,['alerts_10k','false_10k'],
                              ['All alerts per 10,000 inputs','False alerts per 10,000 inputs']):
        for i,(prefix,sub) in enumerate([('url','all'),('log','all'),('log','unseen')]):
            part=frame[frame.model.str.startswith(prefix)&(frame.subset==sub)]
            for baseline,offset,color in [(True,-.17,'#8192a7'),(False,.17,'#006b69')]:
                v=part.loc[part.model.str.endswith('baseline')==baseline,field].item()
                ax.barh(i+offset,v,height=.29,color=color,
                        label=('Baseline' if baseline else 'Neural') if not i else None)
                ax.annotate(f'{v:,.2f}',(v,i+offset),xytext=(4,0),textcoords='offset points',
                            va='center',fontsize=9)
        ax.set_yticks([0,1,2],['URL','HDFS','HDFS unseen'])
        ax.invert_yaxis()
        ax.set_xlim(0,frame[field].max()*1.32)
        ax.set_title(title,loc='left',fontsize=11,weight='bold',pad=10)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.grid(axis='x',alpha=.16)
    axes[0].legend(loc='lower right',fontsize=8,frameon=False)
    fig.suptitle('Forecast at each test group’s observed anomaly or phishing rate',fontsize=13)
    return fig


if __name__=='__main__':
    frame=forecasts()
    frame.to_csv(ART/'forecast.csv',index=False)
    scenarios(frame).to_csv(ART/'forecast_scenarios.csv',index=False)
    plot(frame).savefig(ART/'forecast.png',dpi=160)
    print(frame.round(6).to_string(index=False))
    print(scenarios(frame).round(4).to_string(index=False))
