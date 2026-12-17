import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fashioninsights.analysis import load_reviews, summarize, topics, association, priorities


def run(path, out):
    out = Path(out); out.mkdir(parents=True,exist_ok=True)
    data,audit = load_reviews(path)
    summary = {'source':str(path),'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
               'audit':audit,'mean_rating':float(data.rating.mean()),
               'recommendation_pct':float(100*data.recommended_ind.mean()),
               'low_rating_pct':float(100*data.low_rating.mean()),
               'products':int(data.clothing_id.nunique()),
               'ratings':{str(k):int(v) for k,v in data.rating.value_counts().sort_index().items()},
               'tests':[association(data[data[g]!='Unknown'],g) for g in ['department_name','age_group']]}
    for t in summary['tests']:
        if 'p' in t: t['p_bonferroni'] = min(1,2*t['p'])
    for group in ['department_name','class_name','age_group']:
        summarize(data,group).to_csv(out/f'{group}.csv',index=False)
    topics(data).to_csv(out/'topics.csv',index=False)
    priorities(data).to_csv(out/'products.csv',index=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(7,3.8)); data.rating.value_counts().reindex(range(1,6),fill_value=0).plot.bar(ax=ax,color='#375a63'); ax.set(xlabel='Stars',ylabel='Review count',title='Rating distribution'); ax.tick_params(axis='x',rotation=0); fig.tight_layout(); fig.savefig(out/'ratings.png',dpi=180); plt.close(fig)
    dep=summarize(data,'department_name').sort_values('recommendation_pct'); fig,ax=plt.subplots(figsize=(7,4)); ax.barh(dep.department_name,dep.recommendation_pct,color='#375a63'); ax.set(xlim=(0,100),xlabel='Recommendation (%)',title='Recommendation by department'); fig.tight_layout(); fig.savefig(out/'departments.png',dpi=180); plt.close(fig)
    t=topics(data).set_index('topic')[['low_pct','other_pct']]; fig,ax=plt.subplots(figsize=(7,4)); t.plot.barh(ax=ax,color=['#a85246','#375a63']); ax.set(xlabel='Share of text-bearing reviews (%)',title='Rule-based complaint signals'); ax.legend(['1–2 stars','3–5 stars']); fig.tight_layout(); fig.savefig(out/'topics.png',dpi=180); plt.close(fig)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--data',default='data/reviews.csv'); parser.add_argument('--out',default='results'); a=parser.parse_args(); run(a.data,a.out)
