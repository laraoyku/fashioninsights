"""Local dashboard using Python's standard HTTP server (no web framework required)."""
import argparse
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import pandas as pd
from fashioninsights.analysis import load_reviews, summarize, topics, priorities, RULES

CSS='''body{margin:0;background:#f7f6f3;color:#253337;font:15px system-ui,sans-serif}main{max-width:1120px;margin:auto;padding:30px}h1{font-size:38px;margin:0}h2{font-size:22px;margin-top:30px}p{line-height:1.55}.sub{color:#536568}.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:24px 0}.metric,section,form{background:white;border:1px solid #dfe4e2;border-radius:12px;padding:18px}.metric b{display:block;font-size:28px;color:#294c55}.metric span{color:#536568}form{display:flex;flex-wrap:wrap;gap:14px;align-items:end}label{display:flex;flex-direction:column;gap:5px;font-weight:600}select,input,button{padding:9px;border:1px solid #b9c9c8;border-radius:6px;background:white;font:inherit}button{background:#294c55;color:white;cursor:pointer}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:right;padding:8px;border-bottom:1px solid #e4e9e7}th:first-child,td:first-child{text-align:left}th{background:#e9efed}.scroll{overflow-x:auto}.bars{display:grid;gap:8px}.bar{display:grid;grid-template-columns:100px 1fr 65px;align-items:center;gap:10px}.track{background:#edf1ef;height:14px;border-radius:4px}.fill{height:100%;background:#527b7c;border-radius:4px}a{color:#294c55}.warning{background:#fff1d8;padding:12px;border-radius:8px}.nav{display:flex;gap:18px;flex-wrap:wrap}footer{margin-top:30px;color:#536568}'''

def esc(x): return html.escape(str(x),quote=True)

def table(frame):
    return '<div class="scroll">'+frame.round(2).to_html(index=False,escape=True,na_rep='—',border=0)+'</div>'

def select(name,label,values,current):
    return f'<label>{label}<select name="{name}">'+''.join(f'<option value="{esc(v)}"'+(' selected' if v==current else '')+f'>{esc(v)}</option>' for v in ['All']+sorted(values))+'</select></label>'

def render(data,audit,q,demo=False):
    selections={g:q.get(g,['All'])[0] for g in ['department_name','age_group']}
    subset=data
    for g,v in selections.items():
        if v!='All': subset=subset[subset[g]==v]
    try: minimum=max(1,min(1000,int(q.get('minimum',['30'])[0]))); threshold=max(0,min(100,float(q.get('threshold',['20'])[0])))
    except ValueError: minimum,threshold=30,20
    form='<form method="get">'+select('department_name','Department',list(data.department_name.unique()),selections['department_name'])+select('age_group','Age group',list(data.age_group.unique()),selections['age_group'])+f'<label>Minimum product reviews<input type="number" name="minimum" min="1" max="1000" value="{minimum}"></label><label>Low-rating threshold (%)<input type="number" name="threshold" min="0" max="100" value="{threshold}"></label><button>Apply filters</button><a href="/">Reset</a></form>'
    warning='<p class="warning">SYNTHETIC DEMO — software testing only; not customer evidence.</p>' if demo else ''
    base=f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>FashionInsights</title><style>{CSS}</style><main><h1>FashionInsights</h1><p class="sub">Customer satisfaction · Review-level decision support</p>{warning}{form}'
    if subset.empty: return base+'<p>No reviews match these filters.</p></main></html>'
    metrics=[('Reviews',f'{len(subset):,}'),('Mean rating',f'{subset.rating.mean():.2f}/5'),('Recommended',f'{subset.recommended_ind.mean():.1%}'),('Low ratings',f'{subset.low_rating.mean():.1%}')]
    base+='<div class="metrics">'+''.join(f'<div class="metric"><span>{k}</span><b>{v}</b></div>' for k,v in metrics)+'</div>'
    from urllib.parse import urlencode
    link=lambda name: '/?'+urlencode({**selections,'minimum':minimum,'threshold':threshold,'export':name})
    base+='<nav class="nav"><a href="#segments">Segments</a><a href="#signals">Complaint signals</a><a href="#products">Product priorities</a><a href="#audit">Data quality</a></nav><h2>Rating distribution</h2><section class="bars">'
    for star,count in subset.rating.value_counts().reindex(range(1,6),fill_value=0).items():
        base+=f'<div class="bar"><span>{star} stars</span><div class="track"><div class="fill" style="width:{100*count/len(subset):.2f}%"></div></div><b>{count:,}</b></div>'
    base+='</section><h2 id="segments">Department and age comparisons</h2><section><p>Recommendation share and 95% Wilson intervals; review counts are not customer counts.</p>'+table(summarize(subset,'department_name'))+table(summarize(subset,'age_group'))+f'<a href="{esc(link("segments"))}">Download department CSV</a></section>'
    base+='<h2 id="signals">Complaint signals</h2><section><p>Keyword matches are leads for manual review, not confirmed complaints. Text-bearing review denominators differ.</p>'+table(topics(subset))+f'<a href="{esc(link("topics"))}">Download signals CSV</a><details><summary>Matching rules</summary><ul>'+''.join(f'<li>{esc(k)}: <code>{esc(v)}</code></li>' for k,v in RULES.items())+'</ul></details></section>'
    base+='<h2 id="products">Product priorities</h2><section><p>Flagged products meet the selected review-count and low-rating thresholds. Review these items before changing the assortment.</p>'+table(priorities(subset,minimum,threshold).head(50))+f'<a href="{esc(link("products"))}">Download full product CSV</a></section>'
    base+='<h2 id="audit">Input data quality</h2><section>'+table(pd.DataFrame([(k,v) for k,v in audit.items() if k!='missing_by_column'],columns=['Check','Count']))+table(pd.DataFrame(audit['missing_by_column'].items(),columns=['Field','Missing']))+'</section><footer>FashionInsights | One row = one review. No machine learning.</footer></main></html>'
    return base

def make_handler(data,audit,demo=False):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url=urlparse(self.path); q=parse_qs(url.query)
            if url.path!='/': self.send_error(404); return
            if 'export' in q:
                sub=data
                for g in ['department_name','age_group']:
                    v=q.get(g,['All'])[0]
                    if v!='All': sub=sub[sub[g]==v]
                try: minimum=max(1,min(1000,int(q.get('minimum',['30'])[0]))); threshold=max(0,min(100,float(q.get('threshold',['20'])[0])))
                except ValueError: minimum,threshold=30,20
                kind=q['export'][0]
                funcs={'segments':lambda:summarize(sub,'department_name'),'topics':lambda:topics(sub),'products':lambda:priorities(sub,minimum,threshold)}
                if kind not in funcs: self.send_error(400); return
                body=funcs[kind]().to_csv(index=False).encode(); self.send_response(200); self.send_header('Content-Type','text/csv; charset=utf-8'); self.send_header('Content-Disposition',f'attachment; filename="{kind}.csv"')
            else:
                body=render(data,audit,q,demo).encode(); self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
    return Handler

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/reviews.csv'); p.add_argument('--port',type=int,default=8000); p.add_argument('--demo',action='store_true'); a=p.parse_args()
    if a.demo:
        from demo_data import create
        a.data=create()
    d,audit=load_reviews(a.data); print(f'Dashboard: http://127.0.0.1:{a.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',a.port),make_handler(d,audit,a.demo)).serve_forever()
