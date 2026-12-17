"""Deterministic review analysis; one row represents one review."""
import re
import math
from pathlib import Path
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact

FIELDS = ['clothing_id','age','title','review_text','rating','recommended_ind',
          'positive_feedback_count','division_name','department_name','class_name']
RULES = {
    'Sizing / fit': r'\b(?:runs? (?:small|large|big)|too (?:small|big|large|tight|loose|short|long)|size[ds]? (?:up|down)|ill.fitting)\b',
    'Fabric / quality': r'\b(?:cheap (?:fabric|material)|poor quality|see.through|thin (?:fabric|material)|pilling|pilled|torn|ripped|holes?|fraying)\b',
    'Comfort': r'\b(?:uncomfortable|itchy|scratchy|irritating|restrictive)\b',
    'Colour / appearance': r'\b(?:wrong colou?r|not as pictured|different colou?r|misleading|looks? cheap)\b',
    'Price / value': r'\b(?:overpriced|too expensive|not worth|poor value)\b',
    'Return intention': r'\b(?:return(?:ing|ed)? (?:it|this|them)|send(?:ing)? (?:it|this|them) back|going back)\b',
}


def load_reviews(path):
    raw = pd.read_csv(path)
    raw.columns = [re.sub(r'\s+', '_', str(c).strip().lower()) for c in raw.columns]
    missing = set(FIELDS) - set(raw.columns)
    if missing:
        raise ValueError(f'Missing columns: {", ".join(sorted(missing))}')
    data = raw[FIELDS].copy()
    for col in ['clothing_id','age','rating','recommended_ind','positive_feedback_count']:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    for col in ['title','review_text','division_name','department_name','class_name']:
        data[col] = data[col].astype('string').str.strip().replace('', pd.NA)
    valid = (data.rating.isin(range(1,6)) & data.recommended_ind.isin([0,1]) &
             data.clothing_id.notna() & data.clothing_id.ge(0) & data.clothing_id.mod(1).eq(0))
    audit = {'raw_rows':len(data), 'invalid_core_rows':int((~valid).sum()),
             'missing_by_column':{k:int(v) for k,v in data.isna().sum().items()}}
    data = data.loc[valid].copy()
    audit['exact_duplicate_candidates'] = int(data.duplicated().sum())
    # Keep identical reviews: without a review/customer identifier, duplication is uncertain.
    data['age'] = data.age.where(data.age.between(18,99) & data.age.mod(1).eq(0))
    data['positive_feedback_count'] = data.positive_feedback_count.where(data.positive_feedback_count.ge(0))
    data['age_group'] = pd.cut(data.age, [17,29,39,49,59,99], labels=['18–29','30–39','40–49','50–59','60+']).astype('string').fillna('Unknown')
    for col in ['division_name','department_name','class_name']:
        data[col] = data[col].fillna('Unknown')
    data['has_text'] = data.title.notna() | data.review_text.notna()
    text = data.title.fillna('') + ' ' + data.review_text.fillna('')
    data['low_rating'] = data.rating.le(2)
    for name, pattern in RULES.items():
        data[name] = text.str.contains(pattern, flags=re.I, regex=True, na=False)
    audit['retained_rows'] = len(data)
    audit['text_available'] = int(data.has_text.sum())
    if data.empty:
        raise ValueError('No valid reviews remain.')
    return data, audit


def wilson(k, n):
    if n == 0:
        return float('nan'), float('nan')
    p, z = k/n, 1.959963984540054
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0,center-half), min(1,center+half)


def summarize(data, group):
    out = data.groupby(group, observed=True).agg(reviews=('rating','size'),
        mean_rating=('rating','mean'), recommended=('recommended_ind','sum'),
        low_ratings=('low_rating','sum')).reset_index()
    out['recommendation_pct'] = 100*out.recommended/out.reviews
    out['low_rating_pct'] = 100*out.low_ratings/out.reviews
    bounds = [wilson(k,n) for k,n in zip(out.recommended,out.reviews)]
    out['ci_low_pct'] = [100*x[0] for x in bounds]
    out['ci_high_pct'] = [100*x[1] for x in bounds]
    return out.sort_values('reviews', ascending=False)


def topics(data):
    text = data[data.has_text]
    low = text[text.low_rating]
    high = text[~text.low_rating]
    rows = []
    for name in RULES:
        a, c = int(low[name].sum()), int(high[name].sum())
        rows.append({'topic':name, 'low_mentions':a, 'other_mentions':c,
                     'low_text_n':len(low),'other_text_n':len(high),
                     'low_pct':100*a/len(low) if len(low) else None,
                     'other_pct':100*c/len(high) if len(high) else None})
    return pd.DataFrame(rows).sort_values('low_mentions',ascending=False)


def association(data, group):
    tab = pd.crosstab(data[group],data.recommended_ind)
    if tab.shape[0]<2 or tab.shape[1]<2:
        return {'group':group,'status':'insufficient variation'}
    chi,p,dof,expected = chi2_contingency(tab, correction=False)
    n = int(tab.to_numpy().sum())
    return {'group':group,'status':'exploratory' if expected.min()>=5 else 'sparse: interpret cautiously',
            'n':n,'chi2':float(chi),'p':float(p),'df':int(dof),
            'cramers_v':math.sqrt(chi/(n*min(tab.shape[0]-1,tab.shape[1]-1))),
            'min_expected':float(expected.min())}


def priorities(data, min_reviews=30, threshold=20):
    out = summarize(data,'clothing_id')
    out = out[out.reviews.ge(min_reviews)].copy()
    out['priority'] = out.low_rating_pct.ge(threshold)
    return out.sort_values(['priority','low_ratings','low_rating_pct'],ascending=False)
