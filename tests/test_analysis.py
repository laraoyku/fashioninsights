import pandas as pd
import pytest
from fashioninsights.analysis import load_reviews, summarize, topics, priorities, wilson, association, FIELDS

@pytest.fixture
def dataset(tmp_path):
    rows=[(10,25,'Too small','Returning it',1,0,2,'General','Tops','Blouses'),
          (10,30,'Great','Comfortable',5,1,1,'General','Tops','Blouses'),
          (20,45,'Poor quality','Too expensive',2,0,0,'General','Dresses','Dresses'),
          (20,60,None,None,4,1,0,'General','Dresses','Dresses'),
          (30,25,None,'Fine',9,1,0,'General','Tops','Knits')]
    path=tmp_path/'reviews.csv'; pd.DataFrame(rows,columns=FIELDS).to_csv(path,index=False)
    return load_reviews(path)

def test_validation(dataset):
    d,a=dataset; assert len(d)==4 and a['invalid_core_rows']==1 and a['text_available']==3

def test_group(dataset):
    d,_=dataset; t=summarize(d,'department_name'); assert list(t.reviews)==[2,2]; assert set(t.recommendation_pct)=={50}

def test_topics(dataset):
    d,_=dataset; t=topics(d).set_index('topic'); assert t.loc['Sizing / fit','low_pct']==50; assert t.loc['Comfort','other_mentions']==0

def test_priorities(dataset):
    d,_=dataset; assert priorities(d,2,50).priority.all(); assert priorities(d,3).empty

def test_wilson():
    lo,hi=wilson(0,10); assert lo==0 and 0<hi<1

def test_association(dataset):
    d,_=dataset; t=association(d,'department_name'); assert t['p']==1 and t['cramers_v']==0

def test_missing_schema(tmp_path):
    p=tmp_path/'bad.csv'; p.write_text('Rating\n5\n');
    with pytest.raises(ValueError,match='Missing columns'): load_reviews(p)

def test_dashboard(dataset):
    from dashboard import render
    d,a=dataset; page=render(d,a,{'department_name':['Tops']},True)
    assert 'SYNTHETIC DEMO' in page and '50.0%' in page and 'Download full product CSV' in page
    assert 'No reviews match' in render(d,a,{'department_name':['Not present']})
