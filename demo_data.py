"""Generate synthetic records for smoke testing only; never use as research evidence."""
from pathlib import Path
import pandas as pd
from fashioninsights.analysis import FIELDS

def create(path='data/demo.csv'):
    rows=[]
    for i in range(120):
        dept,cls=[('Tops','Blouses'),('Dresses','Dresses'),('Bottoms','Pants')][i%3]
        low=i%7 in (0,1)
        phrase=['Too small','Poor quality','Too expensive','Itchy','Not as pictured','Returning it'][i%6] if low else 'Fits well and feels comfortable'
        rows.append((100+i%3,20+i%50,'Demo review',phrase,2 if low else 5,0 if low else 1,i%4,'General',dept,cls))
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows,columns=FIELDS).to_csv(path,index=False)
    return path
if __name__=='__main__': print(create())
