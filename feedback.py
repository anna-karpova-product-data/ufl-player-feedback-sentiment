"""Sentiment analysis of fictional English football-game feedback."""
from __future__ import annotations
import argparse,json,re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.pipeline import make_pipeline

# Written for this synthetic demonstration. None are actual UFL player reviews.
TRAIN=[
('matchmaking feels fair and enjoyable','positive'),('the controls are smooth and responsive','positive'),('performance is stable and excellent','positive'),('the prices seem reasonable and good','positive'),('excellent matchmaking makes matches fun','positive'),('the controls feel great','positive'),('good performance without lag','positive'),('the store is enjoyable and fair','positive'),('great match balance','positive'),
('matchmaking feels unfair and frustrating','negative'),('the controls are slow and unresponsive','negative'),('performance is unstable and awful','negative'),('the prices seem expensive and bad','negative'),('terrible matchmaking ruins matches','negative'),('the controls feel terrible','negative'),('bad performance with lag','negative'),('the store is frustrating and unfair','negative'),('awful match balance','negative'),
('matchmaking uses a rating system','neutral'),('the controls are in the settings','neutral'),('performance varies by device','neutral'),('prices are listed in the store','neutral'),('the match uses ranked rules','neutral'),('controls are shown before kickoff','neutral'),('the store contains several packs','neutral'),('the game has matchmaking','neutral'),('performance is measured per match','neutral')]
TEST=[('the controls are excellent','positive'),('matchmaking is good','positive'),('the store feels fair','positive'),('controls are frustrating','negative'),('matchmaking is awful','negative'),('the prices are terrible','negative'),('the store has several prices','neutral'),('matchmaking uses ranked rules','neutral'),('performance varies by match','neutral'),('great another laggy match','negative'),('not good controls','negative'),('good controls but awful matchmaking','mixed')]

def deduplicate(rows):
    seen=set();out=[]
    for text,label in rows:
        key=re.sub(r'\s+',' ',text.lower()).strip()
        if key not in seen:seen.add(key);out.append((text,label))
    return out

def topic(text):
    t=text.lower();mapping={'matchmaking':['matchmaking','match balance'],'controls':['controls'],'performance':['performance','lag'],'monetization':['price','store','packs']}
    return [name for name,terms in mapping.items() if any(word in t for word in terms)] or ['unclassified']

def evaluate():
    train=deduplicate(TRAIN);test=deduplicate(TEST)
    if set(x for x,_ in train)&set(x for x,_ in test):raise ValueError('Exact duplicate across splits')
    # Mixed is intentionally excluded from 3-class metrics and evaluated separately.
    ordinary=[r for r in test if r[1]!='mixed'];x=[t for t,_ in ordinary];y=[v for _,v in ordinary]
    labels=['negative','neutral','positive'];baseline=['neutral']*len(y)
    model=make_pipeline(TfidfVectorizer(ngram_range=(1,2)),LogisticRegression(max_iter=1000,random_state=42))
    model.fit([t for t,_ in train],[v for _,v in train]);pred=model.predict(x)
    return {'train_n':len(train),'ordinary_test_n':len(ordinary),'mixed_n':len(test)-len(ordinary),'labels':labels,
            'baseline_macro_f1':round(classification_report(y,baseline,labels=labels,output_dict=True,zero_division=0)['macro avg']['f1-score'],4),
            'model_macro_f1':round(classification_report(y,pred,labels=labels,output_dict=True,zero_division=0)['macro avg']['f1-score'],4),
            'confusion_matrix':confusion_matrix(y,pred,labels=labels).tolist(),
            'examples':[{'text':text,'true':truth,'predicted':str(p),'topics':topic(text)} for (text,truth),p in zip(ordinary,pred)],
            'mixed_prediction':str(model.predict([r[0] for r in test if r[1]=='mixed'])[0])}

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='results/metrics.json');a=p.parse_args(); result=evaluate();out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
