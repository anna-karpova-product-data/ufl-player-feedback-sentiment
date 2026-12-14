import re,json
from pathlib import Path
import numpy as np,pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from langdetect import detect_langs,DetectorFactory
DetectorFactory.seed=42
root=Path(__file__).resolve().parent
posts=pd.read_csv(root/'input/ufl_reddit_posts_partial.csv').fillna('');comments=pd.read_csv(root/'input/ufl_reddit_comments_partial.csv').fillna('')
patterns={
'gameplay':r'\b(gameplay|game\s*play|passing|passes|pass|through.?ball|dribbl\w*|defend\w*|defen[cs]e|defenders?|goalkeep\w*|keepers?|\bgk\b|shoot\w*|shots?|tackl\w*|movement|intercept\w*|input\s*lag|matchmaking|\bping\b|game\s*mechanic\w*|cross(?:es|ing)?|headers?|rebound\w*|responsiv\w*|scripting|\bscripted\b)\b',
'meta':r'\b(squads?|lineup|line.up|roster|cards?|packs?|store|shop|market|transfers?|currenc\w*|\bcoins?\b|\bcp\b|\blp\b|particles?|fragments?|rewards?|battle\s*pass|team\s*pass|pass\s*price|pay.to.win|\bp2w\b|\bf2p\b|free.to.play|monetiz\w*|monetis\w*|prices?|costs?|pricing|grind\w*|progression|\bupgrade\w*|\bmastery\b|squad\s*swap\w*|trade\w*|licenses?|licences?)\b'}
# Score only text segments explicitly mentioning each aspect; a contribution counts once per category.
regexes={k:re.compile(v,re.I) for k,v in patterns.items()}
def language(text):
 if len(re.findall(r'[A-Za-z]',text))<20:return 'short_or_unknown'
 try:
  candidates=detect_langs(text[:3000]);top=candidates[0]
  return 'en' if top.lang=='en' and top.prob>=.80 else 'other_or_uncertain'
 except Exception:return 'other_or_uncertain'

def split(text):
 return [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+',text) if s.strip()]

an=SentimentIntensityAnalyzer();data=[];exclusions=[]
for kind,frame in [('post',posts),('comment',comments)]:
 for _,row in frame.iterrows():
  body=str(row.get('body',''));title=str(row.get('title',''));text=(title+'\n'+body).strip() if kind=='post' else body.strip()
  rec={'kind':kind,'id':str(row['id']),'created_utc':row['created_utc'],'week_start_utc':row['week_start_utc'],'url':row['url']}
  if body.strip() in ('[removed]','[deleted]'):exclusions.append({**rec,'reason':'removed_or_deleted'});continue
  if len(text)<5:exclusions.append({**rec,'reason':'empty_or_too_short'});continue
  if kind=='comment' and str(row.get('distinguished','')).strip() in ('moderator','admin'):exclusions.append({**rec,'reason':'distinguished_mod_admin'});continue
  if kind=='post' and re.match(r'^(update notes|patch notes|scheduled maintenance)',title.strip(),re.I):exclusions.append({**rec,'reason':'official_patch_note_title'});continue
  lang=language(text)
  if lang!='en':exclusions.append({**rec,'reason':lang});continue
  segments=split(text)
  for category,rgx in regexes.items():
   matched=[s for s in segments if rgx.search(s)]
   if not matched:continue
   compounds=[an.polarity_scores(s)['compound'] for s in matched];mean=float(np.mean(compounds));pos=any(c>=.05 for c in compounds);neg=any(c<=-.05 for c in compounds)
   # Mixed is tracked separately; ordinary positive/negative are aggregate mean classifications.
   label='mixed' if pos and neg else ('positive' if mean>=.05 else ('negative' if mean<=-.05 else 'neutral'))
   data.append({**rec,'category':category,'score':round(mean,4),'label':label,'matched_segments':len(matched),'matched_text':' | '.join(matched)[:4000]})

df=pd.DataFrame(data);df.to_csv(root/'ufl_model_predictions.csv',index=False,encoding='utf-8-sig');pd.DataFrame(exclusions).to_csv(root/'ufl_model_exclusions.csv',index=False,encoding='utf-8-sig')
coverage=pd.read_csv(root/'input/ufl_partial_coverage.csv');summ=[]
for _,w in coverage.iterrows():
 for cat in ('gameplay','meta'):
  d=df[(df.week_start_utc==w.week_start_utc)&(df.category==cat)];n=len(d);p=int((d.label=='positive').sum());negative=int((d.label=='negative').sum());mix=int((d.label=='mixed').sum());neutral=int((d.label=='neutral').sum())
  summ.append({'week_start_utc':w.week_start_utc,'week_end_utc':(pd.to_datetime(w.week_start_utc)+pd.Timedelta(days=6)).strftime('%Y-%m-%d'),'category':cat,'n':n,'positive':p,'negative':negative,'mixed':mix,'neutral':neutral,'net_sentiment_pct':round(100*(p-negative)/n,1) if n else None,'partial_week':w.week_start_utc=='2026-12-10','coverage':'partial_or_unverified','posts_observed':w.posts_observed,'comments_observed':w.comments_observed})
weekly=pd.DataFrame(summ);weekly.to_csv(root/'ufl_model_weekly.csv',index=False,encoding='utf-8-sig')
ex=pd.DataFrame(exclusions)
print('n raw',len(posts),len(comments),'unique items tagged',df[['kind','id']].drop_duplicates().shape[0],'category labels',len(df));print('excluded',ex.reason.value_counts().to_dict());print('labels',df.groupby(['category','label']).size().to_dict());print(weekly.to_string(index=False))
# Fixed, reproducible audit sample for human inspection; no model tuning on these examples.
df.sample(n=min(35,len(df)),random_state=739)[['kind','id','category','label','score','matched_text']].to_csv(root/'audit_candidates.csv',index=False,encoding='utf-8-sig')
