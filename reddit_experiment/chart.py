from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
p=Path(__file__).parent;d=pd.read_csv(p/'ufl_model_weekly.csv');weeks=sorted(d.week_start_utc.unique());x=np.arange(len(weeks))
fig,(ax,bx)=plt.subplots(2,1,figsize=(14,8),sharex=True,gridspec_kw={'height_ratios':[2,1]})
for offset,cat,c,label in [(-.12,'gameplay','#2143e7','Геймплей'),(.12,'meta','#a41fc8','Мета')]:
 v=d[d.category==cat].set_index('week_start_utc').loc[weeks]; scores=v.net_sentiment_pct.to_numpy();ax.scatter(x+offset,scores,color=c,alpha=0.7,s=55,label=label,zorder=3)
 for xx,yy,n in zip(x+offset,scores,v.n):
  if n:ax.annotate(str(n),(xx,yy),xytext=(0,7 if offset<0 else -13),textcoords='offset points',ha='center',fontsize=8,color=c)
 bx.bar(x+offset,v.n,width=.23,color=c,alpha=0.7,label=label)
ax.axhline(0,color='gray',lw=.8);ax.set_ylim(-105,105);ax.set_yticks([-100,-50,0,50,100]);ax.set_ylabel('Net sentiment, %');ax.grid(axis='y',alpha=.2);ax.legend(loc='upper left');ax.set_title('UFL Reddit: экспериментальная оценка неполной выгрузки\nМодель часто ошибается: 13 из 27 совпадений с ручной проверкой',loc='left',fontweight='bold')
bx.set_ylabel('Записей в категории');bx.set_xticks(x);bx.set_xticklabels([pd.to_datetime(w).strftime('%d.%m') for w in weeks],rotation=45);bx.set_xlabel('Четверг, начало недели (UTC), 2026');bx.grid(axis='y',alpha=.2)
fig.text(.1,.02,'Числа над точками — n. Нет точки = нет обработанных данных. Недели несопоставимы по охвату; 10.12 неполная.',fontsize=9)
fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(p/'ufl_vader_experimental.png',dpi=180)
