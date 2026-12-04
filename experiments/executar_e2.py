import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import argparse,json,time
from caminhos import E2, MODELING_NOTEBOOK
from concurrent.futures import ProcessPoolExecutor
notebook = json.loads(MODELING_NOTEBOOK.read_text(encoding='utf-8'))
# Reutiliza configuração, dados, transformadores, pipelines e modelos do notebook.
for i in [1, 2, 4, 5, 7]:
 exec(compile(''.join(notebook['cells'][i]['source']), str(MODELING_NOTEBOOK), 'exec'))
raw={s:TratarCensura(s)._converter(X) for s in TRATAMENTOS}
outer=list(StratifiedKFold(n_splits=10,shuffle=True,random_state=42).split(X,y))
def run(task):
 fold,inner,train,test,names,out=task
 path=out/f'{names[0]}_f{fold:02d}_i{inner:02d}.csv'
 if path.exists(): return str(path)
 rows=[];yt=y.iloc[train].to_numpy();yv=y.iloc[test].to_numpy()
 for si,s in enumerate(TRATAMENTOS):
  imp=SimpleImputer(strategy='median');a=imp.fit_transform(raw[s][train]);b=imp.transform(raw[s][test])
  for ni,norm in enumerate(NORMALIZACOES):
   sc={'nenhuma':None,'standard':StandardScaler(),'minmax':MinMaxScaler(),'robust':RobustScaler()}[norm]
   c,d=(a,b) if sc is None else (sc.fit_transform(a),sc.transform(b))
   for ri,red in enumerate(REDUCOES):
    r={'nenhuma':None,'select_kbest':SelectKBest(score_func=partial(mutual_info_classif,random_state=42),k=7),'pca95':PCA(n_components=.95,svd_solver='full')}[red]
    e,f=(c,d) if r is None else (r.fit_transform(c,yt),r.transform(d))
    for bi,bal in enumerate(BALANCEAMENTOS):
     sampler={'nenhum':None,'smote':SMOTE(random_state=42,k_neighbors=5),'undersampling':RandomUnderSampler(random_state=42)}[bal]
     g,h=(e,yt) if sampler is None else sampler.fit_resample(e,yt)
     pid=si*36+ni*9+ri*3+bi
     for nome in names:
      m=clone(modelos[nome][0]);t=time.perf_counter();m.fit(g,h);pred=m.predict(f);score=m.predict_proba(f)[:,1]
      rows.append(dict(fold=fold,inner=inner,pid=pid,modelo=nome,f1=f1_score(yv,pred,zero_division=0),auc=roc_auc_score(yv,score),fit_predict_seconds=time.perf_counter()-t))
 tmp = path.with_suffix(f'.{os.getpid()}.tmp')
 pd.DataFrame(rows).to_csv(tmp,index=False)
 tmp.replace(path)
 return str(path)
if __name__=='__main__':
 parser = argparse.ArgumentParser(description='Busca de pipelines de E2.')
 parser.add_argument('limit', nargs='?', type=int, help='Limita o número de tarefas para teste.')
 parser.add_argument('--out', type=Path, default=E2)
 args = parser.parse_args()
 args.out.mkdir(parents=True, exist_ok=True)
 tasks=[]
 groups=[['NB','DT','LR','kNN'],['MLP'],['AdaBoost'],['Bagging'],['RF'],['XGBoost']]
 for names in groups:
  for fold,(tr,te) in enumerate(outer):
   for inner,(a,b) in enumerate(StratifiedKFold(n_splits=5,shuffle=True,random_state=42+fold).split(X.iloc[tr],y.iloc[tr])):tasks.append((fold,inner,tr[a],tr[b],names,args.out))
 if args.limit is not None: tasks=tasks[:args.limit]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for result in pool.map(run,tasks): print(result,flush=True)
