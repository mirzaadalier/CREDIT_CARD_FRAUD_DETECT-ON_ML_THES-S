import sys, time, json
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
df = pd.read_csv('creditcard.csv')
y = df['Class']; X = df.drop('Class', axis=1)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)

def scaler():
    return ('scale', ColumnTransformer([('rs', RobustScaler(), ['Amount', 'Time'])], remainder='passthrough'))

def rf(**kw):  # tezdeki en iyi ayar: n_estimators=100, max_depth=50, criterion=entropy
    return RandomForestClassifier(n_estimators=100, max_depth=50, criterion='entropy', random_state=seed, n_jobs=2, **kw)

yontemler = {
    'SMOTE yok':        ImbPipeline([scaler(), ('clf', rf())]),
    'class_weight':     ImbPipeline([scaler(), ('clf', rf(class_weight='balanced_subsample'))]),
    'SMOTE':            ImbPipeline([scaler(), ('smote', SMOTE(random_state=seed)), ('clf', rf())]),
}
sonuc = []
for ad, m in yontemler.items():
    t = time.time(); m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]; yp = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, yp).ravel()
    r = dict(seed=seed, yontem=ad, PR_AUC=round(average_precision_score(yte, p), 4), precision=round(precision_score(yte, yp), 4),
             recall=round(recall_score(yte, yp), 4), F1=round(f1_score(yte, yp), 4), MCC=round(matthews_corrcoef(yte, yp), 4),
             TP=int(tp), FP=int(fp), FN=int(fn), sure_sn=round(time.time() - t))
    print(r, flush=True); sonuc.append(r)
json.dump(sonuc, open(f'adim2_sonuc_seed{seed}.json', 'w'), ensure_ascii=False)
