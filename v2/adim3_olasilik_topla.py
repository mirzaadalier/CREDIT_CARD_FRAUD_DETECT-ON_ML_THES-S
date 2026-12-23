"""Adım 3a: Bir yöntem için (1) eğitim verisinde 3 katlı çapraz doğrulamayla 'görmediği satır' olasılıkları,
(2) tüm eğitimle eğitilip test olasılıkları. Hiçbir eşik burada seçilmez."""
import sys, time
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

yontem = sys.argv[1]            # smote_yok | class_weight | smote
SEED = 42
df = pd.read_csv('creditcard.csv')
y = df['Class'].values; X = df.drop('Class', axis=1)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

def kur():
    adimlar = [('scale', ColumnTransformer([('rs', RobustScaler(), ['Amount', 'Time'])], remainder='passthrough'))]
    kw = dict(n_estimators=100, max_depth=50, criterion='entropy', random_state=SEED, n_jobs=2)
    if yontem == 'class_weight': kw['class_weight'] = 'balanced_subsample'
    if yontem == 'smote': adimlar.append(('smote', SMOTE(random_state=SEED)))
    adimlar.append(('clf', RandomForestClassifier(**kw)))
    return ImbPipeline(adimlar)

t0 = time.time()
oof = np.zeros(len(Xtr))
for k, (a, b) in enumerate(StratifiedKFold(3, shuffle=True, random_state=SEED).split(Xtr, ytr)):
    m = kur().fit(Xtr.iloc[a], ytr[a])            # SMOTE/ölçekleyici SADECE bu katın eğitim kısmında
    oof[b] = m.predict_proba(Xtr.iloc[b])[:, 1]
    print(f'{yontem}: kat {k+1}/3 bitti ({time.time()-t0:.0f} sn)', flush=True)
m = kur().fit(Xtr, ytr)
pte = m.predict_proba(Xte)[:, 1]
np.savez(f'adim3_{yontem}.npz', oof=oof, ytr=ytr, amt_tr=Xtr['Amount'].values, pte=pte, yte=yte, amt_te=Xte['Amount'].values)
print(f'{yontem}: tamam ({time.time()-t0:.0f} sn)', flush=True)
