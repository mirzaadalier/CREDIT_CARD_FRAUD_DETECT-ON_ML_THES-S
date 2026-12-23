import numpy as np, pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

df = pd.read_csv('creditcard.csv')
y = df['Class']; X = df.drop('Class', axis=1)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 1) Ölçekleyicinin öğrendiği sayılar: tüm veri vs sadece eğitim
for col in ['Amount', 'Time']:
    a = RobustScaler().fit(df[[col]]); b = RobustScaler().fit(Xtr[[col]])
    print(f"{col:6s} merkez(medyan) tüm={a.center_[0]:.4f} eğitim={b.center_[0]:.4f} | ölçek(IQR) tüm={a.scale_[0]:.4f} eğitim={b.scale_[0]:.4f}")

# 2) ESKİ YOL: ölçekle -> böl (sızıntılı)   |   YENİ YOL: böl -> pipeline içinde ölçekle
def eski_yol():
    Xs = X.copy()
    for col in ['Amount', 'Time']:
        Xs[col] = RobustScaler().fit_transform(Xs[[col]])
    a, b, c, d = train_test_split(Xs, y, test_size=0.2, random_state=42, stratify=y)
    m = ImbPipeline([('smote', SMOTE(random_state=42)), ('clf', LogisticRegression(max_iter=1000, random_state=42))])
    m.fit(a, c); return average_precision_score(d, m.predict_proba(b)[:, 1])

def yeni_yol():
    from sklearn.compose import ColumnTransformer
    ct = ColumnTransformer([('rs', RobustScaler(), ['Amount', 'Time'])], remainder='passthrough')
    m = ImbPipeline([('scale', ct), ('smote', SMOTE(random_state=42)), ('clf', LogisticRegression(max_iter=1000, random_state=42))])
    m.fit(Xtr, ytr); return average_precision_score(yte, m.predict_proba(Xte)[:, 1])

print(f"\nLojistik Regresyon PR-AUC  | eski yol (sızıntılı): {eski_yol():.4f}  | yeni yol (pipeline): {yeni_yol():.4f}")
