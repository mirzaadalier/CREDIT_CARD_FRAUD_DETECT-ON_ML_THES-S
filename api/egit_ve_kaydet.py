"""Seçilen modeli (class_weight'li Random Forest) eğitir ve API'nin yükleyeceği dosyaya kaydeder.
Eşik, Adım 3'te yalnızca eğitim verisinin çapraz doğrulamasında seçildi (FP maliyeti 20 € senaryosu)."""
import json, joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

SEED = 42
df = pd.read_csv('creditcard.csv')
y = df['Class']; X = df.drop('Class', axis=1)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

model = Pipeline([
    ('scale', ColumnTransformer([('rs', RobustScaler(), ['Amount', 'Time'])], remainder='passthrough')),
    ('clf', RandomForestClassifier(n_estimators=100, max_depth=50, criterion='entropy',
                                   class_weight='balanced_subsample', random_state=SEED, n_jobs=2)),
]).fit(Xtr, ytr)
model.named_steps['clf'].n_jobs = 1          # tek satırlık tahminde iş parçacığı yükünden kaçınmak için
joblib.dump(model, 'api/model.joblib')
json.dump({'esik': 0.23, 'ozellikler': list(X.columns), 'aciklama': 'class_weight RF; FP maliyeti 20 EUR senaryosu'},
          open('api/ayarlar.json', 'w'), ensure_ascii=False)
Xte.assign(Class=yte).to_csv('api/test_ornekleri.csv', index=False)   # gecikme ölçümü için gerçek test satırları
print('kaydedildi; test satırı:', len(Xte))
