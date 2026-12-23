import json, time
import joblib, pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, create_model

AYAR = json.load(open('ayarlar.json'))
MODEL = joblib.load('model.joblib')
OZELLIKLER = AYAR['ozellikler']
ESIK = AYAR['esik']

# 30 özelliğin hepsi zorunlu: Time, V1..V28, Amount
Islem = create_model('Islem', **{ad: (float, ...) for ad in OZELLIKLER})
app = FastAPI(title='Kredi kartı sahtecilik skoru')

@app.get('/saglik')
def saglik():
    return {'durum': 'ok', 'esik': ESIK}

@app.post('/predict')
def predict(islem: Islem):
    baslangic = time.perf_counter()
    satir = pd.DataFrame([islem.model_dump()])[OZELLIKLER]     # sütun sırası eğitimdekiyle aynı
    olasilik = float(MODEL.predict_proba(satir)[0, 1])
    return {'sahtecilik_olasiligi': round(olasilik, 4),
            'karar': 'BLOKLA' if olasilik >= ESIK else 'ONAYLA',
            'model_suresi_ms': round((time.perf_counter() - baslangic) * 1000, 2)}
