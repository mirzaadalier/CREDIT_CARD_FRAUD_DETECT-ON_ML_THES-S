import time, json, numpy as np, pandas as pd, requests, joblib

df = pd.read_csv('test_ornekleri.csv')
ozellikler = json.load(open('ayarlar.json'))['ozellikler']
rng = np.random.default_rng(0)
ornek = df.sample(1000, random_state=0)
govdeler = [r[ozellikler].to_dict() for _, r in ornek.iterrows()]

def ozet(ad, ms):
    ms = np.array(ms)
    print(f"{ad:34s} ort {ms.mean():6.1f} | p50 {np.percentile(ms,50):6.1f} | p95 {np.percentile(ms,95):6.1f} | p99 {np.percentile(ms,99):6.1f} | maks {ms.max():6.1f} ms")

# 1) Yalnızca model (HTTP yok): tek satır predict_proba
model = joblib.load('model.joblib')
sure = []
for g in govdeler[:300]:
    t = time.perf_counter(); model.predict_proba(pd.DataFrame([g])[ozellikler]); sure.append((time.perf_counter()-t)*1000)
ozet('Sadece model (tek satır)', sure[20:])

# 2) Uçtan uca HTTP: istemci tarafında ölçülen toplam süre
s = requests.Session(); url = 'http://127.0.0.1:8000/predict'
for g in govdeler[:30]: s.post(url, json=g)                 # ısınma
toplam, ic = [], []
for g in govdeler:
    t = time.perf_counter(); r = s.post(url, json=g); toplam.append((time.perf_counter()-t)*1000); ic.append(r.json()['model_suresi_ms'])
ozet('API uçtan uca (1000 istek)', toplam)
ozet('API içi model süresi', ic)
print('örnek yanıt:', r.json())
