"""Adım 3c: Yöntemler arası maliyet farkının test setindeki belirsizliği (eşleştirilmiş bootstrap).
Not: Bu yalnızca test setinin örnekleme gürültüsünü ölçer; eğitimin rastgeleliğini ölçmez."""
import numpy as np, pandas as pd
res = pd.read_csv('adim3_sonuclar.csv')
ad2dosya = {'SMOTE yok': 'smote_yok', 'class_weight': 'class_weight', 'SMOTE': 'smote'}
D = {a: np.load(f'adim3_{f}.npz') for a, f in ad2dosya.items()}
y = D['SMOTE yok']['yte']; amt = D['SMOTE yok']['amt_te']
rng = np.random.default_rng(0); B = 2000; n = len(y)
idx = rng.integers(0, n, size=(B, n))
def maliyetler(ad, esik, fp_m):
    t = D[ad]['pte'] >= esik
    per = ((~t) & (y == 1)) * amt + (t & (y == 0)) * fp_m
    return per[idx].sum(axis=1)
for fp_m in [5, 20, 50]:
    sub = res[res.FP_maliyeti == fp_m].set_index('yontem')
    c = {a: maliyetler(a, sub.loc[a, 'secilen_esik'], fp_m) for a in ad2dosya}
    print(f"\nFP maliyeti = {fp_m} EUR (95% aralık, {B} yeniden örnekleme)")
    for a in c: print(f"  {a:13s} ort {c[a].mean():7.0f}  [{np.percentile(c[a],2.5):6.0f} - {np.percentile(c[a],97.5):6.0f}]")
    for a, b in [('SMOTE', 'SMOTE yok'), ('class_weight', 'SMOTE yok'), ('SMOTE', 'class_weight')]:
        d = c[a] - c[b]; lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"  fark {a} - {b}: {d.mean():+6.0f} [{lo:+.0f}, {hi:+.0f}]  0'ı içeriyor: {lo <= 0 <= hi}")
