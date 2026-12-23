"""Adım 3b: Eşik SADECE eğitim verisinin çapraz doğrulama tahminlerinde seçilir; test setinde bir kez ölçülür."""
import numpy as np, pandas as pd
YONTEMLER = {'smote_yok': 'SMOTE yok', 'class_weight': 'class_weight', 'smote': 'SMOTE'}
FP_MALIYETLERI = [5, 20, 50]
esikler = np.round(np.arange(0.01, 1.0, 0.01), 2)

def maliyet(p, y, amt, esik, fp_m):
    tahmin = p >= esik
    fn = (~tahmin) & (y == 1); fp = tahmin & (y == 0)
    return amt[fn].sum() + fp_m * fp.sum(), int((tahmin & (y == 1)).sum()), int(fp.sum()), int(fn.sum())

satirlar = []
for dosya, ad in YONTEMLER.items():
    d = np.load(f'adim3_{dosya}.npz')
    for fp_m in FP_MALIYETLERI:
        oof_maliyet = [maliyet(d['oof'], d['ytr'], d['amt_tr'], e, fp_m)[0] for e in esikler]
        en_iyi = float(esikler[int(np.argmin(oof_maliyet))])
        m_sec, tp, fp, fn = maliyet(d['pte'], d['yte'], d['amt_te'], en_iyi, fp_m)
        m_05, tp5, fp5, fn5 = maliyet(d['pte'], d['yte'], d['amt_te'], 0.5, fp_m)
        satirlar.append(dict(FP_maliyeti=fp_m, yontem=ad, secilen_esik=en_iyi, test_maliyeti=round(m_sec),
                             TP=tp, FP=fp, FN=fn, maliyet_esik_0_5=round(m_05), FN_0_5=fn5, FP_0_5=fp5))
res = pd.DataFrame(satirlar)
d0 = np.load('adim3_smote_yok.npz')
hic_model = d0['amt_te'][d0['yte'] == 1].sum()
print(f"Hiç model yok (tüm sahtecilikler geçer) test maliyeti: {hic_model:,.0f} | test setinde sahtecilik: {int(d0['yte'].sum())}\n")
pd.set_option('display.width', 200)
print(res.to_string(index=False))
res.to_csv('adim3_sonuclar.csv', index=False)
