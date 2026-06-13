```python
import pandas as pd

# 1. Veriyi Oku (Veri setinin adının creditcard.csv olduğuna emin ol)
df = pd.read_csv('creditcard.csv')

# 2. Verinin ilk 5 satırına hızlı bir bakış
print("--- İlk 5 Satır ---")
display(df.head())

# 3. Eksik veri var mı ve veri tipleri neler? (Sağlamlık Testi)
print("\n--- Veri Seti Özeti ---")
df.info()

# 4. En Önemli Kısım: Sınıf Dağılımı (Hedef Değişken)
print("\n--- Normal (0) ve Dolandırıcılık (1) Oranları (%) ---")
print(df['Class'].value_counts(normalize=True) * 100)
```

### 1. Veri Setinin Yüklenmesi ve Keşifsel Veri Analizi (EDA)

Bu aşamada, projenin temelini oluşturan "Credit Card Fraud Detection" veri seti çalışma ortamına aktarılmış ve verinin yapısal bütünlüğü incelenmiştir. Pandas kütüphanesi kullanılarak yapılan ilk analizlerde aşağıdaki temel bulgular elde edilmiştir:

* **Kayıt Sayısı ve Veri Bütünlüğü:** Veri seti toplam 284.807 işlemden ve 31 özellikten (feature) oluşmaktadır. Yapılan kontrolde hiçbir sütunda eksik (null) değere rastlanmamıştır. Verinin bu temiz yapısı, veri doldurma (imputation) işlemlerine gerek kalmadan süreci hızlandırmıştır.
* **Veri Tipleri:** Tüm özelliklerin ondalıklı sayı (`float64`) formatında olduğu görülmüştür. Bu durum, kategorik veri dönüştürme (encoding) ihtiyacını ortadan kaldırmıştır.
* **Problem Tespiti (Sınıf Dengesizliği):** Projenin ana odağı olan hedef değişken (`Class`) analiz edildiğinde; işlemlerin %99.82'sinin normal, yalnızca %0.17'sinin dolandırıcılık (anomali) olduğu tespit edilmiştir. Bu aşırı dengesizlik, kurulacak makine öğrenmesi modelinin "ezberleme" yapmaması için özel stratejiler (ve Precision-Recall gibi metrikler) kullanılmasını zorunlu kılmaktadır.

```python
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler

# 1. Hedef Değişkenin Görselleştirilmesi
plt.figure(figsize=(8, 5))
sns.countplot(x='Class', data=df, palette='Set1')
plt.title('Sınıf Dağılımı (0: Normal, 1: Dolandırıcılık)')
plt.yscale('log') # Aradaki devasa farkı görebilmek için logaritmik ölçek kullanıyoruz
plt.show()

# 2. Time ve Amount Sütunlarını Ölçeklendirme (Scaling)
# Kredi kartı harcamalarında çok uçuk rakamlar (aykırı değerler) olabileceği için RobustScaler kullanıyoruz.
rob_scaler = RobustScaler()

df['scaled_amount'] = rob_scaler.fit_transform(df['Amount'].values.reshape(-1,1))
df['scaled_time'] = rob_scaler.fit_transform(df['Time'].values.reshape(-1,1))

# Eski 'Time' ve 'Amount' sütunlarını siliyoruz
df.drop(['Time','Amount'], axis=1, inplace=True)

# Yeni oluşturduğumuz ölçeklenmiş sütunları verinin en başına ekliyoruz
df.insert(0, 'scaled_amount', df.pop('scaled_amount'))
df.insert(1, 'scaled_time', df.pop('scaled_time'))

print("\n--- Ölçeklendirme (Scaling) Sonrası İlk 5 Satır ---")
display(df.head())
```

### 2. Veri Ön İşleme ve Ölçeklendirme (Data Preprocessing & Scaling)

Keşifsel veri analizi sonrasında, makine öğrenmesi modelinin (özellikle mesafe veya büyüklük temelli hesaplamalarda) sayısal farklılıklardan olumsuz etkilenmemesi için veri standardizasyon aşamasına geçilmiştir.

* **Mevcut Durum:** Veri setindeki `V1` ile `V28` arasındaki özellikler, banka tarafından daha önce PCA (Temel Bileşenler Analizi) işlemine tabi tutulduğu için halihazırda belli bir ölçektedir. Ancak `Time` (işlem zamanı) ve `Amount` (işlem tutarı) sütunları orijinal ve geniş bir sayı aralığına sahiptir.
* **Yöntem Seçimi (RobustScaler):** Kredi kartı verilerinde, harcama tutarları (`Amount`) arasında uçurumlar olması (çok küçük işlemler ile on binlerce dolarlık işlemlerin aynı anda bulunması) beklenen bir durumdur. Standart ölçeklendirme yöntemleri bu tür aşırı uçlardan (aykırı değerler / outliers) olumsuz etkilendiği için, projemizde medyan ve çeyrekler açıklığı (IQR) mantığıyla çalışan, aykırı değerlere karşı dirençli **`RobustScaler`** algoritması tercih edilmiştir.
* **Sonuç:** Yapılan dönüştürme işlemiyle `Time` ve `Amount` değişkenleri, yapısal özellikleri ve aralarındaki orantı bozulmadan makine öğrenmesi standartlarına (-1 ile 1 etrafında yoğunlaşan küçük sayılar) indirgenmiştir. Orijinal sütunlar veri setinden çıkarılarak, yerine `scaled_time` ve `scaled_amount` değişkenleri eklenmiş ve veri modelleme aşamasına tam hazır hale getirilmiştir.

```python
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 1. Özellikler (X) ve Hedef (y) olarak ayırma
# 'Class' sütunu tahmin edeceğimiz şey (y), geri kalan her şey ipuçlarımız (X)
X = df.drop('Class', axis=1)
y = df['Class']

# 2. Veriyi Eğitim (%80) ve Test (%20) olarak bölme
# stratify=y: O çok az olan dolandırıcılık verisinin her iki gruba da eşit oranlarda dağılmasını sağlar.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Veri başarıyla bölündü!")
print(f"Eğitim seti boyutu: {X_train.shape[0]} satır")
print(f"Test seti boyutu: {X_test.shape[0]} satır")

# 3. Random Forest Modelini Kurma ve Eğitme
print("\nModel eğitiliyor... (Bu işlem bilgisayarının hızına göre 1-2 dakika sürebilir, lütfen bekle!)")

# n_estimators=50: İçerisinde 50 adet karar ağacı oluşturur.
# n_jobs=-1: İşlemi hızlandırmak için bilgisayarının tüm işlemci çekirdeklerini kullanır.
rf_model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

# 4. Test seti üzerinde tahmin yapma (Sınav anı)
y_pred = rf_model.predict(X_test)

# 5. Sonuçları Görme (Karne)
print("\n--- Model Başarı Raporu ---")
print(classification_report(y_test, y_pred))
```

```python
!pip install imbalanced-learn
```

```python
!pip install xgboost

```

```python
# --- GLOBAL SETUP VE MERKEZİ HAKEM ---
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_auc_score, matthews_corrcoef, recall_score, precision_score, f1_score, confusion_matrix

# Tüm testler için adalet terazisi (Sabit Random State)
ORTAK_RANDOM_STATE = 42

# Tıpkı bir veritabanı gibi tüm sonuçları biriktireceğimiz global çetele
tum_sonuclar = []

# SIFIR SIZINTILI MERKEZİ HAKEM FONKSİYONU
def model_test_et(model_adi, model_ailesi, model_algoritmasi, X_train, y_train, X_test, y_test):
    print(f"[{model_adi}] arenaya çıkıyor ve sınavdan geçiyor...")
    
    # 1. Her model için YEPYENİ, TERTEMİZ bir üretim bandı (Pipeline) kurulur.
    pipeline = ImbPipeline(steps=[
        ('smote', SMOTE(random_state=ORTAK_RANDOM_STATE)),
        ('classifier', model_algoritmasi)
    ])
    
    # 2. Model sadece Train verisi ile eğitilir (SMOTE sadece buraya uygulanır)
    pipeline.fit(X_train, y_train)
    
    # 3. Test Tahminleri
    y_pred = pipeline.predict(X_test)
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1] # ROC-AUC için 1 (Dolandırıcı) olma ihtimalleri
    
    # 4. Confusion Matrix (TP, FP, TN, FN) Değerleri
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    # 5. Sonuçları Karnelendir
    sonuc = {
        "Model Ailesi": model_ailesi,
        "Model": model_adi,
        "ROC-AUC Skoru": round(roc_auc_score(y_test, y_pred_proba), 4),
        "MCC Skoru": round(matthews_corrcoef(y_test, y_pred), 4),
        "Yakalama (Recall)": round(recall_score(y_test, y_pred), 4),
        "Kesinlik (Precision)": round(precision_score(y_test, y_pred), 4),
        "F1 Skoru": round(f1_score(y_test, y_pred), 4),
        "Gerçek Hırsız Yakalanan (TP)": tp,
        "Yanlış Alarm Masum (FP)": fp
    }
    
    # Sonucu global çeteleye kaydet
    tum_sonuclar.append(sonuc)
    return sonuc

print("✅ Merkezi Hakem ve Altyapı başarıyla kuruldu! Tüm modeller aynı metriklerle sınanacak.")
```

###  Altyapı Analizi: Neden Merkezi Hakem (Pipeline) Kullanıyoruz?

Yukarıda kurduğumuz `model_test_et` fonksiyonu, bu çalışmanın bilimsel geçerliliğini sağlayan en kritik mimaridir. Makine öğrenmesinde, özellikle **SMOTE** gibi sentetik veri üretme teknikleri kullanılırken en sık yapılan "Veri Sızıntısı (Data Leakage)" hatasını önlemek amacıyla **Pipeline (Boru Hattı)** mimarisi tercih edilmiştir.

Bu yapı sayesinde:
1. **Sıfır Veri Sızıntısı:** SMOTE işlemi yalnızca eğitim (`X_train`) verisine uygulanır. Test verisi (`X_test`), algoritmaların karşısına gerçek hayattaki o %99.8'lik acımasız dengesizliğiyle (hiçbir sentetik veri barındırmadan) çıkar.
2. **Ceteris Paribus (Adil Sınav):** Her algoritma ailesi, tamamen aynı rastgelelik tohumuyla (`random_state=42`) ve aynı verilerle sıfırdan sınava girer. 
3. **Kapsamlı Karşılaştırma:** Yalnızca Accuracy (Doğruluk) değil; imbalanced (dengesiz) verilerin gerçek savcıları olan **ROC-AUC** ve **MCC (Matthews Correlation Coefficient)** metrikleri standart olarak kayıt altına alınır.

```python
# --- BÖLÜM 1: DOĞRUSAL MODELLER (LINEAR MODELS) ---
from sklearn.linear_model import LogisticRegression

print("\n--- BÖLÜM 1 BAŞLIYOR ---")

# 1. Modeli Tanımla (Referans/Baseline)
lr_model = LogisticRegression(random_state=ORTAK_RANDOM_STATE, max_iter=1000)

# 2. Merkezi Hakeme Gönder ve Sınavdan Geçir
lr_sonuc = model_test_et(
    model_adi="Logistic Regression", 
    model_ailesi="Doğrusal Modeller", 
    model_algoritmasi=lr_model, 
    X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
)

# 3. Karnesini Ekrana Bastır
print("\nBölüm 1 (Doğrusal Modeller) Karnesi:")
display(pd.DataFrame([lr_sonuc]))
```

###  Bölüm 1 Analizi: Lojistik Regresyon ve "Yanlış Alarm" Tuzağı

Lojistik Regresyon tablosu incelendiğinde, modelin dolandırıcıları yakalama oranının (**Recall: ~%91**) son derece yüksek olduğu görülmektedir. Ancak bu "başarı", arkasında devasa bir operasyonel fiyasko barındırmaktadır: Model, 90 gerçek hırsızı yakalamak için **22.002 adet masum işlemi (False Positive)** hırsızlık şüphesiyle işaretlemiştir.

**Neden Böyle Oldu?**
1. **Doğrusal Sınırlar:** Lojistik Regresyon, veriyi düz bir çizgi (hiper-düzlem) ile ayırmaya çalışır. Ancak kredi kartı dolandırıcılarının taktikleri doğrusal değildir; normal harcama davranışlarının arasına gizlenirler.
2. **SMOTE'un Yan Etkisi:** Model, SMOTE ile çoğaltılmış %50-%50 dengeli veriyi gördüğünde dolandırıcılığın "çok sık rastlanan" bir olay olduğunu zannetmiş, bu nedenle şüphelendiği herkese "Hırsız" damgası vurarak Kesinlik (**Precision: %0.004**) ve **MCC (0.05)** skorlarında tamamen çökmüştür.

Bu sonuç, gerçek zamanlı bir bankacılık sisteminde müşteri hizmetlerini kilitleyecek ve kart iptallerine yol açacak senaryonun matematiksel kanıtıdır.

```python
# --- BÖLÜM 1 EK: OLASILIKSAL MODELLER (NAIVE BAYES) ---
from sklearn.naive_bayes import GaussianNB

print("\n--- 1. Aileye Naive Bayes Ekleniyor ---")

# 1. Modeli Tanımla
# GaussianNB genelde parametre ayarı (tuning) gerektirmez, doğrudan verinin dağılımına bakar.
nb_model = GaussianNB()

# 2. Merkezi Hakeme Gönder ve Sınavdan Geçir
nb_sonuc = model_test_et(
    model_adi="Naive Bayes", 
    model_ailesi="Doğrusal ve Olasılıksal Modeller", 
    model_algoritmasi=nb_model, 
    X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
)

# 3. Güncel Karşılaştırma Tablosunu Göster (1. Ailenin Karnesi)
print("\nBölüm 1 (Doğrusal ve Olasılıksal Modeller) Güncel Tablosu:")
display(pd.DataFrame(tum_sonuclar))
```

###  Bölüm 1 Ek Analizi: Naive Bayes'in Sınırları ve Yeni Aileye Geçiş

Doğrusal ve Olasılıksal Modeller (Baseline) ailesinin ikinci üyesi olan Naive Bayes algoritması da benzer bir zafiyet göstermiştir. Naive Bayes, adındaki "Saf (Naive)" kelimesinin hakkını vererek, tüm özelliklerin (V1, V2, Tutar vb.) birbirinden bağımsız olduğunu varsayar. Kredi kartı işlemlerindeki karmaşık ilişkileri (örneğin; harcama tutarı ile harcama saati arasındaki gizli bağıntıları) yok saydığı için, SMOTE ile beslenen dengesiz bir test ortamında güvenilir bir karar eşiği oluşturamamıştır.

**1. Ailenin (Doğrusal ve Olasılıksal Modeller) Kapanış Kararı:**
Referans (Baseline) modellerimiz, basit mantıkları ve doğrusal/bağımsızlık varsayımları nedeniyle karmaşık dolandırıcılık şablonlarını deşifre edememiştir. Yanlış Alarm (False Positive) sayısını düşürebilmek ve ROC-AUC ile MCC skorlarını makul seviyelere çekebilmek için, veriyi doğrusal olmayan kurallarla (If-Then-Else) parçalara ayırabilen, daha derin bir mimariye ihtiyacımız vardır.

*(Not: Mesafe tabanlı modeller olan KNN ve SVM; SMOTE ile 500.000 satıra ulaşan bu veri hacminde $O(n^2)$ zaman karmaşıklığı yarattığı ve gerçek zamanlı (mikroservis) mimarilerde kabul edilemez gecikmelere (latency) yol açtığı için deneysel kapsama alınmamıştır.)*

**Sıradaki Aşama:** Lojistik Regresyon'un düz çizgilerinin yetmediği bu noktada, binlerce karar ağacının bilgeliğini kullanan **3. Aileye (Ağaç Tabanlı Topluluklar: Random Forest ve Extra Trees)** geçiş yapılacaktır.

### Bölüm 2: Karmaşıklığı Haritalamak (Ağaç Tabanlı Modeller ve Bagging)

Doğrusal modellerin yetersiz kaldığı asimetrik karar sınırlarını çizebilmek için, bu aşamada **Ağaç Tabanlı (Tree-Based)** algoritma ailesine geçiş yapılmıştır. Bu aileden iki farklı mimari test edilmiştir:

1. **Karar Ağacı (Decision Tree - DT):** Değişkenleri belirli eşik değerlerine göre dallandırarak doğrusal olmayan (non-linear) kurallar seti oluşturur. Yüksek açıklanabilirliğe sahip olmakla birlikte, SMOTE gibi sentetik veri çoğaltma durumlarında veriyi ezberleme (overfitting) riski taşır.
2. **Rastgele Orman (Random Forest - RF):** Karar Ağaçlarının ezberleme problemini çözmek için geliştirilmiş bir Topluluk (Ensemble / Bagging) yöntemidir. Onlarca farklı karar ağacını bağımsız olarak eğitip çoğunluk oylaması (majority voting) yaptırarak varyansı düşürür ve çok daha genellenebilir, kararlı bir karar sınırı çizer.

Bu aşamada beklenti, ağaç tabanlı modellerin SMOTE verisinden faydalanarak Recall (Yakalama) oranını yüksek tutarken, doğrusal modellerin sebep olduğu o devasa Yanlış Alarm (False Positive) sayısını dramatik bir şekilde aşağı çekmesi ve MCC skorunu yükseltmesidir.

```python
# --- 3. AİLE: AĞAÇ TABANLI MODELLER (TREE-BASED & BAGGING) ---
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

print("\n--- 3. AİLE BAŞLIYOR (AĞAÇLAR VE ORMAN) ---")

# 1. Modelleri Tanımla
# Karar Ağacı
dt_model = DecisionTreeClassifier(random_state=ORTAK_RANDOM_STATE)

# Random Forest (50 ağaçlık bir orman kuruyoruz, performansı ve süreyi dengede tutmak için)
rf_model = RandomForestClassifier(n_estimators=50, random_state=ORTAK_RANDOM_STATE, n_jobs=-1)

# 2. Decision Tree'yi Hakeme Gönder
dt_sonuc = model_test_et(
    model_adi="Decision Tree", 
    model_ailesi="Ağaç Tabanlı Modeller", 
    model_algoritmasi=dt_model, 
    X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
)

# 3. Random Forest'ı Hakeme Gönder
rf_sonuc = model_test_et(
    model_adi="Random Forest", 
    model_ailesi="Ağaç Tabanlı Modeller", 
    model_algoritmasi=rf_model, 
    X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
)

# 4. Genel Çeteleyi Ekrana Bastır
print("\n🏆 GÜNCEL ŞAMPİYONA TABLOSU (Tüm Modeller):")
# Sonuçları MCC Skoruna göre (en iyiden en kötüye) sıralayarak gösterelim
display(pd.DataFrame(tum_sonuclar).sort_values(by="MCC Skoru", ascending=False))
```

### Bölüm 3: Hatalardan Ders Çıkaran Mimari (Gelişmiş Gradyan Artırma - Boosting)

Ağaç tabanlı topluluklar (Bagging) varyansı düşürmede başarılı olsa da, zorlu ve sınırda kalan dolandırıcılık vakalarını ayırt etmede "çoğunluğun oylamasına" yenik düşebilmektedir. Bu zafiyeti aşmak için tezin bu aşamasında **Gelişmiş Gradyan Artırma (Advanced Gradient Boosting)** ailesine geçiş yapılmıştır.

Bu mimari, ağaçları bağımsız değil, *seri (sequential)* olarak eğitir. Her yeni karar ağacı, bir önceki modelin yapamadığını yapmak (hatasını minimize etmek) üzere sisteme eklenir. Özellikle %0.17 gibi ekstrem sınıf dengesizliklerinde azınlık sınıfını (hırsızları) doğal bir şekilde hedefe kilitlediği için bu ailenin algoritmaları güncel literatürde altın standart olarak kabul edilmektedir.

Merkezi Hakem sisteminde sırasıyla şu modeller test edilmiştir:
1. **Gradient Boosting (GB):** Ailenin temel (baseline) algoritması.
2. **XGBoost (Extreme Gradient Boosting):** Literatürde "iğneyi samanlıkta en iyi bulan", yüksek işlem kapasitesine sahip model.
3. **LightGBM:** Yaprak odaklı (leaf-wise) büyüme stratejisiyle XGBoost'a kıyasla daha hızlı ve düşük bellek tüketimi sunan mimari.
4. **CatBoost:** Veri setindeki gizli örüntüleri deşifre etmekte ustalaşmış, simetrik ağaç yapısıyla aşırı öğrenmeyi engelleyen model.

```python
!pip install lightgbm xgboost
```

```python
# --- 4. AİLE: GELİŞMİŞ GRADYAN ARTIRMA MODELLERİ (BOOSTING) ---
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

print("\n--- 4. AİLE BAŞLIYOR (ŞAMPİYONLAR LİGİ) ---")

# 1. Modelleri Tanımla
gb_model = GradientBoostingClassifier(random_state=ORTAK_RANDOM_STATE)
xgb_model = XGBClassifier(random_state=ORTAK_RANDOM_STATE, eval_metric='logloss')
lgbm_model = LGBMClassifier(random_state=ORTAK_RANDOM_STATE)

# 2. Modelleri Sırasıyla Hakeme Gönder
gb_sonuc = model_test_et("Gradient Boosting", "Boosting Şampiyonları", gb_model, X_train, y_train, X_test, y_test)
xgb_sonuc = model_test_et("XGBoost", "Boosting Şampiyonları", xgb_model, X_train, y_train, X_test, y_test)
lgbm_sonuc = model_test_et("LightGBM", "Boosting Şampiyonları", lgbm_model, X_train, y_train, X_test, y_test)

# 3. Genel Çeteleyi Ekrana Bastır
print("\n🏆 GÜNCEL ŞAMPİYONA TABLOSU (Tüm Modeller):")
display(pd.DataFrame(tum_sonuclar).sort_values(by="MCC Skoru", ascending=False))
```

