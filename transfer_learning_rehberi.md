# Transfer Learning Uygulama Rehberi (Claude İçin)

Bu doküman, önceden eğitilmiş (pre-trained) bir derin öğrenme modelini yükleme, dondurma (freezing) ve yeni bir görev için özelleştirme süreçlerini içeren teknik bir rehberdir.

## 🎯 Proje Hedefi
Görsel tanıma görevlerinde sıfırdan eğitim yerine, devasa veri setlerinde (ImageNet gibi) eğitilmiş modellerin "genel amaçlı özellik vektörü" çıkarma yeteneğini kullanarak yeni bir sınıflandırıcı oluşturmak.

## 🛠️ Teknik İş Akışı

### 1. Model Seçimi ve Yükleme
Modeli yüklerken `include_top=False` parametresi ile son sınıflandırma katmanını (head) hariç tutun.
- **Tercih Edilen Modeller:** ResNet50, MobileNetV2, EfficientNetB0.

### 2. Ağırlıkları Dondurma (Freezing)
Alt katmanlardaki (base model) ağırlıkların eğitim sırasında değişmesini engellemek için dondurma işlemini gerçekleştirin.
- **Neden:** Alt katmanlar kenar, köşe ve doku gibi genel özellikleri zaten öğrenmiştir. Bunları korumak zaman ve hesaplama gücü tasarrufu sağlar.

### 3. Yeni Katmanlar Ekleme (Classification Head)
Modelin çıktısına kendi probleminize uygun katmanları ekleyin:
- `GlobalAveragePooling2D` (Boyut küçültme ve vektörleştirme için).
- `Dense` katmanları (Kendi sınıflarınız için aktivasyon fonksiyonları ile birlikte).

### 4. Eğitim Stratejisi
- **Faz 1:** Sadece yeni eklenen katmanları eğitin (Base model dondurulmuş halde).
- **Faz 2 (Opsiyonel):** Model belli bir başarıya ulaştıktan sonra son birkaç katmanın kilidini açarak (unfreeze) çok düşük bir `learning rate` ile ince ayar (fine-tuning) yapın.

---

## 💻 Claude İçin İstem (Prompt) Taslağı

Aşağıdaki istemi kopyalayarak Claude'a projenin detaylarını sorabilirsin:

> "Transfer Learning yöntemini kullanarak [Örn: meyve çeşitlerini tanıyan] bir model geliştirmek istiyorum. Senden şu adımları içeren bir Python kodu yazmanı bekliyorum:
> 1. [Örn: MobileNetV2] modelini ImageNet ağırlıklarıyla ve üst katmanları olmadan yükle.
> 2. Ana modelin tüm katmanlarını dondur (freeze).
> 3. Üzerine GlobalAveragePooling ve [Örn: 5 sınıf] için son bir yoğun katman ekle.
> 4. Modeli derle ve eğitim için gerekli ayarları yap.
> 5. Son olarak, fine-tuning yapmak için son 20 katmanın kilidini nasıl açabileceğimi göster."

---
*Not: Bu rehber, genel amaçlı özellik vektörlerinin (general-purpose feature vectors) farklı görevlerde (kedi/köpek yerine kurt/tilki gibi) kullanılabilirliği ilkesine dayanmaktadır.*
