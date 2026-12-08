# Araştırma planı ve tamamlama çerçevesi

Bu belge, proje önerisini ve dersin değerlendirme başlıklarını çalışan kod ve ölçülmüş kanıtla eşleştirir. Berk'in raporu kalite ve kanıt sunumu için örnek alınır; veri, model ve sonuçlar bu projeye özgüdür.

## Araştırma hikâyesi

**Problem:** Oxford-IIIT Pet görüntülerinde hayvanı arka plandan piksel düzeyinde ayırmak; tüy, benzer renkli arka plan ve belirsiz trimap sınırlarında hata yapmak kolaydır.

**Ana araştırma sorusu:** Aynı ResNet18 U-Net tarzı segmentasyon modelinde ImageNet ile ön-eğitilmiş encoder, random initialization'a göre pet foreground mIoU'sunu iyileştiriyor mu?

**Hipotez:** Ön-eğitim, sınırlı eğitim verisinde daha iyi görsel özellikler sağlayıp held-out segmentation başarımını artıracaktır. Bu hipotez, sonucu görmeden kurulmuş araştırma beklentisidir; sonuçla aynı şey değildir.

**Ölçüm:** Ana karşılaştırma makro görüntü başına mIoU; ek metrikler pet Dice, pet IoU, precision ve recall. Seed sonuçları ayrı gösterilir ve ortalama ± standart sapma verilir. Test kümesi model seçimi için kullanılmaz.

## Deney düzeni

| Deney | Değişen faktör | Sabit tutulanlar | Durum |
|---|---|---|---|
| Random initialization | Encoder başlangıç ağırlığı | Mimari, split, eşzamanlı dönüşümler, loss, AdamW, schedule, 20 epoch, seed listesi | Tamamlandı; 3 seed |
| ImageNet fine-tuning | Encoder başlangıç ağırlığı | Random koşusuyla aynı düzen ve seed'ler | Tamamlandı; 3 seed |
| ImageNet frozen encoder | Encoder ağırlığı ve BatchNorm istatistikleri eğitim boyunca dondurulur | ImageNet fine-tuning koşusuyla aynı orijinal split, decoder, loss, optimizer bütçesi ve seed'ler | Kod/config hazır; **Not yet evaluated** |

Frozen encoder koşusu, “ön-eğitim var mı?” ana sorusunu değiştirmez; ImageNet bilgisinin encoder'ı güncelleyerek kullanılmasının önemini sınayan bir ablation'dır. Adil kıyas için aynı üç seed gerekir. Bu projede rastgele çok sayıda mimari eklemek yerine bu tek kontrollü ablation seçildi.

## Veri ve bütünlük yaklaşımı

1. Oxford-IIIT Pet resmî listeleri train/validation havuzunu ve resmî test kimliklerini belirler.
2. Ana sonuçları üretmiş orijinal split aynen korunur. Tam audit, 14 resmî trimap'te pet pikseli olmadığını gösterdi. Dosyalar resmi arşivle eşleşti; etiketleri düzeltip sonucu değiştirmiyoruz.
3. dHash taramasındaki adaylar görsel olarak gözden geçirildi. 23 aday train/validation-test çapraz eşleşme olarak raporlanır; pHash benzerliği tek başına kanıt diye sunulmaz.
4. Kaydedilmiş tahminlerde post-hoc sensitivity analizi yapıldı: yedi test maskesindeki tek-sınıf etiketler ve 23 benzer test görüntüsü dışarıda bırakılarak ana fark yeniden hesaplandı. Bu ek analizdir; yeni eğitim veya ana test skoru değildir.
5. `runs_integrity_checked/` altında oluşturulan alternatif manifest 14 tek-sınıf maskeyi ve geliştirme tarafındaki 23 benzer görüntüyü dışlar. Bu manifestle eğitim yapılmadı. Kullanılacaksa ayrı robustness experiment olarak etiketlenecek ve iki ana koşunun her biri için aynı deney düzeniyle çalıştırılacaktır.

## Ders yönergesiyle eşleştirme

| Yönerge boyutu | Projedeki kanıt | Kapanış işi |
|---|---|---|
| Problem, kapsam, araştırma temeli | Proposal, araştırma sorusu/hipotez, birincil literatür | Raporun giriş ve related-work bölümlerinde kaynakları iddialara bağla |
| DL veri analizi ve pipeline | 7,349 çiftte tam audit; mask değeri/boyut kontrolü; split; mask overlay ve leakage incelemesi | Bulgu ve etkiyi raporda açıkla; finalde sınırlılıkları belirt |
| Model implementasyonu ve mühendislik | Eşzamanlı image-mask dönüşümü, ResNet18 U-Net, masked BCE+Dice, resume/checkpoint, CLI inference | MPS makinede frozen ablation'ı çalıştır; yeni run kayıtlarını koru |
| Kontrollü deney ve eleştirel değerlendirme | 6 ana run, test tablosu, seed özetleri, sensitivity analizi, hata galerileri | Frozen ablation'ı tamamla; hata galerilerinde kaynak etiket hatası ile gerçek model hatasını ayır |
| Reproducibility / tracking | YAML ayarları, seed'ler, split manifest, epoch history, checkpoint ve komutlar | Paket/cihaz sürümlerini rapora ekle; config ve komutları doğrula |
| Akademik iletişim | DOCX template, mevcut grafik ve tablolar, referanslar | Template'in 1–11 bölümlerini tamamla; tüm henüz yapılmayanları “Not yet evaluated” yaz |
| Demo ve katkı | `scripts/demo_predict.py` offline görsel inference prototipi | Örnek görselde çalıştır; Colab erişim linki ve kısa demo akışını hazırla |

## Güncel tamamlanan analizler

Ana altı koşu ve resmi test değerlendirmesine ek olarak `scripts/analyze_test_subgroups.py` ile cat/dog, ground-truth pet alanı ve trimap sınır oranı altgrupları incelendi. `scripts/demo_compare.py` aynı held-out örnekte random ve ImageNet fine-tuned checkpoint görsellerini ve maskeden hesaplanan IoU/Dice değerlerini yan yana üretir. Bunlar yeni eğitim değildir; saved prediction/checkpoint artefactlarını kullanır. Genişletilmiş Sections 1–11 DOCX/PDF raporuna eklendi.

## Tamamlama sırası

1. PyCharm/MPS ortamında `configs/checkpoint2.yaml` ile sadece `imagenet_frozen` üç seed koşusunu çalıştır. Ana altı koşuyu tekrar çalıştırma.
2. Yalnızca frozen koşusunu held-out testte değerlendir; ana CSV özetlerine ekle, mevcut primary sonuçları koru.
3. Ana, frozen ve sensitivity tablolarını/şekillerini güncelle. Her metrik için pooled-pixel veya macro-image tanımını belirt.
4. En az birkaç örneği kontrol edip başarı, model sınır hatası, kaynak annotation defect kategorilerini ayrı göster.
5. Rapor template'inin 1–11 bölümleri genişletildi; Related Work, measured results, failure/subgroup analysis, limitations, responsible use, references ve AI beyanı eklendi. Takım katkılarını doğrula ve frozen sonucu gelirse raporu güncelle.
6. Colab ve yerel inference demosunu prova et; README'ye erişilebilir çalıştırma adımları koy.

### Sonuç beyanı kuralı

Checkpoint dosyası, history, test metriği veya gözle görülür çıktı yoksa sonuç **Not yet evaluated** olarak yazılır. Ana altı koşunun sonuçları measured results; frozen ablation ve integrity-aware retraining ise ayrı durumdadır. Performans farkı tek split ve üç seed için betimleyici kanıttır; istatistiksel anlamlılık veya tüm gerçek dünya görüntülerine genelleme iddiası değildir.
