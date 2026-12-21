# Ara sunum konuşması — Türkçe

Sunucu: Umut Hikmet Görür  
Hedef: yaklaşık 4–4,5 dakika. Beş dakikayı geçmeyin.  
Bu metni konuşun. Şekiller ve sayılar slaytta kalır.

## Slayt 1 — Başlık

Günaydın. Ben Umut Hikmet Görür. COMP429 ara sunumum Mini Multi-GPU AI Inference: tensör paralelliği olan, C++ ve CUDA ile yazılmış bir GPT-2 çıkarım motoru.

## Slayt 2 — Genel bakış

Amaç, önceden eğitilmiş ağırlıklarla GPT-2 Small çıkarımı yapmak. Modeli yeniden eğitmiyorum. Paralel iş GPU tarafında. Gömme, katman normalizasyonu, nedensel softmax, GELU, artık bağlantılar ve örnekleme özel CUDA çekirdeklerinde. Matris çarpımları cuBLAS ile yapılıyor. Ardından KV önbelleğiyle token üretiyorum ve modeli bir, iki ve dört GPU’ya bölüyorum. Ölçmem gerekenler hızlanma, paralel verimlilik ve sürenin ne kadarının hesap, ne kadarının iletişim olduğudur. Şu an yalnızca tek GPU doğruluğu tamamlandı.

## Slayt 3 — Tek GPU

Tek GPU yolu tamam ve 0’dan 5’e kadar olan aşamalar VALAR’da kontrol edildi. Ağırlıklar dışa aktarılıyor, sonra FP32 tensörler olarak yükleniyor. On iki bloğun her biri katman normalizasyonu, dikkat ve ileri besleme katmanını çalıştırıyor. Prefill, tüm istem için anahtar ve değerleri yazıyor. Sonraki her adım tek bir token gönderiyor ve önbelleği okuyor; geçmiş yeniden hesaplanmıyor. Hugging Face ikilinin dışında kalıyor. Bir referans dosyası, motorumun ürettiği açgözlü token kimlikleri ve logitlerle karşılaştırılıyor. Tek GPU’daki CUDA çekirdekleri ve cuBLAS çarpımları, çoklu GPU bölmesinin eşlemesi gereken tabandır.

## Slayt 4 — Çoklu GPU

Tensör paralelliği veri paralelliği değildir. Her GPU aynı tokenları görür. İki GPU’da her sıra on iki başlığın altısını alır. Sorgu, anahtar, değer ve ileri besleme genişlemesi sütun paraleldir. İki izdüşüm satır paraleldir; her sıra kısmi bir gizli vektör üretir. NCCL AllReduce bu kısmi sonuçları toplar. Tam bias yalnızca toplamdan sonra eklenir. Bu, katman başına iki AllReduce ve bir ileri geçişte yirmi dört AllReduce demektir. Tek GPU NCCL çağırmaz. Her sıra yalnızca kendi yerel KV önbelleğini tutar.

Dersin asıl dengesi hesap ile iletişim arasındadır. GEMM’leri bölmek GPU başına işi azaltır, ama AllReduce hâlâ tam gizli durumu taşır. Prefill sırasında matrisler daha büyüktür ve hesap iletişimi gizleyebilir. Decode sırasında her adım tek token olduğu için matrisler küçülür; aynı yirmi dört AllReduce yine çalışır ve iletişim baskın hale gelebilir. Hızlanma, tek GPU süresinin çok GPU süresine oranıdır. Paralel verimlilik ise bu hızlanmanın GPU sayısına bölünmesidir. Bu iki sayıyı ancak çoklu GPU doğruluk kapısı geçildikten sonra raporlayacağım. Bu kapı hâlâ açık. Benchmark ve Nsight betikleri yazıldı. Kabul edilmiş bir zaman ölçümüm yok.

## Slayt 5 — Sonuçlar

Gösterebildiğim sonuç, tek bir Tesla T4 üzerindeki tarihsel Aşama 5 koşusudur. On üç CTest testi geçti, sekiz Hugging Face durumu geçti ve otuz yedi açgözlü token eşleşti. En büyük mutlak logit hatası 0.000610352 idi ve 5e-3 sınırının altındaydı. Bu koşu tensör paralelliği ve temizlik commit’lerinden daha eskidir; bugünkü revizyonun kontrolü değildir. Bu slaytta çoklu GPU hızlanması yoktur. VALAR’da T4’ler, CUDA 12.9.1 ve NCCL 2.28.9 ile planlanan ölçümler: prefill verimi, decode gecikmesi, üretim verimi, hızlanma ve bir, iki ve dört GPU’da paralel verimlilik.

## Slayt 6 — İlerleme

0’dan 5’e kadar olan aşamalar doğrulandı. 6, 7 ve 7.5 uygulandı; VALAR kontrolleri hâlâ bekliyor. Rapor başlamadı. Bu sunumdan sonra güncel revizyonu VALAR’da yeniden derleyeceğim, tensör paralel CPU testini yeniden çalıştıracağım ve tahsis izin verdiği ölçüde çoklu GPU doğruluk testlerini koşacağım. Doğruluk geçmeden benchmark satırını kabul etmeyeceğim. Ardından bir, iki ve dört GPU için benchmark matrisini çalıştıracağım. Nsight profillerinde hesap süresini NCCL süresinden ayrı okuyacağım; aynı anda çalışan sıraların NCCL sürelerini birbirine eklemeyeceğim. Final sunum tarihi henüz kesin değil. Bu VALAR koşuları olmadan bir hızlanma sayısı vermeyeceğim.

## Slayt 7 — Kapanış

Teşekkür ederim. Sorularınızı alabilirim.
