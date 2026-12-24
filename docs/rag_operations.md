# Adaptive RAG işletim notu

## Bayraklar

| Değişken | Anlamı |
| --- | --- |
| `ADAPTIVE_RAG=off` | Kullanıcı eski retrieval yolunu görür. Yeni koleksiyon açılmaz. |
| `ADAPTIVE_RAG=shadow` | Yanıt eski yoldan gelir. Yeni retrieval ayrıca çalışır, yanıt modeli ikinci kez çağrılmaz. |
| `ADAPTIVE_RAG=on` | Yanıt yeni motordan gelir. Bunun için `bookstack_articles_pc_v1` doldurulmuş olmalıdır. |
| `ADAPTIVE_INDEXING=1` | Webhook işleri yeni revizyon yayıncısına gider. |
| `ENABLE_INDEX_WORKER=1` | Kuyruk aynı süreçte işlenir. |

`ADAPTIVE_RAG` varsayılanı `off` kalır. `on` moduna geçmeden önce gerçek içerikle indeks ve kalite değerlendirmesi yapılmalıdır.

`WEBHOOK_SECRET` boş ve adaptive indeksleme açıkken servis artık başlatılmaz. `RAG_SECRET_TOKEN` boş veya bilinen örnek değerse de başlatılmaz. Mevcut kurulumda konteyneri yeniden oluşturmadan önce bu iki sırrı ayarlayın; BookStack webhook URL'sindeki `?token=` değeriyle aynı webhook sırrını kullanın. BookStack ve RAG konteynerlerinde servis sırrı aynı olmalıdır.

## Uçlar

- `GET /health` süreç ayaktadır.
- `GET /ready` aktif koleksiyonu ve `checks` alanını gösterir. Worker, webhook sırrı, servis sırrı veya temel indeks erişimi hazır değilse HTTP 503 döner. Bu kontrol tüm BookStack sayfalarının indekslendiğini garanti etmez.
- `GET /api/jobs/status` servis sırrı ister. Kuyruk, lease, dead-letter ve tamamlanan sayıları döner.
- `POST /api/sync` tam uzlaştırmayı kuyruğa yazar ve hemen döner. BookStack'e bu istek sırasında gitmez.
- `POST /api/webhook` `?token=` veya `X-Webhook-Token` ile `WEBHOOK_SECRET` bekler. BookStack gövde imzası göndermez. RAG erişim günlüğünde `token` değeri maskelenir; BookStack ise başarısız webhook çağrısında adresi `laravel.log` dosyasına açık yazar. Ağ sınırı kullanıcı yetkisinin yerine geçmez.

Webhook URL örneği:

`http://rag_service:8000/api/webhook?token=WEBHOOK_SECRET`

### Dış gönderim politikası (`RAG_EGRESS_POLICY_FILE`)

Dış sağlayıcı (OpenAI veya Gemini anahtarı ya da sağlayıcı embedding modeli) yapılandırılmışsa servis yalnız iki korumalı moddan biriyle başlar: egress politikası veya eski sürüm onayı. İkisi birlikte ya da hiçbiri ayarlıysa servis ve `adaptive.cli` başlatılmaz. Koruma modu seçilmeden hiçbir sağlayıcı isteği gönderilmez: dış isteklerin tek denetim noktası, `configure_egress` politika veya onay modunu seçmediyse isteği reddeder.

Politika dosyası konteynerde okunabilir bir JSON dosyasıdır (örnek: `rag_service/deploy/egress-policy.example.json`):

```json
{"version": 1, "deny": {"book_ids": [20], "chapter_ids": [21, 27], "page_ids": []}}
```

Bir sayfa şu durumlarda kısıtlıdır ve hiçbir dış sağlayıcıya (LLM, embedding, görsel) gitmez: sayfa, bölüm veya kitap kimliği listede; kitabı çözülemiyor ya da (`require_ai_tag` açıksa) `AI: true` etiketi yok. Sayfada geçen kelimeler, örneğin `2029`, hiçbir şeyi engellemez. Kısıtlı sayfa indekslenmez; tüm parça, vektör, katalog ve görsel açıklama kayıtları silinir.

#### `AI` etiketi (`require_ai_tag`)

Politika dosyasında `"require_ai_tag": true` varsa asistana yalnız `AI: true` etiketli sayfalar girer. Alan yoksa veya `false` ise etiketler hiçbir şeyi değiştirmez.

- Etiket sayfaya, bölüme veya kitaba konur. En yakın etiket geçerlidir: önce sayfanın kendi etiketi, sonra bölümünki, sonra kitabınki.
- Etiketin adı `AI`, değeri `true` veya `false` olur; büyük/küçük harf fark etmez. Hiçbir yerde etiket yoksa, değer başka bir şeyse, aynı yerde iki etiket çelişiyorsa veya etiketler okunamıyorsa sayfa girmez.
- Girmeyen sayfanın metni, görselleri ve bağlantı adı dış sağlayıcıya gitmez; sayfa kitap ve sayfa listelerinde de görünmez. Onu `{{@id}}` ile içine alan sayfa da girmez.
- `AI: true`, reddedilen kimlikleri (kitap 20) açmaz.
- Etiketi, sayfayı düzenleyebilen herkes değiştirebilir.
- Etiket değişince BookStack webhook’u sayfayı yeniden değerlendirir. Webhook gelmese bile her cevaptan önceki canlı kontrol etiketi yeniden okur; `false` yapılan sayfa hemen cevaplardan çıkar.
- İçe aktarmada etiketi, sayfayı oluşturan API isteğinin içinde gönderin: `"tags": [{"name": "AI", "value": "false"}]`.
- Kullanıcı girmeyen bir sayfanın adını kendi sorusuna yazarsa, soru normal bir soru gibi modele gider. Sayfanın içeriği gitmez.

Hangi sayfanın hangi etiketle girdiğini veya dışarıda kaldığını görmek için (yalnız okur):

```bash
docker exec bookstack_rag_service python deploy/show_ai_pages.py        # bütün sayfalar
docker exec bookstack_rag_service python deploy/show_ai_pages.py 5      # tek kitap
```

Kuralı ilk kez açarken sıra önemlidir, yoksa indeks bir süre boş kalır:

1. Bu sürümü kural kapalıyken kurun.
2. Girecek kitapları `AI: true` ile etiketleyin. Webhook sayfaları yeniden okur ve kararı kaydeder; metin değişmediği için yeniden embedding yapılmaz.
3. `show_ai_pages.py` çıktısını kontrol edin ve kuyruğun boşalmasını bekleyin.
4. Politika dosyasına `"require_ai_tag": true` ekleyip servisi yeniden başlatın. Kararı `true` olmayan sayfalar açılışta indeksten silinir.

Politika modunun davranışı:

- `ADAPTIVE_RAG=1` ve `ADAPTIVE_INDEXING=1` gerekir. `off`/`shadow` eski sorgu yolları, `/api/sources` ve eski koleksiyona yazma kapalıdır.
- Durum dizini `<RAG_DATA_DIR>/egress-policy-v1`, koleksiyon `<ADAPTIVE_COLLECTION>_egress_v1` olur; eski indeks yeniden kullanılmaz. İlk açılışta tam `verify_all` uzlaştırması kuyruğa yazılır. Her açılışta yarım revizyonlar politikaya göre kurtarılır ve saklı sayfalar politikaya göre süpürülür.
- Embedding modeli `EMBEDDING_MODEL_ID` neyse odur. Araçlar açıktır. `ADAPTIVE_MULTI_QUERY` ve `ADAPTIVE_HIERARCHY_SEARCH` boş bırakılırsa açıktır (açıkça `0`/`1` verilirse o geçerlidir): yönlendirici soruyu belgelerin dilinde (`ADAPTIVE_DOCUMENT_LANGUAGE`, varsayılan English) bağımsız bir arama sorgusuna çevirir, takip sorularını geçmişten çözer, belirtiyi konu ve sorumlu rol terimleriyle genişletir; kullanıcının kendi sözleri de ayrıca aranır, sayfa/kitap/bölüm adları sözcük aramasına girer. Gömülen metin `Sayfa | Kitap > Bölüm` yol bilgisiyle başlar (şema `pc-v8`; `pc-v4` iç BookStack bağlantılarını indekslemeden önce kaldırır, `pc-v5` politika metnini yalnız işlenmiş HTML’den üretir, `pc-v6` include edilen sayfaları kaydeder ve denetler, `pc-v7` uzun bölümleri satır ve cümle sonlarından böler, tablo satırlarını sütun adlarıyla birlikte tutar, `pc-v8` başlığı altındaki metinle aynı parçada tutar); yol bilgisi yalnız o sayfanın kimliğiyle gönderilir. Şema değiştiği için mevcut indeks uzlaştırmada yeniden gömülür; ancak açılışta kendiliğinden tam uzlaştırma yalnız boş (yeni) politika indeksinde kuyruğa yazılır. Daha önce `pc-v2` … `pc-v7` ile doldurulmuş bir politika indeksi yükseltmeden sonra kendiliğinden yeniden gömülmez: `POST /api/sync` (`X-RAG-Token`) ile tam uzlaştırmayı elle başlatın. Geçmişten yalnız kullanıcı mesajları modele gider; asistan mesajları gönderilmez.
- Her dış istek gövdesi tek bir denetim noktasından (`adaptive/egress_policy.authorize_outbound`) geçer: her deneme, yeniden deneme ve yedek model dahil. İstek içerdiği sayfa kimliklerini bildirir; kimlik kısıtlıysa, bu istek için canlı BookStack verisiyle bağlanmamışsa ya da gövdede bildirilmemiş bir sayfa kimliği/parça kimliği varsa istek gönderilmez. Gövdenin tamamı yasaklı kimlikler için taranır. Sorgu embedding’i yalnız bu taramadan geçer.
- Canlı bağlama: belge içeriği ilk kez modele gitmeden önce her sayfa BookStack’ten yeniden okunur (yalnız metin ve üst bilgiler) ve `book_id`, `chapter_id`, `updated_at` saklı revizyonla aynı olmalı, canlı sayfa ve görsellerinin sahibi olan sayfalar politikadan geçmelidir. Uyuşmayan sayfa çıkarılır. Okuma hatası nedeniyle hiçbir kaynak kalmazsa veya sağlayıcı hata verirse (403, zaman aşımı) yanıt HTTP 503 olur. Sağlayıcı HTTP 200 dönüp yanıtı yarıda keserse (OpenAI `status: incomplete`, örn. `max_output_tokens`; Gemini `MAX_TOKENS`) bu sağlayıcı hatası sayılmaz: çağrının yeniden deneme hakkı (`max_retries`) içinde çıktı sınırı her seferinde iki katına çıkarılarak (en fazla 4×`OUTPUT_RESERVE_TOKENS`) yeniden denenir. Akıl yürütme jetonları bu sınıra dahildir. Kanıt değerlendirmesi denemelerden sonra da kullanılamazsa yanıt HTTP 200 ile “bulunamadı” metnidir (`stop_reason: evidence_error`); yarıda kalan yanıt modeli çıktısı 200 ile “arama tamamlanamadı” metnidir.
- Görseller yalnız `ADAPTIVE_VISUAL_INDEX=1` iken açıklanır; `0` iken görsel sağlayıcısına hiçbir istek gitmez ve `/ready` `vision: false` gösterir. Görselin kaynağı doğrulanmadan bayt veya alt metin gönderilmez. Doğrulanmış adres yönlendirme yaparsa (301/302/…) yönlendirme izlenmez ve görsel atlanır: `data:` görsel içinde bulunduğu sayfaya aittir; BookStack yüklemesi `/api/image-gallery` ile `uploaded_to` sayfasına çözülür ve hem bu sayfa hem içeren sayfa politikadan geçmelidir; dış adres yalnız `IMAGE_ALLOW_EXTERNAL=1` ve `IMAGE_TRUSTED_HOSTS` birlikte izin verirse kullanılır; çözülemeyen kaynak engellenir. Yükleyen sayfa kısıtlanınca o görselin açıklamaları silinir ve görseli gösteren sayfalar yeniden indekslenir.
- Katalog sayıları ve listeleri yönetici dahil herkes için yalnız politikadan geçen sayfaları sayar. Katalog verisi modele gitmeden önce her istekte BookStack’in sayfa, kitap, bölüm ve raf listeleriyle (tür başına bir liste okuması) doğrulanır: bekleyen işi olan, BookStack’te taşınmış, değişmiş ya da kitap/bölüm adı değişmiş sayfalar sayılmaz. Katalog çıktısı belge içeriği sayılır ve doğrulanmış sayfa kimlikleriyle gönderilir. Listeler okunamazsa yanıt HTTP 503 olur.
- Açık sayfa: widget sayfa başlığını soruya koymaz; sunucu doğrulanmış açık sayfayı kendisi ekler. İstemcinin bildirdiği açık sayfa kısıtlıysa (veya doğrulanamıyorsa), soru o sayfanın istemci başlığını ya da BookStack listesindeki adını içeriyorsa hiçbir sağlayıcıya istek gitmeden “bulunamadı” yanıtı döner; bu başlığı içeren geçmiş mesajları atılır. Karşılama metinleri görsellerden yalnız `ADAPTIVE_VISUAL_INDEX=1` iken söz eder. Belirsizlik notuyla sorulan açıklayıcı soru `clarify_evidence` amacıyla (belge amacı) ve yalnız bağlı sayfa kimlikleriyle gider; sayfalar bağlı değilse model çağrılmaz, sabit soru kullanılır.
- Sohbet: yalnız selamlama veya teşekkürden oluşan mesaj (`hi`, `merhaba`, `hallo`, `bonjour`, `thanks`, `teşekkürler` …) model çağrısı olmadan aynı dilde sabit metinle yanıtlanır (`adaptive/language.py`). Diğer küçük sohbetler ve “ne yapabilirsin?” soruları yönlendiricinin `greeting` niyetiyle `conversation` amacına gider; bu istekte belge içeriği yoktur, asistanın yeteneklerini ve kullanıcının dilinde yanıt vermesini söyler. Model hata verirse, boş ya da e-posta içeren (uydurma iletişim) bir yanıt dönerse yerine kullanıcının dilinde sabit karşılama metni yazılır; bu durum 503 yapmaz. Kanıt değerlendirmesi belirsizlik bildirip kapsam bulamazsa “bulunamadı” yerine tek bir açıklayıcı soru sorulur. Hiçbir yol HTTP 200 ile boş yanıt dönmez; 503 gövdesi `detail` yanında kullanıcının dilinde `answer` metni taşır ve widget bunu gösterir. Belge yanıtlarındaki e-posta/telefon, kaynak sayfada geçiyorsa korunur.
- Webhook olayları: `page_create`, `page_update`, `page_move`, `page_restore`, `page_delete`, `book_update`, `book_sort`, `book_delete`, `chapter_create`, `chapter_update`, `chapter_move`, `chapter_delete`, `bookshelf_update`. Kitap/bölüm olaylarında indeksteki sayfalar hemen gizlenir ve BookStack’teki güncel içerik listesiyle birlikte tek tek yeniden değerlendirilir. Raf olayı tam uzlaştırma başlatır. `rag_service/deploy/register-page-webhook.php` politika modunda bu olayları kaydeder.

`/ready` çıktısındaki `egress_policy` alanı modu, reddedilen kimlik sayılarını, görsel durumunu, `restricted_indexed_pages` ve `reconcile_completed` değerlerini gösterir; ilki 0 değilse `checks.egress_policy`, ilk tam uzlaştırma bir kez başarıyla bitmediyse `checks.egress_reconcile`, yasaklı kimlik listesi (denylist) yüklenmediyse `checks.egress_denylist`, indeks boşken BookStack’te izinli yayımlanmış sayfa varsa `checks.egress_index_populated` yanlış olur ve `/ready` 503 döner. `recover` ayrıca görsel sahibi veya bağlantı hedefi değişmiş sayfaları yeniden kuyruğa yazar. Görselin yüklendiği sayfa reddedilen bir kitapta veya bölümdeyse içeren sayfa da kısıtlı sayılır. `python -m adaptive.cli audit` aynı sayıyı raporlar; `recover` saklı kısıtlı sayfaları mezar taşına çevirir, bu sayfalardan türeyen görsel açıklamalarını siler ve onları gösteren sayfaları yeniden indeks kuyruğuna yazar.

Sayfa metni: politika modunda sayfa metni yalnız BookStack’in işlenmiş HTML’inden üretilir; ham `markdown` alanı hiç kullanılmaz. Her `<a>` bir tarayıcı gibi çözülür: HTML varlıkları ve yüzde kodlaması kararlı hale gelene kadar açılır, göreli ve `../` yollar sayfanın kendi adresine göre birleştirilir, büyük/küçük harf ve `/./` normalleştirilir, şemasız `//host` ve http/https farkı yok sayılır; BOOKSTACK_URL, BOOKSTACK_EXTERNAL_URL ve APP_URL’deki tüm sunucu adları BookStack sayılır (port ve şemadan bağımsız). Bağlantı metni izin listesiyle tutulur, adres asla tutulmaz: metin yalnız bağlantı dış bir http(s) sunucusuna (ya da `mailto:`, `tel:`, sayfa içi `#`) gidiyorsa veya politikanın izin verdiği bir BookStack sayfasına çözülüyorsa kalır; bu sayfa `linked_pages` içinde saklanır ve her istekte canlı doğrulanır. Diğer her bağlantı (kısıtlı veya çözülemeyen sayfa, bölüm, kitap, raf, kısıtlı sayfanın eki, `javascript:` vb.) metni ve adresiyle `[link removed]` olur. Dönüşümden sonra düz metinde kalan, BookStack sunucusunu gösteren ya da BookStack yolu ile başlayan (`link`, `books`, `shelves`, `attachments`, `uploads`, `search`, `pages`, `chapters`, `images`, `tags`, `api`) her adres benzeri parça `[link]` olur; `/etc/hosts` gibi diğer yollar korunur. Görsel alt metni yalnız kaynağı doğrulanmış ve açıklaması üretilmiş görsellerde etiket olarak kullanılır; alt metin, görsel açıklaması ve OCR çıktısı aynı temizlikten geçer.

Yasaklı kimlikler (denylist): politika ve BookStack’in canlı kataloğundan reddedilen kitapların içindeki veya reddedilen bölümler, bunların içindeki veya reddedilen sayfalar (kimlik, slug, ad) ve bu sayfalara yüklenmiş eklerin adları bellekte tutulur. Tam uzlaştırmada ve kitap/bölüm değişikliğinde yenilenir; kısıtlı bir yerde bulunan yeni sayfa hemen eklenir; daha önce kısıtlı olan bir sayfanın işi listeyi yeniler. İzinli bir varlıkla paylaşılan adlar ve slug’lar listeye girmez. Dış istek denetimi her gövdeyi normalleştirir (HTML varlıkları ve yüzde kodlaması açılır, NFKC, görünmez karakterler atılır, küçük harf, boşluklar tekleşir) ve şu durumlarda reddeder: kısıtlı bir ad (tam kelime; 2 kelimeden az VE 12 karakterden kısa adlar çok genel sayılıp atlanır, örn. "Archive", "Notes"), yol parçası olarak kısıtlı bir slug (aynı eşik), kısıtlı bir sayfanın `/link/<id>`’si ve bildirilmiş/bağlı bir sayfaya ait olmayan her iç bağlantı. Liste yüklenmeden hiçbir istek dışarı gitmez. Adlar hiçbir log satırına yazılmaz (yalnız reddetme kategorisi); politika modunda httpx istek logu WARNING seviyesine çekilir. Kısıtlı bir adı düz metin olarak içeren izinli sayfa indekslenmez (geri tutulur).

Tazelik: bir isteğin belge taşıyan her dış çağrısı (judge, judge tekrarı, clarify, tool_answer, catalog_answer, özet, görsel ve yedek görsel modeli, belge embedding’i) gönderilmeden önce bildirilen her sayfayı BookStack’ten yeniden doğrular; canlı okumalar yalnız tek bir çağrının doğrulaması içinde paylaşılır. HTTP yeniden denemeleri, kesik yanıtla büyük sınır ve yedek modeller de ayrı birer doğrulama yapar. Judge’ın kanıttan yazdığı takip sorgusunun embedding’i kanıt sayfalarını bildirir (`derived_query`) ve aynı denetimden geçer.

Include’lar: BookStack bir sayfadaki `{{@<id>}}` ve `{{@<id>#<bölüm>}}` etiketlerini API `html` alanına API token’ının yetkisiyle işler. Bu yüzden sayfanın işlenmemiş kaynağı (`raw_html` ve markdown) yalnız include etiketlerini bulmak için okunur, metin hiçbir zaman ondan üretilmez. Include edilen her sayfa (iç içe olanlar da, en çok 5 düzey) canlı okunur ve politikanın izin verdiği bir yerde olmalıdır; biri kısıtlı, bulunamıyor veya okunamıyorsa sayfanın tamamı indekslenmez. Include edilen sayfalar `included_pages` içinde revizyonlarıyla saklanır: cevapta her çağrıda canlı doğrulanır (izinli ve aynı revizyon), kullanıcı include edilen her sayfayı görebiliyor olmalıdır (BookStack de include’u okuyucunun yetkisiyle işler), include edilen sayfa değişir veya taşınırsa içeren sayfa yeniden kuyruğa yazılır. API yanıtında `raw_html` yoksa sayfa indekslenmez (iş hata verir). Bu kural şema `pc-v6` ile geldi.

Embedding öncesi doğrulama: her embedding grubundan önce sayfanın kendisi ile görsel sahipleri ve include edilen sayfalar (izinli ve aynı revizyon) ve bağlantı hedefleri (izinli) canlı doğrulanır; biri tutmazsa sayfa geri tutulur.

Açık sayfa: yönlendirici açık sayfanın başlığını gördüğünde yazdığı her arama sorgusunun embedding’i o sayfanın kimliğini bildirir (`derived_query`).

Denylist yükleme: servis açılışında yüklenir (dolu indeksle yeniden başlatmada `/ready` istek beklemeden 200 olur), arka planda dakikada bir kontrol edilip `RAG_DENYLIST_REFRESH_S` (varsayılan 900 sn) dolunca yenilenir. İzinli bir sayfa reddedilen bir yere taşınınca aynı işte tam yenileme yapılır (adı izinli listeden çıkar). Politikada reddedilen bir kitap, bölüm veya sayfa kimliği token tarafından listelenemiyorsa (yok ya da görünmüyor) denylist “eksik” sayılır: yüklenmemiş gibi hiçbir istek dışarı gitmez, `/ready` `checks.egress_denylist=false` ve `egress_policy.denylist.status="incomplete"` ile 503 döner. Bu nedenle indeksleme token’ı kısıtlı varlıkların meta verisini (ad, slug, ek adları) okuyabilmelidir; üretimde mevcut Admin düzeyindeki token kalır. Politika dosyasındaki `page_ids` (örn. `[22, 23, 28, 30]`) de aynı şekilde çözülmelidir; silinmiş bir sayfanın kimliği politika dosyasından çıkarılmalıdır.

Geri tutma: indeksleme sırasında herhangi bir adım reddedilirse (örn. sayfa görsel çağrısı sırasında taşındı, gövde yasaklı bir ad içeriyor) sayfanın hiçbir parçası embedding’e gönderilmez ve yayımlanmaz; sayfa mezar taşına çevrilir ve logda yalnız ret kategorisi görünür. İş başarısız sayılmaz, sonsuz yeniden deneme olmaz.

Görsel kaynakları ve bağlantı hedefleri sayfanın kendi revizyonuyla saklanır; görselin yüklendiği sayfa değişirse (taşınma, düzenleme) içeren sayfa yeniden indekslenene kadar cevaplarda kullanılmaz ve webhook onu kuyruğa yazar. Görselden türeyen metin yalnız görselin yüklendiği sayfayı görebilen kullanıcıların cevaplarında kullanılır; aksi halde içeren sayfa o kullanıcı için cevap dışında kalır (bilinçli olarak tutucu). Bağlantı metni için kullanıcı kapsamı kontrol edilmez: bağlantı metni bağlantıyı içeren sayfanın parçasıdır ve kullanıcı bu metni BookStack’te zaten görür (kabul edilen durum). Her sayfa işinden sonra yalnız durumu, onu referans eden sayfa en son işlendikten sonra değişmiş olan hedefler (görsel sahibi, bağlantı hedefi, include) referans eden sayfayı yeniden kuyruğa yazar; izinli ama indekste olmayan bir hedef (henüz işlenmemiş ya da kendi nedeniyle geri tutulmuş) sayfaları sonsuz döngüde birbirini kuyruğa yazdırmaz. `recover` ve açılış süpürmesi bu koşulu aramaz (tek seferlik). Bir istekte BookStack’e giden okuma sayısı arttı: belge taşıyan her çağrıda bildirilen her sayfa için sayfa, kitap ve bölüm okunur.

Kalan risk: Kitap 20’yi görebilen bir kullanıcı PISA 2029 metnini sohbete yapıştırırsa bu metin modele gider. `AI: true` olan başka bir kitaba yazılan PISA 2029 bilgisi de gider. Görselin piksel içeriği gönderimden önce taranamaz; koruma kaynak doğrulamasıdır.

### Canlı kontrollerin BookStack yükü

Politika modunda her soru yaklaşık 15 BookStack API isteği yapar: aday sayfalar, kitapları ve bölümleri her model çağrısından önce yeniden doğrulanır. Bir doğrulamanın sayfaları yan yana okunur (tüm istekler için toplam 3 okuma). BookStack varsayılan olarak IP başına dakikada 180 istek kabul eder (`API_REQUESTS_PER_MIN`), yani servis dakikada yaklaşık 12 sorudan sonra HTTP 429 alır. Sınır BookStack'in `.env` dosyasında `API_REQUESTS_PER_MIN=600` ile yükseltilir; yapılandırma önbelleğe alınmadıysa yeniden başlatma gerekmez. Üretimde 600 ile 4 eşzamanlı istekte dakikada 33 soru hatasız yanıtlandı (2026-12-23). Doğrulanamayan sayfa cevaptan çıkarılır; kullanıcı 503 veya "yeterli bilgi bulamadım" görür, logda `Could not verify BookStack page` yazar.

### Yoğunluk

`RAG_MAX_ACTIVE_SEARCHES=4` ile aynı anda en çok 4 soru işlenir, `RAG_MAX_QUEUED_SEARCHES=20` ile 20 soru sırada bekler. İkisi de varsayılan olarak kapalıdır (0). Sıra doluysa (503) ya da soru süresi içinde sıra gelmediyse (504) yanıtta `"busy": true` bulunur ve widget hata yerine "high traffic" mesajı gösterir. Başka nedenli hatalar bu işareti taşımaz.

Öndeki nginx'te `/api/ai-search` için `proxy_read_timeout` değeri `REQUEST_DEADLINE_SECONDS` değerinden büyük olmalıdır (üretimde 100 sn ve 90 sn). nginx varsayılanı 60 saniyedir; o zaman sırada uzun bekleyen kullanıcı kodsuz bir 504 görür.

### Adım bildirimi

Soru işlenirken widget aynı adrese `GET /api/ai-search` isteğiyle yaklaşık 0,6 saniyede bir o ana kadarki adımları sorar: `waiting`, `understanding`, `searching`, `reading` (okunan parça sayısıyla), `writing`. Soru, tarayıcının ürettiği rastgele `X-Progress-Id` ile bulunur. Yanıtta sayfa adı, metin, kullanıcı veya soru yer almaz. Adımlar yalnız sürecin belleğinde tutulur ve cevap verilince silinir; bu yüzden servis tek worker ile çalışmalıdır (Dockerfile böyledir). Öndeki nginx bu adreste GET isteğine izin vermelidir. Bildirim alınamazsa cevap etkilenmez, widget adımları süreye göre gösterir. Başarılı adım istekleri erişim günlüğüne yazılmaz.

### Hata kayıtları

Hatayla biten her soru `failed_questions` tablosuna saat, kullanıcı, soru, HTTP durumu, sebep (`busy`, `timeout`, `unavailable`, `auth`, `invalid`, `error`), o sırada yazılan uyarılar ve süreyle kaydedilir. Kullanıcı widget'ta aynı kaydın 8 haneli kodunu görür (`X-Error-Code`). Doğrulanamayan kullanıcının sorusu saklanmaz; hiç token göndermeyen istekler yalnız günlüğe yazılır. Tablo son 10.000 kaydı tutar.

```
docker exec bookstack_rag_service python deploy/show_failures.py            # son 50 hata
docker exec bookstack_rag_service python deploy/show_failures.py 1a2b3c4d   # tek kod
```

`RAG_LOG_DIR` verilirse servis günlüğü saatli olarak o klasöre de yazılır (`rag_service.log`, en çok 6 x 10 MB) ve konteyner yenilense de kalır.

### Dış gönderim için sürüm onayı

`RAG_APPROVED_REVISIONS_FILE` ayarı, konteynerin içinde okunabilir bir JSON dosyasını gösterir. Dosya pozitif BookStack sayfa kimliklerini tam revizyon özetlerine eşler. Örneğin `{"42":"<64 karakterlik SHA-256>" }`. Boş bir eşleme hiçbir sayfayı onaylamaz. Adayları otomatik olarak dosyaya eklemeyin.

Özel yönetici konsolunda, hedef RAG servisinin BookStack bağlantı ayarlarıyla `python -m adaptive.review_revision 42 --show-text` çalıştırın. Bu komut dış sağlayıcıya bağlanmadan incelenecek metni ve özetini gösterir. Yalnız incelenip onaylanan revizyonun özetini dosyaya koyun. İşaretli içerik için onay özeti üretilmez. Dosyayı yayımlamadan önce onayları doğrulayın. Değişen dosya için RAG’i yeniden başlatıp `/api/sync` ile uzlaştırın.

Onay modunda RAG, mevcut indeksin yanında ayrı `approved-revisions` durum dizini kullanır. Soru ve sohbet geçmişi yerel kalır. Görseller dışarı gönderilmez. Model çağrısı yalnız onaylı revizyondan doğrulanmış metin parçalarını alır. RAG, cevapta kullanılacak sayfayı ve üst belge bilgilerini BookStack’ten yeniden okuyup onayı doğrular. Okuma başarısız olursa o sayfayı cevap dışında tutar. Değişiklik bildirimi işlendiğinde önceki revizyon indekste de kullanımdan kalkar. Yeni sürüm ayrı onay ister.

Webhook’u etkinleştirmeden önce `/ready` çıktısında `revision_approval_required` doğru ve `approved_active_pages` sıfırdan büyük olmalı. BookStack’in çalışan yapılandırması `http://rag_service:8000/api/webhook` adresine izin vermeli. Mevcut RAG konteynerinin webhook anahtarını yazdırmadan, aday checkout içinde şu komutla aboneliği kurabilirsiniz:

```bash
docker exec bookstack_rag_service sh -c 'printf "%s" "$WEBHOOK_SECRET"' |
  docker exec -i --user abc bookstack php -r "$(sed '1d' rag_service/deploy/register-page-webhook.php)"
```

Olaylar `page_create`, `page_update`, `page_delete` ve `book_update` kabul edilir. Aynı sayfanın bekleyen eski işi `superseded` olur. Gövde yalnız sayfa kimliği taşır. Adaptive indeksleme açıkken iş sayfayı BookStack'ten okur ve yeni koleksiyonu da günceller. Okuma hatası işi başarılı saymaz; kuyruk yeniden dener. Bir okuma hatası varken tam uzlaştırma eksik sayfaları silmez. Durum veritabanındaki işlemler tek kilit altında sıralanır. Süresi dolan `scope_ref` kayıtları okunurken ve worker turunda silinir. Tam uzlaştırmada eski koleksiyon yazısı yeni indeks yayınından önce yapılır; eski yazı hata verirse sayfa değişmiş görünmeye devam eder ve iş yeniden dener. Eski koleksiyondan silme hatası da işi başarısız sayar. Gemini anahtarı istek adresine konmaz. Yanıt modeli hata verirse adaptive arama, bulunan parçaları döndürür. `MAX_MODEL_CALLS` her HTTP denemesini sayar.

## Kuyruk

SQLite dosyası `RAG_STATE_DIR/rag_state.sqlite`. Lease süresi `JOB_LEASE_SECONDS` (varsayılan 120). En fazla `JOB_MAX_ATTEMPTS` (varsayılan 5) denemeden sonra kayıt `dead` olur. Uzun HTTP veya model çağrısı sırasında yazma işlemi açık tutulmaz.

Yerel komutlar, `rag_service` dizininden:

```text
python -m adaptive.cli status
python -m adaptive.cli manifest
python -m adaptive.cli recover
python -m adaptive.cli retry-dead JOB_ID
```

`recover` yarım `prepared` revizyonu siler, yazması bitmiş `indexed` revizyonu yayınlar ve `vector_gc` kimliklerini Chroma'dan temizler. `retry-dead` bir dead-letter işini yeniden kuyruğa alır.

## Yeniden indeks ve geri dönüş

Yeni indeks eski koleksiyonun üstüne yazılmaz. Geri dönüş: `ADAPTIVE_RAG=off` ve `ADAPTIVE_INDEXING=0` yapıp RAG konteynerini yeniden başlatın. Eski `bookstack_articles` koleksiyonu yerinde kalır. Embedding modelini değiştirirken mevcut koleksiyon otomatik silinmez: başlangıç uyuşmazlık hatası verir. `ADAPTIVE_COLLECTION` için yeni sürümlü ad seçin, kontrollü tam uzlaştırma ve değerlendirme yapın, sonra trafiği yeni koleksiyona geçirin.

Yeni indeksi doldurmak üretim verisine karşı bu oturumda çalıştırılmadı. Operatör kendi bakım penceresinde, yedeği aldıktan sonra webhook veya kontrollü uzlaştırma ile doldurmalıdır. Başlangıçta otomatik full sync yoktur.

## Yedek ve geri yükleme

Birlikte kopyalayın:

- Chroma dizini (`CHROMA_PERSIST_DIR`)
- `rag_state.sqlite` ve WAL/SHM dosyaları

Geri yüklemeden önce servisi durdurun. Tek süreç sahip olduğu için kopya, çalışan yazıcı varken tutarlı sayılmaz. Testler, kapatılmış SQLite dosyasının kopyasından aktif revizyon metninin okunabildiğini doğruladı. Tam Chroma dosya kopyası bu oturumda üretim volume'u üzerinde denenmedi.

Sır değiştirmek: `RAG_SECRET_TOKEN` değerini BookStack ve RAG ortamında birlikte değiştirin; `WEBHOOK_SECRET` değerini BookStack webhook ayarındaki URL ile eşleyin; sonra kontrollü konteyner yeniden oluşturması yapın. Eski imzalı sayfa token'ları TTL sonunda reddedilir. Mevcut MariaDB volume'unda yalnız `.env` içindeki `DB_PASS` değişikliği veritabanı kullanıcı şifresini değiştirmez; önce gerçek DB kullanıcısını döndürün, ardından `.env` değerini güncelleyin. Mevcut BookStack `APP_KEY` değerini veri şifrelemesi ve oturumlara etkisini değerlendirmeden değiştirmeyin. Bu iki işlem için doğrulanmış yedek ve bakım penceresi gerekir.

## Migrate an existing deployment to OpenAI

Keep the current RAG instance serving its index during preparation. The staging instance uses a separate directory for Chroma, the job queue, revision state, and the image cache. Both directories live on the existing RAG volume. Use a fresh directory name if that path has already been used with a different model.

1. Make the updated source available on the server and verify the current `OPENAI_API_KEY` can use `/v1/responses` and `/v1/embeddings`. Keep a private copy of the active `.env` for rollback. From the Compose project directory, create a private settings file containing only these overrides:

   ```dotenv
   AI_PROVIDER=openai
   EMBEDDING_MODEL_ID=text-embedding-3-small
   IMAGE_VISION_PROVIDER=openai
   OPENAI_VISION_MODEL=gpt-6-luna
   OPENAI_VISION_REASONING_EFFORT=high
   GEMINI_API_KEY=
   RAG_DATA_DIR=/app/chroma_db/openai-v1
   ADAPTIVE_COLLECTION=bookstack_articles_openai_pc_v1
   ADAPTIVE_RAG=on
   ADAPTIVE_INDEXING=1
   ENABLE_INDEX_WORKER=1
   ```

2. Set `openai_settings` to the path of that file. Start a staging instance with its own data directory and an unpublished port:

   ```bash
   docker compose --env-file .env --env-file "$openai_settings" run \
     --no-deps --detach --rm --name bookstack_rag_openai_staging rag_service
   ```

3. Check readiness and queue a full reconciliation. The worker reads pages visible to the configured BookStack token and writes to the new index. This run sends indexed text and eligible images to OpenAI and incurs API usage.

   ```bash
   docker exec -i bookstack_rag_openai_staging python - <<'PY'
   import os
   import httpx

   base = "http://127.0.0.1:8000"
   health = httpx.get(f"{base}/health").raise_for_status().json()
   ready = httpx.get(f"{base}/ready").raise_for_status().json()
   assert health["provider"] == "openai"
   assert health["chroma_dir"] == "/app/chroma_db/openai-v1"
   assert ready["embedding_model_id"] == "text-embedding-3-small"
   assert ready["active_collection"] == "bookstack_articles_openai_pc_v1"
   assert os.environ.get("IMAGE_VISION_PROVIDER") == "openai"
   assert os.environ.get("OPENAI_VISION_MODEL") == "gpt-6-luna"
   assert os.environ.get("OPENAI_VISION_REASONING_EFFORT") == "high"
   assert not os.environ.get("GEMINI_API_KEY")
   headers = {"X-RAG-Token": os.environ["RAG_SECRET_TOKEN"]}
   print(httpx.post(f"{base}/api/sync", headers=headers).raise_for_status().json())
   PY
   ```

4. Check the queue and published page count in staging. Wait for `done` to increase and for `queued`, `leased`, and `dead` to be zero. Confirm the page count and run a test query from an authorized scope before switching traffic. `/ready` can return 200 when a collection is empty, so use the queue, page count, and retrieval results as well.

   ```bash
   docker exec bookstack_rag_openai_staging python -m adaptive.cli status
   docker exec -i bookstack_rag_openai_staging python - <<'PY'
   import os
   import sqlite3
   from pathlib import Path

   db = Path(os.environ["RAG_STATE_DIR"]) / "rag_state.sqlite"
   with sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True) as conn:
       pages = conn.execute(
           "SELECT COUNT(*) FROM page_state WHERE status = 'published' AND active_revision IS NOT NULL"
       ).fetchone()[0]
   print(f"Published pages: {pages}")
   PY
   ```
5. Stop staging with `docker stop bookstack_rag_openai_staging`. Merge the staging settings into the production `.env`, keeping its other values, and run `docker compose up -d --no-deps --force-recreate rag_service`. Reconcile once more to pick up BookStack edits since staging began. Reload the BookStack page to obtain a new user scope, verify that the widget cites an accessible page, and confirm that a new page change reaches the index.
6. To roll back, restore the saved `.env` and recreate only `rag_service`. The old directory still contains its own index, image cache, and revision state. Reconcile against current BookStack content after rolling back.

## Test komutları

`rag_service` dizininde, ağa ve üretim volume'una gerek olmadan:

```text
python -m pytest -q
```

Küçük kapasite dumanı, varsayılan 40 sayfa, hash gömme:

```text
python benchmarks/capacity_smoke.py --pages 40
```

Gerçek sayfalara daha yakın çok bölümlü sentetik profil (Gemini çağırmaz):

```text
python benchmarks/capacity_smoke.py --pages 10000 --sections 12 --words-per-section 80 --queries 100 --embedder minilm
```

Çıktı gerçek chunk sayısını, sayfa başına chunk'ı ve sıralı aramada p50/p95'i gösterir. Bu yine gerçek BookStack içeriğini, Gemini embedding kotasını veya eşzamanlı kullanıcı yükünü temsil etmez; 10.000 sayfa varsayılan koşu değildir.
