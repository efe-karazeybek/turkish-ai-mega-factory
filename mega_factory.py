import os
import json
import time
import random
import sqlite3
import subprocess
import tempfile
from collections import Counter
from datetime import datetime, timezone
from google import genai
from pydantic import BaseModel

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

MODELS = [
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
]

os.makedirs("datasets/by_module", exist_ok=True)
os.makedirs("datasets/unified_llm_train", exist_ok=True)
now_utc = datetime.now(timezone.utc)
month_tag = now_utc.strftime("%Y_%m")

unified_train_path = f"datasets/unified_llm_train/tr_ai_mega_train_{month_tag}.jsonl"
dpo_train_path = f"datasets/unified_llm_train/tr_ai_dpo_preferences_{month_tag}.jsonl"

existing_hashes = set()
module_counts = Counter()

for fname in os.listdir("datasets/by_module"):
    if fname.endswith(".jsonl"):
        mod_name = fname.split("_20")[0]
        with open(os.path.join("datasets/by_module", fname), "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    sig = obj.get("signature", "")
                    if sig:
                        existing_hashes.add(sig)
                    module_counts[mod_name] += 1
                except Exception:
                    pass

def call_gemini(prompt: str, schema_cls, temp: float = 0.85, seed_offset: int = 0):
    for attempt in range(4):
        model_name = MODELS[(attempt + seed_offset) % len(MODELS)]
        try:
            res = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": schema_cls,
                    "temperature": temp,
                },
            )
            return json.loads(res.text)
        except Exception as e:
            print(f"Geçici yoğunluk ({model_name}): {e}")
            time.sleep(6)
    return None

def save_record(module_name: str, sig: str, raw_obj: dict, instruct_obj: dict | None = None, dpo_obj: dict | None = None) -> bool:
    clean_sig = sig.strip().lower()[:180]
    if not clean_sig or clean_sig in existing_hashes:
        return False
    raw_obj["signature"] = clean_sig
    raw_obj["module"] = module_name
    raw_obj["timestamp"] = datetime.now(timezone.utc).isoformat()

    mod_file = f"datasets/by_module/{module_name}_{month_tag}.jsonl"
    with open(mod_file, "a", encoding="utf-8") as mf:
        mf.write(json.dumps(raw_obj, ensure_ascii=False) + "\n")

    if instruct_obj:
        instruct_obj["module"] = module_name
        with open(unified_train_path, "a", encoding="utf-8") as uf:
            uf.write(json.dumps(instruct_obj, ensure_ascii=False) + "\n")

    if dpo_obj:
        dpo_obj["module"] = module_name
        with open(dpo_train_path, "a", encoding="utf-8") as df:
            df.write(json.dumps(dpo_obj, ensure_ascii=False) + "\n")

    existing_hashes.add(clean_sig)
    module_counts[module_name] += 1
    return True

# --- PYDANTIC ŞEMALARI ---
class CodeItem(BaseModel):
    problem_tr: str
    function_name: str
    solution_code: str
    unit_tests: str
    time_complexity: str
    explanation_tr: str

class CodeBatch(BaseModel):
    items: list[CodeItem]

class SqlItem(BaseModel):
    schema_sql: str
    seed_sql: str
    question_tr: str
    query_sql: str
    explanation_tr: str

class SqlBatch(BaseModel):
    items: list[SqlItem]

class CotItem(BaseModel):
    domain: str
    question_tr: str
    step_by_step_thinking: str
    final_answer_tr: str

class CotBatch(BaseModel):
    items: list[CotItem]

class DpoItem(BaseModel):
    topic: str
    prompt_tr: str
    chosen_factual_tr: str
    rejected_hallucination_tr: str
    error_reason_tr: str

class DpoBatch(BaseModel):
    items: list[DpoItem]

class AgentItem(BaseModel):
    available_tools_json: str
    user_query_tr: str
    step1_tool_call_json: str
    step1_mock_result_json: str
    step2_tool_call_json: str
    step2_mock_result_json: str
    final_response_tr: str

class AgentBatch(BaseModel):
    items: list[AgentItem]

class RagItem(BaseModel):
    context_document_tr: str
    question_tr: str
    is_answerable_from_context: bool
    grounded_answer_tr: str

class RagBatch(BaseModel):
    items: list[RagItem]

class TranslationDeepItem(BaseModel):
    source_lang: str
    source_text: str
    natural_turkish: str
    nuance_note_tr: str

class TranslationDeepBatch(BaseModel):
    items: list[TranslationDeepItem]

class GrammarIdiomItem(BaseModel):
    category: str  # 'deyim_ve_uslup' veya 'turkish_grammar_morph'
    prompt_tr: str
    input_tr: str
    output_tr: str

class GrammarIdiomBatch(BaseModel):
    items: list[GrammarIdiomItem]

added_stats = Counter()

# 1. MODÜL: CANLI TEST EDİLMİŞ PYTHON ALGORİTMA FABRİKASI
print("1/8 - Verified Python modülü çalışıyor...")
code_res = call_gemini("""
Türkçe yapay zeka kodlama veri seti için 8 adet orta-ileri seviye Python algoritma problemi üret.
Kurallar:
- Sadece Python standart kütüphanesi (math, collections, itertools, heapq, re, datetime vb.) kullanılsın.
- 'solution_code' içinde input() veya dosya/ağ erişimi olmasın; saf fonksiyon olsun.
- 'unit_tests' içinde en az 4 adet assert ifadesi olsun ve fonksiyonu doğrudan test etsin.
""", CodeBatch, temp=0.85, seed_offset=1)

if code_res:
    for item in code_res.get("items", []):
        full_script = f"{item['solution_code']}\n\n{item['unit_tests']}\nprint('PASS')\n"
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
                tmp.write(full_script)
                tmp_path = tmp.name
            proc = subprocess.run(["python", tmp_path], capture_output=True, text=True, timeout=4)
            os.remove(tmp_path)
            if proc.returncode == 0 and "PASS" in proc.stdout:
                ok = save_record(
                    "verified_python",
                    item["problem_tr"],
                    item,
                    instruct_obj={
                        "instruction": "Aşağıdaki problemi çözen temiz, optimize edilmiş bir Python fonksiyonu yaz ve zaman karmaşıklığını açıkla.",
                        "input": item["problem_tr"],
                        "output": f"```python\n{item['solution_code']}\n```\n\n**Zaman Karmaşıklığı:** {item['time_complexity']}\n\n**Açıklama:** {item['explanation_tr']}"
                    }
                )
                if ok:
                    added_stats["verified_python"] += 1
        except Exception:
            pass

# 2. MODÜL: CANLI SQLITE DOĞRULAMALI TEXT-TO-SQL FABRİKASI
print("2/8 - Verified Text-to-SQL modülü çalışıyor...")
sql_res = call_gemini("""
Türkçe Text-to-SQL veri seti için 8 adet gerçekçi veritabanı senaryosu üret (yapay zeka sistemleri, e-ticaret, lojistik, yazılım projeleri, kütüphane, finans vb.).
Kurallar:
- 'schema_sql': SQLite uyumlu CREATE TABLE ifadeleri (en az 2 ilişkili tablo).
- 'seed_sql': Tabloları dolduran örnek INSERT INTO ifadeleri.
- 'question_tr': JOIN, GROUP BY, HAVING veya alt sorgu gerektiren doğal Türkçe soru.
- 'query_sql': Soruyu çözen ve en az 1 satır sonuç döndüren geçerli SQLite SELECT sorgusu.
""", SqlBatch, temp=0.85, seed_offset=2)

if sql_res:
    for item in sql_res.get("items", []):
        try:
            conn = sqlite3.connect(":memory:")
            cur = conn.cursor()
            cur.executescript(item["schema_sql"])
            cur.executescript(item["seed_sql"])
            cur.execute(item["query_sql"])
            rows = cur.fetchall()
            conn.close()
            if rows is not None and len(rows) > 0:
                item["verified_row_count"] = len(rows)
                ok = save_record(
                    "verified_sql",
                    item["question_tr"],
                    item,
                    instruct_obj={
                        "instruction": "Verilen SQLite veritabanı şemasına uygun olarak Türkçe soruyu yanıtlayan SQL sorgusunu yaz.",
                        "input": f"Şema:\n{item['schema_sql']}\n\nSoru: {item['question_tr']}",
                        "output": f"```sql\n{item['query_sql']}\n```\n\n**Açıklama:** {item['explanation_tr']}"
                    }
                )
                if ok:
                    added_stats["verified_sql"] += 1
        except Exception:
            pass

# 3. MODÜL: ADIM ADIM AKIL YÜRÜTME (CHAIN-OF-THOUGHT / REASONING)
print("3/8 - Reasoning CoT modülü çalışıyor...")
cot_res = call_gemini("""
Türkçe akıl yürütme (Chain-of-Thought) veri seti için 10 adet zorlayıcı mantık, olasılık, kombinatorik, algoritmik düşünme ve yanal düşünme problemi üret.
'step_by_step_thinking' alanında problemi çözerken yapılan ara kontrolleri, olasılık elemelerini ve adım adım akıl yürütmeyi detaylıca yaz.
""", CotBatch, temp=0.9, seed_offset=0)

if cot_res:
    for item in cot_res.get("items", []):
        ok = save_record(
            "reasoning_cot",
            item["question_tr"],
            item,
            instruct_obj={
                "instruction": "Aşağıdaki problemi adım adım düşünerek ve tüm mantık basamaklarını göstererek çöz.",
                "input": item["question_tr"],
                "output": f"<think>\n{item['step_by_step_thinking']}\n</think>\n\n**Kesin Cevap:** {item['final_answer_tr']}"
            }
        )
        if ok:
            added_stats["reasoning_cot"] += 1

# 4. MODÜL: HALÜSİNASYON AVCISI & DPO TERCİH FABRİKASI
print("4/8 - Hallucination DPO modülü çalışıyor...")
dpo_res = call_gemini("""
Türkçe yapay zeka modellerinin uydurma bilgi (halüsinasyon) üretmesini engellemek için 10 adet DPO (Direct Preference Optimization) veri çifti üret.
- 'prompt_tr': Yanıltıcı öncül içeren veya ince bilgi gerektiren tarih, bilim, coğrafya, dilbilim veya teknoloji sorusu.
- 'chosen_factual_tr': %100 doğru, net ve dürüst yanıt.
- 'rejected_hallucination_tr': İlk bakışta çok akıcı ve ikna edici görünen ama içinde ince bir bilimsel/tarihsel/mantıksal uydurma barındıran yanıt.
""", DpoBatch, temp=0.85, seed_offset=1)

if dpo_res:
    for item in dpo_res.get("items", []):
        ok = save_record(
            "hallucination_dpo",
            item["prompt_tr"],
            item,
            dpo_obj={
                "prompt": item["prompt_tr"],
                "chosen": item["chosen_factual_tr"],
                "rejected": item["rejected_hallucination_tr"],
                "error_analysis": item["error_reason_tr"]
            }
        )
        if ok:
            added_stats["hallucination_dpo"] += 1

# 5. MODÜL: ÇOK ADIMLI AJAN & API ARAÇ KULLANIMI (AGENTIC TOOL-USE)
print("5/8 - Agent Tool-Use modülü çalışıyor...")
agent_res = call_gemini("""
Türkçe otonom yapay zeka ajanları için 8 adet çok adımlı araç kullanımı (Multi-step Function Calling) senaryosu üret.
Kullanıcının karmaşık isteğini çözmek için önce 1. aracın çağrıldığı, sonucunun alındığı, ardından 2. aracın çağrıldığı ve tüm sonuçların doğal Türkçeyle sentezlendiği gerçekçi JSON akışları kur.
""", AgentBatch, temp=0.85, seed_offset=2)

if agent_res:
    for item in agent_res.get("items", []):
        ok = save_record(
            "agent_tool_use",
            item["user_query_tr"],
            item,
            instruct_obj={
                "instruction": "Tanımlı API araçlarını sırasıyla kullanarak kullanıcının çok adımlı görevini tamamla.",
                "input": f"Araçlar: {item['available_tools_json']}\nKullanıcı İsteği: {item['user_query_tr']}",
                "output": f"Adım 1 Çağrı: {item['step1_tool_call_json']}\nAdım 1 Sonuç: {item['step1_mock_result_json']}\nAdım 2 Çağrı: {item['step2_tool_call_json']}\nAdım 2 Sonuç: {item['step2_mock_result_json']}\nFinal Yanıt: {item['final_response_tr']}"
            }
        )
        if ok:
            added_stats["agent_tool_use"] += 1

# 6. MODÜL: BAĞLAMA DAYALI RAG VE BELGE ANLAMA (GROUNDED QA)
print("6/8 - RAG Grounded QA modülü çalışıyor...")
rag_res = call_gemini("""
Türkçe RAG (Retrieval-Augmented Generation) ve belge okuma modelleri için 10 adet veri üret:
- 'context_document_tr': Yapay zeka, yazılım mimarisi, astronomi, ekonomi veya tarih üzerine 3-4 cümlelik yoğun bilgi içeren Türkçe teknik metin.
- 'question_tr': Metinle ilgili soru (7 tanesi metinden doğrudan cevaplanabilir olsun; 3 tanesi metinde HİÇ geçmeyen bir detayı sorsun).
- 'grounded_answer_tr': Cevap metinde varsa yalnızca metindeki bilgilere dayanarak net yanıt ver; metinde yoksa dış bilgi uydurmadan "Verilen metinde bu soruya dair bilgi bulunmamaktadır." şeklinde dürüstçe belirt.
""", RagBatch, temp=0.85, seed_offset=0)

if rag_res:
    for item in rag_res.get("items", []):
        ok = save_record(
            "rag_grounded_qa",
            item["question_tr"],
            item,
            instruct_obj={
                "instruction": "Yalnızca aşağıda verilen referans metindeki bilgilere dayanarak soruyu yanıtla. Metinde olmayan hiçbir bilgiyi tahmin etme veya ekleme.",
                "input": f"Referans Metin:\n{item['context_document_tr']}\n\nSoru: {item['question_tr']}",
                "output": item["grounded_answer_tr"]
            }
        )
        if ok:
            added_stats["rag_grounded_qa"] += 1

# 7. MODÜL: KÜLTÜREL, DEYİMSEL VE TEKNİK ÇEVİRİ DERİNLİĞİ
print("7/8 - İleri Düzey Çeviri Derinliği modülü çalışıyor...")
trans_res = call_gemini("""
Yapay zeka çeviri modellerini geliştirmek için 12 adet yüksek zorlukta çeviri örneği üret (İngilizce, Almanca, İspanyolca ve Fransızcadan doğal Türkçeye).
- Özellikle teknik yazılım terimleri, deyimler, atasözleri ve çeviri hatasına açık kalıplar seç.
- 'natural_turkish': Mekanik kelime çevirisi değil, ana dili Türkçe olan bir uzmanın kuracağı en doğal cümle.
- 'nuance_note_tr': Neden bu şekilde çevrildiğini açıklayan kısa dilbilimsel not.
""", TranslationDeepBatch, temp=0.9, seed_offset=1)

if trans_res:
    for item in trans_res.get("items", []):
        ok = save_record(
            "idiomatic_tr_translation",
            item["source_text"],
            item,
            instruct_obj={
                "instruction": f"Aşağıdaki {item['source_lang']} cümleyi deyimsel ve bağlamsal anlamını koruyarak en doğal Türkçeye çevir ve çeviri nüansını açıkla.",
                "input": item["source_text"],
                "output": f"**Doğal Türkçe Çeviri:** {item['natural_turkish']}\n\n**Çeviri Notu:** {item['nuance_note_tr']}"
            }
        )
        if ok:
            added_stats["idiomatic_tr_translation"] += 1

# 8. MODÜL: TÜRKÇE DİLBİLGİSİ, MORFOLOJİ, ÜSLUP VE SENTETİK OCR ONARIMI
print("8/8 - Türkçe Dilbilgisi, Üslup ve OCR Onarım modülü çalışıyor...")
gram_res = call_gemini("""
Türkçe dil modellerinin yazım, morfoloji ve üslup hakimiyetini artırmak için 12 adet eğitim çifti üret:
- 6 tanesi 'turkish_grammar_morph': Bitişik/ayrı yazılan kelimeler (de/da, ki, şey, birleşik fiiller), anlatım bozukluğu düzeltme ve ses olayları analizi.
- 6 tanesi 'deyim_ve_uslup': Türkçeye özgü deyimlerin bağlam analizi, ironi tespiti ve resmi-günlük dil dönüşümleri.
""", GrammarIdiomBatch, temp=0.85, seed_offset=2)

def corrupt_turkish_ocr(text: str) -> str:
    replacements = {"ş": "s", "ğ": "g", "ı": "i", "ö": "o", "ü": "u", "ç": "c", "İ": "I", "Ş": "S", "Ğ": "G"}
    chars = list(text)
    for i in range(len(chars)):
        if chars[i] in replacements and random.random() < 0.45:
            chars[i] = replacements[chars[i]]
        elif chars[i] == " " and random.random() < 0.12:
            chars[i] = ""
    return "".join(chars)

if gram_res:
    for item in gram_res.get("items", []):
        cat = item.get("category", "turkish_grammar_morph")
        ok = save_record(
            cat,
            item["input_tr"],
            item,
            instruct_obj={
                "instruction": item["prompt_tr"],
                "input": item["input_tr"],
                "output": item["output_tr"]
            }
        )
        if ok:
            added_stats[cat] += 1

        # Temiz Türkçe metinden sıfır ekstra API maliyetiyle sentetik OCR onarım verisi üret
        if len(item["output_tr"]) > 45:
            noisy = corrupt_turkish_ocr(item["output_tr"])
            if noisy != item["output_tr"]:
                ok_ocr = save_record(
                    "ocr_denoising",
                    noisy,
                    {"corrupted_tr": noisy, "clean_tr": item["output_tr"]},
                    instruct_obj={
                        "instruction": "Taranmış belgeden veya hatalı klavye girişinden gelen bozuk Türkçe metni TDK kurallarına uygun olarak onar.",
                        "input": noisy,
                        "output": item["output_tr"]
                    }
                )
                if ok_ocr:
                    added_stats["ocr_denoising"] += 1

# CANLI İSTATİSTİK PANOSU (STATS.md)
total_records = sum(module_counts.values())
total_added_now = sum(added_stats.values())

stats_lines = [
    "# 🇹🇷 Türkçe Yapay Zeka Mega Eğitim Fabrikası - Canlı İstatistikler",
    "",
    f"- **Son Güncelleme (UTC):** `{now_utc.strftime('%Y-%m-%d %H:%M:%S')}`",
    f"- **Toplam Doğrulanmış Benzersiz Kayıt:** `{total_records:,}`",
    f"- **Son Döngüde Eklenen:** `+{total_added_now}`",
    "",
    "## Uzmanlık Modülü Dağılımı",
    "| Modül | Açıklama | Toplam Kayıt | Son Döngü |",
    "| :--- | :--- | :---: | :---: |",
]

desc_map = {
    "verified_python": "Canlı unit-test onaylı Python algoritmaları",
    "verified_sql": "Canlı SQLite çalıştırma onaylı Text-to-SQL sorguları",
    "reasoning_cot": "Adım adım düşünme zinciri (Chain-of-Thought)",
    "hallucination_dpo": "Halüsinasyon engelleme (RLHF / DPO tercih çiftleri)",
    "agent_tool_use": "Çok adımlı API / otonom ajan araç çağrıları",
    "rag_grounded_qa": "Bağlama dayalı belge okuma ve RAG sentezi",
    "idiomatic_tr_translation": "İleri düzey kültürel, deyimsel ve teknik çeviri",
    "turkish_grammar_morph": "TDK yazım, ek-kök ve anlatım bozukluğu onarımı",
    "deyim_ve_uslup": "Türkçe deyim, bağlam ve üslup dönüşümleri",
    "ocr_denoising": "Bozuk Türkçe & OCR metin onarımı",
}

for mod, count in module_counts.most_common():
    desc = desc_map.get(mod, "Türkçe AI uzmanlık veri seti")
    stats_lines.append(f"| `{mod}` | {desc} | **{count:,}** | +{added_stats[mod]} |")

with open("STATS.md", "w", encoding="utf-8") as sf:
    sf.write("\n".join(stats_lines) + "\n")

print(f"Mega Döngü Tamamlandı: +{total_added_now} yeni doğrulanmış kayıt eklendi. Genel Toplam: {total_records}")
