# المواصفات الهندسية للمستوى 6D: المواجهة العادلة وجهاً لوجه — SpringV6 (10M) ضد Dense Transformer (10M)

* **الإصدار:** `6.3.0-locked` (Level 6D — Head-to-Head Continual Learning Benchmark)
* **الحالة:** مواصفات مغلقة وجاهزة للتنفيذ المحلي ثم التشغيل على `Google Colab Pro (A100 / L4)`
* **المتطلب الأساسي:** إغلاق ووسم **`v6.2.0-locked`** على الالتزام **`438f03b`** (بعد التحقّق الحيّ على `NVIDIA A100`: مطابقة `fp32 = 4.77e-7`، تسريع `7.19×`، إيقاظ ذاتي `100%`، و`avg_final_val_bpb = 3.6602` في `scale_10m_v6`).
* **النطاق:** بناء مرجع **`Dense Transformer`** قياسي (Pre-LN `RMSNorm` + `RoPE` + `SwiGLU` + `Causal SDPA` + `AdamW`) معزولاً بالكامل داخل `experiments/` لمقارنة **`SpringV6 (10M)`** ضده على نفس البيانات التدفقية الثلاثة (`15 MB` لكل مجال، بدون `Replay`) وبنفس خط السير `experiments/runner.py` ومقاييس `metrics.json`، مع أداة مقارنة آلية (`experiments/compare.py`).

---

## 1. قاعدة العزل المعماري (`Zero Core Touch`)

1. **تجميد تام لـ `src/spring_cell/` و`pyproject.toml`:** يُمنع تعديل أي ملف داخل `src/spring_cell/**` (المستويات `1–6C`) أو اختبارات `Levels 1–6C` (`328` اختباراً) أو `pyproject.toml`.
2. **عزل `Autograd / nn.Module` داخل `experiments/` فقط:** يمثّل `Dense Transformer` النموذج القياسي المرجعي (المُدرَّب بـ `PyTorch Autograd + AdamW`)، لذا يعيش كوده حصرياً في `experiments/transformer_baseline.py` حتى تبقى نواة `src/spring_cell/` نظيفة `100%` من أي `Autograd` وتحت حماية حارس الـ `AST` المزدوج.
3. **ملفات المستوى `6D` المعزولة:**
   * `experiments/transformer_baseline.py` — معمارية `ByteDenseTransformer` القياسية (إعدادات `preset_1m` و`preset_10m`، حفظ/تحميل نقاط التوقف `.pt` ذرّياً، `evaluate_bpb`، وتوليد `generate`).
   * `experiments/adapters.py` — إضافة `DenseTransformerAdapter(BenchmarkModel)` وتسجيل `model_kind == "dense_transformer"` في المصنع (`build_model_adapter`).
   * `experiments/configs/smoke_1m_transformer.yaml` و`experiments/configs/scale_10m_transformer.yaml`.
   * `experiments/compare.py` — أداة `CLI` (`python -m experiments.compare --spring <metrics.json> --transformer <metrics.json>`) تولّد جدول مقارنة رقمي واضح (`Markdown` + `JSON`) لمصفوفات `3×3`، و`BWT / FWT`، و`Avg Final Val BPB`، و`Peak VRAM (128/512/2048)`، و`bytes/sec`.
   * `notebooks/colab_level6b.ipynb` — إضافة خلية تشغيل `scale_10m_transformer.yaml --resume` وخلية عرض المقارنة وجهاً لوجه (`compare.py`).
   * `tests/test_level6d_transformer_benchmark.py` — اختبارات العقود والتكامل المحلي السريع (`CPU`, `< 25s`, `0` تحذيرات).

---

## 2. شروط العدالة الصارمة في المقارنة (`Fairness Contract`)

لضمان أن المقارنة علمية ونزيهة بلا أي انحياز لأي طرف:

| البعد | `SpringV6 (scale_10m_v6.yaml)` | `Dense Transformer (scale_10m_transformer.yaml)` |
| :--- | :--- | :--- |
| **التمثيل والمفردات** | بايتات `UTF-8` خام (`V = 260`) بدون علامات مجال | نفس بايتات `UTF-8` خام (`V = 260`) بدون علامات مجال |
| **ميزانية المعاملات (`10M`)** | `10.09M` (قبل `Hot-Plug`) / `12.19M` (بعده) | **`~10.1M – 10.5M`** (`d_model=384, n_layers=6, n_heads=6, d_ff=1024` أو مكافئ دقيق `10.1M–10.5M`) |
| **ميزانية المعاملات (`1M`)** | `1.18M` | **`~1.18M`** (`d_model=160, n_layers=4, n_heads=4, d_ff=448`) |
| **البيانات والتقسيم** | `TinyStories` $\to$ `GSM8K` $\to$ `Alpaca Python` (`15 MB` تدريب + `512 KB` `Held-out Val` لكل مرحلة، `Zero Replay`) | **نفس الترتيب، نفس الميزانية، نفس `seed=20260610`، نفس `B=32, chunk_bytes=256`، `Zero Replay`** |
| **الدقة والعتاد** | `bfloat16` حوسبة / `float32` أوزان سيادية (`A100/L4`) | `bfloat16` حوسبة (`autocast`) / `float32` أوزان ومُحسّن `AdamW` (`A100/L4`) |
| **المُحسّن (`Optimizer`)** | نوابض `Implicit Euler` المحلية (صفر `BPTT`) | **`AdamW` القياسي** (`lr=3e-4`, `weight_decay=0.01`, `grad_clip=1.0`, `betas=(0.9, 0.95)`) |
| **الـ `Hot-Plug` قبل المرحلة 3** | `+2` خبراء (`hot_plug_before_phase3: 2`) | `hot_plug_before_phase3: 0` (نموذج كثيف ثابت السعة؛ `hot_plug_max_diff: 0.0`) |

---

## 3. مواصفات `ByteDenseTransformer` (`experiments/transformer_baseline.py`)

1. **البنية القياسية الحديثة (LLaMA-style Byte Transformer):**
   * طبقة تضمين بايتات `nn.Embedding(260, d_model)` + رأس إخراج `nn.Linear(d_model, 260, bias=False)` (مربوط الوزن `weight-tied` أو منفصل حسب الميزانية الدقيقة `~10.2M`).
   * `n_layers` كتلة `Pre-LN`: `RMSNorm` $\to$ `Causal Multi-Head Self-Attention` مع **`RoPE`** و`F.scaled_dot_product_attention(..., is_causal=True)` (يستفيد تلقائياً من `FlashAttention` على `A100/L4`) $\to$ `RMSNorm` $\to$ **`SwiGLU`** (`w1, w2, w3`).
   * نافذة سياق تدعم حتى `T = 2048` (لقياس `peak_vram_by_seq_len` عند `T ∈ {128, 512, 2048}` وإبراز فارق نمو الذاكرة التربيعي/الخطي أمام $O(1)$ في `SpringV6`).
2. **واجهة `DenseTransformerAdapter`:**
   * تطابق عقد `BenchmarkModel` بالكامل: `train_chunk()`, `evaluate_bpb()`, `generate()`, `save_checkpoint()`, `load_checkpoint()`, `capacity_report()`, و`parameter_breakdown()`.
   * عند حفظ نقطة التوقف عبر `runner.py --resume`، تحفظ حالة أوزان النموذج + حالة `AdamW` ذرّياً (`.pt` عبر ملف مؤقت + `os.replace`) لضمان استئناف سليم على `Google Drive`.

---

## 4. أداة المقارنة الآلية (`experiments/compare.py`)

تقرأ ملفي `metrics.json` (`SpringV6` و`Dense Transformer`) وتنتج:
1. **جدول المقارنة الرئيسي (`Markdown`):**
   * `Avg Final Val BPB`، و`BWT` (النسيان الخلفي)، و`FWT` (كفاءة التعلّم).
   * مصفوفة `3×3` جنباً إلى جنب مع إبراز **`ΔForgetting`** في النثر والرياضيات بعد المرحلة الثالثة.
   * جدول `Peak VRAM (MB)` و`Forward ms` عند `T = 128, 512, 2048`.
   * الإنتاجية (`bytes/sec`) وإجمالي زمن التدريب.
2. **ملف ملخّص `comparison_summary.json`** يُحفظ تلقائياً في مسار اختياري `--out`.

---

## 5. الاختبارات المحلية الإلزامية (`tests/test_level6d_transformer_benchmark.py`)

تُنفَّذ محلياً على `Windows CPU` بدون إنترنت (`0` تحذيرات، `< 25s`):
1. **`test_L6D_01_transformer_configs_and_param_parity`:** التحقق من صحة `smoke_1m_transformer.yaml` و`scale_10m_transformer.yaml` وأن عدد معاملات `10M Transformer` يقع ضمن `[9.8M, 10.8M]` (مطابق لـ `preset_10m` في `SpringV6`).
2. **`test_L6D_02_transformer_causal_and_checkpoint_roundtrip`:** التحقق من السببية الصارمة (تعديل بايت مستقبلي لا يغيّر `logits` السابقة بفرق `< 1e-6`) وتطابق الحفظ/التحميل الذرّي `.pt` (`0.0`).
3. **`test_L6D_03_offline_end_to_end_and_resume`:** تشغيل `runner.py --offline-smoke` مع `DenseTransformerAdapter` (3 مراحل + `--resume` بعد المرحلة 1) والتحقق من اكتمال `metrics.json` ومصفوفة `3×3` و`BWT/FWT` وعينات التوليد.
4. **`test_L6D_04_compare_cli_generates_valid_report`:** تشغيل `experiments/compare.py` على مخرجي `--offline-smoke` (`SpringV6` و`Dense Transformer`) والتحقق من صحة جدول `Markdown` و`comparison_summary.json`.