# المواصفات الهندسية للمستوى 6B: خط سير التجارب الموحّد ومنصة التوسيع على Colab A100 (Unified Experiment Workflow & Profiler Harness)

* **الإصدار:** `6.1.0-locked` (Level 6B — Unified Continual Benchmark & A100 Profiling Harness)
* **الحالة:** مواصفات مغلقة وجاهزة للتنفيذ والاختبار المحلي ثم التشغيل على `Google Colab Pro (A100)`
* **المتطلب الأساسي:** استقرار الإصدار المغلق **`v6.0.0-locked`** (`Levels 1–6A`, **`308 / 308` PASS**, `0` تحذيرات) في سجل `Git` (`acb5956`).
* **النطاق:** بناء منصّة تجارب موحّدة ومحايدة (`experiments/` + `notebooks/colab_level6b.ipynb`) معزولة تماماً عن نواة `src/spring_cell/`، تخدم المراحل الثلاث القادمة دون إعادة كتابة: **`6B` (`SpringV6 1M → 10M` بـ `PyTorch` + `torch.profiler`)**، ثم **`6C` (`Triton` على نفس الـ `YAML` والبيانات)**، ثم **`6D` (المقارنة الشاملة ضد `10M Dense Transformer`)**.

---

## 1. قاعدة العزل المعماري (Read-Only Core Mandate)

1. **تجميد تام للنواة (`308 / 308` غير ممسوسة):** يُمنع تعديل أي سطر في `src/spring_cell/` (بما فيها `v6/` و`Levels 1–5C`) أو `tests/test_level[1-6a]*.py` أو `pyproject.toml`.
2. **ملفات المستوى `6B` المعزولة فقط:**
   * `experiments/__init__.py`
   * `experiments/config.py` — `ExperimentConfig` (قراءة/حفظ `YAML`/`JSON` بدون تبعيات إلزامية معقدة، والتحقق الصارم من القيم).
   * `experiments/datasets.py` — محمّل بايتات تدفقي (`HFByteStream` لـ `HuggingFace streaming=True` + `OfflineSyntheticStream` لاختبارات `pytest` المحلية بدون إنترنت) مع تقسيم حتمي صارم **`Train / Held-out Val`**.
   * `experiments/adapters.py` — واجهة `BenchmarkModel` المجردة والمحايدة + مغلّف `SpringV6Adapter` (جاهزة لاستقبال `TritonSpringV6Adapter` في `6C` و`DenseTransformerAdapter` في `6D` دون تعديل `runner.py`).
   * `experiments/telemetry.py` — حساب مصفوفة **`3×3` لـ `Held-out Val BPB`** (`Avg Final Val BPB`, `BWT`, `FWT`)، ذروة `VRAM` عبر أطوال سياق `[128, 512, 2048]`، وملخّص **`torch.profiler`** (أعلى `15` عملية استهلاكاً للزمن والذاكرة) مع حفظ `metrics.json` ذرّياً.
   * `experiments/runner.py` — المحرك الموحّد (`CLI` قابل للاستدعاء بـ `python -m experiments.runner --config ... [--resume] [--offline-smoke]`).
   * `experiments/configs/smoke_1m_v6.yaml` و`experiments/configs/scale_10m_v6.yaml`.
   * `notebooks/colab_level6b.ipynb` — دفتر `Google Colab Pro (A100)` جاهز للربط مع `Google Drive` والتشغيل والاستئناف.
   * `tests/test_level6b_workflow.py` — اختبارات العقود والتكامل المحلي السريع (`Offline Smoke`, `Resume`, `Hot-Plug 0.0`, `3×3 BWT/FWT`, `YAML` validation).

---

## 2. بوابة التحقق من `CUDA` وسياسة الدقة لـ `A100` (`CUDA Smoke & Auto-Precision`)

1. **الاختيار التلقائي لدقة الحوسبة (`compute_dtype: "auto"`):**
   * عند التشغيل على `A100 / L4` (`torch.cuda.is_available() and torch.cuda.is_bf16_supported()`): يختار تلقائياً **`bfloat16`** للحوسبة مع إبقاء الأوزان السيادية وحالات النوابض (`W, W0, K, U`) بـ **`float32`** وإحصاءات دورة الحياة بـ **`float64`**.
   * على `T4` أو `CPU`: يتراجع تلقائياً إلى **`float32`** لتجنّب بطء محاكاة `bf16`.
2. **فحص `CUDA` الإلزامي قبل التدريب (`run_cuda_smoke_check`, `< 30s`):**
   عند توفر `device="cuda"`، ينفّذ `runner.py` تلقائياً قبل بدء المرحلة 1 التحقق من:
   * إنشاء `SpringV6Network(preset_mini(), device="cuda")` وتمرير دفعة تدريب بدون أخطاء جهاز.
   * مطابقة الحفظ والتحميل الذرّي `.npz` عبر الأجهزة (**`CUDA → disk → CPU → CUDA`**) بفرق **`0.000e+00`** في الاحتمالات.
   * سلامة `torch.Generator(device="cuda")` في التوليد (`generate()`) وتطابق `add_dormant_experts(2)` بتشويش **`0.000e+00`** على الـ `GPU`.

---

## 3. البيانات التدفقية والتقسيم الصارم (`Train / Held-out Val`)

تُقرأ جميع المجالات الثلاثة كتيار بايتات `UTF-8` خام بلا أي علامات مجال (`<TEXT>/<MATH>/<CODE>` غائبة تماماً)، مفصولة برمز `<EOS>` ومُعبّأة في دفعات مستطيلة `(B, chunk_bytes)`:

| المرحلة | المجال | مصدر `HuggingFace` (`streaming=True`) | التنسيق النصّي | ميزانية `1M Smoke` | ميزانية `10M A100` |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **1** | **`Prose`** | `roneneldan/TinyStories` | حقل `text` مباشرة | `2 MB` تدريب + `256 KB` تحقق | `15 MB` تدريب + `512 KB` تحقق |
| **2** | **`Math`** | `openai/gsm8k` (`main`) | `question + "\n" + answer` | `2 MB` تدريب + `256 KB` تحقق | `15 MB` تدريب + `512 KB` تحقق |
| **3** | **`Code`** | `iamtarun/python_code_instructions_18k_alpaca` | `instruction + "\n" + output` | `2 MB` تدريب + `256 KB` تحقق | `15 MB` تدريب + `512 KB` تحقق |

* **عقد العزل الصارم للتحقق (`Zero Contamination`):** يُقتطع تيار **`Held-out Val`** أولاً من بداية الدفق (أو من قسم `validation`/`test` الرسمي إن وُجد) ويُخزّن محلياً ككتلة بايتات ثابتة طوال التجربة؛ ولا يبدأ تيار التدريب إلا بعد استبعاد كامل عينات التحقق، مع إمكانية تدوير دفق التدريب (`epoch wrap`) فقط عندما يكون حجم المصدر أقل من الميزانية المستهدفة (كما في `gsm8k`).

---

## 4. بروتوكول التعلّم المستمر الكامل والـ `Hot-Plug` في `scale_10m_v6.yaml`

تُنفَّذ المراحل الثلاث بالتقسيط الصارم (**`Zero Replay`**) مع تفعيل الإيقاظ الذاتي **`auto_wake`** وحفظ ذرّي دوري على مسار الإخراج (أو `Google Drive`) يدعم الاستئناف **`--resume`**:

1. **المرحلة 1 (`Prose`):** تدريب `SpringV6 (preset_10m(), B=32, chunk_bytes=256)` $\to$ حفظ `phase1_final.npz` + `state.json` $\to$ تقييم `Held-out Val BPB` على `[Prose, Math, Code]` (الصف 1 من مصفوفة `3×3`).
2. **المرحلة 2 (`Math`):** استئناف من المرحلة 1 بدون بيانات `Prose` (مع `auto_wake` للخبراء النائمين) $\to$ حفظ `phase2_final.npz` $\to$ تقييم `Held-out Val BPB` على `[Prose, Math, Code]` (الصف 2).
3. **التوسيع الجراحي الحيّ (`Hot-Plug +2 Experts`):** قبل بدء المرحلة 3، يُنفَّذ `add_dormant_experts(2)` (`6 → 8` خبراء موجَّهين) مع **تحقق فوري من تشويش `0.000e+00`** على دفعة تحقق حقيقية من `Prose` و`Math` وتسجيل `hot_plug_max_diff` في `metrics.json`.
4. **المرحلة 3 (`Code`):** تدريب بدون بيانات سابقة (مع `auto_wake` للخبيرين المضافين حيّاً) $\to$ حفظ `phase3_final.npz` $\to$ تقييم `Held-out Val BPB` على `[Prose, Math, Code]` (الصف 3).

---

## 5. مقاييس الإخراج الموحّدة (`metrics.json`) وتقرير `torch.profiler`

تُحفظ النتائج النهائية ذرّياً في `<output_dir>/metrics.json` وتشمل:
1. **مصفوفة `3×3` لـ `Held-out Val BPB`** ($R_{i,j}$: أداء المجال $j$ بعد المرحلة $i$) مع حساب:
   * **`avg_final_val_bpb`** $= \frac{1}{3}\sum_{j=1}^3 R_{3,j}$
   * **النقل الخلفي / النسيان (`BWT`)** $= \frac{1}{2}\big((R_{3,1} - R_{1,1}) + (R_{3,2} - R_{2,2})\big)$ *(الأقرب للصفر أو السالب أفضل؛ الموجب يعني نسياناً)*
   * **كفاءة التعلّم (`FWT / Gain`)** $= \frac{1}{3}\sum_{j=1}^3 (R_{0,j} - R_{j,j})$
2. **مقاييس الأداء والموارد:** `bytes_per_sec`، `patches_per_sec`، `compression_ratios`، `hot_plug_max_diff`، `capacity_report()` بعد كل مرحلة، وجدول **`peak_vram_by_seq_len`** عند `T ∈ {128, 512, 2048}`.
3. **تقرير `torch.profiler` (عند تفعيل `profile_steps > 0`):** تشغيل `3` خطوات إحماء + `5` خطوات قياس في المرحلة 1 واستخراج أعلى `15` عملية حسب `cuda_time_total` (أو `cpu_time_total`) في `profiler_summary.txt` و`metrics.json` لتحديد نواة **`Triton`** رقم `#1` في `Level 6C`.
4. **عينات توليد مفتوح:** `3` نصوص مولَّدة (`128` بايتاً لكل مجال) في نهاية التجربة للتحقق البشري من جودة اللغة والكود.

---

## 6. الاختبارات المحلية الإلزامية (`tests/test_level6b_workflow.py`)

تُنفَّذ محلياً على `Windows CPU` بدون إنترنت (`0` تحذيرات، `< 30s`):
1. **`test_L6B_01_yaml_configs_valid_and_10m_budget`:** التحقق من صحة `smoke_1m_v6.yaml` و`scale_10m_v6.yaml` وأن الأخير يُنشئ `preset_10m()` (~`10.08M`) ويفعّل `hot_plug_before_phase3 = 2` و`auto_wake = True`.
2. **`test_L6B_02_dataset_strict_train_val_isolation`:** التحقق من عدم تسرب أي عينة من `Held-out Val` إلى تيار التدريب ومن سلامة التعبئة `(B, chunk_bytes)` وفواصل `<EOS>`.
3. **`test_L6B_03_offline_end_to_end_3phase_hotplug_and_metrics`:** تشغيل `runner.py` كاملاً بوضع `--offline-smoke` (3 مراحل + `Hot-Plug +2` بتشويش `0.000e+00` + مصفوفة `3×3` + `BWT/FWT` + `profiler_summary.txt` + `metrics.json` + عينات توليد).
4. **`test_L6B_04_atomic_resume_after_interruption`:** محاكاة انقطاع بعد المرحلة 1 ثم الاستئناف بـ `--resume` وإثبات استكمال المرحلتين 2 و3 بنجاح وتطابق `metrics.json`.
5. **`test_L6B_05_colab_notebook_valid_json`:** التحقق من أن `notebooks/colab_level6b.ipynb` ملف `nbformat 4` سليم وخالٍ من مسارات محلية مكسورة.