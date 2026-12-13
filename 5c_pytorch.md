# المواصفات الهندسية للمستوى 5C: محرك PyTorch بالدفعات بدون Autograd والنصوص الحقيقية (Batched Zero-Autograd Real-Text Spring-PC)

* **الإصدار:** `5.3.0-locked` (Level 5C — Batched Zero-Autograd PyTorch Engine, Byte-Level UTF-8, Subspace-Orthogonal Fixed Projection & Real-Text Continual Learning)
* **الحالة:** مواصفات مغلقة وجاهزة للتنفيذ والاختبار (Ready for Implementation & Verification)
* **المتطلب الأساسي:** إغلاق المستويات `1` (`53/53`)، `2` (`63/63`)، `4A` (`24/24`)، `4B` (`37/37`)، `5A` (`30/30`)، و`5B` (`39/39`) بنجاح إجمالي **`246 / 246`** اختباراً دون أي تحذيرات عددية.
* **النطاق:** نقل المرجع الرياضي الذهبي لـ `Level 5B (v5.2.1-locked)` إلى محرك **`PyTorch` نقي بالدفعات بدون `Autograd`** يعمل بواجهة موحّدة على `CPU` و`CUDA` بدقة مزدوجة (`float64` للمطابقة الذهبية و`float32` للتدريب السريع)، مع مُرمّز بايت شامل (`Byte-Level UTF-8`, $V = 264$)، وإسقاط ثابت مضغوط متعامد الفضاء الجزئي ($V = 264 \to d = 64$)، وقناع حشو صارم للدفعات، وحفظ ذرّي عابر للأجهزة `.npz`، وواجهة تدفق نصوص حقيقية جاهزة للتوسّع على `Google Colab`.

---

## 1. قاعدة عدم التراجع والعزل المعماري (Read-Only Core Mandate)

1. **تجميد النواة (`246 / 246` غير ممسوسة):** يُمنع تعديل أي سطر في الملفات الـ `26` السابقة (`Level 1 + 2 + 4A + 4B + 5A + 5B`) أو `pyproject.toml` أو ملفات الاختبارات الـ `18` القائمة (`246 / 246 PASS`).
2. **وحدات المستوى 5C المستقلة (`7` ملفات جديدة فقط):**
   * `src/spring_cell/torch_realtext_tokenizer.py` (`TextTokenizer`, `ByteLevelTokenizer`, `OneHotTorchEncoder`, `FixedProjectionEncoder`, `TextBatcher`)
   * `src/spring_cell/torch_realtext_config.py` (`TorchRealTextConfig`)
   * `src/spring_cell/torch_realtext_layer.py` (`TorchSelectiveResidualLayer`, `TorchSoftmaxVocabHead`)
   * `src/spring_cell/torch_realtext_network.py` (`TorchRealTextNetwork`)
   * `tests/test_level5c_contracts.py`
   * `tests/test_level5c_invariants.py`
   * `tests/test_level5c_continual.py`
3. **عقد انعدام `Autograd` الصارم (`Strict Zero-Autograd Contract`):**
   * جميع المعاملات والمصفوفات داخل `5C` تُنشأ بـ `requires_grad=False`، وجميع عمليات التشغيل محصورة داخل `torch.no_grad()`.
   * يُمنع تماماً استدعاء `.backward()` أو `torch.autograd.grad()` أو استخدام `torch.nn.Parameter`؛ ويُتحقق من ذلك آلياً عبر فحص `AST` ساكن وفحص زمني (`grad_fn is None`).
   * يُستخدم مولّد عشوائي معزول (`torch.Generator`) داخل الشبكة دون تعديل البذرة العامة للنظام.

---

## 2. المُرمّز الشامل (`ByteLevelTokenizer`) والإسقاط المتعامد (`FixedProjectionEncoder`)

### 2.1 مُرمّز البايت (`ByteLevelTokenizer`, $V = 264$)
* يُنفَّذ خلف واجهة `TextTokenizer` القابلة للتبديل لاحقاً بمُرمّز `BPE`:
  * المعرّفات `0..7` لرموز التحكم والمجالات الثمانية: `<PAD>=0`, `<BOS>=1`, `<EOS>=2`, `<TEXT>=3`, `<MATH>=4`, `<CODE>=5`, `<SYS>=6`, `<USR>=7`.
  * المعرّفات `8..263` لقيم البايت الخام `0..255` (`UTF-8`) — **صفر رموز مجهولة (`Zero <UNK>`)** عبر الإنجليزية، الرياضيات، الكود، العربية، وأي نص مستقبلي.

### 2.2 الإسقاط الثابت المتعامد الفضاء الجزئي (`FixedProjectionEncoder`, $V = 264 \to d = 64$)
لمنع تداخل رموز التحكم والمجال مع البايتات النصية وتجنّب مشكلة "الأرض المتحركة":
* تُقسَّم مصفوفة الإسقاط المجمّدة $E \in \mathbb{R}^{V \times d}$ (بذرة ثابتة `proj_seed`) إلى فضاءين جزئيين متعامدين تماماً:
  1. **كتلة التحكم والمجالات (`rows 0..7`, `cols 0..7`):** مصفوفة متعامدة $8 \times 8$ مولَّدة عبر تحليل `QR` (وأصفار في الأعمدة `8..d-1`)، بجداء نقطي `0.0` بين أي رمزين من رموز التحكم.
  2. **كتلة البايتات (`rows 8..263`, `cols 8..d-1`):** متجهات عشوائية ثابتة البذرة مطبّعة الطول ($\|E_v\|_2 = 1.0$) ومحصورة في الأعمدة `8..d-1` (وأصفار في الأعمدة `0..7`).
* **النتيجة الهندسية:** الجداء النقطي بين أي علامة مجال (`<TEXT>`, `<MATH>`, `<CODE>`) وأي بايت نصي يساوي **`0.000000` بالضبط**، وتبقى بصمة `SHA-256` لمصفوفة $E$ محفوظة داخل ملف الـ `Checkpoint`.
* يُوفَّر أيضاً `OneHotTorchEncoder` ($E = I_V$) للتحقق من التطابق الذهبي (`< 1e-12`) مع `Level 5B (NumPy)`.

---

## 3. الصياغة الرياضية للمحرك المتجهي بالدفعات (`Batched Spring-PC`)

### 3.1 أثر السياق التراكمي الموزون بالبداية (`Dense vs One-Hot Context Trace`)
* **مع الإسقاط الكثيف الموقَّع (`FixedProjectionEncoder`):** يُلغى القص السالب (`clip(0, 1)`) لمنع انهيار التشابه الجيبي إلى $1/\pi \approx 0.318$:
  $$\tilde{x}_{b, t} = \tilde{x}_{b, t-1} + \gamma_{\text{onset}}^{t_b} \cdot x_{b, t}, \qquad \gamma_{\text{onset}} = 0.50$$
  $$\hat{s}_{b, t} = \frac{\tilde{x}_{b, t}}{\|\tilde{x}_{b, t}\|_2 + \epsilon}$$
* **مع `OneHotTorchEncoder`:** يُحافظ تلقائياً على `clip(..., 0.0, 1.0)` مع $\gamma_{\text{onset}} = 0.60$ لضمان التطابق الذهبي `< 1e-12` مع `Level 5B`.

### 3.2 التهيئة ثابتة المقياس (`Unit-Norm Layer 1 & Top-K Scale-Invariant Upper Layers`)
* **الطبقة الأولى ($l = 1$):** لأن $\|E_v\|_2 = 1.0$ لكل رمز، تبقى التهيئة **`std_w = g_tok = 1.2`** و**`std_g = sigma_g = 0.25`** (بدون القسمة على $\sqrt{d}$).
* **الطبقات العليا ($l \ge 2$):** الحفاظ الصارم على ثبات المقياس عند التوسيع الجراحي من `v5.2.1-locked`:
  $$N_{\text{eff}} = \max\!\big(1,\; \min(N_{\text{act\_in}}, \text{top\_k})\big), \qquad \text{std}_W = \frac{\text{upper\_w\_gain}}{\sqrt{N_{\text{eff}}}}, \qquad \text{top\_m} = \max\!\left(1, \left\lceil \frac{N_{\text{eff}}}{10} \right\rceil\right)$$
  مع `upper_w_gain = 2.5`، و`gate_lr_mult = 30.0`، و`alpha_init_bank = (0.30, 0.15, 0.08, 0.04)`، و`t_grace = 1600`، و`t_cooldown = 1600`.

### 3.3 قناع الحشو الصارم للدفعات (`Padding-Invariant Batching`)
لأي دفعة من $B$ تسلسلات (`token_ids` بشكل `(B, T)` و`loss_mask` بشكل `(B, T)`):
* عند كل خطوة زمنية $t$، يُحسب القناع `is_pad = (token_ids[:, t] == pad_id)` وتُجمَّد جميع متغيرات الذاكرة العاملة للعينات المحشوة عبر `torch.where(is_pad, prev, new)` لكلٍّ من `(v, psi_W, psi_b, psi_G, psi_c, ctx_trace, ctx_step)`.
* تُحسب خسارة `Cross-Entropy` حصراً عبر `torch.log_softmax(logits, dim=-1)` وتُطبَّع بـ $\ln(V)$ ($E_{\text{norm}} = \mathcal{L}_{\text{CE}} / \ln(V)$).
* يُؤخذ متوسط التدرّجات المحلية ومتوسط $E_{\text{norm}}$ عبر **العينات النشطة فقط** (`active_count = loss_mask[:, t].sum().clamp(min=1.0)`).
* تُحدَّث بصمة العمود $p_j$ نحو متوسط `ctx_trace[b]` للعينات النشطة التي وجّهت العمود $j$ فقط (`r[b, j] == 1`).

### 3.4 البحث التراجعي المتجهي لكل عينة والدقة الهجينة (`Per-Sample Backtracking & float64 Lifecycle`)
* يحافظ استدلال `Local PC` على المشتقة العميقة ثلاثية المسارات من `v5.2.1-locked` بمتجه معامل خطوة مستقل لكل عينة `beta_pc` بحجم `(B,)`، مع سماحية متكيفة مع الدقة:
  * `float64`: `energy_tol = 1e-12`
  * `float32`: `energy_tol = 1e-5 * (1.0 + |F_old|)`
* تبقى جميع المصفوفات الثقيلة بدقة التشغيل (`float32` أو `float64`)، بينما تُحفظ **إحصاءات دورة الحياة الخفيفة** (`Dual Welford count/mean/M2`, `E_out EMA`, `tau`) بـ **`float64` دائماً** لمنع انجراف قرارات التخرّج وتدوير الضوضاء تحت `float32`.

---

## 4. الحفظ الذرّي عابر الأجهزة، التوسيع الحيّ، وواجهة `TextBatcher`

1. **`save_checkpoint(filepath)` / `load_checkpoint(filepath, device=None, dtype=None)`:**
   * كتابة ذرّية عبر ملف مؤقت ثم `os.replace()` بصيغة `.npz` (`allow_pickle=False`)، تشمل بيانات `JSON` الوصفية، وجميع مصفوفات الطبقات $1 \dots D$ ورأس المفردات والبصمات، وبصمة **`SHA-256`** لمصفوفة `FixedProjectionEncoder`.
   * تُستبعد الذاكرة العاملة وتُصفّر بالبت عند التحميل، مع التحقق الصارم من تطابق بصمة `SHA-256` ورفض الملف عند أي تعارض.
2. **`expand_dormant_columns(num_new_columns)`:** توسيع حيّ داخل الجهاز الحالي (`CPU` أو `CUDA`) بتشويش **`0.0` بالبت** على جميع المجالات السابقة.
3. **`TextBatcher` ومقاييس الأداء:** واجهة خفيفة لتحميل ملفات نصية خام أو `JSONL` (`prompt/completion`) إلى دفعات `(token_ids, loss_mask)` جاهزة للتشغيل على `CPU` و`CUDA`، مع إدراج `tokens_per_sec` و`memory_mb` داخل `capacity_report()`.

---

## 5. مصفوفة الاختبارات الإلزامية للمستوى 5C (`Level 5C Verification Suite`)

تُنفَّذ الاختبارات السبعة الآتية بالإضافة إلى اختبارات العقود (`test_level5c_contracts.py`) وجميع الاختبارات الـ `246` السابقة عبر `pytest -v` دون أي تحذيرات:

1. **`test_L5C_01_golden_parity_with_level5b_and_zero_autograd_guard`:** تطابق `< 1e-12` مع `DeepSelectiveNetwork (Level 5B NumPy)` عند `B = 1`, `float64`, `OneHot` عبر الاحتمالات و`Local PC` و`15` خطوة تدريب و`wake_columns` و`expand_dormant_columns` + فحص `AST` وزمن التشغيل لمنع أي `Autograd`.
2. **`test_L5C_02_padding_invariant_batching_and_vectorized_energy_descent`:** تطابق الاحتمالات والتوليد والتحديثات بين `B = 1` ودفعة محشوة غير متساوية الطول `B = 6` + هبوط طاقة رتيب مستقل لكل عينة في `float64` و`float32`.
3. **`test_L5C_03_subspace_orthogonality_and_deep_silent_hotplug`:** جداء نقطي `0.0` بالضبط بين علامات المجال والبايتات الـ `256`، تشابه سياقي `< 0.10` عبر `50` بايتاً مشتركاً، وتشويش `0.000e+00` بعد `wake_columns()` و`expand_dormant_columns(16)`.
4. **`test_L5C_04_batched_float32_deep_noise_recycling`:** تدوير **`9 / 9`** أعمدة ضوضاء عبر `3` بذور في `float32` بالدفعات مع تصفير ذرّي عبر الطبقات الثلاث ورأس المفردات.
5. **`test_L5C_05_atomic_cross_device_checkpoint_and_sha256_guard`:** تطابق **`0.000e+00`** بالبت بعد حفظ `.npz` (`allow_pickle=False`) $\to$ حذف $\to$ تحميل $\to$ توليد واستكمال `10` خطوات تدريب، مع رفع `ValueError` عند اختلاف بصمة `SHA-256` للإسقاط.
6. **`test_L5C_06_realtext_batcher_utf8_and_throughput_metrics`:** ترميز/فك ترميز `UTF-8` بلا `<UNK>` (إنجليزية، رياضيات، `Python`، عربية)، تحميل `JSONL` ونص خام، وتقارير `tokens_per_sec` و`memory_mb` في `capacity_report()`.
7. **`test_L5C_07_realtext_three_domain_incremental_ablation` (الاختبار الحاسم على النصوص الحقيقية):**
   `Byte-Level V = 264 -> d = 64`، `D = 3`، `H: 32 -> 48`، `top_k = 16`، `b_wake = 16`، `B = 6`، `float32`، بدون إعادة بيانات (`Zero Replay`) على `18` جملة حقيقية (`6` لكل مجال):
   * **المرحلة 1 (`<TEXT>`):** `<TEXT> A whale lives near ` $\to$ `the sea.<EOS>` (`camel -> sand`, `robin -> tree`, `trout -> lake`, `bison -> hill`, `panda -> wood`).
   * **حفظ `phase1.npz` $\to$ حذف $\to$ تحميل.**
   * **المرحلة 2 (`<MATH>`):** `<MATH> calc: 12 + 15 = ` $\to$ `27.<EOS>` (`12+24=36`, `25+14=39`, `45-12=33`, `45-24=21`, `54-12=42`).
   * **حفظ `phase2.npz` $\to$ حذف $\to$ تحميل $\to$ `expand_dormant_columns(16)` (`H: 32 -> 48`) والتحقق من `0.0` تشويش.**
   * **المرحلة 3 (`<CODE>`):** `<CODE> def get(item: int): ` $\to$ `return item<EOS>` (`node`, `user`, `data`, `code`, `text`).
   * **المقارنة الثلاثية (`Model A` الكامل vs `Model B` مرجع `Fixed-λ` مطابِق vs `Model C` انتقائي عميق غير محمي `H = 48`, `top_k = None`, $\gamma = \alpha_k = 0$):**
     * يحقق `Model A` حيرة `PPL < 1.30`، `E_norm < 0.05`، **تطابقاً نصياً كاملاً $\ge 90\%$** على المجالات الثلاثة، ونسياناً `< 0.02`، وتداخلاً `< 0.05`، وإثبات نشاط وتصلّب الطبقات العليا (`l = 2, 3`)، وتفوّقاً حاسماً على `Model B` و`Model C`.