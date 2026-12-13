# المواصفات الهندسية للمستوى 5A: النواة اللغوية المجهرية والتدريب بالتقسيط (Micro-Language Spring-PC & Incremental Checkpointing)

* **الإصدار:** `5.0.0-locked` (Level 5A — Symbolic Language Core, Softmax-CE, Autoregressive Generation, Checkpointing & Hot-Plug Expansion)
* **الحالة:** مواصفات مغلقة وجاهزة للتنفيذ والاختبار (Ready for Implementation & Verification)
* **المتطلب الأساسي:** إغلاق المستوى الأول (`1.1.0-locked`, `53/53`) والمستوى الثاني (`2.5.0-locked`, `63/63`) والمستوى `4A` (`4.1.0-locked`, `24/24`) والمستوى `4B` (`4.3.1-locked`, `37/37`) بنجاح إجمالي `177 / 177` اختباراً دون تحذيرات عددية.
* **النطاق:** ترقية الشبكة النابضة التنبؤية الزمنية المزوّدة بـ `Thresholded Top-K` إلى **محرك لغوي رمزي متكامل** عبر واجهة `TokenEncoder` معزولة (`One-Hot` $E = I_V$)، ورأس مفردات احتمالي (`Softmax + Cross-Entropy`) داخل `Local PC`، ومحرك توليد ذاتي (`Autoregressive Generation`)، وحفظ ذرّي للتدريب بالتقسيط (`Atomic Checkpointing`)، وتوسيع جراحي للخلايا النائمة (`Hot-Plug Expansion`) بتشويش صفري بالبت (`0.0`).

---

## 1. قاعدة عدم التراجع والعزل المعماري (Read-Only Core Mandate)

1. **تجميد النواة (`177 / 177` غير ممسوسة):** يُمنع تعديل أي سطر في الملفات الـ `16` السابقة (`Level 1 + 2 + 4A + 4B`) أو `pyproject.toml` أو ملفات الاختبارات الـ `12` القائمة (`177 / 177 PASS`).
2. **وحدات المستوى 5A المستقلة (`7` ملفات جديدة فقط):**
   * `src/spring_cell/language_vocab.py` (القاموس وواجهة `TokenEncoder` المعزولة)
   * `src/spring_cell/language_config.py` (إعدادات المحرك اللغوي `LanguageSpringConfig`)
   * `src/spring_cell/language_layer.py` (الطبقة المخفية اللغوية `LanguageTopKSpringLayer` ورأس المفردات `SoftmaxVocabHead`)
   * `src/spring_cell/language_network.py` (الشبكة اللغوية `LanguageSpringNetwork`، التوليد، الحفظ الذرّي، التوسيع الجراحي، مراقب السعة)
   * `tests/test_level5a_contracts.py`
   * `tests/test_level5a_invariants.py`
   * `tests/test_level5a_continual.py`

---

## 2. واجهة الرموز والتمثيل (`LanguageVocab` & `TokenEncoder`)

* يدير `LanguageVocab` التحويل ثنائي الاتجاه بين الرموز النصية (`str`) ومعرّفاتها الصحيحة (`int` في $[0, V-1]$) مع رموز خاصة قياسية (`<PAD>`, `<BOS>`, `<EOS>`) وعلامات المجالات (`<TEXT>`, `<MATH>`, `<CODE>`).
* توفّر واجهة `TokenEncoder` المعزولة دالة `encode(token_id) -> np.ndarray` بدقة `float64`:
  * في **`Level 5A`:** يُعتمد التمثيل المتعامد المباشر (`OneHotTokenEncoder`, $E = I_V \in \mathbb{R}^{V \times V}$) لضمان تعامد مثالي (`0.0` تداخل)، ودقة تامة لأثر الأهلية $\psi_t$، وأرضية ثابتة لبصمات `Top-K`.
  * تبقى الواجهة مفتوحة في **`Level 5C`** لتركيب `FixedProjectionEncoder` ($E \in \mathbb{R}^{V \times d}$) دون تعديل معادلات الطبقات.

---

## 3. الصياغة الرياضية الكاملة للمستوى 5A

### 3.1 تهيئة الطبقة المخفية المستقبلة لـ `One-Hot`
لأن كل خطوة زمنية في اللغة تحمل رمزاً واحداً نشطاً ($\|x_t\|_2 = 1$) عبر تدفق مستمر من الرموز، تُهيّأ الأوزان الواردة للخلايا المخفية الأولى (سواء `ACTIVE` الابتدائية أو المستيقظة في `wake_cells()`) بتباين **LRU القياسي بدون القسمة على $\sqrt{V}$ وبدون القسمة على $\beta_j$**:
$$W_{ji}^{(1)} \sim \mathcal{N}\!\left(0, \; g_{\text{tok}}^2\right), \qquad g_{\text{tok}} = 1.0$$
*(يبقى صف الخلايا `DORMANT` صفراً بالبت `0.0`، وتبقى $W_0 = K = U = 0.0$ والأعمدة الخارجة للخلايا المستيقظة `0.0` بالبت حفاظاً على الإيقاظ الصامت).*

### 3.2 أثر السياق التراكمي الموزون بالبداية (`Onset-Weighted Cumulative Context Trace`)
لمنع تلاشي علامة بداية السياق أثناء التوليد الطويل ومنع تسرّب الرموز المشتركة في منتصف الجملة (مثل `=`, `2`, `4`)، يُحدَّث أثر السياق العامل $\tilde{x}_t^{(0)} \in [0, 1]^V$ في كل خطوة زمنية $t = 0, 1, 2, \dots$ بعد `reset_state()` كالتالي:
$$\tilde{x}_t^{(0)} = \text{clip}\!\left(\tilde{x}_{t-1}^{(0)} + \gamma_{\text{onset}}^{t} \cdot x_t, \; 0.0, \; 1.0\right), \qquad \gamma_{\text{onset}} = 0.60$$
$$\hat{s}_t^{(0)} = \frac{\tilde{x}_t^{(0)}}{\|\tilde{x}_t^{(0)}\|_2 + \epsilon}$$
* يبدأ العدّاد `ctx_step` من `0` بعد كل `reset_state()` ويزداد بـ `1` بعد كل خطوة (`observe`, `predict`, `step`).
* تبقى قواعد `Thresholded Top-K` (منافسة `ACTIVE` فقط، عتبة $\theta_{\text{sim}} = 0.30$، عزل `MATURING` بعد الإحماء بعتبة $\theta_{\text{sim}}$، سقف الإيقاظ السياقي `min(b_wake, top_k - routed_active_count)`، وتحديث البصمات $p_j$ المجمّد بـ $(1 - k_{\text{eff}, j})$) مطابقة تماماً لـ **`v4.3.1-locked`**.

### 3.3 رأس المفردات الاحتمالي (`SoftmaxVocabHead`) والطاقة الحرة في `Local PC`
* تحسب طبقة المخرج اللحظية ($\lambda = 0, \beta = 1$) درجات الترجيح (`Logits`) وتوزيع الاحتمالات المستقر عددياً:
  $$z_t = W^{(L)} \hat{\mu}_{\text{fwd}, t}^{(L-1)} + b^{(L)}, \qquad \hat{p}_t = \text{Softmax}(z_t) = \frac{\exp(z_t - \max z_t)}{\sum_{u=1}^{V} \exp(z_{t, u} - \max z_t)}$$
  مع تثبيت انحياز المخرج **`b^{(L)} = b_0^{(L)} = k_b^{(L)} = 0.0`** عند تفعيل `top_k` (`freeze_output_bias = True`) لمنع تآكل احتمالات رموز المجالات السابقة.
* **خسارة `Cross-Entropy` المطبّعة بالقاموس (`Vocabulary-Invariant Error`):**
  عند استلام الرمز الهدف $y^* \in \{0, \dots, V-1\}$ (بتمثيله `one-hot` $y \in \{0, 1\}^V$):
  $$\mathcal{L}_{\text{CE}}(y^*, z_t) = -\ln(\hat{p}_{t, y^*} + \epsilon), \qquad E_{\text{norm}} = \frac{\mathcal{L}_{\text{CE}}(y^*, z_t)}{\ln(V)}$$
  وتُغذّي $E_{\text{norm}}$ بوابة تصلّب النوابض و`Dual Welford` ومتحكّم المخزون النائم `DormantPoolController`.
* **الطاقة الحرة والتدرّج الدقيق في حلقة الاستدلال التنبؤي (`Local PC`):**
  $$\mathcal{F}(\mu) = \mathcal{L}_{\text{CE}}\!\big(y^*, \; W^{(L)}\mu^{(L-1)} + b^{(L)}\big) + \frac{1}{2}\sum_{l=1}^{L-1} \big\|\mu^{(l)} - \hat{\mu}^{(l)}\big\|_2^2$$
  $$e^{(L)} = y - \text{Softmax}\!\big(W^{(L)}\mu^{(L-1)} + b^{(L)}\big) \in [-1, 1]^V$$
  $$\delta_\mu^{(L-1)} = -e^{(L-1)} + (W^{(L)})^\top e^{(L)}$$
  مع الحركية المقترنة بالصلابة $m_{\text{infer}} = g_{\text{eff}}(1 - k_{\text{eff}})$ وحارس الهبوط الرتيب للطاقة الحرة ($\mathcal{F}(s+1) \le \mathcal{F}(s) + 10^{-12}$).
* **تحديث النوابض:**
  * رأس المفردات ($l = L$): دافع `Unified Output-Layer Forward Drive` باستخدام $(\hat{\mu}_{\text{fwd}, t}^{(L-1)}, \; e_{\text{fwd}, t}^{(L)} = y - \hat{p}_{\text{fwd}, t})$ مع تعزيز $\eta_{\text{mat}}$ للخلايا قيد النضج.
  * الطبقات المخفية ($1 \le l < L$): نفس التحديث المحلي بأثر الأهلية $\psi_t^{(l)}$ والانتقائية الزمنية $\bar{x}_t^{(l)}$ من `v4.3.1-locked`.

### 3.4 تدريب التسلسلات (`Prompt-Completion`) والتوليد الذاتي (`Autoregressive Generation`)
* **`train_sequence(token_ids, loss_start_idx)`:** تستدعي `reset_state()`، ثم تمرّر الرموز $0 \dots \text{loss\_start\_idx}-1$ عبر `observe(token_id)`، ثم تمرّر كل زوج متتالٍ `(token_ids[t], target=token_ids[t+1])` لـ $t \ge \text{loss\_start\_idx} - 1$ عبر `step()` دون تصفير الذاكرة العاملة بين خطوات الإكمال.
* **`generate(prompt_ids, max_new_tokens, temperature=0.0, top_p=1.0, eos_id=None, rng=None)`:**
  * **قراءة فقط 100% (`Strict Read-Only`):** لا تعدّل أي نابض أو بصمة أو عدّاد.
  * تنفّذ `reset_state()`، ثم `observe()` لكل رمز في المقدمة، ثم حلقة `predict_probs()` $\to$ اختيار حتمي (`argmax` عند `temperature == 0.0`) أو سحب بـ `Temperature + Top-p` عند `temperature > 0.0` $\to$ `observe(next_id)` حتى توليد `eos_id` أو بلوغ `max_new_tokens`.

---

## 4. الحفظ الذرّي (`Checkpointing`) والتوسيع الجراحي (`Hot-Plug`) ومراقب السعة

1. **`save_checkpoint(filepath)` و`load_checkpoint(filepath)`:**
   * حفظ في ملف `.npz` واحد (`allow_pickle=False`) يشمل: `schema_version`، `vocab`، `config`، `controller_state` كـ `JSON`، وجميع مصفوفات الحالة الدائمة (`W, W0, K, U, b, b0, kb, lambdas, prototypes, proto_steps, cell_states, ages, Welford stats`) بدقة `float64`.
   * تُستبعد الذاكرة العاملة المؤقتة (`v, psi, x_bar, ctx_trace, ctx_step`) وتُصفّر بالبت (`0.0`) عند التحميل.
2. **`expand_dormant_pool(layer_idx, num_new_cells)`:**
   * يوسّع الطبقة المخفية `layer_idx` بـ `num_new_cells` خلية `DORMANT` بأصفار مطابقة بالبت (`0.0`) في جميع صفوفها وأعمدتها الخارجة في الطبقة التالية، مع استكمال توزيع $\lambda_j$ دورياً من `(old_H + i) % len(lambda_bank)`.
   * يرفض توسيع طبقة المخرج أو `num_new_cells <= 0` برفع `ValueError`.
   * تأثير التوسيع على `predict_probs()` و`generate()` يجب أن يكون **`0.0` بالبت**.
3. **`capacity_report()`:** يُرجع لكل طبقة مخفية قاموساً يحتوي: `total`, `active_locked` ($k_{\text{eff}} \ge 0.70$), `active_plastic` ($k_{\text{eff}} < 0.70$), `maturing`, `dormant`.

---

## 5. مصفوفة الاختبارات الإلزامية للمستوى 5A (`Level 5A Verification Suite`)

تُنفَّذ الاختبارات السبعة الآتية بالإضافة إلى اختبارات العقود (`test_level5a_contracts.py`) وجميع الاختبارات الـ `177` السابقة عبر `pytest -v` دون أي تحذيرات:

1. **`test_L5A_01_softmax_ce_eligibility_exact_gradient`:** تطابق أثر الأهلية مع الفروق المنتهية المركزية لخسارة `Softmax-CE` عبر `5` خطوات (`4 observe + 1 step`) لجميع قيم $\lambda$ الأربع بدقة `< 1e-7` بدون `BPTT`.
2. **`test_L5A_02_softmax_ce_energy_descent`:** هبوط رتيب للطاقة الحرة ($\mathcal{F}(s+1) \le \mathcal{F}(s) + 10^{-12}$ و$\mathcal{F}_{\text{final}} < 0.5\mathcal{F}_0$) تحت أوزان ضغط عالية بصفر `NaN/Inf`.
3. **`test_L5A_03_silent_wake_and_hotplug_zero_perturbation`:** تطابق بالبت (`0.0`) في `predict_probs()` و`generate()` بعد `wake_cells()` وبعد `expand_dormant_pool()`.
4. **`test_L5A_04_temporal_noise_recycling_under_softmax_ce`:** تدوير `9 / 9` خلايا ضوضاء زمنية عبر `3` بذور تحت `Softmax-CE` مع تصفير ذرّي للأعمدة الخارجة والبصمات.
5. **`test_L5A_05_onset_trace_stability_and_context_separation`:** ثبات وزن رمز البداية $\ge 0.75$ بعد `50` خطوة توليد، وبقاء التداخل بين `<MATH>` و`<CODE>` `< 0.10` رغم مشاركة الرموز (`=`, `2`, `3`, `4`).
6. **`test_L5A_06_atomic_checkpoint_roundtrip_parity`:** حفظ `.npz` $\to$ حذف الكائن $\to$ تحميل جديد يعطي فرقاً **`0.0` بالبت** في الاحتمالات والتوليد واستكمال خطوات التدريب.
7. **`test_L5A_07_incremental_three_domain_language_ablation` (الاختبار الحاسم بالتقسيط والتوسيع الجراحي):**
   تدريب متتابع بدون أي إعادة بيانات (`Zero Replay`) على **3 مجالات لغوية تتقاسم القاموس ورأس الـ `Softmax` المشترك**:
   * **المرحلة 1 (`<TEXT>`, `4` أنماط):** `<TEXT> cat` $\to$ `eats fish <EOS>`، `dog` $\to$ `eats bone <EOS>`، `bird` $\to$ `eats seed <EOS>`، `cow` $\to$ `eats grass <EOS>`.
   * **حفظ `phase1.npz` $\to$ حذف الكائن $\to$ تحميل `phase1.npz`.**
   * **المرحلة 2 (`<MATH>`, `6` معادلات):** `<MATH> 2 + 3 =` $\to$ `5 <EOS>`، `2 + 4 =` $\to$ `6 <EOS>`، `3 + 4 =` $\to$ `7 <EOS>`، `5 - 2 =` $\to$ `3 <EOS>`، `6 - 2 =` $\to$ `4 <EOS>`، `6 - 4 =` $\to$ `2 <EOS>`.
   * **حفظ `phase2.npz` $\to$ حذف الكائن $\to$ تحميل `phase2.npz` $\to$ `expand_dormant_pool(0, 16)` (`H_1: 24 -> 40`) والتحقق من `0.0` تشويش.**
   * **المرحلة 3 (`<CODE>`, `6` أنماط):** `<CODE> let x = 2 ;` $\to$ `ret x <EOS>`، `let y = 4 ;` $\to$ `ret y <EOS>`، `let z = 3 ;` $\to$ `ret z <EOS>`، `fn a :` $\to$ `use a <EOS>`، `fn b :` $\to$ `use b <EOS>`، `fn c :` $\to$ `use c <EOS>`.
   * **المقارنة الثلاثية الحاسمة:**
     * **`Model A` (`Level 5A Top-K + Checkpointing + Hot-Plug`, يبدأ `H_1=24` ويتوسّع إلى `40`, `top_k=12`):** يحقق `E_norm < 0.05` ودقة **توليد حتمي كامل `100%`** على المجالات الثلاثة جميعها، بنسيان إجمالي `< 0.015` وتداخل سياقي `< 0.05`.
     * **`Model B` (سكوني $\lambda = 0$):** يفشل في التوليد الزمني على المجالات الثلاثة.
     * **`Model C` (زمني غير محمي بدون `Top-K`, `H_1=40` منذ البداية):** ينسى `<TEXT>` و`<MATH>` كارثياً بعد تعلّم `<CODE>` على الرأس المشترك.