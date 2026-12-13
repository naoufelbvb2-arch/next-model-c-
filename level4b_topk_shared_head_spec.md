# المواصفات الهندسية للمستوى 4B: الكبح الجانبي التنافسي على الرأس المشترك (Thresholded Top-K Temporal Spring Network)

* **الإصدار:** `4.3.1-locked` (Level 4B — Thresholded Top-K & Shared-Head Continual Learning)
* **الحالة:** مواصفات مغلقة نهائياً (`Locked & Verified`)
* **المتطلب الأساسي:** إغلاق المستوى الأول (`1.1.0-locked`, `53/53`) والمستوى الثاني (`2.5.0-locked`, `63/63`) والمستوى `4A` (`4.1.0-locked`, `24/24`) بنجاح إجمالي `140 / 140` اختباراً دون تحذيرات عددية.
* **النطاق:** تمكين الشبكة النابضة التنبؤية الزمنية من التعلّم المستمر على **رأس مخرج واحد مشترك (`H_L = 1` بدون أي `output_mask`)** عبر الكبح الجانبي التنافسي المقيّد بعتبة تعرّف (`Thresholded Top-K`) المعتمد على البصمات السياقية المحلية (`Local Prototype Affinity`)، مع التهيئة المعزّزة للمدخلات المتناثرة، والانتقاء المتوازن للمخزون النائم، وسقف الإيقاظ السياقي لمنع الطرد الداخلي.

---

## 1. قاعدة عدم التراجع والعزل المعماري (Read-Only Core Mandate)

1. **تجميد النواة (`140 / 140` غير ممسوسة):** يُمنع تعديل أي سطر في ملفات المستوى الأول والثاني العشرة الأساسية، أو ملفات المستوى `4A` الثلاثة (`temporal_config.py`, `temporal_layer.py`, `temporal_network.py`)، أو ملفات الاختبارات التسعة القائمة (`140 / 140 PASS`).
2. **وحدات المستوى 4B المستقلة (6 ملفات فقط):**
   * `src/spring_cell/temporal_topk_config.py`
   * `src/spring_cell/temporal_topk_layer.py`
   * `src/spring_cell/temporal_topk_network.py`
   * `tests/test_level4b_contracts.py`
   * `tests/test_level4b_invariants.py`
   * `tests/test_level4b_continual.py`

---

## 2. البنية التنافسية للطبقة المخفية (`TemporalTopKSpringLayer`)

ترث كل طبقة مخفية $l \in \{1, \dots, L-1\}$ كامل بنية `Level 4A` (بنك المقاييس الزمنية الدوري `(0.0, 0.60, 0.85, -0.80)`، التطبيع الحافظ للطاقة $\beta_j = \sqrt{1 - \lambda_j^2}$، والذاكرة العاملة $v_t, \psi_t, \bar{x}_t$)، وتضيف نظام التوجيه التنافسي المحلي بدقة `float64`:

### 2.1 معاملات التهيئة والمعايرة (`TemporalTopKConfig`, `v4.3.1-locked`)
* `top_k: int | None = 12`: الحد الأقصى لعدد الخلايا الـ `ACTIVE` الفائزة في كل طبقة مخفية (`None` يعطّل الكبح التنافسي ويُعيد التكافؤ التام بالبت مع `Level 4A`).
* `b_wake: int = 8`: حجم دفعة الإيقاظ الافتراضي لتجاوز نقطة السرج الباردة في المحاولة الأولى على المهام المتعامدة الجديدة (ومقيّد تلقائياً بسقف السياق `min(b_wake, top_k - routed_active_count)`).
* `t_grace: int = 800`, `t_cooldown: int = 800`: نافذة حضانة وتهدئة كافية لخروج دفعات `MATURING` من `W_out = 0.0` على الدوال الزوجية المغلقة مع الحفاظ على `100%` رفض للضوضاء.
* `w_init_gain: float | None = None`: معامل تعزيز التهيئة للطبقات المخفية؛ يُحسم تلقائياً إلى `2.0` عندما يكون `top_k is not None` (لتعويض تخفيف التباين في المدخلات المتناثرة ذات قنوات السياق `one-hot`)، وإلى `1.0` عندما يكون `top_k is None` لضمان التكافؤ التام `< 1e-12` مع `Level 4A`.
  $$\text{std}\!\big(W_{ji}^{(l)}\big) = \frac{w_{\text{init\_gain}}}{\beta_j^{(l)} \sqrt{\max(1, N_{\text{act}})}}$$
* `sim_threshold: float = 0.30`: عتبة التعرّف الدنيا $\theta_{\text{sim}} \in [-1, 1)$ لمرور الخلية `ACTIVE`.
* `lambda_ctx: float = 0.85`: معامل الاحتفاظ الزمني لأثر السياق $\tilde{x}_t^{(l-1)}$.
* `eta_proto: float = 0.05`: معدل التحديث المحلي للبصمة السياقية $p_j^{(l)}$.
* `proto_warmup_steps: int = 20`: عدد خطوات التعلّم الأولى للخلية `ACTIVE` قبل فرض عتبة التعرّف.
* `freeze_output_bias: bool = True`: تثبيت انحياز طبقة المخرج عند `0.0` عندما يكون `top_k is not None`.

### 2.2 متغيرات البصمة السياقية وأثر السياق
* **أثر السياق العامل (`Working Context Trace`):** متجه $\tilde{x}_t^{(l-1)} \in \mathbb{R}^{H_{l-1}}$ يُصفَّر عند التهيئة وعند `reset_state()` دون مساس بالبصمات المتعلّمة.
* **بصمات الخلايا (`Learned Prototypes`):** مصفوفة $P^{(l)} \in \mathbb{R}^{H_l \times H_{l-1}}$ وعدّاد خطوات التعلّم `proto_steps` $\in \mathbb{Z}_{\ge 0}^{H_l}$ (مصفّرة للخلايا `DORMANT`، ولا تُصفَّر عند `reset_state()`).

---

## 3. الصياغة الرياضية الكاملة للمستوى 4B (`v4.3.1-locked`)

### 3.1 أثر السياق الزمني ودرجة التطابق
في كل خطوة زمنية $t$ (سواء في `observe(x)` أو `step(x, target)` أو `predict(x)`):

$$\tilde{x}_t^{(l-1)} = \lambda_{\text{ctx}} \, \tilde{x}_{t-1}^{(l-1)} + (1 - \lambda_{\text{ctx}}) \, \hat{\mu}_{\text{fwd}, t}^{(l-1)}, \qquad \hat{s}_t^{(l-1)} = \frac{\tilde{x}_t^{(l-1)}}{\|\tilde{x}_t^{(l-1)}\|_2 + \epsilon}$$

لكل خلية غير نائمة $j$ في الطبقة المخفية $l$:
* إذا كانت الخلية `ACTIVE` ولديها `proto_steps[j] < proto_warmup_steps`: $\text{sim}_{t, j}^{(l)} = 1.0$.
* وإلا:
  $$\hat{p}_j^{(l)} = \frac{p_j^{(l)}}{\|p_j^{(l)}\|_2 + \epsilon}, \qquad \text{sim}_{t, j}^{(l)} = \hat{p}_j^{(l)} \cdot \hat{s}_t^{(l-1)}$$

### 3.2 قاعدة الكبح التنافسي المقيّد (`Thresholded Top-K`) وعزل `MATURING`
يُحسب قناع التوجيه الثنائي $r_{t, j}^{(l)} \in \{0, 1\}$ في الطبقة المخفية $l$:
1. **الخلايا `DORMANT`:** $r_{t, j}^{(l)} = 0$ دائماً.
2. **الخلايا `MATURING`:** تبقى **خارج منافسة `ACTIVE` `Top-K`** دائماً (لا تطرد أي خلية `ACTIVE` وتضمن الإيقاظ الصامت بدقة `0.0` بالبت):
   * عند `top_k is None` أو أثناء فترة الإحماء الأولي (`proto_steps < proto_warmup_steps`): $r_{t, j}^{(l)} = 1$ دون شرط.
   * بعد انتهاء الإحماء (`proto_steps >= proto_warmup_steps` مع `top_k is not None`): $r_{t, j}^{(l)} = 1$ فقط إذا تحقق $\text{sim}_{t, j}^{(l)} \ge \theta_{\text{sim}}$، وإلا $r_{t, j}^{(l)} = 0$ لمنع تسرّب خلايا الحضانة إلى سياقات غير مرتبطة أثناء التقييم أو تبدّل المهام.
   * يتقدّم عدّاد الحضانة $\tau_j$ بمقدار `+1` في كل خطوة تعلّم (`target is not None`) حتى لو كُتمت الخلية، مع حصر تحديثات Welford والنوابض والبصمة بالخطوات الموجّهة ($r_{t, j} = 1$)، منعاً لتجمّد قفل التسلسل.
3. **الخلايا `ACTIVE`:**
   * إذا كان `top_k is None`: $r_{t, j}^{(l)} = 1$ لجميع الخلايا `ACTIVE`.
   * وإلا: تُرشَّح الخلايا `ACTIVE` التي تحقق $\text{sim}_{t, j}^{(l)} \ge \theta_{\text{sim}}$، ويُختار أعلى `min(top_k, عدد المرشحات)` خلية بفرز مستقر لتأخذ $r_{t, j}^{(l)} = 1$، وتُكتم البقية ($r_{t, j}^{(l)} = 0$).

### 3.3 البوابة الفعّالة، الاستدلال التنبؤي، واختصار القناع المثبّت
* **البوابة الفعّالة اللحظية:** $g_{\text{eff}, t, j}^{(l)} = a_j^{(l)} \cdot r_{t, j}^{(l)}$.
* **التمرير الأمامي الزمني:** تُحدَّث $(v_{\text{fwd}, t}^{(l)}, \psi_t^{(l)}, \bar{x}_t^{(l)})$ للخلايا غير النائمة كما في `Level 4A`، ثم $\hat{\mu}_{\text{fwd}, t, j}^{(l)} = g_{\text{eff}, t, j}^{(l)} \, f(\Theta_{\text{fwd}, t, j}^{(l)})$.
* **تثبيت القناع واختصار الحساب داخل الاستدلال:** يُثبَّت $r_{t, j}^{(l)}$ من التمرير الأمامي طوال حلقة الاستدلال التنبؤي (مع اختصار إعادة حساب التوجيه داخل `peek_forward` عند تمرير `fixed_route_mask` لتسريع التنفيذ دون أي تغيير عددي)، وتُستخدم $g_{\text{eff}, t, j}^{(l)}$ في التنبؤ المرشّح واليعقوبي الدقيق والحركية $m_{\text{infer}, j}^{(l)} = g_{\text{eff}, t, j}^{(l)}(1 - k_{\text{eff}, j}^{(l)})$ مع حارس الهبوط الرتيب ($\mathcal{F}(s+1) \le \mathcal{F}(s) + 10^{-12}$).

### 3.4 التحديث المحلي، الانتقاء المتوازن للمخزون، وسقف الإيقاظ السياقي
* **الخلايا المكتومة ($r_{t, j}^{(l)} = 0$):** لا تتلقى أي تحديث لنوابضها الواردة أو صلابتها أو بصمتها $p_j^{(l)}$ أو أعمدتها الخارجة في الطبقة $l+1$.
* **تحديث البصمة السياقية ($r_{t, j}^{(l)} = 1$ وفقط عند `target is not None`):**
  $$p_j^{(l)} \leftarrow p_j^{(l)} + \eta_p \, \big(1 - k_{\text{eff}, j}^{(l)}\big) \big(\hat{s}_t^{(l-1)} - p_j^{(l)}\big), \qquad \text{proto\_steps}[j] \leftarrow \text{proto\_steps}[j] + 1$$
* **طبقة المخرج ($l = L$):** إذا كان `top_k is not None` و`freeze_output_bias = True`، يبقى $b^{(L)} = b_0^{(L)} = k_b^{(L)} = 0.0$.
* **الانتقاء المتوازن غير الصفري للمخزون النائم (`Balanced Non-Zero-First Dormant Selection`):** عند `wake_layer_batch()` وتفعيل `top_k is not None`، تُنتقى الخلايا النائمة دورياً عبر خانات `lambda_bank` مع إعطاء الأولوية للخانات الزمنية غير الصفرية ($\lambda_j \neq 0$) قبل الخانات اللحظية ($\lambda_j = 0$)، لمنع تراكم خلايا $\lambda = 0$ المعاد تدويرها وتجويع المهام اللاحقة.
* **سقف ميزانية الإيقاظ السياقي (`Per-Context Top-K Auto-Wake Budget Cap`):** أثناء الإيقاظ التلقائي (`auto_wake`) وتفعيل `top_k is not None`، يُحسب عدد الخلايا الـ `ACTIVE` الموجّهة حالياً $n_{\text{routed\_act}}$ ويُقيّد حجم الدفعة بـ:
  $$\text{wake\_count} = \min\!\big(b_{\text{wake}}, \; \text{top\_k} - n_{\text{routed\_act}}\big)$$
  ويُتخطّى الإيقاظ التلقائي نظيفاً دون استهلاك فترة التهدئة إذا كان $n_{\text{routed\_act}} \ge \text{top\_k}$، مما يمنع رياضياً حدوث طرد داخلي للخلايا عند التخرّج (`MATURING -> ACTIVE`) وانقسام البصمات.

---

## 4. مصفوفة الاختبارات الإلزامية للمستوى 4B (`v4.3.1-locked`)

تُنفَّذ الاختبارات الستة الآتية بالإضافة إلى اختبارات العقود (`test_level4b_contracts.py`) وجميع الاختبارات الـ `140` السابقة عبر `pytest -v` دون أي تحذيرات:

1. **`test_L4B_01_parity_with_level4a_when_topk_disabled`:** عند `top_k = None` و`freeze_output_bias = False` (حيث `w_init_gain = 1.0`)، تتطابق `TemporalTopKSpringNetwork` مع `Level 4A` عبر 30 خطوة زمنية بدقة `< 1e-12`.
2. **`test_L4B_02_dormant_isolation_and_silent_wake_under_topk`:** بقاء $p_j = 0.0$ للخلايا `DORMANT`، وإيقاظ صامت بتشويش صفري بالبت (`0.0`) على `predict(x)` دون طرد أي خلية `ACTIVE`.
3. **`test_L4B_03_observe_freeze_reset_state_and_energy_descent`:** ثبات $(P, W, K)$ و`proto_steps` بالبت أثناء `observe(x)`، وتصفير $\tilde{x}_t$ في `reset_state()` دون لمس $P$، وهبوط رتيب للطاقة الحرة $\mathcal{F}(s+1) \le \mathcal{F}(s) + 10^{-12}$ و$\mathcal{F}_{\text{final}} < 0.5\mathcal{F}_0$.
4. **`test_L4B_04_temporal_noise_recycling_under_topk`:** إعادة تدوير `9 / 9` خلايا ضوضاء زمنية عبر `3` بذور مع تصفير ذري لـ $p_j$ و`proto_steps[j]`.
5. **`test_L4B_05_prompt_prefix_context_separation`:** احتفاظ $\tilde{x}_t$ بمقدمة السياق في $t=0$ وكتم `100%` لخلايا المهمة الأولى عند دخول مقدمة سياق متعامدة.
6. **`test_L4B_06_single_head_temporal_continual_ablation` (الاختبار الحاسم على الرأس المشترك، البنية المتكافئة `[5, 36, 1]`):**
   * **المهام الثلاث (`6,000` حلقة/مهمة، `H_0 = 5`، `H_L = 1` بدون أي `output_mask`):**
     * المهمة 1 (`c = [1, 0, 0]` في $t=0$ — `Delayed 2D XOR`): $y_1 = 0.75\tanh(3.0\,ab)$.
     * المهمة 2 (`c = [0, 1, 0]` في $t=0$ — `Cross-Time 2D XOR`): $y_2 = 0.75\tanh(3.0\,ab)$.
     * المهمة 3 (`c = [0, 0, 1]` في $t=0$ — `Cross-Time Radial Circle`): $y_3 = 0.75\tanh(3.5(0.65 - a^2 - b^2))$.
   * **المقارنة الثلاثية المتكافئة على `[5, 36, 1]` (`3 tasks × 12 Top-K slots = 36`):**
     * **`Model A` (`Level 4B — Thresholded Top-K`, `init=8`, `b_wake=8`, `top_k=12`):** يحقق `< 0.03` على المهام الثلاث، ونسيان إجمالي `< 0.015`، وتداخل توجيه `< 0.05`، وتفوّق حاسم (`< 0.25×`) على `Model B` و`Model C` في متوسط الخطأ والنسيان.
     * **`Model B` (`Level 4A — No Top-K`, `init=8`, `b_wake=8`):** يعاني من تداخل شديد على الرأس المشترك.
     * **`Model C` (`Unprotected Temporal PC`, `init=36`, $\gamma=0, \alpha_k=0$):** ينسى المهام السابقة كارثياً على الرأس المشترك.
