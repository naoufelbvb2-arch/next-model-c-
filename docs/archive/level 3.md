# المواصفات الهندسية للمستوى الثالث: تجربة التفرّعات الشجيرية السياقية (Contextual Dendritic Branching Ablation)

* **الإصدار:** `3.0.0-experiment`
* **الحالة:** تجربة فرضية معزولة وقابلة للإلغاء الفوري (Isolated & Reversible Hypothesis Test)
* **المتطلب الأساسي:** إغلاق المستوى الثاني `level2_predictive_spring_network_spec.md` (`2.5.0-locked`) بنجاح `116 / 116` اختباراً دون تحذيرات عددية.
* **النطاق:** تقييم جدوى إضافة **التفرّعات الشجيرية السياقية (Contextual Dendritic Branches)** لحل معضلة **الرأس المشترك (Single-Head Continual Learning without `output_mask`)**، بمقارنة عادلة متكافئة المعاملات مع معمارية المستوى الثاني (`v2.5.0-locked`).

---

## 1. عقد العزل المعماري الصارم (Strict Modular Isolation Contract)

تُعامل هذه المرحلة كتجربة علمية قابلة للإزالة الفورية (**Zero-Impact Reversibility**) لضمان بقاء النواة المثبتة سليمة مهما كانت نتيجة التجربة:

1. **تجميد النواة (`Read-Only Core`):** يُمنع تعديل أو إضافة أي سطر في الملفات التسعة الأساسية للمستويين الأول والثاني (`activations.py`, `types.py`, `config.py`, `cell.py`, `network_types.py`, `network_config.py`, `layer.py`, `controller.py`, `network.py`) أو في ملفات الاختبارات الـ `116` القائمة.
2. **حصر المستوى الثالث في 5 ملفات معزولة فقط:**
   * `src/spring_cell/dendritic_config.py`
   * `src/spring_cell/dendritic_layer.py`
   * `src/spring_cell/dendritic_network.py`
   * `tests/test_level3_contracts.py`
   * `tests/test_level3_ablation.py`
   *(لا يجوز تعديل `pyproject.toml` أو `__init__.py` لإقحام المستوى الثالث في التصدير الافتراضي حتى يصدر قرار `KEEP` الصريح. إذا صدر قرار `DISCARD`، يُحذف هذا الطقم المكوّن من 5 ملفات فقط ليعود المستودع فورياً إلى حالة `v2.5.0-locked` النظيفة بنسبة `100%`).*
3. **قاعدة عدم التراجع:** يجب أن تظل جميع الاختبارات الـ `116` للمستويين الأول والثاني ناجحة بنسبة `100%` دون تحذيرات (`RuntimeWarning`).

---

## 2. البنية الداخلية للخلية الشجيرية (`DendriticSpringLayer`)

في كل طبقة شجيرية $l \in \{1, \dots, L\}$ بأبعاد مدخلات $N_l = H_{l-1}$ وخلايا $H_l$، يحتوي كل عصبون $j \in \{0, \dots, H_l - 1\}$ على $B \ge 2$ تفرّعات شجيرية متوازية ($b \in \{0, \dots, B-1\}$)، يتكوّن كل تفرّع من حجرتين محميتين بنوابض ثلاثية الحالة بدقة `float64`:

### 2.1 الحجرة القاعدية (Basal Feature Compartment)
* مصفوفات النوابض القاعدية: $W^{\text{bas}}, W_0^{\text{bas}}, K^{\text{bas}}, U^{\text{bas}} \in \mathbb{R}^{H_l \times B \times N_l}$
* الانحياز القاعدي المحمي: $b^{\text{bas}}, b_0^{\text{bas}}, k_b^{\text{bas}} \in \mathbb{R}^{H_l \times B}$
* استجابة التفرّع القاعدي:

$$\Theta_{j, b}^{\text{bas}} = \sum_{i=1}^{N_l} W_{j, b, i}^{\text{bas}} \, \mu_i^{(l-1)} + b_{j, b}^{\text{bas}}, \qquad d_{j, b} = \tanh\!\big(\Theta_{j, b}^{\text{bas}}\big)$$

### 2.2 الحجرة السياقية (Apical / Contextual Gating Compartment)
* مصفوفات النوابض السياقية: $W^{\text{ctx}}, W_0^{\text{ctx}}, K^{\text{ctx}}, U^{\text{ctx}} \in \mathbb{R}^{H_l \times B \times N_l}$
* الانحياز السياقي المحمي: $b^{\text{ctx}}, b_0^{\text{ctx}}, k_b^{\text{ctx}} \in \mathbb{R}^{H_l \times B}$
* بوابة Sigmoid الشجيرية المستقلة (بدلاً من Softmax لتجنب نقطة السرج الصفرية والسماح بالإطفاء الكامل للتفرّعات عند تغيّر السياق):

$$\Theta_{j, b}^{\text{ctx}} = \sum_{i=1}^{N_l} W_{j, b, i}^{\text{ctx}} \, \mu_i^{(l-1)} + b_{j, b}^{\text{ctx}}, \qquad \sigma_{j, b} = \text{sigmoid}\!\big(\Theta_{j, b}^{\text{ctx}}\big) = \frac{1}{1 + \exp\!\big(-\text{clip}(\Theta_{j, b}^{\text{ctx}}, -30, 30)\big)}$$

### 2.3 مخرج الخلية الشجيرية (Dendritic Cell Output)
بدمج بوابة دورة الحياة $a_j^{(l)} \in [0, 1]$ (`DORMANT` / `MATURING` / `ACTIVE`):

$$\hat{\mu}_j^{(l)} = a_j^{(l)} \sum_{b=1}^{B} \sigma_{j, b}^{(l)} \, d_{j, b}^{(l)}$$

### 2.4 التهيئة المتدرّجة للاستعداد السياقي (Staggered Contextual Readiness)
لمنع تطابق التفرّعات وقفلها دفعة واحدة في المهمة الأولى:
* تُضبط انحيازات السياق الابتدائية وعند `wake_cells()` وفق جدول متدرج $b^{\text{ctx}}_{\text{schedule}}$ (مثلاً لـ $B = 3$: `[+1.0, -1.0, -2.5]`، وبشكل عام يتناقص خطياً من `+1.0` إلى `-2.5`) بينما تبقى $b_{0}^{\text{ctx}} = 0.0$ و$k_b^{\text{ctx}} = 0.0$.
* بهذا يفتح التفرّع `0` ($\sigma \approx 0.73$) فوراً للمهمة الأولى، بينما تبقى التفرّعات `1, 2` مغلقة جزئياً وطريّة ($k \approx 0$) لاستيعاب المهام اللاحقة.
* تُهيّأ الأوزان القاعدية للخلايا النشطة والمستيقظة بـ $\mathcal{N}(0, 1 / \max(1, N_{\text{act}}))$ وتُهيّأ الأوزان السياقية بقيم صغيرة $\mathcal{N}(0, \sigma_{\text{ctx,init}}^2)$ (مع $\sigma_{\text{ctx,init}} = 0.15$) لالتقاط إشارات السياق.
* عند `wake_cells()` في الطبقة المخفية $l$، تُصفَّر جميع الأوزان القاعدية والسياقية المرتبطة بالعمود الخارج $j$ في الطبقة $l+1$ (`(W_bas, W0_bas, K_bas, U_bas, W_ctx, W0_ctx, K_ctx, U_ctx)[:, :, j] = 0.0`) لضمان الإيقاظ الصامت بدقة `0.0` بت.

---

## 3. الصياغة الرياضية للاستدلال والتحديث الشجيري

### 3.1 اليعقوبي الشجيري الدقيق وحركية الاستدلال المرجّحة بالسياق
للحفاظ على الهبوط الرتيب الصارم للطاقة الحرة $\mathcal{F}(\mu) = \frac{1}{2}\sum_{l=1}^{L} \|e^{(l)}\|_2^2$ داخل حلقة الاستدلال التنبؤي:

1. **اليعقوبي الدقيق للطبقة الشجيرية $l+1$:**

$$J_{j, i}^{(l+1)} = a_j^{(l+1)} \sum_{b=1}^{B} \Big[ \sigma_{j, b}^{(l+1)} f'\!\big(\Theta_{j, b}^{\text{bas}, (l+1)}\big) W_{j, b, i}^{\text{bas}, (l+1)} + d_{j, b}^{(l+1)} \sigma_{j, b}^{(l+1)}\big(1 - \sigma_{j, b}^{(l+1)}\big) W_{j, b, i}^{\text{ctx}, (l+1)} \Big]$$

   فيكون اتجاه الهبوط الدقيق للطبقة المخفية $l < L$:

$$\delta_\mu^{(l)} = -e^{(l)} + J^{(l+1)\top} e^{(l+1)}$$

2. **الصلابة الفعّالة لكل تفرّع والمرونة الاستدلالية المرجّحة:**
   * لكل تفرّع $(j, b)$، تُحسب صلابة التفرّع $k_{\text{branch}, j, b}^{(l)}$ بمتوسط أعلى عُشر (`Top-Decile`) من مشابكه القاعدية غير النائمة (أو الحد الأقصى بين القاعدية والسياقية).
   * تُعرَّف الحركية الاستدلالية المرجّحة بالسياق:

$$m_{\text{infer}, j}^{(l)} = a_j^{(l)} \cdot \text{clip}\!\left(\frac{\sum_{b=1}^{B} \sigma_{j, b}^{(l)} \big(1 - k_{\text{branch}, j, b}^{(l)}\big)}{\sum_{b=1}^{B} \sigma_{j, b}^{(l)} + 10^{-8}}, \; 0.0, \; 1.0\right)$$

   * تُطبَّق نفس خطوة التحديث مع حارس الطاقة (`Backtracking Energy Guard`, $\mathcal{F}(s+1) \le \mathcal{F}(s) + 10^{-12}$).

### 3.2 التحديث المحلي للنوابض القاعدية والسياقية
باستخدام الخطأ الفعّال للطبقة (الأمامي $e_{\text{fwd}}^{(L)}$ لطبقة المخرج كما في `v2.5.0-locked`، وبعد الاستدلال $e_{\text{post}}^{(l)}$ للطبقات المخفية)، تُحسب المشتقات المحلية بأرضية $\tilde{f}'(\Theta) = \max(1 - \tanh^2(\Theta), \epsilon_f)$ و$\tilde{\sigma}'(\Theta) = \max(\sigma(1 - \sigma), \epsilon_f)$:

$$\Delta_{\text{PC}, j, b, i}^{\text{bas}, (l)} = m_i^{\text{in}} \cdot \text{clip}\!\Big(e_j^{(l)} \cdot a_j^{(l)} \cdot \sigma_{j, b}^{(l)} \cdot \tilde{f}'\!\big(\Theta_{j, b}^{\text{bas}, (l)}\big) \cdot \mu_i^{(l-1)}, \; -\Delta_{\max}, \; +\Delta_{\max}\Big)$$

$$\Delta_{\text{PC}, j, b, i}^{\text{ctx}, (l)} = m_i^{\text{in}} \cdot \text{clip}\!\Big(e_j^{(l)} \cdot a_j^{(l)} \cdot d_{j, b}^{(l)} \cdot \tilde{\sigma}'\!\big(\Theta_{j, b}^{\text{ctx}, (l)}\big) \cdot \mu_i^{(l-1)}, \; -\Delta_{\max}, \; +\Delta_{\max}\Big)$$

تُحدَّث كلتا الحجرتين (`bas` و`ctx`) بنفس معادلات التكامل الضمني والدرع الرباعي وانتقائية المساهمة `Contribution Selectivity` والبوابة المزدوجة Welford، حيث تُعرَّف الصلابة الفعّالة الكلية للخلية $k_{\text{eff}, j}^{(l)} = \max_{b} k_{\text{branch}, j, b}^{(l)}$.

---

## 4. تصميم تجربة الحسم الثلاثية على الرأس المشترك (`test_level3_ablation.py`)

### 4.1 مسألة المعيار: الرأس المشترك المتعدّد السياقات (`Single-Head Contextual Nonlinear Benchmark`)
* **المدخلات ($H_0 = 5$):** إحداثيتان مستمرتان مشتركتان $(x_1, x_2) \in [-1, 1]^2$ + متجه سياق المهمة $c \in \{0, 1\}^3$ (ترميز `one-hot` للمهمة الحالية).
* **المخرج ($H_L = 1$):** **رأس مخرج واحد مشترك** بدون أي `output_mask` أثناء التدريب أو التقييم:
  * **المهمة 1 ($c = [1, 0, 0]$):** $y = 0.75 \tanh(3.0 \, x_1 x_2)$ (`XOR` المستمر).
  * **المهمة 2 ($c = [0, 1, 0]$):** $y = 0.75 \tanh(3.0 \, (x_1^2 - x_2^2))$ (`XOR` المدوّر $45^\circ$).
  * **المهمة 3 ($c = [0, 0, 1]$):** $y = 0.75 \tanh(3.5 \, (0.65 - (x_1^2 + x_2^2)))$ (الدائرة المغلقة).

### 4.2 تكافؤ ميزانية المعاملات (`Matched Parameter Budget`)
تُدرَّب النماذج الثلاثة بنفس البذور ونفس ميزانية الخطوات (`6,000` خطوة لكل مهمة) وبنفس معاملات الشبكة الافتراضية (`v2.5.0-locked`):

1. **`Model A — Dendritic Spring-PC + Pool`:** البنية `[5, 12, 1]` مع $B = 3$ تفرّعات، `init_active = [4]` (`4` نشطة + `8` نائمة) $\longleftarrow$ إجمالي **`510` نابض** (مع `b_wake = 2`).
2. **`Model B — Standard Spring-PC + Pool (v2.5.0)`:** البنية `[5, 72, 1]` من المستوى الثاني، `init_active = [24]` (`24` نشطة + `48` نائمة) $\longleftarrow$ إجمالي **`505` نابض** (نفس الميزانية ونفس نسبة النشط/النائم $1:2$، مع `b_wake = 12`).
3. **`Model C — Unprotected PC`:** البنية `[5, 72, 1]`، `init_active = [72]`، $\gamma = 0.0, \alpha_k = 0.0$ $\longleftarrow$ إجمالي **`505` نابض** غير محمية.

---

## 5. اختبارات التحقق وقاعدة القرار المسبقة (`KEEP / DISCARD Gate`)

### 5.1 الاختبارات الإلزامية للمستوى الثالث
1. `test_level3_contracts.py`: التحقق من حدود `DendriticConfig`، وحساب عدد النوابض المتكافئ، وعزل `DORMANT`، وثبات `relax()`.
2. `test_L3_01_dendritic_silent_wake_and_recycling`: التحقق من الإيقاظ الصامت بدقة `0.0` بت، وإعادة التدوير الذرية لخلايا الضوضاء (صفوف وأعمدة قاعدية وسياقية = `0.0`).
3. `test_L3_02_dendritic_energy_monotonic_descent`: التحقق من الهبوط الرتيب للطاقة الحرة $\mathcal{F}(s+1) \le \mathcal{F}(s) + 10^{-12}$ باستخدام اليعقوبي الشجيري الدقيق.
4. `test_L3_03_single_head_contextual_ablation`: تشغيل المقارنة الثلاثية المتكافئة على الرأس المشترك وطباعة جدول النتائج الكامل وقرار الحسم الآلي.

### 5.2 قاعدة القرار النهائية (`KEEP` مقابل `DISCARD`)
* **`KEEP` (الاحتفاظ بالمستوى الثالث):** يُعتمد المستوى الثالث ويُدمج في المشروع فقط إذا حقق `Model A`:
  1. `MSE_T1_post < 0.03` و`MSE_T2_post < 0.03` و`MSE_T3_post < 0.03` على الرأس المشترك.
  2. نسيان إجمالي منخفض: `Total_Forgetting_A = max(ΔT1, 0) + max(ΔT2, 0) < 0.015`.
  3. **تفوّق حاسم على المستوى الثاني (`Model B`):** `Avg_MSE_A < 0.5 * Avg_MSE_B` **أو** `Total_Forgetting_A < 0.5 * Total_Forgetting_B` (مع تفوّق واضح على `Model C`).
* **`DISCARD` (الاستغناء عن المستوى الثالث):** إذا كفى `Model B` (`v2.5.0-locked`) لحل الرأس المشترك بالكفاءة نفسها، أو لم يحقق `Model A` تفوّقاً حاسماً يبرّر تعقيد التفرّعات الشجيرية، نُصدر توصية `DISCARD` ونحذف ملفات المستوى الثالث الخمسة فوراً للانتقال للمستوى الرابع.