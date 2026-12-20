# المواصفات الهندسية للمستوى 7A: النوابض المحليّة التكيّفية (`Adaptive Factored-RMS Momentum Springs`)

* **الإصدار:** `7.0.0-locked` (Level 7A — Local Second-Order Adaptive Springs)
* **الحالة:** مواصفات مغلقة وجاهزة للتنفيذ المحلي ثم التحقق الحيّ عبر `smoke_1m_v7a.yaml` على `Google Colab (A100 / L4)`
* **المتطلب الأساسي:** إغلاق ووسم **`v6.3.0-locked`** على الالتزام **`82677de`** (`332` اختباراً، `Level 6D` مكتمل ومُتحقَّق منه حيّاً على `CUDA`).
* **النطاق:** إغلاق فجوة التقارب الداخلي (`2.75–3.61 BPB` مقابل `1.13–1.44 BPB` في `Dense Transformer`) عبر إضافة خيار **`spring_optimizer: str = "factored_rms_mom"`** (`opt-in` مع بقاء `"sgd"` افتراضياً لحفظ `332 / 332` اختباراً) داخل `src/spring_cell/v6/` بصفر `Autograd`، وصفر `BPTT`، وصفر مزامنة `CPU-GPU`، وبكلفة ذاكرة `~+13%` فقط قابلة للتوسّع نحو `1T`.

---

## 1. قاعدة العزل والتوافق العكسي (`Zero-Regression Opt-In`)

1. **تجميد تام للنواة التأسيسية:** يُمنع تعديل أي ملف في `Levels 1–5C` (`src/spring_cell/*.py` خارج `v6/`) أو اختبارات `Levels 1–6D` القائمة (`332` اختباراً) أو `pyproject.toml` أو تحريك الوسوم (`v5.3.2-locked` ← `v6.3.0-locked`).
2. **التفعيل الاختياري (`opt-in`) في `SpringV6Config`:**
   * `spring_optimizer: str = "sgd"` — القيم المسموحة: `"sgd"` (الافتراضي، متطابق بالبت مع `v6.2.0-locked`) أو `"factored_rms_mom"`.
   * معاملات المُكيِّف في `SpringV6Config`:
     * `spring_beta1: float = 0.90` (زخم محلي مخمَّد بالصلابة، ضمن $[0.0, 1.0)$).
     * `spring_beta2: float = 0.99` (تباين ثانٍ محلّل بالصف والعمود، ضمن $(0.0, 1.0)$).
     * `spring_rms_eps: float = 1e-8` (استقرار المقام في `float32`).
     * `spring_rms_clip: float = 1.0` (قصّ جذر متوسط المربعات `Adafactor RMS Clipping` لمنع القفزات المتطرفة).
     * `spring_momentum_k_damp: float = 1.0` (تخميد الزخم بالصلابة $\lambda_k \in [0.0, 1.0]$).
     * `spring_eta_adapt_scale: float = 0.05` (تحجيم خطوة المُكيِّف لتتوافق مع `eta` الافتراضية دون كسر `eta_spring` في مقام النابض).
3. **حارس `AST` المزدوج:** صفر `Autograd`، وصفر `.item() / .cpu() / .numpy() / .tolist() / .nonzero()` في المسار الساخن عبر جميع ملفات `src/spring_cell/v6/*.py`.

---

## 2. المعادلات الرياضية المغلقة (`Factored fp32 RMS + bf16 Stiffness-Damped Momentum`)

### 2.1 لـ `SpringMatrix` ($W \in \mathbb{R}^{m \times n}$)
تُحفظ الحالات الإضافية التالية لكل مصفوفة عند تفعيل `"factored_rms_mom"`:
* $r \in \mathbb{R}^{m}$ (`float32`): تباين الصفوف (مُهيّأً إلى `0.0`).
* $c \in \mathbb{R}^{n}$ (`float32`): تباين الأعمدة (مُهيّأً إلى `0.0`).
* $M \in \mathbb{R}^{m \times n}$ (`bfloat16` على `CUDA` و`float32` على `CPU` عند غياب `bf16` أو للتوافق العددي في `fp32`؛ يُقرأ ويُجمّع داخلياً في `float32`).
* $s \in \mathbb{R}^{m}$ (`float32`): عدّاد خطوات فعّال لكل صف (مُهيّأً إلى `0.0`، يزداد بـ $g_{\text{row}}$ بدون أي مزامنة).

عند كل استدعاء لـ `spring_update(grad, ..., update_gate)`:
1. **حماية البوابة الصفرية (`update_gate == 0`):** لأي صف أو مصفوفة بوابته $g_{\text{row}} = 0$ (`DORMANT` أو `tau == 0` أو صف غير مرئي)، تبقى $(r, c, M, s, W, W_0, K, U)$ غير معدّلة **بالبت (`0.0`)**.
2. **تحديث التباين المحلّل (Row/Col Factored Second Moment):**
   $$r_t = \big(1 - (1 - \beta_2) g_{\text{row}}\big) r_{t-1} + (1 - \beta_2) g_{\text{row}} \cdot \operatorname{mean}_j(g_{ij}^2 + \epsilon_1)$$
   $$c_t = \big(1 - (1 - \beta_2) g_{\text{glob}}\big) c_{t-1} + (1 - \beta_2) g_{\text{glob}} \cdot \operatorname{mean}_i(g_{ij}^2 + \epsilon_1)$$
   حيث $g_{\text{glob}} = \operatorname{mean}_i(g_{\text{row}, i})$ و$\epsilon_1 = 10^{-30}$، ومع تصحيح انحياز محلي $b_2 = 1 - \beta_2^{\max(s_t, 1)}$:
   $$\hat{v}_{ij} = \frac{(r_{t,i} / b_{2,i}) \cdot (c_{t,j} / b_{2,\text{glob}})}{\max\!\big(\operatorname{mean}_i(r_{t,i} / b_{2,i}),\; \epsilon_2\big)}, \qquad \epsilon_2 = 10^{-12}$$
3. **التطبيع وقصّ `RMS` (`Adafactor-style`):**
   $$u_{ij} = \frac{g_{ij}}{\sqrt{\hat{v}_{ij}} + \epsilon}, \qquad \tilde{u}_{ij} = \frac{u_{ij}}{\max\!\left(1,\; \frac{\operatorname{RMS}(u)}{d_{\text{clip}}}\right)}$$
4. **الزخم المخمَّد بالصلابة (`Stiffness-Damped Momentum`):**
   $$m_{t,ij} = \big(1 - g_{\text{row},i}\big) m_{t-1,ij} + g_{\text{row},i}\Big(\beta_1 (1 - \lambda_k K_{ij})\, m_{t-1,ij} + (1 - \beta_1)\, \tilde{u}_{ij}\Big)$$
   $$\Delta_{\text{adapt}, ij} = \operatorname{clip}\!\left(\frac{m_{t,ij}}{1 - \beta_1^{\max(s_{t,i}, 1)}},\; -\Delta_{\max},\; +\Delta_{\max}\right)$$
5. **تحديث أويلر الضمني للنابض (ثابت الفيزياء `v5.3.2-locked`):**
   $$W_{t+1} = \frac{W_t + \eta_{\text{adapt}} \cdot \text{plasticity\_scale} \cdot \Delta_{\text{adapt}} + \eta \gamma K W_0}{1 + \eta \gamma K}$$
   مع إبقاء تحديث متراكم الانتقائية $U$ وتصلّب $K$ والدرع الرباعي $(1 - K)^4$ على التدرّج الخام $g$ كما في `v6` دون تعديل.

### 2.2 لـ `SpringVector` ($w \in \mathbb{R}^{m}$)
يستخدم تبايناً متجهياً مباشراً $v \in \mathbb{R}^{m}$ (`float32`) وزخماً $m \in \mathbb{R}^{m}$ (`float32`) بنفس معادلة التخميد بالصلابة $(1 - \lambda_k K)$ وبنفس حماية البوابة الصفرية.

---

## 3. الدمج في نوى `Triton` والحفظ الذرّي (`.npz`)

1. **توسيع `triton_kernels.py` بدون زيادة عدد الإطلاقات:**
   * إضافة نواة `triton_adaptive_spring_update(...)` (بنفس شبكة `(out_dim,)` وحارس `in_dim <= 2048` والـ `num_warps` المعتمدة) لتنفيذ خطوات `Factored RMS + Stiffness-Damped Momentum + Implicit Euler` في **إطلاق نواة واحد** لكل مصفوفة، مع تطابق عددي `< 1e-5` في `fp32` و`< 2e-2` في `bf16` ضد مرجع `PyTorch` في `springs.py`.
   * تحديث `run_triton_parity_and_speed_gate()` في `experiments/adapters.py` لتشمل مطابقة `triton_adaptive_spring_update` (في `fp32` و`bf16` و`gate=0.0`).
2. **التسلسل الذرّي في `.npz` (`save_checkpoint` / `load_checkpoint`):**
   * حفظ وتحميل `(r, c, m, s)` لكل `SpringMatrix` و`(v, m, s)` لكل `SpringVector` عند تفعيل `"factored_rms_mom"` بتطابق **`0.0`** بالبت بعد الحفظ والتحميل، مع بقاء نقاط التوقف القديمة لـ `"sgd"` متوافقة `100%`.

---

## 4. ملف التجربة السريعة `smoke_1m_v7a.yaml` وخلية `Colab`

* إنشاء `experiments/configs/smoke_1m_v7a.yaml` مطابقاً تماماً لـ `smoke_1m_v6.yaml` في البيانات والبذرة والخطوات، مع تفعيل:
  * `spring_optimizer: "factored_rms_mom"`
  * `spring_beta1: 0.90`, `spring_beta2: 0.99`, `spring_rms_clip: 1.0`, `spring_momentum_k_damp: 1.0`, `spring_eta_adapt_scale: 0.05`
* إضافة خلية سريعة في `notebooks/colab_level6b.ipynb` لتشغيل `smoke_1m_v7a.yaml --resume` (`~8` دقائق على `A100/L4`) ومقارنتها تلقائياً بـ `smoke_1m_v6` عبر `experiments.compare`.

---

## 5. الاختبارات المحلية الإلزامية (`tests/test_level7a_adaptive_springs.py`)

تعمل محلياً على `Windows CPU` (`< 20s`, `0` تحذيرات):
1. **`test_L7A_01_config_validation_and_sgd_bitwise_parity`:** التحقق من خيارات `spring_optimizer` والحدود الرقمية، والتأكّد أن `"sgd"` الافتراضي يطابق السلوك السابق بالبت.
2. **`test_L7A_02_zero_gate_and_stiffness_damping_invariants`:** التحقق من أن `update_gate == 0` يجمّد $(r, c, M, s, W, W_0, K, U)$ بـ **`0.0`** بالبت، وأن المشابك المقفولة ($K \to 1$) تخمّد الزخم إلى الصفر وتُبقي الوزن مقفولاً قرب $W_0$.
3. **`test_L7A_03_checkpoint_roundtrip_and_hotplug_zero_perturbation`:** تطابق الحفظ والتحميل الذرّي `.npz` (`0.0`) وتطابق `Hot-Plug (+2)` (`0.0`) عند تفعيل `"factored_rms_mom"`.
4. **`test_L7A_04_faster_convergence_vs_sgd_on_synthetic_stream`:** إثبات أن `"factored_rms_mom"` يحقّق هبوطاً أسرع وملحوظاً في `BPB` مقارنةً بـ `"sgd"` على نفس التدفق الاصطناعي والبذرة خلال `20` خطوة دون `NaN/Inf`.
5. **`test_L7A_05_dual_ast_guard_and_smoke_v7a_yaml_valid`:** التحقق من بقاء حارس الـ `AST` المزدوج أخضر `100%` وصحة `smoke_1m_v7a.yaml`.