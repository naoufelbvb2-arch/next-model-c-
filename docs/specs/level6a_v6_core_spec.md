# المواصفات الهندسية للمستوى 6A: نواة Spring-PC القابلة للتوسّع من 10M إلى 1T (Scalable Zero-Autograd Hourglass, Predictive Gated-Delta & Continual Spring-MoE)

* **الإصدار:** `6.0.0-locked` (Level 6A — Isolated Scalable Core)
* **الحالة:** مواصفات مغلقة وجاهزة للتنفيذ والتحقق المحلي (Ready for Implementation & Verification)
* **المتطلب الأساسي:** استقرار الأرشيف الذهبي المغلق `v5.3.2-locked` (`Levels 1–5C`, **`276 / 276` PASS**, `0` تحذيرات) والالتزام النظيف في `Git`.
* **النطاق:** بناء حزمة إنتاجية معزولة ومسطّحة (`src/spring_cell/v6/`) تحلّ جذرياً الجدران الخمسة للتوسّع (`10M` $\to$ `30B` $\to$ `1T`): (1) إلغاء الـ `Tokenizer` الجامد عبر **الساعة الرملية التنبؤية (`V = 260`)**، (2) كسر جدار الذاكرة $O(B \cdot P)$ والحلقة التسلسلية عبر **الأهلية المرافقة بالكتل الجزئية** و**مسحة `Gauss-Seidel PC` المتوازية** (`Zero-Sync CUDA`)، (3) إلغاء علامات المجال الإجبارية عبر **`Continual Sparse Spring-MoE`**، و(4) توسيع الذاكرة العاملة `64x` عبر **نابض دلتا التنبؤي متعدد الرؤوس (`Predictive Gated-Delta State`)**.

---

## 1. قاعدة العزل المعماري وحارس انعدام `Autograd` والمزامنة (Isolation & Guards)

1. **تجميد تام للأرشيف الذهبي (`276 / 276` غير ممسوسة):** يُمنع تعديل أي سطر في الملفات القائمة داخل `src/spring_cell/*.py` أو `tests/test_level*.py` أو `pyproject.toml`.
2. **حزمة المستوى `6A` المعزولة (`7` ملفات مصدر + `3` ملفات اختبار فقط):**
   * `src/spring_cell/v6/__init__.py` — الواجهة العامة.
   * `src/spring_cell/v6/config.py` — `SpringV6Config` مسطّح (صفر وراثة من المستويات السابقة، صفر حقول ميتة) مع القوالب: `preset_mini()`, `preset_1m()`, `preset_10m()`.
   * `src/spring_cell/v6/springs.py` — `SpringMatrix`, `SpringVector`, `RMSNorm` بالجاكوبيان الدقيق، وتحديث `Implicit Euler` بدقة سيادية `float32`.
   * `src/spring_cell/v6/hourglass.py` — `ByteStreamTokenizer` ($V = 260$)، `FastByteEncoder` (عتبة إنتروبيا تكيّفية + بصمة بايت ثابتة)، و`FastByteDecoder`.
   * `src/spring_cell/v6/gated_delta.py` — `PredictiveGatedDeltaLayer` متعدد الرؤوس + التفاف سببي قصير (`k = 4`) + مسح ومرافق مصفوفي محلي بالكتل الجزئية.
   * `src/spring_cell/v6/spring_moe.py` — `ContinualSpringMoE` (خبير مشترك + $E$ خبراء موجَّهين + موجّه بصمات انزلاقي + `Scoped Bias Balancing` + `Hot-Plug` وإيقاظ صامت كامل الرتبة).
   * `src/spring_cell/v6/network.py` — `SpringV6Network` (الجذع العميق + `Gauss-Seidel PC` + حفظ `.npz` ذرّي + توليد مفتوح + `capacity_report()`).
   * `tests/test_level6a_contracts.py`، `tests/test_level6a_invariants.py`، `tests/test_level6a_continual.py`.
3. **حارس `AST` المزدوج (`Zero-Autograd` + `Zero-Sync Hot-Path`):**
   * تُنشأ جميع المصفوفات بـ `requires_grad=False` ويُحصر التشغيل داخل `torch.no_grad()` بمولّد عشوائي معزول (`torch.Generator`).
   * يُمنع في جميع ملفات `src/spring_cell/v6/*.py` استدعاء `.backward()` أو `torch.autograd.grad()` أو `nn.Parameter`.
   * يُمنع في المسار الساخن للتدريب (`train_chunk`, `forward`, `backward_local`, `spring_update`) أي استدعاء مزامنة حاجز للـ `GPU` (`.item()`, `.cpu()`, `.numpy()`).

---

## 2. الساعة الرملية التنبؤية السببيّة (`Predictive Surprise-Patching Hourglass`)

### 2.1 مُرمّز البايت الخام بلا علامات مجال (`ByteStreamTokenizer`, $V = 260$)
* المعرّفات `0..3` للتحكم الأساسي فقط: `<PAD>=0`, `<BOS>=1`, `<EOS>=2`, `<SEP>=3` (**صفر علامات مجال** `<TEXT>/<MATH>/<CODE>`).
* المعرّفات `4..259` لبايتات `UTF-8` الخام (`0..255`) — **صفر `<UNK>`** عبر جميع اللغات والرياضيات والكود.

### 2.2 التقطيع السببي بعتبة الإنتروبيا التكيّفية (`Zero Future Leak`)
عند كل موقع بايت $t$ (المدخل $x_t$، الهدف $x_{t+1}$):
1. يُحدّث `FastByteEncoder` حالته المحلية السببيّة من $x_{\le t}$ فقط ويُنتج توزيعاً محلياً $P_{\text{local}}(x_{t+1} \mid x_{\le t})$ وإنتروبيا قبليّة:
   $$H_t = -\sum_{v=0}^{V-1} P_{\text{local}}(v \mid x_{\le t}) \log P_{\text{local}}(v \mid x_{\le t})$$
2. تُحفظ إحصاءات الإنتروبيا $(\mu_H, \sigma_H)$ في **`float64` EMA** وتُحسب العتبة التكيّفية $\theta_t = \mu_H + \kappa \sigma_H$.
3. يُرفع علم إغلاق القطعة $b_t \in \{0, 1\}$ عند تحقق:
   $$(L_t \ge L_{\min} \;\land\; (H_t > \theta_t \;\lor\; H_t - H_{t-1} > \delta_H)) \;\lor\; (L_t \ge L_{\max})$$
   مع `L_min = 2` و`L_max = 8` بايتات (واستثناء `L_min = 1` عند فواصل الأسطر/المسافات الصريحة)، مما يضمن نسبة ضغط مستقرة في النطاق `2.5x–6.5x` منذ الخطوة الأولى دون انهيار البدء البارد.
4. **عقد السببية الصارم:** القطعة $z_m$ المغلقة عند $t$ لا ترى إلا $x_{\le t}$، ويُثبَّت التوقّع التنازلي $\hat{c}_m$ من الجذع العميق على جميع بايتات القطعة التالية $m+1$ ابتداءً من التنبؤ بـ $x_{t+1}$.

### 2.3 ربط الإشراف المحلي بين المفكّك والجذع والمرمّز
* يدخل التوقّع التنازلي $\hat{c}_m$ إلى `FastByteDecoder` بإسقاط خطي مباشر $u_t^{\text{dec}} = W_x^{\text{dec}} h_t^{\text{dec}} + W_c^{\text{dec}} \hat{c}_{m(t)}$ نحو رأس `Softmax(260)` المشترك.
* يعود خطأ `Local PC` إلى الجذع عند كل مفهوم $m$ بجمع أخطاء بايتات القطعة $m+1$:
  $$\delta_{\text{trunk}, m} = \frac{1}{\sqrt{L_{m+1}}} \sum_{t \in \text{patch}(m+1)} \big(W_c^{\text{dec}}\big)^\top \delta_{u, t}^{\text{dec}}$$
* يتدرّب `FastByteEncoder` بإشارتين محليتين معاً: خسارة التنبؤ المحلي بالبايت التالي (`Local Byte CE` التي تُغذّي إنتروبيا التقطيع وتمنع انهيار التمثيل إلى الصفر) + خطأ الطبقة الأولى من الجذع العائد عند حدّ القطعة.

---

## 3. نابض دلتا التنبؤي متعدد الرؤوس والمرافق بالكتل الجزئية (`Predictive Gated-Delta`)

لكل رأس $h \in \{1, \dots, N_{\text{head}}\}$ ببُعد $d_h$ (حيث $N_{\text{head}} \cdot d_h = d_{\text{model}}$) بعد التفاف سببي قصير (`Conv1D`, $k = 4$):
* تُطبَّع المفاتيح والاستعلامات صارماً على معيار $L_2$: $\|k_t^{(h)}\|_2 = \|q_t^{(h)}\|_2 = 1$ ($\epsilon = 10^{-6}$)، وتُحصر البوابتان $\gamma_t^{(h)}, \beta_t^{(h)} \in (0, 1)$ عبر `sigmoid` لضمان الانكماش الطيفي ومنع انفجار الحالة.
* **المسار الأمامي الترابطي (ذاكرة $O(1)$ تجاه طول السياق $T$):**
  $$\hat{u}_t^{(h)} = \gamma_t^{(h)}\, S_{t-1}^{(h)}\, k_t^{(h)}, \qquad \varepsilon_t^{(h)} = u_t^{(h)} - \hat{u}_t^{(h)}$$
  $$S_t^{(h)} = \gamma_t^{(h)}\, S_{t-1}^{(h)} + \beta_t^{(h)}\, \varepsilon_t^{(h)} \big(k_t^{(h)}\big)^\top, \qquad o_t^{(h)} = S_t^{(h)}\, q_t^{(h)}$$
* **المرافق المصفوفي المحلي بالكتل الجزئية (`Sub-Chunked Adjoint`, $B_c = 16$):**
  تُخزَّن حالة الحدود $S_{[c]}$ فقط كل $B_c = 16$ مفهوماً داخل القطعة $C$ (خفض ذاكرة `16x`)، وتُعاد بناء $S_t$ محلياً أثناء المسح العكسي الدقيق بمتغيّر مرافق واحد $G_t \in \mathbb{R}^{d_h \times d_h}$ يتحرّك للخلف داخل الطبقة $l$ فقط (صفر `BPTT` عالمي):
  $$G_t \leftarrow G_t + \delta_{o,t}\, q_t^\top, \qquad g_{\varepsilon, t} = \beta_t (G_t k_t)$$
  $$\delta_{u,t} = g_{\varepsilon,t}, \quad \delta_{\beta,t} = \langle G_t k_t,\, \varepsilon_t\rangle, \quad \delta_{\gamma,t} = \langle G_t,\, S_{t-1}\rangle - \langle g_{\varepsilon,t},\, S_{t-1} k_t\rangle, \quad \delta_{k,t} = \beta_t G_t^\top \varepsilon_t - \gamma_t S_{t-1}^\top g_{\varepsilon,t}$$
  $$G_{t-1} = \gamma_t \big(G_t - g_{\varepsilon,t}\, k_t^\top\big)$$

---

## 4. `RMSNorm` الدقيق ومسحة `Gauss-Seidel PC` المتوازية

* **جاكوبيان `RMSNorm` الدقيق الكامل** ($y = g \odot x / r$):
  $$\delta_x = \frac{1}{r}\left(g \odot \delta_y - \frac{x}{r^2}\cdot\frac{1}{d}\langle g \odot \delta_y,\, x\rangle\right), \qquad \delta_g = \frac{x}{r} \odot \delta_y$$
* **مسحة `Gauss-Seidel PC` التنازلية (`K_pc = 1` أو `2`):** مع مقياس التخطّي $\alpha_{\text{res}} = 1/\sqrt{D}$، تُنفَّذ المسحة التنازلية من الطبقة العليا $l = D$ إلى $l = 1$ بتوازي كامل عبر جميع المواضع $(B \times C)$ بخطوة تحليلية ثابتة ($\beta_{\text{pc}} = 1.0$ عند `K_pc = 1`، و$\beta_{\text{pc}} = 0.5$ عند `K_pc = 2`)، بدون أي بحث تراجعي وبصفر استدعاء `.item()`.
* تُطبَّق تقييدات المعيار (`Per-Token Norm Clipping`) على المتجهات الداخلة *قبل* الـ `GEMM`، ثم قصّ مصفوفي خفيف *بعد* الـ `GEMM` — لإلغاء جميع المصفوفات ثلاثية الأبعاد `(B, V, H)` و`(B, H, H)` نهائياً.

---

## 5. `Continual Sparse Spring-MoE` والتوجيه غير المشروط بعلامات

1. **البنية الكتلية المتناثرة:** في كل طبقة من الجذع، يتكوّن `FFN` من **خبير مشترك واحد (`Shared Spring Expert`)** نشط دائماً + **$E$ خبيراً موجَّهاً (`Routed Spring Experts`)** يُفعَّل منها `top_k` خبراء فقط لكل مفهوم.
2. **متجه التوجيه الانزلاقي غير القابل للانجراف:**
   $$c_m = (1 - \beta_{\text{ctx}})\, c_{m-1} + \beta_{\text{ctx}}\, \phi_m, \qquad \beta_{\text{ctx}} = 0.12$$
   حيث تدمج $\phi_m$ بين **بصمة بايتات عشوائية مجمّدة (`Frozen Byte N-gram Sketch`)** و**متجه المفهوم المطبَّع (`RMSNorm(z_m)`)**.
3. **موجّه البصمات المحمي (`Spring Prototype Router`):**
   * درجة التوجيه: $s_{m, e} = \cos(\tilde{c}_m, p_e) + b_{\text{bal}, e}$.
   * **تجميد المفاتيح المقفولة:** عند وصول الخبير $e$ إلى حالة `LOCKED`، يُجمَّد مفتاحه $p_e$ بالبت ويُثبّت $b_{\text{bal}, e} = 0.0$، ويُحصر `Scoped Bias Balancing` بالخبراء اللدنين فقط.
   * **كشف الحداثة الإحصائي (`Per-Expert Cosine Z-Score`) + `Hot-Plug` الصامت:** تُوقَظ كتلة خبراء نائمة تلقائياً عند اجتماع هبوط أفضل تشابه تحت غلاف الخبراء الفاعلين بـ $z_{\text{novel}}$ انحرافاً معيارياً مع ارتفاع `E_norm > theta_err`. يُهيّأ الخبير المستيقظ برتبة كاملة مع بوابة تدرّج صفرية $a_e(0) = 0.0$ (تشويش **`0.000e+00` بالبت** عند الإيقاظ و`add_dormant_experts()`).
   * **تطبيع `tau` بالمفاهيم الفاعلة:** تتقدّم عدّادات `tau` و`t_grace` بعدد المفاهيم الفاعلة المعالَجة لا بعدد الدفعات.

---

## 6. سياسة الدقة الهجينة، الحماية المتدرّجة، والحفظ الذرّي

* **سياسة الدقة السيادية:** تُحفظ حالات النوابض الأربع (`W, W0, K, U`) دائماً بدقة **`float32`** (أو `float64` في وضع التحقق الرياضي)، وإحصاءات دورة الحياة والإنتروبيا بـ **`float64`**، مع دعم `compute_dtype` من `{"float64", "float32", "bfloat16"}`. وتُستخدم `torch.topk(..., sorted=False)` بدلاً من `torch.sort` الكامل.
* **درع اللدونة المتدرّج للعمود الفقري المشترك:** يُمنح العمود الفقري المشترك (`Hourglass` + `Gated-Delta` + `Shared Expert`) معامل تصلّب أسرع $\alpha_{k, \text{shared}} = 2.0 \times \alpha_{k, \text{expert}}$ مع كبح لدونة تدريجي $(1 - \bar{k}_{\text{eff}})$.
* **الحفظ الذرّي عابر الأجهزة:** كتابة ذرّية `.npz` (`allow_pickle=False`، ملف مؤقت + `os.replace()`) تشمل بصمة `SHA-256` لبصمة البايتات المجمّدة، وتصفير الذاكرة العاملة ($S_t, c_m$) عند التحميل.
* **قالب الـ `10M` القياسي (`SpringV6Config.preset_10m()`):** `V = 260`, `d_byte = 128`, `D = 6`, `d_model = 320`, `n_heads = 5`, `d_head = 64`, `1` خبير مشترك + `6` خبراء موجَّهين (`top_k = 2`) $\implies$ إجمالي **`~10.08M`** معاملاً، حصة رأس `Softmax(260)` أقل من **`0.2%`**.

---

## 7. مصفوفة الاختبارات الإلزامية للمستوى 6A (`Level 6A Verification Suite`)

1. **`test_L6A_01_math_parity_and_dual_ast_guard`:** تحقق الفروق المنتهية بـ `float64` (`< 1e-6`) لجاكوبيان `RMSNorm`، والمرافق المصفوفي بالكتل الجزئية لـ `Predictive Gated-Delta`، و`Spring-MoE`، و`Gauss-Seidel PC` (`K_pc = 1`) + حارس `AST` المزدوج (`0` `Autograd` + `0` `.item()/.cpu()/.numpy()` في المسار الساخن).
2. **`test_L6A_02_hourglass_strict_causality_and_compression`:** تعديل أي بايت مستقبلي $x_{> t}$ يُحدث فرق **`0.000e+00` بالبت** في الحدود $b_{\le t}$ والقطع واحتمالات المفكّك عند $\le t$، مع نسبة ضغط مستقرة ضمن `2.5x–6.5x` منذ الخطوة الأولى.
3. **`test_L6A_03_padding_invariance_and_chunk_state_continuity`:** تطابق `B = 1` ضد دفعة محشوة `B = 4`، واستمرارية الحالة $S_t$ عند تقسيم النص إلى قطعة `64` مقابل `4 x 16` بذاكرة ثابتة $O(1)$.
4. **`test_L6A_04_silent_expert_wake_hotplug_and_locked_key_freeze`:** تشويش **`0.000e+00` بالبت** بعد `wake_experts()` و`add_dormant_experts(2)` مع تهيئة كاملة الرتبة، وبقاء مفاتيح الخبراء المقفولين ثابتة بالبت تحت مجالات جديدة.
5. **`test_L6A_05_atomic_checkpoint_and_10m_budget_audit`:** تطابق **`0.000e+00` بالبت** بعد حفظ `.npz` (`allow_pickle=False`) $\to$ حذف $\to$ تحميل $\to$ استئناف التدريب + التحقق من `preset_10m()` (`~10.08M` معاملاً، رأس `Softmax(260)` `< 0.2%`) ودعم `compute_dtype="bfloat16"`.
6. **`test_L6A_06_non_oracle_mid_document_routing_switch`:** تمرير وثيقة متصلة **بلا أي علامات مجال** تنتقل من نثر إنجليزي $\to$ حساب $\to$ كود `Python` وإثبات تحوّل متجه التوجيه الانزلاقي $c_m$ وتبدّل الخبراء تلقائياً في منتصف الوثيقة.
7. **`test_L6A_07_untagged_three_domain_continual_ablation`:** تدريب بالتقسيط بدون `Replay` على نصوص حقيقية **غير موسومة** (`Prose -> Math -> Python Code` + `Hot-Plug` للخبراء) بقياس **`Bits-Per-Byte (BPB)`** ونسبة الضغط والنسيان $\Delta\text{BPB}$، وإثبات تفوّق **`Model A` (`SpringV6` الكامل)** بفارق حاسم على **`Model B` (`SpringV6` غير محمي)** في منع النسيان الكارثي مع قياس انجراف العمود الفقري المشترك.