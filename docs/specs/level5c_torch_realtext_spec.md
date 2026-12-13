# المواصفات الهندسية للمستوى 5C: محرك PyTorch بالدفعات بدون Autograd والنصوص الحقيقية (Batched Zero-Autograd Real-Text Spring-PC)

* **الإصدار:** `5.3.2-locked` (Level 5C — Batched Zero-Autograd PyTorch Engine, Byte-Level UTF-8, Subspace-Orthogonal Fixed Projection, Zero-Gate Full-Rank Silent Wake, Physical Implicit-Euler Gate Spring & Real-Text Continual Learning)
* **الحالة:** مواصفات مغلقة ومُعايرة (`Locked & Ready for Final Closure`)
* **المتطلب الأساسي:** إغلاق المستويات `1` (`53/53`)، `2` (`63/63`)، `4A` (`24/24`)، `4B` (`37/37`)، `5A` (`30/30`)، و`5B` (`39/39`) بنجاح إجمالي **`246 / 246`** اختباراً دون أي تحذيرات عددية.
* **النطاق:** نقل المرجع الرياضي الذهبي لـ `Level 5B (v5.2.1-locked)` إلى محرك **`PyTorch` نقي بالدفعات بدون `Autograd`** يعمل بواجهة موحّدة على `CPU` و`CUDA` بدقة مزدوجة (`float64` للمطابقة الذهبية و`float32` للتدريب السريع)، مع مُرمّز بايت شامل (`Byte-Level UTF-8`, $V = 264$)، وإسقاط ثابت مضغوط متعامد الفضاء الجزئي ($V = 264 \to d = 64$)، وإيقاظ صامت كامل الرتبة ببوابة صفرية (`Zero-Gate Full-Rank Silent Wake`)، وقناع حشو صارم للدفعات، وحفظ ذرّي عابر للأجهزة `.npz` مع بصمة `SHA-256`.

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
   * جميع المعاملات والمصفوفات تُنشأ بـ `requires_grad=False` وجميع العمليات محصورة داخل `torch.no_grad()` دون `.backward()` أو `torch.autograd.grad()` أو `nn.Parameter`، مع مولّد عشوائي معزول (`torch.Generator`).

---

## 2. المُرمّز الشامل (`ByteLevelTokenizer`) والإسقاط المتعامد (`FixedProjectionEncoder`)

* **`ByteLevelTokenizer` ($V = 264$):** المعرّفات `0..7` لرموز التحكم والمجالات (`<PAD>, <BOS>, <EOS>, <TEXT>, <MATH>, <CODE>, <SYS>, <USR>`)، و`8..263` لبايتات `UTF-8` الخام — صفر `<UNK>`.
* **`FixedProjectionEncoder` ($V = 264 \to d = 64$):** فضاء جزئي متعامد `QR` (`cols 0..7`) لرموز التحكم والمجالات + متجهات وحدة عشوائية ثابتة البذرة (`cols 8..63`) للبايتات، بجداء نقطي **`0.000000` بالضبط** وبصمة `SHA-256` محفوظة في الـ `Checkpoint`، مع توفير `OneHotTorchEncoder` للمطابقة الذهبية `< 1e-12` مع `Level 5B`.

---

## 3. الصياغة الرياضية للمحرك المتجهي بالدفعات (`v5.3.2-locked`)

### 3.1 أثر السياق الموزون بالبداية
* مع `FixedProjectionEncoder`: أثر سياق غير مقصوص $\tilde{x}_{b, t} = \tilde{x}_{b, t-1} + 0.50^{t_b} x_{b, t}$ مع تطبيع $\hat{s}_{b, t} = \tilde{x}_{b, t} / (\|\tilde{x}_{b, t}\|_2 + \epsilon)$.
* مع `OneHotTorchEncoder`: `clip(0.0, 1.0)` مع $\gamma_{\text{onset}} = 0.60$ لمطابقة `Level 5B` بدقة `< 1e-12`.

### 3.2 التهيئة ثابتة المقياس، المعايرة البايتية، نابض البوابة الفيزيائي، والإيقاظ الصامت كامل الرتبة (`v5.3.2-locked`)
* **الطبقة الأولى ($l = 1$):** `std_w = g_tok = 1.2` و`std_g = sigma_g = 0.25` (بدون القسمة على $\sqrt{d}$).
* **الطبقات العليا ($l \ge 2$):** $N_{\text{eff}} = \max(1, \min(N_{\text{act\_in}}, \text{top\_k}))$ لتهيئة `upper_w_gain = 2.5` وصلابة أعلى عُشر `top_m = max(1, (N_eff + 9) // 10)`.
* **معايرة النصوص الحقيقية على مستوى البايت ($V = 264$):** `sigma_e = 0.035`، `eta_act = 0.15`، `eta_mat = 0.18`، `gate_lr_mult = 30.0`، `alpha_init_bank = (0.30, 0.15, 0.08, 0.04)`، `t_grace = t_cooldown = 1600`، `top_k = 16`، `b_wake = 16`.
* **نابض أويلر الضمني الفيزيائي الدقيق للبوابة (`Physical Implicit-Euler Gate Spring`):** يُفصل دافع البوابة المحلّي $(\text{gate\_lr\_mult} \cdot \eta)\Delta_{\text{PC}, G}$ عن قوة استرجاع النابض الفيزيائي $\eta\gamma K_G$ (بنفس ثابت النابض $\gamma$ لأوزان المحتوى $W$):
  $$G_{t+1} = \frac{G_t + (\text{gate\_lr\_mult}\cdot\eta)\,\Delta_{\text{PC}, G} + (\eta\gamma K_G)\,G_0}{1 + \eta\gamma K_G}, \qquad c_{t+1} = \frac{c_t + (\text{gate\_lr\_mult}\cdot\eta)\,\Delta_{\text{PC}, c} + (\eta\gamma k_c)\,c_0}{1 + \eta\gamma k_c}$$
* **الإيقاظ الصامت كامل الرتبة ببوابة صفرية (`Zero-Gate Full-Rank Silent Wake`):**
  عند استخدام الترميز الكثيف (`not encoder.is_one_hot`)، تُستخدم بوابة النضج $a_j(\tau) = \min(1.0, \tau / T_{\text{ramp}})$ (بحيث $a_j(0) = 0.0$ فور `wake_columns()` لإعطاء تشويش `0.000e+00` بالبت)، وتُهيّأ أعمدة رأس المفردات `W_out[:, woken] ~ N(0, 1 / N_eff)` لكسر انهيار التناظر ذي الرتبة الصفرية على البادئات الطويلة (`"return "`)، مع إبقاء `[existing, woken] = 0.0` في الطبقات العليا وتصفير `W_out[:, recycled] = 0.0` ذرّياً عند `sleep_columns()`. وعند `encoder.is_one_hot` يُحافظ على $a_j(\tau) = \min(1.0, (\tau + 1) / T_{\text{ramp}})$ و`W_out[:, woken] = 0.0` للمطابقة الذهبية `< 1e-12` مع `Level 5B`.

### 3.3 قناع الحشو الصارم، الاستئصال المتجهي، والدقة الهجينة
* تجميد `(v, psi_W, psi_b, psi_G, psi_c, ctx_trace, ctx_step)` على `<PAD>` عبر `torch.where(is_pad, prev, new)`، وحساب `Cross-Entropy` عبر `torch.log_softmax`.
* تنفيذ الاستئصال السببي للمرحلة `1b` بتمرير متجهي واحد `(M * B, H)` متكافئ رياضياً مع الاستئصال التسلسلي.
* بحث تراجعي مستقل لكل عينة `beta_pc` بشكل `(B,)` بسماحية `1e-12` (`float64`) أو `1e-5 * (1 + |F_old|)` (`float32`)، وحفظ إحصاءات دورة الحياة (`Welford`, `E_out EMA`, `error_ema`, `tau`) في `float64`/`int64`.

---

## 4. الحفظ الذرّي (`5.3.2-locked`)، التوسيع الحيّ، و`TextBatcher`

* حفظ/تحميل ذرّي `.npz` (`allow_pickle=False`, `os.replace()`) عابر للأجهزة والدقة مع تحقق صارم من بصمة `SHA-256` للإسقاط وتصفير الذاكرة العاملة عند التحميل.
* `expand_dormant_columns(num_new_columns)` داخل الجهاز بتشويش `0.0` بالبت، و`TextBatcher` لتحميل `JSONL` والنصوص الخام، وإدراج `tokens_per_sec` و`memory_mb` في `capacity_report()`.

---

## 5. مصفوفة الاختبارات الإلزامية (`v5.3.2-locked`)

1. **`test_L5C_01`:** تطابق `< 1e-12` مع `Level 5B (v5.2.1-locked)` + حارس `AST` وزمن التشغيل لانعدام `Autograd`.
2. **`test_L5C_02`:** تكافؤ الحشو (`B = 1` ضد `B = 6` غير متساوي الطول) + هبوط طاقة رتيب لكل عينة في `float64` و`float32`.
3. **`test_L5C_03`:** تعامد `0.0` للفضاءات الجزئية + تشابه سياقي `< 0.10` عبر 50 بايتاً + تشويش `0.0` عند `tau = 0` في الإيقاظ الصامت كامل الرتبة وعند التوسيع `expand_dormant_columns(16)` مع نشاط غير صفري عند `tau = 1`.
4. **`test_L5C_04`:** تدوير `9 / 9` أعمدة ضوضاء بالدفعات في `float32`.
5. **`test_L5C_05`:** تطابق `0.000e+00` بالبت للـ `Checkpoint` + رفض `ValueError` عند اختلاف `SHA-256`.
6. **`test_L5C_06`:** ترميز/فك ترميز `UTF-8` بلا `<UNK>`، `TextBatcher` (`JSONL` + نص خام)، ومقاييس `tokens_per_sec` و`memory_mb`.
7. **`test_L5C_07`:** `V = 264 -> d = 64`, `D = 3`, `H: 32 -> 48`, `top_k = 16`, `b_wake = 16`, `B = 6`, `float32`, ميزانية متكافئة `(450, 750, 450)` حقبة بدون إعادة بيانات على `<TEXT>`, `<MATH>`, `<CODE>` (`Model A` vs `Model B` vs `Model C`): يحقق `Model A` `PPL < 1.30`، `E_norm < 0.05`، تطابقاً نصياً `>= 90%` على المجالات الثلاثة، نسياناً `< 0.02`، تداخلاً `< 0.05`، إثبات نشاط وصلابة الطبقات العليا (`l = 2, 3`)، وتفوّقاً حاسماً على `Model B` و`Model C`.
