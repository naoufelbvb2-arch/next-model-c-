# المواصفات الهندسية للمستوى 5B: الذاكرة الزمنية الانتقائية والأعمدة القشرية العميقة (Deep Selective-Gate Residual Columns)

* **الإصدار:** `5.2.1-locked` (Level 5B — Coupled Selective Memory Gate, Deep Aligned Residual Columns & Long-Range Continual Learning)
* **الحالة:** مواصفات مغلقة ومُعايرة (`Locked & Ready for Final Verification`)
* **المتطلب الأساسي:** إغلاق المستويات `1` (`53/53`)، `2` (`63/63`)، `4A` (`24/24`)، `4B` (`37/37`)، و`5A` (`30/30`) بنجاح إجمالي **`207 / 207`** اختباراً دون تحذيرات عددية.
* **النطاق:** ترقية المحرك اللغوي إلى **مكدّس عميق من الأعمدة القشرية المتراصة (`D = 3`)** مزوّد بـ **بوابة زمنية انتقائية مقترنة (`Coupled Selective Gate`)** بذاكرة $O(1)$ وآثار أهلية دقيقة بدون `BPTT`، مع مضاعف تعلّم محلي للبوابة (`gate_lr_mult = 30.0`)، ومعامل لاخطّية للطبقات العليا (`upper_w_gain = 2.5`)، وبنك بوابات طويل المدى `(0.30, 0.15, 0.08, 0.04)`، وحماية نابضة مزدوجة، وإيقاظ صامت كتلي، وتوسيع جراحي للأعمدة وحفظ ذرّي.

---

## 1. قاعدة عدم التراجع والعزل المعماري (Read-Only Core Mandate)

1. **تجميد النواة (`207 / 207` غير ممسوسة):** يُمنع تعديل أي سطر في الملفات الـ `20` السابقة (`Level 1 + 2 + 4A + 4B + 5A`) أو `pyproject.toml` أو ملفات الاختبارات الـ `15` القائمة (`207 / 207 PASS`).
2. **وحدات المستوى 5B المستقلة (`6` ملفات فقط، مع إعادة استخدام `LanguageVocab` و`OneHotTokenEncoder` و`SoftmaxVocabHead` و`DormantPoolController` بالقراءة فقط):**
   * `src/spring_cell/deep_selective_config.py`
   * `src/spring_cell/deep_selective_layer.py`
   * `src/spring_cell/deep_selective_network.py`
   * `tests/test_level5b_contracts.py`
   * `tests/test_level5b_invariants.py`
   * `tests/test_level5b_continual.py`

---

## 2. البنية العميقة للأعمدة القشرية المتراصة (`Aligned Residual Columns`)

تتكوّن الشبكة من $D = 3$ طبقات مخفية متراصة بنفس العرض $H$، متبوعة برأس المفردات `SoftmaxVocabHead` (مع تثبيت $b^{(L)} = 0.0$ عند تفعيل `top_k`):

* **التوحيد العمودي (`Column-Aligned Lifecycle & Routing`):**
  * يمتلك كل عمود $j \in \{0, \dots, H-1\}$ حالة حياة واحدة مشتركة (`ACTIVE / MATURING / DORMANT`)، وبصمة سياقية واحدة $p_j \in \mathbb{R}^V$ مرتبطة بأثر السياق الموزون بالبداية ($\gamma_{\text{onset}} = 0.60$).
  * يُحسب قناع `Thresholded Top-K` (`top_k = 12`, `b_wake = 12`, `t_grace = 1600`, `t_cooldown = 1600`, $\theta_{\text{sim}} = 0.30$، تقييد `MATURING` بعد الإحماء، وسقف الإيقاظ السياقي `min(b_wake, top_k - routed_active_count)`) مرة واحدة ويُطبَّق عمودياً: $g_{\text{eff}, t, j} = a_j \cdot r_{t, j}$.
* **تيار التخطّي المحافظ على العزل (`Residual Stream`):** مع $\alpha_{\text{res}} = 1 / \sqrt{D}$:
  $$\hat{\mu}_{\text{fwd}, t}^{(1)} = g_{\text{eff}, t} \odot \tanh\!\big(v_{\text{fwd}, t}^{(1)}\big), \qquad \hat{\mu}_{\text{fwd}, t}^{(l)} = \hat{\mu}_{\text{fwd}, t}^{(l-1)} + \alpha_{\text{res}}\, g_{\text{eff}, t} \odot \tanh\!\big(v_{\text{fwd}, t}^{(l)}\big) \quad (l = 2, \dots, D)$$

---

## 3. البوابة الانتقائية المقترنة، آثار الأهلية الدقيقة، والمعايرة (`v5.2.1-locked`)

### 3.1 معادلة الذاكرة الانتقائية المقترنة
$$u_{t, j}^{(l)} = \sum_i W_{ji}^{(l)} x_{t, i}^{(l)} + b_j^{(l)}, \qquad \alpha_{t, j}^{(l)} = \sigma\!\left(\sum_i G_{ji}^{(l)} x_{t, i}^{(l)} + c_j^{(l)}\right), \qquad v_{t, j}^{(l)} = \big(1 - \alpha_{t, j}^{(l)}\big) v_{t-1, j}^{(l)} + \alpha_{t, j}^{(l)} u_{t, j}^{(l)}$$
*(يدعم وضع `use_selective_gate = False` قفل $\alpha_{t, j}^{(l)} = \alpha_{0, j}$ للمقارنة العادلة مع `Model B`).*

### 3.2 آثار الأهلية المحلية الدقيقة بذاكرة $O(1)$ (بدون `BPTT`)
$$\psi_{W, t, ji}^{(l)} = \big(1 - \alpha_{t, j}^{(l)}\big)\psi_{W, t-1, ji}^{(l)} + \alpha_{t, j}^{(l)} x_{t, i}^{(l)}, \qquad \psi_{b, t, j}^{(l)} = \big(1 - \alpha_{t, j}^{(l)}\big)\psi_{b, t-1, j}^{(l)} + \alpha_{t, j}^{(l)}$$
$$\Delta_{t, j}^{(l)} = \big(u_{t, j}^{(l)} - v_{t-1, j}^{(l)}\big)\,\alpha_{t, j}^{(l)}\big(1 - \alpha_{t, j}^{(l)}\big)$$
$$\psi_{G, t, ji}^{(l)} = \big(1 - \alpha_{t, j}^{(l)}\big)\psi_{G, t-1, ji}^{(l)} + \Delta_{t, j}^{(l)} x_{t, i}^{(l)}, \qquad \psi_{c, t, j}^{(l)} = \big(1 - \alpha_{t, j}^{(l)}\big)\psi_{c, t-1, j}^{(l)} + \Delta_{t, j}^{(l)}$$

### 3.3 التهيئة والمعايرة النابضة المزدوجة (`v5.2.1-locked`)
* **الطبقة الأولى ($l = 1$):** $W_{ji}^{(1)} \sim \mathcal{N}(0, g_{\text{tok}}^2)$ مع $g_{\text{tok}} = 1.2$، و$G_{ji}^{(1)} \sim \mathcal{N}(0, \sigma_G^2)$ مع $\sigma_G = 0.25$.
* **الطبقات العليا ($l \ge 2$) بتطبيع ثابت المقياس تحت التوسيع (`Top-K Scale-Invariant Fan-In`):** يُعرَّف عدد المدخلات الممرَّرة الفعّال $N_{\text{eff}} = \min(N_{\text{act\_in}}, \text{top\_k})$ عند تفعيل `top_k` (وإلا $N_{\text{act\_in}}$)، وتُهيّأ أوزان الطبقات العليا بـ $W_{ji}^{(l)} \sim \mathcal{N}(0, \text{upper\_w\_gain}^2 / N_{\text{eff}})$ مع **`upper_w_gain = 2.5`** و$G_{ji}^{(l)} \sim \mathcal{N}(0, \sigma_G^2 / N_{\text{eff}})$، وتُحسب صلابة أعلى عُشر بـ `top_m = max(1, (N_eff + 9) // 10)` لضمان ثبات التباين والصلابة عبر التوسيعات المتتالية.
* **بنك انحياز البوابة طويل المدى ونافذة النضوج العميق:** $\alpha_0 \in (0.30, 0.15, 0.08, 0.04)$ (آفاق احتفاظ `3.3 -> 25` رمزاً) مع $c = c_0 = \text{logit}(\alpha_0)$، ونافذة نضوج وتبريد `t_grace = t_cooldown = 1600` (`800` حلقة ثنائية الخطوات).
* **معدّل تعلّم البوابة المحلي (`gate_lr_mult = 30.0`):** $\eta_{\text{act}} = 0.12$، $\eta_{\text{mat}} = 0.15$، وتُحدَّث بوابات $(G, c)$ بمعدّل محلي $\eta_G = \text{gate\_lr\_mult} \cdot \eta$ لتعويض عامل انحناء السجمويد والأفق $\alpha(1-\alpha)(1-\alpha)^T$ بدون `BPTT`.
* **فيزياء النوابض المزدوجة والإيقاظ الصامت الكتلي:** نوابض $(w, w_0, k, u)$ كاملة لـ $(W, b)$ و$(G, c)$، وتصفير `W[existing, woken] = 0.0`, `G[existing, woken] = 0.0` ($l \ge 2$) و`W_out[:, woken] = 0.0` عند `wake_columns()`.

### 3.4 الطاقة الحرة والمشتقة العميقة ثلاثية المسارات (`Local PC`)
$$\mathcal{F}(\mu) = \mathcal{L}_{\text{CE}}\!\big(y^*, W^{(L)}\mu^{(D)} + b^{(L)}\big) + \frac{1}{2}\sum_{l=1}^{D} \|\mu^{(l)} - \hat{\mu}^{(l)}\|_2^2$$
$$-\frac{\partial \mathcal{F}}{\partial \mu^{(D)}} = -e^{(D)} + (W^{(L)})^\top(y - \hat{p})$$
$$-\frac{\partial \mathcal{F}}{\partial \mu^{(l)}} = -e^{(l)} + e^{(l+1)} + (W^{(l+1)})^\top(\alpha^{(l+1)} \odot \delta_v^{(l+1)}) + (G^{(l+1)})^\top(\Delta^{(l+1)} \odot \delta_v^{(l+1)})$$
مع $\delta_v^{(l+1)} = \alpha_{\text{res}}\, g_{\text{eff}} \odot \text{sech}^2(v^{(l+1)}) \odot e^{(l+1)}$ والحركية $m_{\text{infer}} = g_{\text{eff}}(1 - k_{\text{eff}})$ وحارس الهبوط الرتيب ($\mathcal{F}(s+1) \le \mathcal{F}(s) + 10^{-12}$).

---

## 4. الحفظ الذرّي (`5.2.1-locked`)، التوسيع الجراحي العميق، ومراقب السعة

* `save_checkpoint()` / `load_checkpoint()` بملف `.npz` (`allow_pickle=False`) وتصفير كامل للذاكرة العاملة عند التحميل.
* `expand_dormant_columns(num_new_columns)` لتوسيع جميع الطبقات $1 \dots D$ ورأس المفردات بأصفار بالبت (`0.0` تشويش) واستكمال `alpha_init_bank` دورياً.
* `capacity_report()` يعرض إحصاءات الأعمدة (`total, active_locked, active_plastic, maturing, dormant`) ومقاييس النشاط والصلابة لكل طبقة $l \in \{1, \dots, D\}$.

---

## 5. مصفوفة الاختبارات الإلزامية (`v5.2.1-locked`)

1. **`test_L5B_01`:** دقة `< 1e-7` ضد الفروق المنتهية على `D=1` (6 خطوات CE)، و`D=3` آثار الأهلية لكل طبقة، و`D=3` المشتقة ثلاثية المسارات.
2. **`test_L5B_02`:** هبوط رتيب للطاقة الحرة ($\mathcal{F}_{\text{final}} < 0.5\mathcal{F}_0$) على `D=3` + إثبات تدفّق الإشارة للطبقة الأولى عند تصغير الأوزان العليا `0.05×`.
3. **`test_L5B_03`:** تشويش `0.0` بالبت بعد `wake_columns()` وبعد `expand_dormant_columns(12)`.
4. **`test_L5B_04`:** تدوير `9 / 9` أعمدة ضوضاء عبر 3 بذور على `D=3`.
5. **`test_L5B_05`:** تخصّص البوابة الانتقائية على استرجاع `14` حشو مع `<EOS>` (`sel_acc >= 90%`، `fix_acc < 70%`، `mean(top_half_gaps) > 0.25`، `all_col_mean > 0.10`).
6. **`test_L5B_06`:** تطابق `0.000e+00` بالبت بعد حفظ/تحميل `.npz` واستكمال 20 خطوة تدريب على `D=3`.
7. **`test_L5B_07` (`D=3`, `H: 24 -> 36`, `init=12`, `top_k=12`, `b_wake=12`, ميزانية `3,000 / 3,000 / 3,600` حلقة):**
   `<RECALL>` -> `phase1.npz` -> `<OVERWRITE>` -> `phase2.npz` -> `expand_dormant_columns(12)` (`24 -> 36`, `0.0` تشويش) -> `<BIND>`، مع تحقق `Gen Acc >= 90%` و`E_norm < 0.08` على المجالات الثلاثة، ونسيان `< 0.02`، وتداخل `< 0.05`، وإثبات نشاط وصلابة الطبقات العليا (`l = 2, 3`)، وتفوّق حاسم على `Model B` (ثابت-$\lambda$ متكافئ تماماً) و`Model C` (غير محمي).
