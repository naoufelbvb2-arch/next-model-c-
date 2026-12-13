# المواصفات الهندسية للمستوى 4A: الشبكة النابضة التنبؤية الزمنية (Temporal Predictive Spring Network)

* **الإصدار:** `4.1.0-locked` (Level 4A — Temporal Dynamics without Top-K)
* **الحالة:** مواصفات مغلقة وجاهزة للتنفيذ والاختبار (Ready for Implementation & Verification)
* **المتطلب الأساسي:** إغلاق المستوى الأول (`1.1.0-locked`, `53/53`) والمستوى الثاني (`2.5.0-locked`, `63/63`) بنجاح إجمالي `116 / 116` اختباراً دون تحذيرات عددية.
* **سجل التغييرات (`4.0.0` -> `4.1.0`):**
  * **تهيئة أوزان مخفية معوّضة بـ $\beta_j$ (القسم 2.1):** تهيئة الأوزان الداخلة للخلايا المخفية النشطة والمستيقظة بتباين $1 / (\beta_j^2 \cdot \max(1, N_{\text{act}}))$ لمعادلة التوهين النبضي مع الإبقاء التام على التكافؤ الساكن عند $\lambda = 0$ ($\beta = 1$) ودقة المشتقة الزمنية.
  * **تحديث تهيئة إجهاد `test_L4A_04` وسعة `test_L4A_06`:** استخدام مدخلات في `[-0.008, +0.008]` مع أوزان إجهاد $W \sim \mathcal{N}(0, 2.0^2)$ لضمان `max(|y_pred_init|) < 0.85`، وسعة `[2, 12, 1]` في `test_L4A_06` (`eval_mse < 0.02`).
  * **معيار المهام الزمنية الثلاث المشترك على قناتي المدخل (`test_L4A_08` — القسم 6):** ثلاث مهام زمنية ثنائية القناة قابلة للتمثيل الكامل بطبقة مخفية واحدة (`Delayed 2D XOR`، `Cross-Time 2D XOR`، و`Cross-Time Closed Radial Circle`).

---

## 1. قاعدة عدم التراجع والعزل المعماري (Read-Only Core Mandate)

1. **تجميد النواة (`Read-Only Core`):** يُمنع تعديل أي سطر في ملفات المستويين الأول والثاني العشرة الأساسية (`__init__.py`, `activations.py`, `types.py`, `config.py`, `cell.py`, `network_types.py`, `network_config.py`, `layer.py`, `controller.py`, `network.py`) أو في ملفات الاختبارات الستة القائمة (`116 / 116 PASS`).
2. **وحدات المستوى 4A المستقلة:**
   * `src/spring_cell/temporal_config.py`
   * `src/spring_cell/temporal_layer.py`
   * `src/spring_cell/temporal_network.py`
   * `tests/test_level4a_contracts.py`
   * `tests/test_level4a_invariants.py`
   * `tests/test_level4a_continual.py`
3. **خارج نطاق 4A:** الكبح الجانبي التنافسي (`Top-K / k-WTA`) وتوحيد رأس المخرج المشترك مؤجّلان إلى **المستوى `4B`**.

---

## 2. البنية الزمنية للطبقة (`TemporalSpringLayer`)

### 2.1 بنك المقاييس الزمنية الدوري والتهيئة المعوّضة بـ $\beta_j$
* معامل الاحتفاظ الدوري للطبقات المخفية ($1 \le l < L$):
  $$\text{lambda\_bank} = \big(0.00, \; +0.60, \; +0.85, \; -0.80\big), \qquad \lambda_j^{(l)} = \text{lambda\_bank}\big[j \bmod |\text{lambda\_bank}|\big]$$
* معامل التطبيع الحافظ للطاقة:
  $$\beta_j^{(l)} = \sqrt{1 - \big(\lambda_j^{(l)}\big)^2} \in (0, 1]$$
* **التهيئة المعوّضة بـ $\beta_j$ (`v4.1.0`):** لكل خلية مخفية نشطة أو مستيقظة في `wake_cells()`، تُهيّأ الأوزان الداخلة للأعمدة غير النائمة وفق:
  $$W_{ji}^{(l)} \sim \mathcal{N}\!\left(0, \; \frac{1}{\beta_j^2 \cdot \max(1, N_{\text{act}})}\right)$$
  *(عند $\lambda_j = 0$ يكون $\beta_j = 1.0$ فيتطابق التوزيع مع تهيئة المستوى الثاني `v2.5.0` بتّياً؛ وتبقى صفوف `DORMANT` والأعمدة الخارجة للخلايا المستيقظة صفرية بتّياً `0.0`).*
* **طبقة المخرج ($l = L$):** لحظية دائماً ($\lambda_j^{(L)} = 0.0, \beta_j^{(L)} = 1.0$).

### 2.2 متغيرات الذاكرة العاملة (`Working Memory Tensors`)
تحتفظ كل طبقة بـ $(v_t^{(l)}, \psi_t^{(l)}, \bar{x}_t^{(l)})$ وتُصفَّر عند التهيئة وعند `reset_state()` دون تعديل النوابض أو العدّادات.

---

## 3. الصياغة الرياضية للمستوى 4A

### 3.1 التمرير الأمامي الزمني (`Clean Forward Temporal Pass`) ومنع تسرّب الهدف
$$v_{\text{fwd}, t, j}^{(l)} = m_{\text{nd}, j}^{(l)} \left( \lambda_j^{(l)} v_{t-1, j}^{(l)} + \beta_j^{(l)} \sum_{i=1}^{H_{l-1}} W_{ji}^{(l)} \hat{\mu}_{t, i}^{(l-1)} \right), \qquad \Theta_{\text{fwd}, t, j}^{(l)} = v_{\text{fwd}, t, j}^{(l)} + b_j^{(l)}, \qquad \hat{\mu}_{\text{fwd}, t, j}^{(l)} = a_j^{(l)} f(\Theta_{\text{fwd}, t, j}^{(l)})$$
$$\psi_{t, ji}^{(l)} = m_{\text{nd}, j}^{(l)} m_i^{\text{in}} \big(\lambda_j^{(l)} \psi_{t-1, ji}^{(l)} + \beta_j^{(l)} \hat{\mu}_{\text{fwd}, t, i}^{(l-1)}\big), \qquad \bar{x}_{t, ji}^{(l)} = m_{\text{nd}, j}^{(l)} m_i^{\text{in}} \big(|\lambda_j^{(l)}| \bar{x}_{t-1, ji}^{(l)} + \beta_j^{(l)} |\hat{\mu}_{\text{fwd}, t, i}^{(l-1)}|\big)$$
في `observe(x)` / `step(x, target=None)` تُحدَّث الذاكرة العاملة فقط دون لمس النوابض أو العدّادات. وحتى عند `target is not None` تُخزَّن القيم الأمامية الصافية للخطوة التالية (`Zero Target Leakage`).

### 3.2 الاستدلال التنبؤي الزمني (`Temporal Discriminative PC Inference`)
$$\delta_\mu^{(l)} = -e^{(l)} + W^{(l+1)\top} \Big( e^{(l+1)} \odot a^{(l+1)} \odot \beta^{(l+1)} \odot f'\big(\Theta^{(l+1)}\big) \Big)$$
مع حركية الصلابة $m_{\text{infer}, j}^{(l)} = a_j^{(l)}(1 - k_{\text{eff}, j}^{(l)})$ وحارس رتابة الطاقة الحرة ($\mathcal{F}(s+1) \le \mathcal{F}(s) + 10^{-12}$).

### 3.3 التحديث المحلي للنوابض وآثار الأهلية والانتقائية الزمنية
* طبقة المخرج ($l = L$): دفع أمامي موحّد $(\hat{\mu}_{\text{fwd}, t}^{(L-1)}, e_{\text{fwd}, t}^{(L)})$.
* الطبقات المخفية ($1 \le l < L$):
  $$\Delta_{\text{PC}, ji}^{(l)} = m_i^{\text{in}} \cdot \text{clip}\!\Big( a_j^{(l)} e_{\text{post}, t, j}^{(l)} \tilde{f}'(\Theta_{t, j}^{(l)}) \psi_{t, ji}^{(l)}, \; -\Delta_{\max}, \; +\Delta_{\max} \Big)$$
  $$U_{ji}^{(l)}(t+1) = m_i^{\text{in}} \Big[ (1 - \rho_u) U_{ji}^{(l)}(t) + \rho_u |W_{ji}^{(l)}(t+1)| \bar{x}_{t, ji}^{(l)} \Big]$$

---

## 4. مصفوفة الاختبارات الإلزامية (`v4.1.0-locked`)

1. `test_level4a_contracts.py` (متضمناً اختبار تباين التهيئة المعوّضة بـ $\beta_j$).
2. `test_L4A_01_static_parity_zero_lambda` (`< 1e-12`).
3. `test_L4A_02_eligibility_trace_exact_gradient` (`< 1e-7` عبر 6 خطوات).
4. `test_L4A_03_dormant_isolation_and_reset_state`.
5. `test_L4A_04_observe_freeze_and_energy_descent` (`W ~ N(0, 2^2)` و`x ~ U(-0.008, 0.008)`، `max|y_pred_init| < 0.85`).
6. `test_L4A_05_silent_wake_and_temporal_noise_recycling` (`0.0` بت، `9/9` تدوير).
7. `test_L4A_06_delayed_nonlinear_recall` (`[2, 12, 1]`، `5,000` حلقة، `eval_mse < 0.02`، `sign_acc > 0.90`، `mean k_eff > 0.25`).
8. `test_L4A_07_cross_time_xor` (`[1, 8, 1]`، `eval_mse < 0.02`، `sign_acc == 1.0`).
9. **`test_L4A_08_continual_three_temporal_tasks_ablation` (`[2, 24, 3]`، `init=[8]`، `b_wake=4`، `6,000` حلقة/مهمة):**
   * **Task 1 — Delayed 2D XOR (head 0):** $x_0 = [a, b], x_1 = x_2 = [0, 0] \to y_1 = 0.75\tanh(3.0 \, a b)$.
   * **Task 2 — Cross-Time 2D XOR (head 1):** $x_0 = [a, 0], x_1 = [0, 0], x_2 = [0, b] \to y_2 = 0.75\tanh(3.0 \, a b)$.
   * **Task 3 — Cross-Time Closed Radial Circle (head 2):** $x_0 = [0, 0], x_1 = [0, a], x_2 = [b, 0] \to y_3 = 0.75\tanh(3.5(0.65 - a^2 - b^2))$.
   * **شروط النجاح الصارمة:** `T1_pre, T1_post, T2_post, T3_post < 0.03`، `ΔT1 < 0.01`، `Total_Forgetting < 0.015`، نمو ديناميكي للمخزون النائم، تفوق حاسم على `Model B` الساكن (`Avg_A < 0.25 * Avg_B`)، وتفوق مباشر في مقاومة النسيان والاحتفاظ على `Model C` كامل السعة (`ΔT1_C > 0.015`، `max(ΔT1_A, 0) < 0.25 * ΔT1_C`، `TotForg_C > 0.015`، `TotForg_A < 0.25 * TotForg_C`، و`T1_post_A < T1_post_C`).
