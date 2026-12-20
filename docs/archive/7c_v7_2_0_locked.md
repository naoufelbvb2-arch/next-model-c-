# المواصفات الهندسية للمستوى 7C: القفل الحقيقي للخبراء (`Hard-Lock`) ومنع اختطاف التوجيه (`Anti-Hijack Routing`)

* **الإصدار:** `7.2.0-locked` (Level 7C — Hard-Locked Experts, Orthogonal Wake Keys & Unchoked Backbone Floor)
* **الحالة:** مواصفات مغلقة وجاهزة للتنفيذ المحلي ثم التحقّق الحيّ عبر `smoke_1m_v7c.yaml` و`scale_10m_v7c.yaml` على `Google Colab (A100 / L4)`
* **المتطلب الأساسي:** تثبيت ووسم **`v7.1.0-locked`** على الالتزام **`5f5c850`** (بعد التحقّق الحيّ على `NVIDIA A100`: مطابقة `5.49e-7`، تسريع `7.27×`، وهبوط `Prose` على `10M` إلى `1.3544 BPB`).
* **النطاق:** معالجة الجناة الثلاثة الذين كشفتهم مواجهة `scale_10m_v7b` (`BWT = +1.407` وتراجع `Code` إلى `2.492 BPB`) عبر ثلاث ترقيات اختيارية (`opt-in`) خفيفة وصفرية العبء الحسابي، تستهدف هبوط `BWT` إلى ما دون **`+0.55`** وكسر حاجز **`2.286 BPB`** أمام **`Dense Transformer 10M`**.

---

## 1. قاعدة العزل والتوافق العكسي (`Zero-Regression Opt-In`)

1. **تجميد تام للنواة التأسيسية:** يُمنع تعديل أي ملف في `Levels 1–5C` (`src/spring_cell/*.py` خارج `v6/`) أو اختبارات `Levels 1–7B` القائمة (`341` اختباراً) أو `pyproject.toml` أو تحريك الوسوم (`v5.3.2-locked` ← `v7.1.0-locked`).
2. **التوافق العكسي الكامل:** جميع الحقول الجديدة في `SpringV6Config` تحمل قيماً افتراضية تحفظ السلوك المتطابق بالبت مع `v7.1.0-locked` عند عدم تفعيلها.
3. **حارس `AST` المزدوج:** صفر `Autograd`، وصفر `.item() / .cpu() / .numpy() / .tolist() / .nonzero()` في المسار الساخن عبر جميع ملفات `src/spring_cell/v6/*.py`.

---

## 2. الركيزة #1 — القفل الحقيقي للخبراء (`hard_lock_experts`)

في `v6/v7b`، الانتقال إلى حالة `LOCKED` يجمّد `prototype_key` فقط، بينما تستمر مصفوفات `W1/W2` في استقبال تحديثات `Factored-RMS` التي تُعيد الكتابة فوق المشابك الأقل صلابة داخل الخبير المقفول.

* **حقل `SpringV6Config` الجديد:** `hard_lock_experts: bool = False`.
* **السلوك عند `True`:**
  * أي خبير في حالة `LOCKED` (`state == 2`) يُضرب `update_gate` الخاص به في `0.0` (تجميد بالبت `0.0` لجميع مصفوفاته ومتجهاته وحالات `r, c, m, s` داخل `ContinualSpringMoE`).
  * يظلّ الخبير المقفول يشارك طبيعياً `100%` في التمرير الأمامي والاستدلال دون أي تغيير.
  * فقط الخبراء في حالة `MATURING` (`state == 1`) يستقبلون تحديثات النوابض التكيّفية، مما يقضي نهائياً على تآكل ذاكرة الخبراء المقفولين.

---

## 3. الركيزة #2 — منع اختطاف التوجيه (`Orthogonal Wake Keys` + `Locked-Expert Priority`)

كشفت عينات توليد `scale_10m_v7b` أن خبراء المرحلة الثالثة (`Alpaca Python`) اختطفوا مدخلات النثر والرياضيات الإنجليزية لأن تعليمات `Python` تبدأ بنص إنجليزي، فاستقرّت مفاتيحهم قريبة من مفاتيح النثر في فضاء جيب التمام.

1. **`ortho_wake_keys: bool = False` (تعامد مفاتيح الاستيقاظ عبر `Gram-Schmidt`):**
   * عند استيقاظ خبير `DORMANT` إلى `MATURING` (سواء في المرحلة 2 أو بعد `Hot-Plug` في المرحلة 3)، يُسقط متجه الاستيقاظ المبدئي $v_{\text{new}}$ على الفضاء المتعامد مع مفاتيح جميع الخبراء الـ `LOCKED` الحاليين $P_{\text{locked}}$ (بصفر مزامنة `CPU-GPU` عبر قناع `locked_mask`):
     $$v_{\perp} = v_{\text{new}} - \sum_{e \in \text{LOCKED}} \operatorname{proj}_{p_e}(v_{\text{new}}), \qquad p_{\text{new}} = \frac{v_{\perp}}{\max(\|v_{\perp}\|_2,\; \epsilon)}$$
   * مع حماية آمنة: إذا كانت $\|v_{\perp}\|_2 < 10^{-3}$ (حالة نادرة لتطابق كامل)، نرجع لـ $v_{\text{new}}$ المطبّع لتجنب القسمة على الصفر.
   * يُجبر هذا التعامد الهندسي مفاتيح الخبراء الجدد على التقاط **السمات المميِّزة للمجال الجديد** (بنية الكود والرموز الرياضية) بدلاً من استنساخ مفاتيح النصوص الإنجليزية العامة.
2. **`router_locked_bonus: float = 0.0` (هامش أولوية للخبراء المقفولين، ضمن `[0.0, 0.5]`):**
   * عند حساب درجات التوجيه (`cosine similarity`) داخل `ContinualSpringMoE`، يُضاف هامش صغير `router_locked_bonus` (مثلاً `0.06` في `v7c`) للخبراء الـ `LOCKED` فقط عندما يتجاوز تشابههم الجيبي الخام عتبة المألوفية (`sim > 0.25`)، حتى تبقى مدخلات النثر والرياضيات المألوفة موجَّهة إلى خبرائها الأصليين ولا يختطفها خبراء المرحلة الثالثة.

---

## 4. الركيزة #3 — فكّ خنق العمود الفقري (`backbone_floor_mult`)

في `scale_10m_v7b`، هبط درع العمود الفقري المركّب `0.45 * (1 - k_bar)^2.5` إلى `0.01` في المرحلة الثالثة، ما خنق `Hourglass` وأوقف تعلّم `Code` عند `2.49 BPB`.

* **حقل `SpringV6Config` الجديد:** `backbone_floor_mult: float = 0.01` (الافتراضي `0.01` للحفاظ على التطابق بالبت مع `v7.1.0-locked`، ضمن `(0.0, 1.0]`).
* **المعايرة في `smoke_1m_v7c.yaml` و`scale_10m_v7c.yaml`:**
  * بما أن `hard_lock_experts=True` و`ortho_wake_keys=True` يتولّيان الآن الجزء الأكبر من حماية الذاكرة، نضبط العمود الفقري بتوازن أدق:
    * `backbone_eta_mult: 0.35`
    * `backbone_k_shield_power: 0.5`
    * `backbone_floor_mult: 0.12` (لا تهبط لدونة `Hourglass` أبداً دون `12%` في المرحلة الثالثة، فيتعلّم مفردات `Python` دون تدمير النثر والرياضيات).

---

## 5. ملفات التجارب والاختبارات المحلية (`tests/test_level7c_true_lock_routing.py`)

* **ملفات `YAML` الجديدة:**
  * `experiments/configs/smoke_1m_v7c.yaml` (`hard_lock_experts: true`, `ortho_wake_keys: true`, `router_locked_bonus: 0.06`, `backbone_eta_mult: 0.35`, `backbone_k_shield_power: 0.5`, `backbone_floor_mult: 0.12`).
  * `experiments/configs/scale_10m_v7c.yaml` (مطابق لـ `scale_10m_v7b.yaml` و`scale_10m_transformer.yaml` بالبايت في البيانات والبذرة `20266110` والميزانية `10.19M`، مع تفعيل إعدادات `7C`).
* **تحديث `notebooks/colab_level6b.ipynb`:** إضافة الخلية `[11]` لتشغيل `smoke_1m_v7c.yaml --resume` ومقارنتها بـ `smoke_1m_v7b`، والخلية `[12]` لتشغيل `scale_10m_v7c.yaml --resume` ومقارنتها بـ `scale_10m_transformer`.
* **الاختبارات المحلية الإلزامية (`tests/test_level7c_true_lock_routing.py` — تعمل على `CPU` في `< 20s`, `0` تحذيرات):**
  1. **`test_L7C_01_config_defaults_and_v7c_yaml_parity`:** التحقق من القيم الافتراضية للتوافق العكسي وصحة `smoke_1m_v7c.yaml` و`scale_10m_v7c.yaml`.
  2. **`test_L7C_02_hard_lock_experts_bitwise_freeze`:** إثبات أن خبيراً في حالة `LOCKED` عند `hard_lock_experts=True` يحتفظ بأوزانه `W1, W2, b1, b2` وحالاته التكيّفية بتغيّر **`0.0`** بالبت بعد `10` خطوات تدريب، بينما يتعلّم خبير `MATURING` طبيعياً.
  3. **`test_L7C_03_ortho_wake_keys_and_locked_bonus_routing`:** إثبات أن `ortho_wake_keys=True` يُنتج مفتاح استيقاظ متعامداً (`|cos| < 1e-4`) مع المفاتيح الـ `LOCKED`، وأن `router_locked_bonus > 0` يحمي المدخلات المألوفة من اختطاف التوجيه.
  4. **`test_L7C_04_backbone_floor_checkpoint_and_ast_guard`:** التحقق من تطبيق `backbone_floor_mult`، وتطابق `.npz` (`0.0`)، و`Hot-Plug (+2)` (`0.0`)، وبقاء حارس الـ `AST` المزدوج أخضر `100%`.