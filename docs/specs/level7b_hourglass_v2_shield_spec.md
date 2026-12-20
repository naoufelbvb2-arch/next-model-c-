# المواصفات الهندسية للمستوى 7B: `Hourglass v2` ودرع العمود الفقري التكيّفي وتعميم نوى `Triton`

* **الإصدار:** `7.1.0-locked` (Level 7B — Byte-Path Capacity, Backbone Plasticity Shield & Full-Network Adaptive Triton)
* **الحالة:** مواصفات مغلقة وجاهزة للتنفيذ المحلي ثم التحقق الحيّ عبر `smoke_1m_v7b.yaml` (متبوعاً بمواجهة `scale_10m_v7b.yaml` ضد `Dense Transformer 10M`) على `Google Colab (A100 / L4)`
* **المتطلب الأساسي:** تثبيت ووسم **`v7.0.0-locked`** على الالتزام **`fd5d86e`** (بعد التحقّق الحيّ على `NVIDIA A100`: مطابقة `4.77e-7`، زيادة ذاكرة `+13.4%`، وهبوط `smoke_1m_v7a` إلى `3.5560 BPB` — أفضل من `scale_10m_v6`).
* **النطاق:** معالجة المقايضتين اللتين كشفتهما تجربة `smoke_1m_v7a` (ارتفاع `BWT` إلى `+1.00` وهبوط السرعة إلى `6,819 B/s`) مع كسر عنق زجاجة `d_byte = 64`، وذلك عبر ثلاث ترقيات اختيارية (`opt-in`) تحفظ جميع الاختبارات الـ **`337`** السابقة خضراء `100%`.

---

## 1. قاعدة العزل والتوافق العكسي (`Zero-Regression Opt-In`)

1. **تجميد تام للنواة التأسيسية:** يُمنع تعديل أي ملف في `Levels 1–5C` (`src/spring_cell/*.py` خارج `v6/`) أو اختبارات `Levels 1–7A` القائمة (`337` اختباراً) أو `pyproject.toml` أو تحريك الوسوم (`v5.3.2-locked` ← `v7.0.0-locked`).
2. **التوافق العكسي الكامل:** جميع الحقول الجديدة في `SpringV6Config` تحمل قيماً افتراضية تحافظ على السلوك المتطابق بالبت مع `v7.0.0-locked` عند عدم تفعيلها.
3. **حارس `AST` المزدوج:** صفر `Autograd`، وصفر `.item() / .cpu() / .numpy() / .tolist() / .nonzero()` في المسار الساخن عبر جميع ملفات `src/spring_cell/v6/*.py`.

---

## 2. الركيزة #1 — `Hourglass v2` (توسيع مسار البايت وفكّ التشفير المتبقّي)

كشفت تجربة `7A` أن مفكّك البايت النحيف (`d_byte = 64`؛ `34K` معاملاً في `1M` و`95K` في `10M`) يشكّل عنق زجاجة أمام هبوط `Val BPB` دون `~2.3` ويفاقم التصادم بين المجالات الثلاثة.

1. **حقول `SpringV6Config` الجديدة (`opt-in`):**
   * `hourglass_v2: bool = False` — عند `True` يُفعّل مسار فكّ تشفير أغنى مع اتصال متبقٍّ مضبوط (`Gated Residual MLP` محلي بـ `SpringMatrix` داخل `FastByteDecoder` بعد طبقة `Gated-EMA` وقبل `W_out`).
   * دعم قيم `d_byte` أوسع نظيفاً في `preset_1m` / `preset_10m` عبر `model_overrides`:
     * في `smoke_1m_v7b.yaml`: `d_byte = 128` (بدلاً من `64`) مع `hourglass_v2: true`.
     * في `scale_10m_v7b.yaml`: `d_byte = 192` (بدلاً من `64`) مع `hourglass_v2: true` وضبط `d_model / d_ff` ليظل إجمالي المعاملات قبل `Hot-Plug` ضمن `[10.0M, 10.6M]` (تكافؤ تام مع `Dense Transformer 10.28M`).
2. **التعلّم المحلي الصارم:** تستخدم كتلة `Residual MLP` المضافة داخل `FastByteDecoder` نوابض `SpringMatrix` قياسية وتحديثاً محلياً مطابقاً لقواعد `v6/v7A` (صفر `Autograd`)، وتُحفظ وتُحمّل ذرّياً ضمن `.npz` مع الحفاظ على توافق نقاط توقف `hourglass_v2=False`.

---

## 3. الركيزة #2 — درع العمود الفقري التكيّفي (`Adaptive Backbone Plasticity Shield`)

في `smoke_1m_v7a`، طبّع `Factored-RMS` التدرّجات الصغيرة على العمود الفقري المشترك (`Hourglass` + `Gated-Delta` + `W_out`) بنفس قوة الخبراء المستيقظين، فارتفع `BWT` من `+0.312` إلى `+1.001`.

1. **حقول `SpringV6Config` الجديدة (`opt-in`):**
   * `backbone_eta_mult: float = 1.0` — معامل تحجيم مستقل للقوة الدافعة التكيّفية على العمود الفقري المشترك (`Hourglass`, `Gated-Delta`, `W_out`, `shared_expert`) مقارنةً بالخبراء الموجَّهين (`routed_experts`). عند تفعيل الدرع في `v7b` يُضبط ضمن `[0.35, 0.55]`.
   * `backbone_k_shield_power: float = 0.0` — أسّ تخميد إضافي للقوة الدافعة التكيّفية على العمود الفقري المشترك بدلالة صلابته المحلية:
     $$\eta_{\text{bb,eff}} = \eta_{\text{adapt}} \cdot \text{backbone\_eta\_mult} \cdot (1 - \bar{k}_{\text{bb}})^{\,p_{\text{bb}}}$$
     حيث $\bar{k}_{\text{bb}}$ هو متوسط صلابة العمود الفقري المحسوب بدون مزامنة (`tensor` محلي في `float32`).
   * **النتيجة الفيزيائية:**
     * في المرحلة 1 (`Prose`، حيث $\bar{k}_{\text{bb}} \approx 0$): يتعلّم العمود الفقري بسرعة عالية لتأسيس تمثيل بايتي قوي.
     * في المرحلتين 2 و3 (`Math` و`Code` بعد ارتفاع $\bar{k}_{\text{bb}}$ واستيقاظ الخبراء النائمين والـ `Hot-Plugged`): تتباطأ لدونة العمود الفقري تلقائياً فتتولّى الخبراء الجديدة عبء التعلّم التخصصي بكامل سرعتها (`eta_mult = 1.0`)، مما يخفض `Shared Backbone Drift` ويهبط بـ `BWT` دون التضحية بسرعة تعلّم المجالات الجديدة.

---

## 4. الركيزة #3 — تعميم نوى `Triton` التكيّفية على كامل الشبكة (`Full-Network Adaptive Triton`)

أظهر `profiler_summary.txt` في `smoke_1m_v7a` ارتفاع زمن الـ `CPU` من `1.65s` إلى `3.01s` لأن `triton_adaptive_spring_update` استُدعيت لـ `ContinualSpringMoE` فقط، بينما نُفّذت بقية `SpringMatrix` و`SpringVector` عبر `~20` عملية `PyTorch` منفصلة لكل تنسور.

1. **تعميم `triton_adaptive_spring_update` في `springs.py`:**
   * ربط المسار التكيّفي داخل `SpringMatrix.spring_update()` مباشرةً بنواة `triton_adaptive_spring_update` متى ما تحقق `should_use_triton(...)` و`in_dim <= 2048` — فيشمل تلقائياً جميع مصفوفات `Hourglass` و`Gated-Delta` و`W_out` و`MoE` في إطلاق نواة واحد لكل مصفوفة.
2. **نواة `triton_adaptive_spring_vector_update` لـ `SpringVector` (`triton_kernels.py`):**
   * نواة `Triton` مدمجة أحادية الإطلاق (`1D grid`, `BLOCK_N`, تجميع `tl.float32`, حماية `gate == 0.0` بالبت) لجميع متجهات الانحياز والـ `RMSNorm` (`SpringVector`) عند `spring_optimizer == "factored_rms_mom"`.
3. **توسيع بوابة المطابقة (`run_triton_parity_and_speed_gate`):**
   * إضافة فحص مطابقة `triton_adaptive_spring_vector_update` (`fp32 < 1e-5`, `bf16` cos `> 0.9999`, `gate=0.0`) وقياس التسريع على `preset_1m` بـ `factored_rms_mom`.

---

## 5. ملفات التجارب والاختبارات المحلية (`tests/test_level7b_hourglass_shield.py`)

* **ملفات `YAML` الجديدة:**
  * `experiments/configs/smoke_1m_v7b.yaml` (`d_byte=128`, `hourglass_v2=True`, `spring_optimizer="factored_rms_mom"`, `backbone_eta_mult=0.45`, `backbone_k_shield_power=1.5`).
  * `experiments/configs/scale_10m_v7b.yaml` (`d_byte=192`, `hourglass_v2=True`, `~10.2M` معامل قبل `Hot-Plug`, مطابق تماماً لـ `scale_10m_transformer.yaml` في البيانات والبذرة والخطوات).
* **تحديث `notebooks/colab_level6b.ipynb`:** إضافة خلية تشغيل `smoke_1m_v7b.yaml --resume` ومقارنتها بـ `smoke_1m_v7a` و`smoke_1m_v6`، وخلية تشغيل `scale_10m_v7b.yaml --resume` ومقارنتها بـ `scale_10m_transformer`.
* **الاختبارات المحلية الإلزامية (`tests/test_level7b_hourglass_shield.py` — تعمل على `CPU` في `< 20s`, `0` تحذيرات):**
  1. **`test_L7B_01_config_defaults_and_10m_param_parity`:** التحقق من القيم الافتراضية للتوافق العكسي، وصحة `smoke_1m_v7b.yaml` و`scale_10m_v7b.yaml`، وأن معاملات `scale_10m_v7b` ضمن `[9.8M, 10.8M]`.
  2. **`test_L7B_02_hourglass_v2_forward_checkpoint_and_hotplug`:** التحقق من سلامة `Hourglass v2`، وتطابق الحفظ/التحميل الذرّي `.npz` (`0.0`)، وتطابق `Hot-Plug (+2)` (`0.0`).
  3. **`test_L7B_03_backbone_shield_reduces_drift_preserving_expert_learning`:** إثبات أن تفعيل `backbone_eta_mult < 1.0` و`backbone_k_shield_power > 0` يخفض انجراف أوزان العمود الفقري المشترك على مرحلة ثانية مقارنةً بغياب الدرع مع إبقاء تحديث الخبراء الجدد بكامل قوته.
  4. **`test_L7B_04_adaptive_vector_triton_fallback_and_ast_guard`:** التحقق من سقوط `triton_adaptive_spring_vector_update` النظيف على `CPU`، وتكامل بوابة المطابقة، وبقاء حارس الـ `AST` المزدوج أخضر `100%` عبر جميع ملفات `v6`.