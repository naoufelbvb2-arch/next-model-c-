# المواصفات الهندسية للمستوى 6C: نوى Triton المستهدفة بالبروفايلر وبوابة المطابقة والسرعة (Profiler-Guided Triton Kernels for Level 6)

* **الإصدار:** `6.2.0-locked` (Level 6C — Targeted Triton Kernel Acceleration)
* **الحالة:** مواصفات مغلقة وجاهزة للتنفيذ المحلي ثم التحقق الحيّ على `Google Colab (L4 / A100)`
* **المتطلب الأساسي:** استقرار الالتزام **`8e67abf`** (`Levels 1–6B`, **`324 / 324` PASS**, `0` تحذيرات) مع بقاء الأرشيف المجمّد (`Levels 1–5C`, `276` اختباراً) و`pyproject.toml` غير ممسوسين `100%`.
* **النطاق:** القضاء على عنق زجاجة إطلاق النوى على الـ `CPU` (`94.7%` خمول للـ `GPU` و`288,877` إطلاق نواة/خطوة في تقرير `L4`) عبر دمج الحلقات التسلسلية الثلاث الأثقل في ملف معزول واحد `src/spring_cell/v6/triton_kernels.py` مع سقوط تلقائي شفاف إلى مرجع `PyTorch` على الـ `CPU`، وبوابة مطابقة وسرعة إلزامية على `CUDA`.

---

## 1. قاعدة العزل وسياسة السقوط التلقائي (`Isolation & Auto-Fallback`)

1. **تجميد تام للنواة التأسيسية:** يُمنع تعديل أي ملف في `Levels 1–5C` (`src/spring_cell/*.py` خارج `v6/`) أو اختبارات `Levels 1–5C` أو `pyproject.toml` أو تحريك الوسوم القائمة (`v5.3.2-locked`, `v6.0.0-locked`, `v6.1.0-locked`).
2. **ملف نوى معزول واختياري (`src/spring_cell/v6/triton_kernels.py`):**
   * يُستورد `triton` و`triton.language as tl` بشكل آمن ومحصور داخل `try/except ImportError` مع دالة `is_triton_available() -> bool`.
   * إضافة حقل `use_triton: str = "auto"` إلى `SpringV6Config` (`"auto" | "on" | "off"`):
     * `"auto"`: يُفعّل نوى `Triton` تلقائياً فقط عندما يكون `tensor.is_cuda` و`is_triton_available()` صحيحين؛ وإلا يسقط بشفافية إلى المرجع النقي `PyTorch`.
     * `"on"`: يفرض استخدام `Triton` على `CUDA` (ويرفع `RuntimeError` صريحاً إذا لم يتوفر `CUDA` أو `Triton`).
     * `"off"`: يفرض مرجع `PyTorch` النقي (مطلوب لبوابة المطابقة وقياس التسريع `Speedup ×`).
3. **حارس `AST` المزدوج:** يسري حارس `Zero-Autograd` و`Zero-Sync Hot-Path` (صفر `.backward()`, `autograd.grad`, `nn.Parameter`, `.item()`, `.cpu()`, `.numpy()`, `.tolist()`, `.nonzero()`) على `triton_kernels.py` وعلى جميع مسارات الاستدعاء في `gated_delta.py` و`hourglass.py` و`network.py` و`spring_moe.py`.

---

## 2. الأهداف الثلاثة لنوى `Triton` (الموجَّهة بتقرير بروفايلر `L4`)

### 2.1 النواة #1 (الأولوية القصوى) — مسح ومرافق `PredictiveGatedDeltaLayer` بالكتل الجزئية
* **المصدر المستهدف:** `src/spring_cell/v6/gated_delta.py` (المسؤولة عن `99.9%` من `einsum/bmm`، `54.9%` من `scalar_tensor`، `49.5%` من `where`، و`54.0%` من `mul`).
* **النواتان:** `triton_gated_delta_fwd(...)` و`triton_gated_delta_bwd(...)`.
* **المتطلبات الرياضية والذاكرة:**
  * الشبكة (`Grid`): `(B, N_head)` — كل برنامج `Triton` يعالج رأساً واحداً $h$ ودفعة واحدة $b$ بالكامل داخل سجلات/ذاكرة `SRAM` السريعة ($S_t^{(h)}, G_t^{(h)} \in \mathbb{R}^{d_h \times d_h}$ بدقة تجميع `tl.float32` حتى عند مدخلات `bfloat16`).
  * **المسار الأمامي:** ينفّذ المسح الترابطي الكامل عبر $t \in [0, C_{\text{cap}})$ مع قناع الصلاحية `valid_mask` (بلا تخصيص `scalar_tensor`)، ويحفظ فقط حالات حدود الكتل الجزئية $S_{[c]}$ كل $B_c = 16$ مفهوماً + المخرجات $o_t$ + الحالة النهائية $S_{\text{final}}$.
  * **المسار العكسي (المرافق المصفوفي المحلي):** يعيد بناء $S_t$ محلياً داخل كل كتلة جزئية $B_c$ ويمسح المرافق $G_t$ عكسياً من $C_{\text{cap}} - 1$ إلى $0$ لإنتاج $(\delta_q, \delta_k, \delta_u, \delta_\gamma, \delta_\beta)$ في **إطلاق نواة واحد فقط لكل طبقة**.

### 2.2 النواة #2 (كسر سقف أمدال) — مسح `Gated-EMA` للبايتات في `_CausalByteBackbone`
* **المصدر المستهدف:** `src/spring_cell/v6/hourglass.py` (المسؤولة عن `27.8%` من `where` و`27.8%` من `mul` و`27.5%` من `scalar_tensor` عبر المُرمّز والمفكّك).
* **النواتان:** `triton_gated_ema_fwd(...)` و`triton_gated_ema_bwd(...)`.
* **المتطلبات:**
  * الشبكة (`Grid`): `(B, cdiv(d_byte, BLOCK_D))` — تدمج كامل حلقة البايتات $t \in [0, T)$ للأمام والخلف (مع احترام `valid_mask` والحالة الأولية $h_0$) في **إطلاق نواة واحد** للأمام وإطلاق واحد للخلف لكلٍّ من المُرمّز والمفكّك (`4` إطلاقات/خطوة بدل `~12,000`).
  * التجميع الداخلي بدقة `tl.float32` لضمان الاستقرار العددي مع `bfloat16`.

### 2.3 النواة #3 (إغلاق الـ `20.7%` المتبقية + كفاءة `10M` بعد `Hot-Plug`)
1. **`triton_sliding_context_ema(...)`** (`src/spring_cell/v6/network.py`):
   * تدمج حلقة السياق الانزلاقي $c_m = (1 - \beta_{\text{ctx}}) c_{m-1} + \beta_{\text{ctx}} \phi_m$ عبر $m \in [0, C_{\text{cap}})$ في إطلاق نواة واحد بشبكة `(B, cdiv(d_ctx, BLOCK_D))`.
2. **`triton_surprise_patcher_fwd(...)`** (`src/spring_cell/v6/hourglass.py`):
   * تدمج حلقة البايتات $t \in [0, T)$ لكشف حدود الإنتروبيا التكيّفية (`b_mask`, `patch_idx`, `patch_len`, `closed_count`) مع احترام `patch_l_min`, `patch_l_max`, `delim_min` وحدّ `c_cap` في إطلاق نواة واحد بشبكة `(B,)` بدقة `tl.float64` لإحصاءات الإنتروبيا والعتبة.
3. **تسريع `ContinualSpringMoE` بدون مزامنة (`src/spring_cell/v6/spring_moe.py`):**
   * إزالة الهدر الخطي في إطلاقات تحديث النوابض (`triton_implicit_euler_spring_update(...)` اختياري أو دمج مصفوفي مجمّع للأوزان النشطة) مع الحفاظ الصارم على `0` مزامنة `.item()` وتشويش `0.000e+00` عند الـ `Hot-Plug`.

---

## 3. بوابة المطابقة العددية والسرعة الإلزامية على `CUDA` (`Triton Parity & Speed Gate`)

تُضاف دالة `run_triton_parity_and_speed_gate(device="cuda")` داخل `experiments/adapters.py` وتُستدعى تلقائياً في `experiments/runner.py` (بجانب `run_cuda_smoke_check`) عند توفر `CUDA` و`Triton`:
1. **مطابقة كل نواة ضد مرجع `PyTorch` (`use_triton="off"` vs `"on"`):**
   * **`float32`:** أقصى فرق مطلق `< 1e-5` (للأمام والعكس في `Gated-Delta` و`Gated-EMA` و`Sliding Context` و`Surprise Patcher`، وتطابق تام `== 0` في `b_mask` و`patch_idx`).
   * **`bfloat16`:** تشابه جيبي `> 0.9999` وأقصى فرق مطلق ضمن حدّ التكميم المتوقّع (`< 2e-2`) مع `0` `NaN/Inf`.
2. **قياس التسريع الحقيقي (`Speedup ×`):**
   * تشغيل `3` خطوات إحماء + `10` خطوات قياس على `preset_1m` (`B=16, T=256`) بـ `use_triton="off"` ثم `use_triton="on"`.
   * طباعة فورية (`flush=True`) وحفظ النتائج في `metrics.json` تحت مفتاح `"triton_gate"` (`parity_passed`, `pytorch_ms_per_step`, `triton_ms_per_step`, `speedup_x`, `triton_bytes_per_sec`).

---

## 4. الاختبارات المحلية الإلزامية (`tests/test_level6c_triton_contracts.py`)

تعمل محلياً على `Windows CPU` بدون `CUDA/Triton` (`0` تحذيرات، `< 15s`)، وتُفعّل تلقائياً اختبارات المطابقة الحيّة عند تشغيلها على `CUDA`:
1. **`test_L6C_01_config_and_auto_fallback_on_cpu`:** التحقق من خيارات `use_triton ∈ {"auto", "on", "off"}`، والسقوط الآمن لـ `"auto"` على `CPU`، ورفض `"on"` صراحةً بـ `RuntimeError` على `CPU` بلا `Triton`.
2. **`test_L6C_02_dual_ast_guard_on_triton_module`:** توسيع حارس `AST` المزدوج ليشمل `src/spring_cell/v6/triton_kernels.py` (`0` `Autograd` و`0` مزامنة حاجزة في المسار الساخن).
3. **`test_L6C_03_triton_gate_schema_and_cpu_skip`:** التحقق من سلوك `run_triton_parity_and_speed_gate` النظيف على `CPU` (يُرجع `{"ran": False, "reason": ...}` دون تعطل) وسلامة تكامله مع `runner.py --offline-smoke`.
4. **`test_L6C_04_cuda_triton_exact_parity` (`@pytest.mark.skipif(not (cuda and triton))`):** اختبار المطابقة الكامل لـ `float32` (`< 1e-5`) و`bfloat16` على `Colab L4/A100` لكل نواة من النوى الثلاث + خطوة `train_chunk` كاملة.