# 🚀 NEKO TRAINER — TAM, GÜNCEL, KESİN VE EKSİKSİZ MİMARİ (FINAL + STABLE)

✔ Birleşik plan  
✔ Tüm ek özellikler  
✔ Final Sandbox Runtime  
✔ Final CLI  
✔ Kalıcı uygulama standardı

## 📋 İçindekiler

1. [Sistemin Zorunlu Özellik Seti (Full)](#1-sistemin-zorunlu-özellik-seti-full)
2. [Sandbox Runtime – Kalıcı, Gerçek GPU İle, Tam İzole (Final Standard)](#2-sandbox-runtime--kalıcı-gerçek-gpu-ile-tam-izole-final-standard)
3. [Sandbox Teknik Detaylar (Zorunlu)](#3-sandbox-teknik-detaylar-zorunlu)
4. [Sandbox Env Kontrolü & Kurulum Doğrulama (Zorunlu)](#4-sandbox-env-kontrolü--kurulum-doğrulama-zorunlu)
5. [Self-Test & Auto-Repro (Zorunlu)](#5-self-test--auto-repro-zorunlu)
6. [Performans Otomasyonu (Zorunlu)](#6-performans-otomasyonu-zorunlu)
7. [Gerçek Kullanıcı Deneyimi (CLI Standartları)](#7-gerçek-kullanıcı-deneyimi-cli-standartları)
8. [VRAM Adaptif Eğitim – Full Pipeline (Final)](#8-vram-adaptif-eğitim--full-pipeline-final)
9. [Ticari Kalite Eğitim – Full Endüstri Seviyesi](#9-ticari-kalite-eğitim--full-endüstri-seviyesi)
10. [Gelişmiş Modüller – Tamamlanmış Versiyon](#10-gelişmiş-modüller--tamamlanmış-versiyon)
11. [Tam Klasör Yapısı – Final](#11-tam-klasör-yapısı--final)
12. [Faz Planı](#12-faz-planı)
13. [Teknik Standartlar ve Protokoller (EK-01 - EK-21)](#13-teknik-standartlar-ve-protokoller-ek-01---ek-21)

---

## 1. Sistemin Zorunlu Özellik Seti (Full)

### 1.1 🔥 Model Bağımsızlığı

#### Desteklenen Model Aileleri

- SD 1.5
- SDXL
- SD3
- SVD
- v-pred modelleri

#### Desteklenen Text Encoder'lar

- CLIP / OpenCLIP
- T5 (SDXL / SD3)
- SDXL Dual Encoders

#### Desteklenen Mimari Çeşitliliği

- Farklı UNet topolojileri
- Adapter tabanlı model soyutlama

#### İlke

- Tüm modeller `models/*_adapter.py` üzerinden soyutlanır
- `core/engine.py` model mimarisini bilmez; sadece adapter interface'ini kullanır
- Böylece engine tamamen model-agnostik çalışır

### 1.2 🔥 VRAM Adaptif Eğitim

- **microbatch** - Küçük batch boyutları ile VRAM optimizasyonu
- **gradient accumulation** - Gradient birikimi
- **automatic gradient checkpointing** - Otomatik gradient checkpointing
- **fp32 / fp16 / bf16 / fp8 otomatik geçiş** - Precision auto-switch
- **tiling (2D split)** - 2D bölme
- **IDM micro-distributed training** - İteratif dağıtılmış mikro batch
- **deferred compute scheduling** - Ertelenmiş hesaplama planlaması
- **block-wise freeze / partial unfreeze** - Blok bazlı dondurma eğitimi

### 1.3 🔥 Kararlılık

- **OOM → otomatik küçültme** - OOM anında otomatik optimizasyon
- **otomatik çözüm ara** - resolution ↓, precision ↓, microbatch ↓
- **state machine** - INIT → TRAINING → OOM_RECOVERY → DEGRADED_TRAINING
- **snapshot/restore** (isteğe bağlı) - Durum kaydetme/geri yükleme
- **crash-resistant checkpoint resume** - Çökme dayanımlı checkpoint devamı

### 1.4 🔥 Ticari Eğitim Pipeline

**Config Katmanları:**

NEKO TRAINER config sistemi dört katmanlıdır:

1. **Model Defaults**
   - Belirli model ailesine (sd15 / sdxl / sd3 / vs.) ait, kod içinde gelen varsayılan değerler
   - Değiştirilemez; sadece alt katmanlar tarafından override edilir

2. **VRAM Profile**
   - `profile_report.py` ve `qa/benchmarks.py` tarafından üretilen, donanıma özel öneri seti
   - Örnek alanlar: `base_resolution`, `max_batch_size`, `max_microbatch`, `tiling_enabled_suggestion`

3. **User Config**
   - Kullanıcının `config.yaml` veya `config.toml` içinde yazdığı değerler
   - VRAM profile ve model defaults üzerinde önceliklidir

4. **Pattern / Autotune Layer**
   - `experiments/patterns.py` ve `experiments/autotune.py` tarafından, önceki koşulara ve pattern havuzuna göre üretilen ayarlamalar
   - Sadece `config.autotune.apply = true` ise devreye girer

**Nihai merge sırası (alttan üste):** Model Defaults → VRAM Profile → User Config → Pattern/Autotune

**Diğer Özellikler:**

- **optimizer set:** adamw8bit, lion, dadapt, prodigy, EMA
- **auto-caption + augmentation + latent caching** - Otomatik veri işleme
- **webdataset desteği** - Büyük dataset'ler için
- **CLIPScore + Aesthetic predictor** - Kalite metrikleri
- **overfit_detector** - Overfitting tespiti
- **style_drift analizleri** - Stil sapma ölçümü
- **PDF/HTML rapor** - Detaylı raporlama
- **JSON loglar** - Yapılandırılmış loglama

---

## 2. Sandbox Runtime – Kalıcı, Gerçek GPU İle, Tam İzole (Final Standard)

### 2.1 Amaç

Sistemi bozmadan, çakışma olmadan, her çalıştırmada temiz bir çalışma OS'i yaratmak.

### 2.2 Sandbox'ın Tanımı

- ✔ Gerçek GPU ile çalışır
- ✔ pip paketleri izole
- ✔ config, log, modeller sandbox içinde
- ✔ ana sisteme 0 dosya eklenir
- ✔ persistent (kalıcı) + ephemeral + layered modlar
- ✔ overlay filesystem
- ✔ union FS virtual root
- ✔ genel OS'den bağımsız Python runtime

### 2.3 Sandbox Dosya Sistemi

```
sandbox_root/
  bin/          # kendi python yorumlayıcı
  lib/          # pip paketleri
  cache/        # huggingface, torch
  models/       # safetensors
  logs/
  configs/
  snapshots/
```

### 2.4 Çalışma Mantığı

- Engine yalnız sandbox içinden çalışır
- CLI komutları çalıştığında sandbox otomatik başlatılır
- `isolated_pip` → her pip işlemi sandbox'a gider
- `isolated_cache` → HF/Torch cache sandbox içinde durur
- `gpu_adapter` → CUDA_VISIBLE_DEVICES sandbox içinden map edilir

**CLI-Sandbox Entegrasyonu:**

Hangi komutların sandbox içinde çalıştığı açıkça tanımlanmıştır:

- **Sandbox içinde çalışan komutlar:** `train`, `traindry`, `resume`, `prepare-cache`
  - Bu komutlar otomatik olarak sandbox başlatır
  - Engine sandbox içinde çalışır
  
- **Sandbox dışında çalışan komutlar (host'ta):** `diagnose`, `profile`, `installdry`, `report`, `eval`
  - Env kontrolü ve sistem diagnostics için host'ta çalışır
  - Sandbox başlatılmaz
  
- **Sandbox yönetim komutları:** `sandboxmake`, `sandboxclean`
  - Sandbox lifecycle yönetimi için

### 2.5 Sandbox Modları

🔧 **PATCH-001 — Sandbox Modları (ISSUE-001)**

Sandbox modları üç tanedir:
1. **clean** - Her başlatmada sıfırdan
2. **persistent** - Paketleri saklar, hızlı başlar
3. **layered** - base layer + project layer + run layer

**"ephemeral" resmi bir mod değildir.** "ephemeral" = clean modunun açıklayıcı takma adıdır.

CLI yalnızca şu değerleri kabul eder:
```bash
--mode=clean | persistent | layered
```

---

## 3. Sandbox Teknik Detaylar (Zorunlu)

### 3.1 Overlay Mantığı

- `/usr/lib/python` — read-only
- `sandbox_root/lib` — writable
- **Path yönlendirmeleri:**
  - `PYTHONPATH=sandbox_root/lib`
  - `PIP_TARGET=sandbox_root/lib`
  - `HF_HOME=sandbox_root/cache`
  - `TORCH_HOME=sandbox_root/cache/torch`
  - `MODEL_PATH=sandbox_root/models`

**Not:** `isolated_cache.initialize()` sandbox runner başlatıldığında otomatik çağrılır.

### 3.2 isolated_pip.py

🔧 **PATCH-013 — isolated_pip Konum Notu (ISSUE-013)**

- `isolated_pip` modülü **her zaman** `runtime/isolated_pip.py` altındadır
- `env/` ile hiçbir ilişkisi yoktur
- `pip install` → sandbox/lib
- ana python etkilenmez
- torch sürümü sandbox içinde
- dependency conflict çözümü sandbox içinde tutulur

**Sandbox başlatma sırası:**

1. `overlay_fs.mount_overlay(...)`
2. `isolated_cache.init_cache(sandbox_root)`
3. `isolated_pip.init(sandbox_root)`
4. `gpu_adapter.init()`
5. `engine.start()`

`runtime/isolated_pip.py` içinde:

```python
def init(root: str) -> None:
    """
    root: sandbox_root dizini.
    Davranış:
      - root yoksa oluşturulur.
      - pip için izole bir `site-packages` alanı hazırlanır.
      - Başarılıysa sessiz çalışır, hiçbir şey döndürmez.
    Hatalar:
      - root yoluna erişilemiyorsa `IsolatedPipError` exception fırlatılır.
      - Tüm hatalar loglanır: logging kanalı 'isolated_pip'.
    """
```

**Sandbox başlatma akışı:**

`sandbox_runner.py` içinde `isolated_pip.init(sandbox_root)` çağrılır.
Exception fırlarsa sandbox başlatma fail kabul edilir ve state `ENV_ERROR` olarak işaretlenir.

**Sandbox init timeout:** 60 saniye (overlay mount + pip init işlemleri için). Timeout aşılırsa ERROR_FATAL state'ine geçilir.

### 3.3 isolated_cache.py

`isolated_cache.py` görevleri:

1. HF_HOME, TORCH_HOME, TRANSFORMERS_CACHE path'lerini `sandbox_root/cache` içine yazmak
2. cache klasörünü oluşturmak
3. tüm kütüphane download işlemlerini bu dizine yönlendirmek
4. `cache_reset()` fonksiyonu → sandbox ephemeral modunda otomatik çağrılır

**API:**

- `init_cache(root: str)` - Cache dizinini başlatır
- `get_hf_cache_dir() -> str` - HuggingFace cache dizinini döndürür
- `get_torch_cache_dir() -> str` - PyTorch cache dizinini döndürür
- `cache_reset() -> None` - Cache'i temizler

**cache_reset() Davranışı:**

`cache_reset()` sadece **clean** sandbox modunda çağrılır.
- Her clean sandbox başlatıldığında 1 kez, sandbox içindeki ilk training komutundan önce çağrılır
- **persistent** ve **layered** modlarında otomatik `cache_reset()` çağrılmaz
- Sadece CLI veya özel script'ler tarafından manuel tetiklenebilir

### 3.4 gpu_adapter.py

- Gerçek GPU telemetry → sandbox'a yönlendirilir
- NVML erişimi izole edilebilir
- GPU memory tracking sandbox içinde tutulur

**Resmi interface:**

```python
# runtime/gpu_adapter.py
from typing import Dict, Any, List, Literal
from typing_extensions import TypedDict

class DeviceProperties(TypedDict):
    """
    DeviceProperties Python tarafında TypedDict olarak tanımlanır.
    
    Zorunlu alanlar:
      - name: str              # "NVIDIA RTX 4060"
      - total_vram_mb: int     # 16384
      - compute_capability: str  # "8.6"
      - backend: Literal["cuda", "rocm", "mps", "cpu"]
    
    Ek alanlar (ör. driver_version, sm_count) opsiyoneldir ve
    total_vram_mb / backend semantiğini bozmaz.
    
    Runtime'da tüm DeviceProperties örnekleri bu TypedDict'e göre
    validate edilir; eksik zorunlu alan varsa EnvError üretilir.
    """
    name: str
    total_vram_mb: int
    compute_capability: str
    backend: Literal["cuda", "rocm", "mps", "cpu"]

def list_devices() -> List[DeviceProperties]:
    """Tüm görünür GPU'ları döndürür."""

def get_device_properties(index: int) -> DeviceProperties:
    """
    0-based index ile tek bir GPU device property'si döndürür.
    Index hatalı ise ValueError fırlatır.
    """

def set_active_device(index: int) -> None:
    """
    CUDA_VISIBLE_DEVICES veya torch.cuda.set_device üzerinden
    aktif GPU'yu değiştirir. Geçersiz index için ValueError fırlatır.
    """
```

**Not:**

Gerçek cihaz implementasyonu `runtime/gpu_adapter.py` içindedir.

GPU olmayan sistemlerde `env/mock_devices.py` sahte DeviceProperties döndürür; runtime/gpu_adapter bunları kullanarak davranabilir.

---

## 4. Sandbox Env Kontrolü & Kurulum Doğrulama (Zorunlu)

### 4.1 Dizin Yapısı

```
env/
  env_checker.py
  mock_devices.py
  installer_simulator.py
  profile_report.py
```

### 4.2 env_checker.py

- Python sürümü
- CUDA sürümü
- GPU compute capability
- xformers/triton uyumu
- system disk I/O testi
- network erişimi
- Torch CUDA build doğrulaması

### 4.3 installer_simulator.py

- pip/conda kurulumlarını gerçek kurmadan simüle eder
- disk gereksinimi simüle
- bağımlılık uyumu test edilir

### 4.4 mock_devices.py

- GPU yoksa bile eğitim loop'u test edilebilir
- VRAM simülatörü
- NVML mock

### 4.5 profile_report.py

- sistem skoru
- tavsiye edilen resolution
- tavsiye edilen batch/microbatch
- sd15/sdxl öneri skoru

**Çıktı Formatı:**

`env/profile_report.py` çıktısı JSON dosyasıdır:

**Dosya yolu:** `sandbox_root/profile/report.json`

**JSON alanları:**

```json
{
  "score": 0.85,              // 0.0 - 1.0 arası sistem skoru
  "recommended": {
    "resolution": [1024, 1024],  // [width, height]
    "batch_size": 4,
    "microbatch": 2,
    "model_family": "sdxl"    // "sd15" | "sdxl" | "sd3"
  },
  "device": {
    "name": "NVIDIA RTX 4060",
    "total_vram_mb": 16384
  }
}
```

`config/wizard.py`, bu dosyayı okuyarak VRAM Profile katmanını doldurur.

---

## 5. QA (Self-Test & Auto-Repro) (Zorunlu)

### 5.1 Dizin Yapısı

```
qa/
  self_test.py
  repro_builder.py
  benchmarks.py
```

### 5.2 self_test

**Anahtar Dosya:** `qa/self_test.py`

- Unit tests for core modules:
  - Adapter interface tests (forward, compute_loss, precision switching)
  - Scheduler interface tests (get_timestep, sample_noise)
  - ResourceManager tests (pre_step, post_step)
  - StateMachine transition tests
- Integration tests:
  - Full training loop mini test (10 steps, mock data)
  - OOM recovery simulation

**Test Edilen Hata Türleri (Detaylı Liste):**

`self_test.py` aşağıdaki hata türlerini test eder:

1. **OOM Errors:**
   - `torch.cuda.OutOfMemoryError` simulation
   - OOM recovery pipeline (microbatch, precision downgrade, tiling)
   - OOM counter overflow (3+ fail → ERROR_FATAL)

2. **NaN/Inf Errors:**
   - Loss değerinde NaN detection
   - Loss değerinde Inf detection
   - Gradient explosion (gradient norm > threshold)

3. **Distributed Init Fail:**
   - Multi-GPU init failure (NCCL init error)
   - World size mismatch
   - Rank assignment error

4. **Config Errors:**
   - YAML/TOML parse hatası
   - Missing required fields
   - Invalid value types
   - Conflicting config values

5. **Env Errors:**
   - CUDA not available (`torch.cuda.is_available() == False`)
   - Driver version mismatch
   - Compute capability too low
   - Insufficient VRAM (< minimum)

6. **Checkpoint Errors:**
   - Corrupt checkpoint file
   - Version mismatch
   - Missing state_dict keys

7. **Sandbox Errors:**
   - Overlay filesystem mount fail
   - Isolated pip init fail
   - Permission errors

**Test Komutu:**

```bash
neko self-test
neko self-test --verbose
```
  - Checkpoint save/load verification
- Mocked GPU tests:
  - mock_devices.py integration
  - CPU-only mode tests

### 5.3 repro_builder

**Anahtar Dosya:** `qa/repro_builder.py`

- Error context'inden minimal repro config üretir
- Repro package oluşturur:
  - Minimal config YAML
  - Error log excerpt
  - Environment info (GPU, CUDA, torch versions)
  - Dataset subset (ilk 10 image)
- CLI: `neko repro-build --error-log logs/error.log --output repro.zip`

### 5.4 benchmarks

**Anahtar Dosya:** `qa/benchmarks.py`

- Step time benchmarking:
  - Forward pass latency
  - Backward pass latency
  - Full step time (forward + backward + optimizer)
- VRAM usage profiling:
  - Peak VRAM per step
  - VRAM breakdown (UNet, VAE, optimizer states)
- Throughput measurement:
  - Images/second
  - Steps/second
  - Total training time estimate
- CLI: `neko benchmark --model sd15 --resolution 512 --batch-size 4`

**Girdi:**

- `problem_id: str` (problem_registry kaydı)
- `full_config: dict`
- `dataset_manifest: dict`

**Çıktı:**

- `repro_config.yaml`
- `repro_dataset.txt` (seçilmiş subset listesi)

**Çıktı dosyaları:**

- `sandbox_root/repro/<problem_id>/repro_config.yaml`
- `sandbox_root/repro/<problem_id>/repro_dataset.txt`

**Tetikleme:**

- **Otomatik:** problem_registry kritik bir hata (OOM, NaN) kaydettiğinde opsiyonel flag açıksa
- **Manuel:** `neko repro --problem <problem_id>` CLI komutuyla

### 5.4 benchmarks

- CPU/GPU latency
- VRAM hız testi
- augment pipeline hız testi

---

## 6. Performans Otomasyonu (Zorunlu)

### 6.1 Auto-profiling (Eğitim Öncesi)

- VRAM ölç
- augment throughput ölç
- model yükleme süresi ölç
- **Otomatik belirlenen optimum değerler:**
  - resolution
  - precision
  - microbatch
  - gradient accumulation
  - tiling

**Çıktı:**

`neko diagnose` output (human-readable):

```
[✓] CUDA Available (12.1)
[✓] GPU: NVIDIA RTX 4090 (24GB)
[✓] Compute Capability: 8.9
[✓] Torch: 2.1.0
[✓] Diffusers: 0.25.0
[✓] Transformers: 4.36.0
[✓] Sandbox: Ready
[✓] Overlay FS: Mounted
[✓] Isolated Pip: Active
[⚠] Driver: 535.xx (recommended: 545+)
[✓] VRAM Profile: HIGH (24GB detected)
```

**Tüm koşul:**

`neko diagnose --json` → JSON machine-readable format (EK'te tanımlı)

```bash
neko diagnose --json > diagnose_report.json
```

ile detaylı sistem raporu elde edilir ve hata çözüm ekibine iletilebilir.

**diagnose --full JSON Çıktı Şeması:**

```json
{
  "system": {
    "os": str,
    "python_version": str,
    "cuda_version": str,
    "gpu": [{"name": str, "memory_mb": int, "compute_capability": float}]
  },
  "dependencies": {
    "torch": str,
    "diffusers": str,
    "transformers": str
  },
  "sandbox": {
    "status": "ok" | "error",
    "overlay_fs": bool,
    "isolated_pip": bool
  },
  "vram_profile": {
    "recommended": "low" | "mid" | "high",
    "max_batch_size": int,
    "tiling_required": bool
  },
  "errors": [
    {"type": str, "message": str, "severity": "low" | "medium" | "high"}
  ]
}
```

**Aynı cihaz için sonraki çalıştırmalarda:**

- Eğer `--force-profile` verilmezse, eski rapor tekrar kullanılır
- Profil yeniden çalıştırılmaz

### 6.2 Continuous Profiling (Eğitim Sırasında)

Eğitim sırasında performans düşerse, pipeline otomatik olarak yeniden optimize edilir.

**Trigger Koşulları:**
- Her 50 step'te throughput ortalaması hesaplanır.
- Eğer throughput son baseline'a göre %10 veya daha fazla düşerse, profil yeniden çalışır.
- Yeni optimum ayarlar (microbatch, resolution, precision) otomatik uygulanır.

**Optimizasyon Adımları:**
- augment hafifletilir
- tiling moduna geçilir
- caching stratejisi değişir

---

## 7. Gerçek Kullanıcı Deneyimi (CLI Standartları)

### 7.1 Komut Standartları

**KOMUTLAR KISA VE ÇİZGİSİZ OLACAK.**

Tüm komutlar tire içermez, sandbox komutları da dahil (`sandboxclean`, `sandboxmake`).

- `train` - Eğitim başlat
- `resume` - Checkpoint'ten devam
- `diagnose` - Sistem tanılama
- `profile` - VRAM profili
- `traindry` - Kuru çalıştırma (test)
- `installdry` - Kurulum simülasyonu
- `patterns` - Config pattern önerileri
- `report` - Rapor üretimi
- `eval` - Sadece değerlendirme
- `prepare-cache` - Latent cache ön-hesaplama (EK-20)
- `sandboxclean` - Sandbox temizle
- `sandboxmake` - Sandbox oluştur

### 7.2 Örnek Kullanım

```bash
train myconfig.yaml
traindry myconfig.yaml
diagnose
profile
sandboxmake persistent
```

**CLI Çıkış Kodları:**

Tüm CLI komutları için:

- **exit code 0:** Başarılı çalıştırma
- **exit code 1:** Generic error (genel hata)
- **exit code 2:** Config error (config parse hatası, validation fail)
- **exit code 3:** User interrupt (Ctrl+C)
- **exit code 10:** OOM error (3x retry fail)
- **exit code 11:** NaN/Inf error (sürekli NaN/Inf loss)
- **exit code 12:** Distributed init fail (multi-GPU başlatılamadı)
- **exit code 20:** Env check fail (CUDA yok, driver uyumsuz)
- **exit code 21:** Insufficient VRAM (minimum gereksinimler karşılanmıyor)
- **exit code 30:** Sandbox init fail (sandbox başlatılamadı)
- **exit code 31:** Sandbox overlay mount fail (overlay filesystem mount hatası)
- **exit code 32:** Isolated pip init fail (pip izolasyonu başarısız)

**JSON çıktı:**

`--json` argümanı verilirse stdout'a:

```json
{
  "status": "ok",  // "ok" | "error"
  "code": 0,
  "message": "Training completed successfully"
}
```

yazılır; ayrıntılı loglar log dosyalarında kalır.

---

## 8. VRAM Adaptif Eğitim – Full Pipeline (Final)

### 8.1 Verimli Hesaplama

- **micro-batch** - Küçük batch boyutları ile VRAM optimizasyonu
- **gradient accumulation** - Gradient birikimi
- **automatic gradient checkpointing** - Otomatik gradient checkpointing
- **precision auto-switch:**
  - fp32 → bf16 → fp16 → fp8 (EK-02 ile uyumludur)
  - **NOT:** SD3 modelleri fp8 desteklemez, SD3 için downgrade chain: fp32 → bf16 → fp16 (stop)
- **deferred compute scheduling** - Ertelenmiş hesaplama planlaması
- **memory prioritization** - Bellek önceliklendirme
- **tiling (2D split)** - 2D bölme
- **patch stitching** - Yama birleştirme
- **IDM (iterative distributed microbatch)** - İteratif dağıtılmış mikro batch
- **torch.compile / cudagraphs / nvfuser entegrasyonu**
  - Graph optimizer ile otomatik hızlandırma

### 8.2 Offload ve Freeze

- **VAE CPU offload** - VAE'yi CPU'ya taşıma
- **VAE DISK offload** - VAE'yi diske taşıma
- **Block-wise freeze training** - Blok bazlı dondurma eğitimi
- **Partial UNet unfreeze planları:**
  - Epoch 1: mid+high
    → `down_blocks: []` (hepsi frozen)
      `mid_blocks: [tümü trainable]`
      `up_blocks: üst kısımlar trainable`
  - Epoch 2: mid+up
    → `down_blocks: []`
      `mid_blocks: [tümü trainable]`
      `up_blocks: [tümü trainable]`
  - Epoch 3: down+mid
    → `down_blocks: [tümü trainable]`
      `mid_blocks: [tümü trainable]`
      `up_blocks: []` (tamamen freeze)
  - Epoch 4: full
    → hiçbir block freeze edilmez (freeze_blocks boş çağrılabilir).

(Buradaki "tümü" adapter implementasyonunda block sayısına göre map edilir.)

**Epoch Bazlı Freeze Planı (Config Şeması):**

`config.yaml` içinde:

```yaml
unet_freeze_plan:
  enabled: true
  schedule:
    - epoch: 1
      trainable_blocks: ["mid", "high"]
    - epoch: 2
      trainable_blocks: ["mid", "up"]
    - epoch: 3
      trainable_blocks: ["full"]
```

`trainable_blocks` değerleri adapter tarafından tanınan sembolik isimlerdir:
`"low"`, `"mid"`, `"high"`, `"up"`, `"full"`.

`core/engine.py`, epoch başında schedule'ı okuyup `adapter.freeze_blocks(plan)` çağırır.

### 8.3 Dayanıklılık – OOM ve Çökme Dayanımı

#### OOM Recovery Pipeline (Kesin Sıra)

1. **engine → resource_manager:** OOM tespit edildi
2. **resource_manager:**
   - grad_accum ↓
   - microbatch ↓
   - resolution ↓
   - precision ↓ (fp32→bf16→fp16→fp8)
   - VAE → CPU → DISK
   - Freeze UNet blocks
3. **resource_manager → state_machine:** OOM event bildir
4. **state_machine.next()** → "OOM_RECOVERY"
5. **engine.apply_action(Action.OOM_RECOVERY)**
6. yeni step koşulur

**OOM Recovery Counter Management:**

`resource_manager.py` şu counter'ları tutar:

```python
{
    "oom_counter": int,              # Toplam OOM sayısı (tüm run boyunca)
    "consecutive_oom": int,          # Ardışık başarısız OOM sayısı
    "oom_attempts": int,             # OOM_RECOVERY state'indeki deneme sayısı (max 3)
    "clean_steps_in_recovery": int,  # OOM_RECOVERY'deki başarılı step sayısı
    "last_successful_step": int      # Son başarılı step numarası
}
```

**Counter Reset Kuralları:**

- Bir step başarıyla tamamlanırsa: `consecutive_oom = 0`, `clean_steps_in_recovery += 1`
- OOM tekrar ederse: `consecutive_oom += 1`, `oom_attempts += 1`, `clean_steps_in_recovery = 0`
- `oom_attempts >= 3` ise: `state_machine.transition("ERROR_FATAL")`
- State TRAINING veya DEGRADED_TRAINING'e geçerse: `oom_attempts = 0`, `clean_steps_in_recovery = 0`
- Epoch değiştiğinde: `consecutive_oom = 0` (oom_counter değişmez)

#### OOM Recovery Adım Büyüklükleri

Recovery sırası:

1. **grad_accum azaltma**
   - Mevcut değer `g`
   - Yeni değer: `max(1, floor(g / 2))`

2. **microbatch azaltma**
   - Mevcut microbatch = `m`
   - Yeni değer: `max(1, floor(m / 2))`

3. **Çözünürlük düşürme**
   - resolution = `(w, h)`
   - Yeni değer: `(floor(w * 0.75), floor(h * 0.75))`

4. **Precision düşürme**
   - Zincir: fp32 → bf16 → fp16 → fp8
   - Her OOM'da sıradaki precision'a geçilir

**CRITICAL RULE - Fallback Chain Tükendiğinde:**

Eğer OOM recovery sırasında fallback chain tamamen tükendiyse (grad_acc=1, microbatch=1, res minimum, precision=fp8), bir sonraki OOM'da:

- `resource_manager.check_fallback_exhausted()` → True döner
- `state_machine.transition("ERROR_FATAL")` direkt çağrılır
- 3 deneme kuralı atlanır

Tüm bu değişiklikler `resource_manager` üzerinden tek noktadan uygulanır ve `engine_status` içinde loglanır.

#### Ek Özellikler

- **checkpoint resume** - Her N adımda güvenli save
- **crash-resistant training** - En son başarılı state'ten devam

### 8.4 Telemetrik VRAM İzleme

- **VRAM telemetry stream** - Anlık ölçüm
- **Peak / avg VRAM kayıt sistemi** - Tepe ve ortalama VRAM kaydı
- **VRAM profiline göre otomatik config üretimi** - Otomatik yapılandırma
- **Thermal-aware mod** - GPU ısısına göre hafifletilmiş ayar (opsiyonel)

**utils/vram_probe.py:**

`utils/vram_probe.py` şu fonksiyonları sağlar:

- `get_current_vram_mb() -> int`       # anlık kullanılan VRAM
- `get_peak_vram_mb() -> int`          # process bazlı peak VRAM
- `reset_peak_vram() -> None`          # peak ölçümü sıfırlar

`resource_manager.post_step()` ve `adapter.adapter_report()`, VRAM ölçümleri için bu yardımcı fonksiyonları kullanır.

**vram_probe.py Hata Davranışı:**

`get_current_vram_mb()` ve `get_peak_vram_mb()`:
- GPU erişimi başarısız olursa exception fırlatmaz
- Bunun yerine:
  - `None` döndürür
  - `logging.warning("VRAM probe failed: <sebep>")` yazar

`resource_manager`, `None` değeri aldığında:
- VRAM bazlı karar vermeyi devre dışı bırakır
- Sadece config tabanlı varsayılanlara döner

### 8.5 Kararlılık Yönetimi

- **spike detect** - Ani loss/grad sıçramaları tespiti
- **auto-retry** - Otomatik yeniden deneme
- **fallback state (DEGRADED_TRAINING)** - Yedek durum
- **loss trend analizine göre:**
  - LR micro ayarı
  - scheduler ayarı
  - gerekirse EMA ağırlıklarına dönüş

---

## 9. Ticari Kalite Eğitim – Full Endüstri Seviyesi

### 9.1 Konfigürasyon Sistemi (Root Control Mimarisi)

**Config Sistemi — DÖRT Katmanlı, Son Katman Opsiyonel (Kesin Final)**

NEKO Trainer Config Merge Architecture = 4 Katman

1. **Model Defaults Layer**
   - `/config/defaults/sd15.yaml`
   - `/config/defaults/sdxl.yaml`
   - `/config/defaults/sd3.yaml`
   - Tüm modeller için değişmez minimal konfigürasyon.

2. **VRAM Profile Layer**
   - `/config/profiles/low_vram.yaml`
   - `/config/profiles/mid_vram.yaml`
   - `/config/profiles/high_vram.yaml`
   - Donanıma uygun otomatik kapasite ayarları.

3. **User Config Layer**
   - `/config/user_configs/<user>.yaml`
   - Kullanıcı overrides. Varsayılan olarak **her şeyi ezebilir.**

4. **Pattern / Autotune Layer (OPSİYONEL)**
   - `/experiments/patterns.py`
   - `/experiments/autotune.py`
   - **MODE A: Suggestion** → Yalnızca rapora yazar, override ETMEZ.
   - **MODE B: Override** → User Config üzerini otomatik düzenler.
   - **MODE C: Mixed** → Sadece belirli alanları override eder.

**Kesin kural:**
- Eğer `config.autotune.mode = "override"` → 4. katman en yüksek öncelikli olur.
- Eğer `config.autotune.mode = "suggest"` → override yapılmaz, rapor üretilir.

#### Desteklenen Formatlar

- YAML (varsayılan)
- TOML (isteğe bağlı, config_loader tarafından otomatik algılama ile kullanılır)
  - `.toml` ve `.yaml` aynı directory'de bulunabilir.
  - Config loader aynı klasörde `.yaml` ve `.toml` gördüğünde önce `config.yaml` yükler. Eğer yoksa `config.toml` yükler.
  - TOML dosyaları YAML ile aynı schema'ya parse edilir.
  - TOML içinde tüm top-level anahtarlar YAML ile aynı olmak zorundadır.
  - File extension → otomatik loader seçimi: `.toml` => tomllib, `.yaml|.yml` => PyYAML
  - **TOML sadece User Config layer'ında desteklenir. Defaults ve VRAM profil dosyaları her zaman YAML formatındadır ve TOML ile yazılamaz.**

#### Akış:

- `defaults/sd15.yaml | sdxl.yaml | sd3.yaml` → temel model config
- `profiles/low_vram.yaml | mid_vram.yaml | high_vram.yaml` → VRAM'a göre override
- `user_configs/*.yaml` → son kullanıcı düzenlemeleri
- `patterns.py` + `autotune.py` → opsiyonel pattern önerileri

Hepsi `base_schema.py` ile valide edilir.

Son config hash'i → `experiments/registry.py` içinde run ile beraber kaydedilir.

### 9.2 Optimize Edilebilir Pipeline

#### Optimizer'lar (modüler)

- adamw8bit
- lion
- dadapt
- prodigy
- EMA (moving average ağırlıkları)

**EMA Behavior Rules:**
- EMA her optimizer step'ten SONRA update edilir.
- Eğer optimizer değişirse EMA state RESET edilmez.
- EMA decay varsayılan: 0.9999
- Mixed optimizers → "current active optimizer" belirleyici olur.

#### Scheduler (modüler)

- cosine / cosine with restarts
- linear
- step
- warmup + decay kombinasyonları

**Not:** Scheduler = Eğitim içi zaman türevli noise trajectory yönetimi (UNet). Sampler = İnference sırasında görüntü üretimi için adım hesaplayıcı. Eğitim boyunca SAMPLER asla kullanılmaz. İnference boyunca SCHEDULER asla kullanılmaz.

**Scheduler vs Sampler Kullanımı:**

**Scheduler:**
- Sadece eğitim döngüsünde kullanılır
- `core/engine.py` içinde yer alır

**Sampler:**
- Inference ve eval modunda kullanılır
- `evaluation/` ve `utils/sampler.py` içinde yer alır

**Eval akışı:**

Training sonrası eval çalışırken:
- UNet + VAE + text encoder eğitim parametreleri kullanılır
- Noise örnekleme ve adım ilerlemesi `utils/sampler.py` üzerinden yapılır
- Training scheduler kullanılmaz

### 9.3 LoRA / LyCORIS Sistemi

#### `lora/injector.py`

- hedef modülleri otomatik tespit eder (CrossAttention, Linear, Conv vb.)
- scale / rank / dynamic rank yönetimi

#### LyCORIS

- LoCon
- LoHa
- DynaLoRA:
  - eğitim sırasında rank adaptasyonu

**LoRA + EMA Kullanım Sırası:**

**CRITICAL RULE:** LoRA merge her zaman EMA swap'ten **SONRA** yapılmalıdır.

```python
# Doğru sıra:
1. adapter.swap_to_ema()        # EMA weights'i model'e yükle
2. lora_injector.merge()        # LoRA'yı merge et
3. adapter.save_checkpoint()    # Merge edilmiş state'i kaydet
4. lora_injector.unmerge()      # Merge'i geri al (devam edeceğimiz için)
5. adapter.swap_from_ema()      # Normal weights'e geri dön
```

**Not:** Eğer sadece inference için checkpoint kaydediyorsanız adım 4-5 atlanabilir.

**Resume Sırasında LoRA State Loading:**

Checkpoint'ten resume yaparken:

1. `adapter.load_checkpoint(path)` çağrılır
2. Checkpoint içinde LoRA state varsa (`lora_state` dict), otomatik olarak restore edilir
3. LoRA state, adapter state dict'inin bir parçası olarak `adapter.pt` içinde saklanır:
   ```python
   checkpoint = {
       "unet_state": {...},
       "text_encoder_state": {...},
       "lora_state": {...},  # LoRA parametreleri burada
       ...
   }
   ```
4. Resume sonrası LoRA weights doğrudan model'e inject edilmiş halde gelir
5. `lora_injector.inject()` tekrar çağrılmasına gerek yoktur

**LoRA Injector Kuralları:**

**Varsayılan hedef modüller:**
- CrossAttention
- Linear
- Conv2d

**Tespit kuralı:**

Tüm modüller dolaşılır; isim pattern'lerine göre filtre:
- `attn`, `to_q`, `to_k`, `to_v`, `to_out`, `proj`, `ff`, `mlp` içeren isimler önceliklidir

**Config override:**

```yaml
lora:
  include_patterns: ["*.attn*", "*.ff*"]
  exclude_patterns: ["*.time_embed*"]
```

- `include_patterns` belirtilirse, sadece bu pattern'lere uyan modüller hedef alınır
- `exclude_patterns` her zaman son filtre olarak uygulanır

### 9.4 Data Pipeline

```python
class DataPipeline:
    def __init__(self, config: Dict[str, Any], device: torch.device):
        """
        Args:
            config: Pipeline config (dataset, augmentation, latent_cache, vb.)
            device: Target device
        """
        
    def build_dataloader(self, batch_size: int) -> torch.utils.data.DataLoader:
        """
        DataLoader oluşturur ve döndürür.
        
        Args:
            batch_size: Batch size
            
        Returns:
            torch.utils.data.DataLoader configured with:
            - dataset: LatentCachedDataset or ImageDataset
            - sampler: BucketedSampler (smart_bucket integration)
            - collate_fn: aspect_ratio_collate (handles variable resolutions)
            - num_workers: config.data.num_workers
            - pin_memory: True (if CUDA available)
        """

#### `data/latent_cache.py`

Latent caching sistemi, VAE encode işlemlerini önceden yapıp disk'e kaydeder, training loop'unda tekrar encode işlemi yapmayı engeller.

**Dosya Konumu:** `neko_trainer/data/latent_cache.py`

**Zorunlu Interface:**

```python
class LatentCachedDataset(torch.utils.data.Dataset):
    def __init__(self, cache_dir: str, manifest_path: str, device: torch.device):
        """
        Args:
            cache_dir: Cached latent NPZ dosyalarının dizini
            manifest_path: Image-caption manifest JSON yolu
            device: Target device
        """
        
    def __len__(self) -> int:
        """Dataset boyutu."""
        
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Cached latent'i yükler.
        
        Returns:
            {
                "latents": torch.Tensor,  # [C, H, W]
                "caption": str,
                "metadata": Dict[str, Any]  # resolution, aspect_ratio vs.
            }
        """
        
    def get_cache_path(self, idx: int) -> str:
        """Index için cache dosya yolunu döndürür."""
```

**NPZ Cache Format:**

```python
# Her image için ayrı NPZ dosyası: {cache_dir}/{image_hash}.npz
{
    "latents": np.ndarray,      # [C, H, W], dtype=float16 veya float32
    "caption": str,
    "resolution": [int, int],   # [width, height]
    "vae_scale_factor": float   # VAE downsampling factor (genelde 8)
}
```

**Cache Generation:**

CLI komutu: `neko prepare-cache config.yaml`

- Dataset'teki tüm imgeleri VAE encode eder
- NPZ formatında cache_dir'e kaydeder
- Manifest dosyasını günceller

**Role:** `data/latent_cache.py` sadece latent caching dataset implementation'ını içerir. VAE encode/decode logic'i adapter içindedir.

#### `data/augmentation.py`

- blur, jitter, flip, contrast, crop
- base augmentler (CPU)

**Augmentation Order (Kesin Sabit):**

1. Load image
2. Pre-resize (bucket)
3. Color jitter
4. Flip / Rotate
5. Random crop
6. Normalize
7. ToTensor
8. GPU-augment (opsiyonel)

Eğer augmentation disable edilirse → sadece (1 + bucket + normalize).

**Augmentation vs Bucket:**

**Bucket (smart_bucket / pre-resize):**
- Augmentation'dan bağımsızdır
- `augmentation.enabled = false` olsa bile bucket her zaman aktiftir

**augmentation.enabled = false iken pipeline:**
1. Dosya okuma
2. Bucket / pre-resize
3. Normalize
4. Tensor'a çevirme

Renk / geometri augmentation adımları uygulanmaz.

#### `data/gpu_augment.py`

- GPU tabanlı augment (Kornia / custom CUDA ops)

#### `data/smart_bucket.py`

- dataset'i analiz edip aspect ratio cluster'larına ayırır
- her batch'e uygun resolution bucket verir

#### `data/auto_caption.py`

- WD14 / BLIP / NED pipeline entegrasyonu
- otomatik caption üretimi ve kaydı

**VAE encode/decode Çağrı Kuralı:**

- Eğer `config.data.latent_cache.enabled = true`:
  - VAE encode sadece cache generation aşamasında çağrılır (CLI: `neko prepare-cache`)
  - Eğitim loop'u cache'ten okur, `adapter.encode_vae()` çağrılmaz
- Eğer `config.data.latent_cache.enabled = false`:
  - Her batch için `adapter.encode_vae(images)` runtime'da çağrılır
  - VAE decode hiçbir zaman eğitim loop'unda çağrılmaz (sadece evaluation/visualization için)

**Not:** `data/latent_cache.py` dosyası yukarıda Bölüm 9.2'de detaylı açıklanmıştır. Tekrar eden liste gerekmez.

### 9.5 Evaluation Sistemi

**Evaluation Timing:**

Evaluation modülleri iki şekilde çalıştırılabilir:

1. **Training içinde (otomatik):**
   - `engine.on_epoch_end()` içinde çağrılır
   - `config.evaluation.enabled = true` ise aktif
   - Her epoch sonunda otomatik metrik hesaplaması
   
2. **Manuel çalıştırma:**
   - `neko eval <checkpoint_path>` CLI komutu ile
   - Training dışında bağımsız evaluation
   - Custom validation dataset'i ile test

#### `evaluation/clip_score.py`

```python
class CLIPScoreEvaluator:
    def __init__(self, model_name: str = "openai/clip-vit-large-patch14"):
        """
        Args:
            model_name: CLIP model identifier
        """
        
    def compute(self, images: List[PIL.Image], captions: List[str]) -> Dict[str, float]:
        """
        CLIP score hesaplar.
        
        Args:
            images: Generated images
            captions: Corresponding captions
            
        Returns:
            {
                "clip_score_mean": float,
                "clip_score_std": float,
                "per_image_scores": List[float]
            }
        """
```

#### `evaluation/aesthetic_predictor.py`

```python
class AestheticPredictor:
    def __init__(self, model_path: str):
        """
        Args:
            model_path: Aesthetic model checkpoint path
        """
        
    def predict(self, images: List[PIL.Image]) -> Dict[str, float]:
        """
        Aesthetic score tahmin eder.
        
        Args:
            images: PIL images
            
        Returns:
            {
                "aesthetic_score_mean": float,
                "aesthetic_score_std": float,
                "per_image_scores": List[float]
            }
        """
```

#### `evaluation/metrics.py`

Tüm evaluation modüllerini birleştiren facade/interface sınıfı.

**Amaç:**
- CLIPScore, FID, LPIPS, Aesthetic Predictor, Overfit Detector, Style Drift modüllerini tek bir interface altında toplar
- Engine'in evaluation modüllerini tek bir çağrı ile kullanmasını sağlar
- Config'e göre hangi metriklerin hesaplanacağını yönetir

```python
def compute_all(images: List[torch.Tensor], prompts: List[str], adapter: BaseAdapter, config: Dict[str, Any]) -> Dict[str, float]:
    """
    Tüm evaluation metriklerini hesaplar.
    
    Args:
        images: [N, C, H, W] generated images (torch.Tensor, 0-1 range)
        prompts: [N] text prompts
        adapter: Model adapter (for generating samples if needed)
        config: Evaluation config
        
    Returns:
        {
            "clip_score": float,
            "aesthetic_score": float,
            "fid_score": float,
            "lpips_score": float,
            "style_drift": float,
            "overfitting_detected": bool
        }
        
    Behavior:
        - config.evaluation.metrics listesine göre aktif metrikleri hesaplar
        - Örn: config.evaluation.metrics = ["clip", "fid"] → sadece CLIP ve FID hesaplanır
    """
```
                "aesthetic_score_std": float,
                "per_image_scores": List[float]
            }
        """
```

#### `evaluation/overfit_detector.py`

```python
class OverfitDetector:
    def __init__(self, window_size: int = 100):
        """
        Args:
            window_size: Loss history window size
        """
        
    def check(self, train_loss: List[float], val_loss: List[float]) -> Dict[str, Any]:
        """
        Overfit kontrolü yapar.
        
        Args:
            train_loss: Training loss history
            val_loss: Validation loss history
            
        Returns:
            {
                "is_overfitting": bool,
                "confidence": float,
                "train_val_gap": float
            }
        """
```

#### `evaluation/style_drift.py`

```python
class StyleDriftAnalyzer:
    def __init__(self, reference_images: List[PIL.Image]):
        """
        Args:
            reference_images: Reference style images
        """
        
    def analyze(self, current_images: List[PIL.Image]) -> Dict[str, float]:
        """
        Style drift analizi.
        
        Args:
            current_images: Current generated images
            
        Returns:
            {
                "drift_score": float,
                "similarity_to_reference": float
            }
        """
```

#### `lora/injector.py`

LoRA katmanlarını modele enjekte eder, dynamic rank ayarı destekler.

**Zorunlu API:**

```python
class LoRAInjector:
    def __init__(self, model: nn.Module, config: Dict[str, Any]):
        """
        Args:
            model: Target model (UNet/Text Encoder)
            config: LoRA config
        """
        
    def inject(self, target_modules: List[str], rank: int = 4, alpha: float = 1.0) -> None:
        """
        LoRA katmanlarını enjekte eder.
        
        Args:
            target_modules: ["to_q", "to_k", "to_v", "to_out.0"] gibi modül isimleri
            rank: LoRA rank (default: 4)
            alpha: LoRA alpha (default: 1.0)
        """
        
    def merge(self) -> None:
        """LoRA ağırlıklarını base model'e merge eder."""
        
    def unmerge(self) -> None:
        """Merge'i geri alır."""
        
    def get_lora_parameters(self) -> Iterator[nn.Parameter]:
        """Sadece LoRA parametrelerini döndürür."""
        
    def save_lora(self, path: str) -> None:
        """LoRA ağırlıklarını SafeTensors formatında kaydeder."""
        
    def load_lora(self, path: str) -> None:
        """LoRA ağırlıklarını yükler."""
```

**style_drift.py Prompt Seti:**

Stil drift analizi için prompt seti:

**Dosya:** `evaluation/style_prompts.yaml`

**Yapı:**

```yaml
prompts:
  - "a girl in a forest"
  - "city skyline at night"
```

Kullanıcı isterse kendi prompt setini CLI ile belirtebilir:

```bash
neko style-drift --prompts-file custom_prompts.yaml
```

### 9.6 Loglama + Raporlama

#### `logging/logger.py`

```python
class TrainingLogger:
    def __init__(self, run_id: str, log_dir: str):
        """
        Args:
            run_id: Unique run identifier
            log_dir: Log directory path
        """
        
    def log_metrics(self, step: int, metrics: Dict[str, float]):
        """Metrikleri loglar."""
        
    def log_event(self, event_type: str, data: Dict[str, Any]):
        """Event loglar."""
        
    def flush(self):
        """Buffer'ı flush eder."""
```

#### `logging/tb_logger.py`

- TensorBoard uyumlu log

#### `experiments/registry.py`

Başarılı run'ları kaydeder ve benzer config'ler için öneride bulunur.

```python
class ExperimentRegistry:
    def __init__(self, storage_path: str):
        """
        Args:
            storage_path: Registry JSON dosya yolu
        """
        
    def register_run(self, run_id: str, config: Dict, metrics: Dict) -> None:
        """
        Run'ı kaydet.
        
        Args:
            run_id: Unique run identifier
            config: Training config
            metrics: Final metrics (loss, clip_score, etc.)
        """
        
    def find_similar(self, config: Dict[str, Any], filters: Optional[Dict[str, Any]] = None, limit: int = 5) -> List[str]:
        """
        Benzer başarılı run'ları bulur.
        
        Args:
            config: Query config
            filters: Opsiyonel filtreler:
                - "model_type": "sd15" | "sdxl" | "sd3"
                - "min_score": float (minimum success score)
                - "dataset_similar": bool (dataset similarity check)
            limit: Maksimum sonuç sayısı
            
        Returns:
            run_id listesi (benzerlik skoruna göre sıralı)
            
        Matching logic:
        - model_type exact match
        - Dataset size ±20% similarity
        - Resolution exact or closest
        - Loss pattern similarity (cosine distance)
        """

#### `logging/json_logger.py`

JSON formatında structured logging sağlar, özellikle WebUI/API backend'i için kullanılır.

**Amaç:**
- Her step'te structured JSON log yazmak (ELK, Loki, Grafana uyumlu)
- WebUI'nin real-time monitoring yapabilmesi için JSON stream
- Otomasyonda parse edilebilir log formatı

**Örnek çıktı:**
```json
{"run_id": "uuid", "step": 100, "loss": 0.123, "lr": 1e-5, "vram_mb": 8192, "timestamp": "..."}
```

#### `logging/problem_registry.py`

Kritik hataları kaydeder ve auto-repro için kullanılır.

**Lifecycle:**

- **OOM Error:** `resource_manager.trigger_oom_recovery()` içinde `problem_registry.log("OOM", context)` çağrılır
- **NaN/Inf Loss:** `stability_manager.detect_instability()` içinde `problem_registry.log("NaN", context)` çağrılır
- **Config Error:** CLI parsing aşamasında `problem_registry.log("config_error", context)` çağrılır

**Kayıt Format:**

EK-09'da JSON schema tanımlı. Her entry:

```json
{
  "problem_id": "uuid",
  "error_type": "OOM" | "NaN" | "config_error" | "distributed_fail",
  "timestamp": "2025-11-19T10:30:00Z",
  "context": {
    "step": 150,
    "config_snapshot": {...},
    "stack_trace": "..."
  }
}
```

#### `logging/run_summary.py`

```python
class RunSummary:
    def __init__(self, run_id: str):
        """
        Args:
            run_id: Run identifier
        """
        
    def generate(self, metrics_history: List[Dict], config: Dict) -> Dict[str, Any]:
        """
        Run summary üretir.
        
        Returns:
            {
                "run_id": str,
                "duration_seconds": float,
                "final_loss": float,
                "best_loss": float,
                "oom_count": int,
                "state_transitions": List[str],
                "config": Dict
            }
        """
        
    def save_json(self, path: str):
        """JSON olarak kaydeder."""
```

#### `logging/report_generator.py`

```python
class ReportGenerator:
    def __init__(self, run_id: str):
        """
        Args:
            run_id: Run identifier
        """
        
    def generate_html(self, output_path: str):
        """HTML rapor üretir."""
        
    def generate_pdf(self, output_path: str):
        """PDF rapor üretir."""
```

> **Not:** CLI komutları için Bölüm 7'ye bakın.

---

## 10. Gelişmiş Modüller – Tamamlanmış Versiyon

### 10.1 Experiments & Pattern System

#### Dizin

```
experiments/
  registry.py
  patterns.py
  autotune.py
```

#### `registry.py`

```python
class ExperimentRegistry:
    def __init__(self, registry_path: str):
        """
        Args:
            registry_path: Registry database path (JSON file path)
        """
...
    def get_best_run(self, metric: str = "loss") -> Optional[Dict[str, Any]]:
        """
        En iyi run'ı döndürür.
        
        Args:
            metric: Comparison metric
            
        Returns:
            Best run dict veya None
        """
```

**Registry Database Format:**

`ExperimentRegistry` veriyi **JSON formatında** saklar. SQLite kullanılmaz.

- **Format:** JSON file (`registry.json`)
- **Konum:** `sandbox_root/experiments/registry.json`
- **Yapı:** Aşağıdaki şemaya uygun JSON dictionary

**Registry Format (JSON):**

```json
{
    "runs": [
        {
            "run_id": "run_20241119_001",
            "timestamp": "2024-11-19T10:30:00Z",
            "config": {
                "model_type": "sdxl",
                "resolution": [1024, 1024],
                "batch_size": 4
            },
            "metadata": {
                "dataset_size": 5000,
                "gpu": "NVIDIA RTX 4090",
                "vram_gb": 24
            },
            "metrics": {
                "final_loss": 0.085,
                "best_loss": 0.082,
                "training_time_hours": 3.5,
                "oom_count": 0
            },
            "status": "completed",
            "checkpoint_path": "/path/to/checkpoint"
        }
    ]
}
```

**Read/Write Davranışı:**

- `register_run()` → JSON dosyasını okur, yeni entry ekler, geri yazar
- `query_runs()` → JSON dosyasını okur, filtreleri uygular, sonuçları döner
- **Thread safety:** JSON okuma/yazma işlemleri file lock ile korunur (fcntl/Windows equivalent)

#### `patterns.py`

- başarılı run'lardan "pattern" çıkarır
- VRAM profili + model tipi + dataset tipi bazlı tipik config setleri

#### `autotune.py`

- kullanıcı config'ine bakıp en yakın 3 pattern'i önerir
- VRAM yöneticisiyle entegre:
  - "Önce şunu dene, OOM olursa bunu uygula"

### 10.2 Config Sistemi — Dört Katman (4) — Son Katman Opsiyonel

**NEKO Trainer'ın tüm config merge pipeline'ı 4 katmandan oluşur. Bu yapı değiştirilemez.**

1. **Model Defaults**
2. **VRAM Profil**
3. **User Config (Kullanıcı Ayarı)**
4. **Pattern/Autotune Layer (Opsiyonel)**

**4 Katmanlı Config Tutarlılığı:**

Config sistemi daima 4 kavramsal katmandan oluşur:

1) Model Defaults
2) VRAM Profile
3) User Config
4) Pattern/Autotune (opsiyonel)

Her yerde "Dört Katman" ifadesi bu yapıyı kasteder; 4. katman aktif olmasa bile kavramsal olarak sıra değişmez.

#### Dizin

```
config/
  base_schema.py
  base_config.py
  defaults/
    sd15.yaml
    sdxl.yaml
    sd3.yaml
  profiles/
    low_vram.yaml
    mid_vram.yaml
    high_vram.yaml
  user_configs/
    example.yaml
  wizard.py
```

#### `base_schema.py`

- tip güvenli şema (Pydantic / dataclass)

#### `wizard.py`

- VRAM ölç → profil seç
- model tipi + dataset tipi sor
- pattern engine ile birlikte öneri config üret

### 10.3 Plugin Sistemi – Lifecycle Hooks

#### Dizin

```
plugins/
  registry.py
  hooks.py
  examples/
    sample_plugin.py
```

#### Hook'lar

- `on_config_loaded(config)` - Config yüklendikten sonra
- `on_dataset_ready(dataset)` - Dataset hazırlandıktan sonra
- `on_before_train_start(config)` - Training loop başlamadan önce (setup aşaması için)
- `on_step_start(state)` - Her step başında
- `on_step_end(state)` - Her step sonunda
- `on_epoch_end(metrics)` - Her epoch sonunda
- `on_oom_event(context)` - OOM tespit edildiğinde
- `on_training_end(report)` - Training tamamlandığında

LoRA injector dahil tüm özel davranışlar plugin olarak da yazılabilir.

**Plugin Hook Sırası ve Hata Yönetimi:**

Bir hook'u implement eden birden fazla plugin varsa:

**Çalışma sırası:**
1. Resmi / core plugin'ler
2. Üçüncü parti plugin'ler
3. Kullanıcı plugin'leri

Aynı sınıf içindeki plugin'ler alfabetik sıraya göre (plugin adı) çağrılır.

**Hata yönetimi:**

Bir plugin hook içinde exception atarsa:
- Exception loglanır (`logging.error`, plugin adı ile)
- **Varsayılan davranış:** Diğer plugin hook'ları çağrılmaya devam eder
- Sadece `fatal=True` ile işaretlenmiş core hook'larda training abort edilir

### 10.4 Distributed Training Sistemi

#### Dizin

```
distributed/
  launcher.py
  strategies.py
  config_adapter.py
  fsdp_auto_wrap.py
  zero_auto_config.py
```

#### `distributed/launcher.py`

Multi-GPU training başlatma modülü.

**Multi-Node Support:**

- Single-node multi-GPU için DDP/FSDP doğrudan desteklenir.
- Multi-node setup için torchrun veya SLURM entegrasyonu **opsiyonel**dir.
- Kullanıcı multi-node ortamda çalıştırmak isterse `torchrun` veya SLURM job script kullanmalıdır.

**Zorunlu Interface:**

```python
def launch_distributed(
    config: Dict[str, Any],
    num_gpus: int,
    master_addr: str = "localhost",
    master_port: int = 29500
) -> subprocess.Popen:
    """
    Distributed training başlatır.
    
    Args:
        config: Training config
        num_gpus: GPU sayısı
        master_addr: Master node adresi
        master_port: Master node portu
        
    Returns:
        subprocess.Popen: Training process
        
    Implementation:
    - torchrun kullanılır: `torchrun --nproc_per_node={num_gpus} ...`
    - Her GPU için ayrı process spawn edilir
    - MASTER_ADDR, MASTER_PORT, WORLD_SIZE, RANK env variables set edilir
    """
```

**CLI Integration:**

`neko train config.yaml --num-gpus 2` → `launcher.launch_distributed(config, num_gpus=2)`

#### `core/parallel_pipeline.py`

Model bölümlerini pipeline parallelism ile böler.

```python
class ParallelPipeline:
    def __init__(self, model: nn.Module, num_stages: int, devices: List[torch.device]):
        """
        Args:
            model: Model to split
            num_stages: Pipeline stage sayısı
            devices: Her stage için device
        """
        
    def split_model(self) -> List[nn.Module]:
        """
        Model'i stage'lere böler.
        
        Stage order:
        1. Text Encoder
        2. UNet input blocks
        3. UNet middle blocks
        4. UNet output blocks
        
        Returns:
            [stage1_module, stage2_module, ...]
        """
```

- UNet bloklarını akıllı şekilde wrap eder

#### `zero_auto_config.py`

- VRAM'a göre uygun ZeRO config üretir

### 10.5 Hata Yönetimi + State Machine

#### Dizin

```
core/
  state_machine.py
```

#### Durumlar

- INIT
- WARMUP
- TRAINING
- OOM_RECOVERY
- DEGRADED_TRAINING
- ERROR_FATAL

#### Geçişler

- OOM → OOM_RECOVERY
- recovery başarısız (3 kez) → ERROR_FATAL
- recovery başarılı → DEGRADED_TRAINING veya TRAINING

`stability_manager.py` ve `resource_manager.py` bu state machine ile konuşur.

### 10.6 Engine Performans Katmanı

#### Ek Core Dosyaları

```
core/
  parallel_pipeline.py   # pipeline parallelism
  async_prefetcher.py    # async dataloader
  graph_optimizer.py     # torch.compile, cudagraphs, nvfuser
```

#### `parallel_pipeline.py`

Pipeline parallelism: Encoder / UNet / VAE aşamalarını pipeline eder

**Zorunlu Interface:**

```python
class ParallelPipeline:
    def __init__(self, adapter, config: Dict[str, Any]):
        """
        Config:
        - pipeline_stages: List[str] = ["encoder", "unet", "vae"]
        - pipeline_enabled: bool = False
        """
        
    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Batch'i pipeline stage'lerinden geçirir.
        Returns: {"model_pred": Tensor, ...}
        """
        
    def is_enabled(self) -> bool:
        """Pipeline aktif mi?"""
```

#### `async_prefetcher.py`

Async dataloader: sonraki batch'i önceden hazırlar

**Zorunlu Interface:**

```python
class AsyncPrefetcher:
    def __init__(self, dataloader, device: torch.device, config: Dict[str, Any]):
        """
        Config:
        - prefetch_batches: int = 2
        - prefetch_enabled: bool = True
        """
        
    def __iter__(self):
        """Iterator döndürür, arka planda prefetch yapar."""
        
    def prefetch_next(self) -> None:
        """Bir sonraki batch'i arka planda CUDA'ya aktarır."""
        
    def stop(self) -> None:
        """Prefetch thread'ini durdurur."""
```

#### `graph_optimizer.py`

Torch.compile / CUDA graphs / NVFuser optimizasyonları

**Zorunlu Interface:**

```python
class GraphOptimizer:
    def __init__(self, config: Dict[str, Any]):
        """
        Config:
        - graph_optimization.enabled: bool
        - graph_optimization.backend: "inductor" | "cudagraphs"
        """
        
    def apply(self, model: torch.nn.Module, model_type: str) -> torch.nn.Module:
        """
        Model'i optimize eder (torch.compile vs).
        
        Args:
            model: optimize edilecek model
            model_type: "sd15" | "sdxl" | "sd3"
            
        Returns:
            Optimize edilmiş model
        """
        
    def is_enabled(self) -> bool:
        """Optimization aktif mi?"""
```

**graph_optimizer.py Kuralları:**

`torch.compile` sadece şu durumda otomatik aktif edilir:
- Backend: cuda
- Model: sd15 veya sdxl
- Config: `graph_optimization.enabled = true`

**SD3 için default:**
- `graph_optimization.enabled = false`
- Kullanıcı override edebilir ama "experimental" olarak işaretlenir

**🔧 PATCH-V3.008 — SD3 "experimental" İşaretleme Standardı:**

`graph_optimizer.apply()` çalıştığında:
```python
eğer model.type == "sd3":
    log.warn({"graph_opt": "experimental"})
    engine_status.flags["graph_opt_experimental"] = true
```

Ayrıca `config.base_schema`'ya alan eklenir:
```yaml
model:
  experimental_flags: Dict[str, bool]
```

### 10.7 Dataloader Performans Katmanı

#### Ek Data Dosyaları

```
data/
  smart_bucket.py
  gpu_augment.py
```

**Supported Augmentation Types:**

- `flip` - Horizontal flip
- `rotate` - Random rotation (±15 degrees)
- `color_jitter` - Color jittering (brightness, contrast, saturation, hue)
- `brightness` - Brightness adjustment (±20%)
- `contrast` - Contrast adjustment (±20%)
- `saturation` - Saturation adjustment (±20%)
- `gaussian_blur` - Gaussian blur (kernel size 3-7)
- `random_crop` - Random crop with resize

**Config Example:**

```yaml
data:
  augmentation:
    enabled: true
    ops: ["flip", "rotate", "color_jitter", "brightness"]
    prob: 0.5
```

```python
class SmartBucket:
    def __init__(self, config: Dict[str, Any]):
        """
        Config:
        - bucket_resolutions: List[Tuple[int, int]]
        - aspect_ratio_tolerance: float = 0.05
        - cluster_method: "kmeans" | "fixed"
        """
        
    def analyze_dataset(self, image_paths: List[str]) -> Dict[str, Any]:
        """
        Dataset'teki tüm görsellerin aspect ratio'larını analiz eder.
        
        Returns:
            {
                "buckets": List[Tuple[int, int]],
                "distribution": Dict[str, int],
                "recommended_buckets": List[Tuple[int, int]]
            }
        """
        
    def assign_to_bucket(self, width: int, height: int) -> Tuple[int, int]:
        """Bir görsel için en uygun bucket resolution'ı döndürür."""
        
    def get_bucket_batch(self, bucket_id: int, batch_size: int) -> List[str]:
        """Belirli bir bucket'tan batch çıkarır."""
```

#### `smart_bucket.py`

Aspect ratio cluster analizi ve bucket stratejisi

**Zorunlu Interface:**

```python
class SmartBucket:
    def __init__(self, config: Dict[str, Any]):
        """
        Config:
        - bucket_resolutions: List[Tuple[int, int]]
        - aspect_ratio_tolerance: float = 0.05
        - cluster_method: "kmeans" | "fixed"
        """
        
    def analyze_dataset(self, image_paths: List[str]) -> Dict[str, Any]:
        """
        Dataset'teki tüm görsellerin aspect ratio'larını analiz eder.
        
        Returns:
            {
                "buckets": List[Tuple[int, int]],
                "distribution": Dict[str, int],
                "recommended_buckets": List[Tuple[int, int]]
            }
        """
        
    def assign_to_bucket(self, width: int, height: int) -> Tuple[int, int]:
        """Bir görsel için en uygun bucket resolution'ı döndürür."""
        
    def get_bucket_batch(self, bucket_id: int, batch_size: int) -> List[str]:
        """Belirli bir bucket'tan batch çıkarır."""
```

```python
class GPUAugment:
    def __init__(self, config: Dict[str, Any], device: torch.device):
        """
        Config:
        - augment_enabled: bool = True
        - augment_prob: float = 0.5
        - augment_ops: List[str] = ["flip", "rotate", "color_jitter"]
        """
        
    def apply(self, images: torch.Tensor) -> torch.Tensor:
        """
        GPU'da batch augmentation uygular.
        
        Args:
            images: [B, 3, H, W] tensor
            
        Returns:
            Augmented images [B, 3, H, W]
        """
        
    def is_enabled(self) -> bool:
        """GPU augmentation aktif mi?"""
        
    def fallback_to_cpu(self) -> None:
        """VRAM yetersizse CPU augmentation'a geçiş yapar."""
```

```python
class StepTimer:
    def __init__(self):
        """Timer'ı başlatır."""
        
    def start(self):
        """Step timer başlatır."""
        
    def stop(self) -> float:
        """
        Step timer durdurur.
        
        Returns:
            Step süresi (saniye)
        """
        
    def get_average_step_time(self, window: int = 10) -> float:
        """
        Ortalama step süresini döndürür.
        
        Args:
            window: Son N step'in ortalaması (default: 10)
            
        Returns:
            Ortalama step süresi (saniye)
        """
        
    def estimate_eta(self, remaining_steps: int) -> float:
        """
        Kalan süreyi tahmin eder.
        
        Args:
            remaining_steps: Kalan step sayısı
            
        Returns:
            Tahmini kalan süre (saniye)
        """
```

#### `utils/gpu_monitor.py`

```python
class GPUMonitor:
    def __init__(self, device: torch.device):
        """
        GPU monitoring başlatır.
        
        Args:
            device: Target device (cuda:0, cuda:1, etc.)
        """
        
    def get_vram_usage(self) -> Dict[str, int]:
        """
        VRAM kullanımını döndürür.
        
        Returns:
            {
                "allocated_mb": int,
                "reserved_mb": int,
                "peak_mb": int,
                "total_mb": int
            }
        """
        
    def get_gpu_utilization(self) -> float:
        """
        GPU kullanım yüzdesini döndürür.
        
        Returns:
            0.0 - 100.0 arası float
        """
        
    def get_temperature(self) -> float:
        """
        GPU sıcaklığını döndürür.
        
        Returns:
            Sıcaklık (Celsius)
        """
        
    def reset_peak_stats(self) -> None:
        """Peak memory istatistiklerini resetler."""
```

### 10.8 Sampler Genişlemesi

`utils/sampler.py` genişletildi:

- DPM++ 2M, 3M
- TCD, Restart samplers
- Euler, Heun
- UniPC Turbo
- SDXL refiner zinciri
- CFG rescale opsiyonları

**Not:** Bu bölümde listelenen yapılar inference samplerlardır. Eğitim pipeline'ında kullanılmazlar.

### 10.9 Checkpoint Genişletmesi

`utils/checkpoint.py`:

- sharded checkpoint
- SafeTensors merge
- UNet / TE / VAE ayrı save
- metadata embed:
  - tags
  - dataset hash
  - config hash
  - training metadata

**Checkpoint Metadata training Alanı:**

`training` alanı:

```json
"training": {
  "step": 1000,          // zorunlu
  "epoch": 5,            // zorunlu
  "global_step": 5000,   // zorunlu
  "loss": 0.123,         // opsiyonel
  "lr": 0.0001,          // opsiyonel
  "ema_enabled": true,   // zorunlu
  "scheduler_state": "present"  // opsiyonel işaret
}
```

Resume sırasında en az `step`, `epoch`, `global_step` ve `ema_enabled` beklenir.

**🔧 PATCH-V3.009 — Checkpoint scheduler_state Netleştirme:**

Checkpoint formatı:
```json
{
  "step": int,
  "epoch": int,
  "model_state": {...},
  "optimizer_state": {...},
  "scheduler_state": {...},  // tam scheduler parametreleri
  "has_scheduler_state": bool
}
```

**Checkpoint Dosya Yapısı:**

```
checkpoints/<run_id>/
    step_<N>/
        adapter.pt              # Adapter state (UNet, TE, VAE, LoRA state)
        optimizer_state.pt      # Optimizer state dict: torch.save(optimizer.state_dict(), ...)
        ema.pt                  # EMA shadow params (varsa)
        config.yaml             # Merged config (4-layer)
        metadata.json           # Step, loss, VRAM, timestamp
```

Kurallar:
- `scheduler_state` gerçek parametre dict'idir
- `has_scheduler_state = true` → resume sırasında `scheduler.load_state_dict` çağrılır
- `has_scheduler_state = false` → scheduler yeniden oluşturulur

Resume algoritması:
```python
if ckpt.has_scheduler_state:
    scheduler.load_state_dict(ckpt.scheduler_state)
else:
    scheduler.reset()
```

### 10.10 WebUI Backend + Real-time Monitor

#### Dizin

```
api/
  server.py
  websocket_stream.py
```

#### REST Endpoints

- `GET /status` - Sistem durumu
- `POST /train` - Eğitim başlat
- `POST /stop` - Eğitimi durdur
- `GET /logs/<run_id>` - Run loglarını getir
- `GET /metrics/<run_id>` - Run metriklerini getir

#### WebSocket

WebSocket real-time stream loss, lr, VRAM ve training state bilgilerini client'a aktarır.

**WebSocket Lifecycle:**

```python
# Connection
- Client connects to ws://localhost:54321/functions/v1/websocket-stream
- Server assigns session_id
- Server buffers son 100 mesajı (disconnect recovery için)

# Disconnect Handling
- Training devam eder (WebSocket bağımsız)
- Buffer son 100 mesajı tutar
- Reconnect → buffer flush edilir

# Authentication
- WebSocket public ise: auth yok
- Production'da: JWT token Authorization header ile
```

**Message Format:**

```json
{
  "version": "1.0",
  "type": "training_step" | "vram_update" | "state_change",
  "timestamp": 1234567890.123,
  "data": { ... }
}
```

Faz 6'da WebUI bu API üzerine kurulacak.

### 10.11 Config ve Data Hazırlama Modülleri

**Not:** `smart_bucket.py`, `patterns.py`, `wizard.py` ve `autotune.py` **sadece CLI pre-flight aşamasında** çalışır.

- Bu modüller **engine tarafından import edilmez**
- Runtime loop'u bu modülleri direkt çağırmaz
- Sadece ürettikleri config'i kullanır

**Çalışma Zamanları:**

- `wizard.py`: `neko wizard` komutu ile manuel çağrılır
- `patterns.py`: `neko train` öncesi config merge sırasında (autotune enabled ise)
- `smart_bucket.py`: `neko prepare-cache` veya `neko train` ilk başlatma sırasında dataset analizi için
- `autotune.py`: Config merge katmanında (Layer 4) devreye girer

**Dependency İzolasyonu:**

Engine modülleri (`core/engine.py`, `runtime/`) bu dosyaları import etmez. Sadece CLI entry points (`cli/train.py`, `cli/wizard.py`) import eder.

---

## 11. Tam Klasör Yapısı – Final

```
neko_trainer/
  core/
    engine.py
    scheduler.py           # BaseScheduler abstract class
    resource_manager.py
    stability_manager.py
    precision_manager.py
    state_machine.py
    parallel_pipeline.py
    async_prefetcher.py
    graph_optimizer.py

  schedulers/               # Concrete scheduler implementations
    ddpm_scheduler.py
    euler_scheduler.py
    flow_scheduler.py
    sd3_scheduler.py

  runtime/
    sandbox_runner.py
    isolated_pip.py
    isolated_cache.py
    gpu_adapter.py
    overlay_fs.py

  env/
    env_checker.py
    mock_devices.py
    installer_simulator.py
    profile_report.py

  qa/
    self_test.py
    repro_builder.py
    benchmarks.py

  optimizers/
    adamw8bit.py
    lion.py
    dadapt.py
    prodigy.py
    ema.py

  models/
    base_adapter.py
    sd15_adapter.py
    sdxl_adapter.py
    sd3_adapter.py

  lora/
    injector.py
    lycoris.py
    locon.py
    dynalora.py

  data/
    __init__.py
    cache/                  # Latent cache dosyaları için dizin (NPZ formatında)
    dataset.py
    latent_cache.py         # Latent önbellek yönetimi (EK-20'de tanımlı prepare-cache CLI komutu tarafından kullanılır)
    augmentation.py
    auto_caption.py
    smart_bucket.py
    gpu_augment.py

  experiments/
    registry.py
    patterns.py
    autotune.py

  evaluation/
    __init__.py
    clip_score.py
    aesthetic_predictor.py
    fid.py
    lpips.py                # LPIPS (Perceptual Loss) metriği
    overfit_detector.py
    style_drift.py
    metrics.py

  logging/
    logger.py
    tb_logger.py
    problem_registry.py
    json_logger.py
    run_summary.py
    report_generator.py

  plugins/
    registry.py
    hooks.py
    examples/
      sample_plugin.py

  distributed/
    launcher.py
    strategies.py
    config_adapter.py
    fsdp_auto_wrap.py
    zero_auto_config.py

  utils/
    checkpoint.py
    sampler.py
    vram_probe.py
    distributed.py
    timer.py
    gpu_monitor.py

  config/
    base_schema.py
    base_config.py
    defaults/
      sd15.yaml
      sdxl.yaml
      sd3.yaml
    profiles/
      low_vram.yaml
      mid_vram.yaml
      high_vram.yaml
    user_configs/
      example.yaml
    wizard.py

  tests/
    test_resource_manager.py
    test_precision.py
    test_adapter_sd15.py
    test_tiling.py
    test_lora.py

  api/
    server.py
    websocket_stream.py

  cli.py
```

**🔧 PATCH-V3.001 — core/strategies.py Adlandırma Düzeltmesi**

**Önemli Not:** `core/` altında `strategies.py` dosyası YOKTUR. Tüm training dağıtım stratejileri `distributed/strategies.py` altında tanımlanır. Klasör yapısında `core/strategies.py` satırı bulunmaz.

---

## 12. Faz Planı

### Faz 1 – SD15 LoRA Minimal + VRAM Adapt + EMA + Mixed Precision

- SD15 LoRA eğitimi
- VRAM adaptif sistem
- EMA desteği
- Mixed precision (fp16/bf16)

**Kriter:**
- Tek GPU, sd15 için full training loop'un OOM/NaN olmadan tamamlanması
- Tüm state geçişlerinin loglanması

**🔧 PATCH-V3.002 — Faz 1 Somut Test Kriterleri:**
- `isolated_pip.init()` → 1 saniye altında çalışmalı
- `overlay_fs.create_upper()` → başarılı return True
- `cache_reset()` → çağrı sonrası cache klasörü boş olmalı
- `sandbox_runner diagnostics` → stdout: `{"sandbox_ready": true}`

### Faz 2 – Augmentation + Auto Caption + Optimizer Çeşitleri

- Data augmentation pipeline
- Otomatik caption üretimi
- Çeşitli optimizer desteği (adamw8bit, lion, dadapt, prodigy)

**Kriter:**
- En az 3 farklı VRAM profiline göre (örn. 6GB, 8GB, 12GB) auto-profiling sonuçları alınmış olmalı
- OOM recovery pipeline test senaryoları PASS

**🔧 PATCH-V3.002 — Faz 2 Somut Test Kriterleri:**
- `config.load_all_layers()` → 4 katmanın tamamı yüklenmiş olmalı
- `merge_result.schema_valid == true`
- Her alan için type validation geçmeli

### Faz 3 – SDXL Adapter + Tiling + Block Training

- SDXL model desteği
- Tiling sistemi
- Block-wise freeze training

**Kriter:**
- En az 2 GPU ile DDP/ZeRO-2 başarılı run
- Gradient sync doğruluğu testlerden geçmiş olmalı

**🔧 PATCH-V3.002 — Faz 3 Somut Test Kriterleri:**
- `engine.init()` → 0 exception
- `engine_status.state == "IDLE"`
- `compute_loss` dummy run → valid float döndürmeli

### Faz 4 – Evaluation + Reporting (Grafikli Rapor Dahil)

- CLIP score, aesthetic predictor
- Overfit detection
- Style drift analizi
- PDF/HTML rapor üretimi

**Kriter:**
- REST ve WebSocket endpoint'leri OpenAPI test setini PASS etmeli

**🔧 PATCH-V3.002 — Faz 4 Somut Test Kriterleri:**
- `resource_manager.trigger_oom()` → recovery pipeline 4 adımı sırayla loglamalı
- Recovery sonrası training loop yeniden başlamalı

### Faz 5 – Multi-GPU, DeepSpeed, Zero-offload, FSDP

- Distributed training desteği
- DeepSpeed entegrasyonu
- ZeRO-offload
- FSDP desteği

**Kriter:**
- En az 3 plugin ile full training + eval senaryosu, hata olmadan çalışmalı

**🔧 PATCH-V3.002 — Faz 5 Somut Test Kriterleri:**
- `dist_strategy.init()` → world_size >= 1
- `optimizer_step()` → ZeRO stage doğrulama logları

### Faz 6 – WebUI Panel + Real-time Monitor

- REST API
- WebSocket stream
- WebUI frontend (bu backend'i kullanarak)

**Kriter:**
- Uzun süreli (≥24h) stress test, OOM/NaN olmadan tamamlanmalı

**🔧 PATCH-V3.002 — Faz 6 Somut Test Kriterleri:**
- `POST /train` → 200 + `{"session": "..."}` yanıtı
- WebSocket stream → JSONL formatında sample path akışı

---

## 13. Teknik Standartlar ve Protokoller (EK-01 — EK-21)


#### 0. GLOBAL KURALLAR & NORMALİZASYONLAR

##### 0.1 Precision Temsili (ISSUE-003, 006, 013, 026, 031)

🔧 **PATCH-003 — Precision Temsil Standardı (ISSUE-003, ISSUE-013)**

**Yeni global kural:**

Precision temsili stand-alone stringtir: `"fp32"` | `"bf16"` | `"fp16"` | `"fp8"`

Config / Resource Manager / Engine ↔ precision'i daima **string** olarak taşır.

PrecisionManager ↔ tek yetkili string→dtype dönüştürücüdür.

```python
# precision_manager.py
def str_to_dtype(precision: str) -> torch.dtype:
    mapping = {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp8": torch.uint8,  # FP8 temsil
    }
    return mapping[precision]
```

Adapter.set_precision() daima torch.dtype alır:

```python
def set_precision(self, dtype: torch.dtype) -> None:
    ...
```

**Modüller arasında precision veri aktarımı STRING olacaktır.**

Engine'de zorunlu akış:

```python
step_cfg = resource_manager.pre_step()
prec_str = step_cfg["precision"]     # "fp32" | "bf16" | "fp16" | "fp8"
dtype = precision_manager.str_to_dtype(prec_str)

adapter.set_precision(dtype)
scheduler.notify_precision_change(dtype)
```

🔧 **PATCH-006 — Precision Downgrade Mantığı (ISSUE-006)**

Precision downgrade sırası GLOBAL ve SABİT:

`fp32 → bf16 → fp16 → (fp8 sadece destekleyen modellerde) → ERROR_FATAL`

**Model Bazlı FP8 Desteği:**

- **SDXL, Flux:** FP8 desteklenir, downgrade zincirinde kullanılabilir
- **SD3 (flow scheduler kullanan):** FP8 desteklenmez, fp16'da kalır
- Adapter'ın `supports_fp8()` metodu model tipine göre `True`/`False` döner

**SD3 gibi modellerde:**
- Bloom Text Encoder ve bazı UNet blokları fp32'de sabit tutulabilir
- Bu alanlar `config.unet.fp32_forced_blocks` listesi ile belirlenir

**PrecisionManager davranışı:**

Adapter veya scheduler FP8 desteklemiyorsa (`supports_fp8=False`):

PrecisionManager, "fp8" seviyesini atlayıp fp16'da kalır veya ERROR_FATAL'a geçer.

Blueprint içinde:
"FP8 desteklemeyen scheduler'lar bu çağrıyı görmezden gelir" +
"PrecisionManager FP8 seviyesini atlayabilir" ifadesi eklenir.

##### 0.2 Model Type String Standardı (ISSUE-024)

model_type string'i tüm sistemde lowercase, kısa kod ile temsil edilir:

- `"sd15"`  → Stable Diffusion 1.5
- `"sdxl"` → Stable Diffusion XL
- `"sd3"`  → Stable Diffusion 3
- `"svd"`  → Stable Video Diffusion
- `"vpred"` → v-prediction tabanlı özel modeller

Bu isimler case-sensitive'dir; kıyaslamalar daima bu canonical stringlerle yapılır.

##### 0.3 run_id Standardı (ISSUE-038)

🔧 **PATCH-015 — run_id Üretimi (ISSUE-015)**

run_id daima UUID4 formatında bir string'tir (örn: `"550e8400-e29b-41d4-a716-446655440000"`).

**run_id her zaman engine tarafından üretilir.**
- UUID4 formatındadır
- Tekillik engine içinde garanti edilir

CLI'de `neko resume <run_id>` argümanı olarak bu değer kullanılır.
run_id:

- experiments/registry.py
- logging/json_logger.py
- run_summary.json
- problem_registry
- WebSocket mesajları

içinde aynı formatta tutulmak zorundadır.

---

### EK-01 — base_adapter.py İçin Zorunlu Interface Standardı

Tüm model adapter'ları (sd15_adapter, sdxl_adapter, sd3_adapter) aşağıdaki interface'i **DESTEKLEMEK ZORUNDA**:

#### 1️⃣ Zorunlu Özellikler

Her adapter en az şu alanlara sahip olmalı:

- `model_type: str` - Örn: "sd15", "sdxl", "sd3"
- `unet, text_encoder, vae` - Model bileşenleri
- `dtype` (torch dtype) - Precision tipi
- `device` (cuda / cpu) - Cihaz bilgisi

#### 2️⃣ Zorunlu Metodlar

##### Eğitim & Forward

- `prepare(batch, config) -> BatchTensors`
  - gelen raw batch'i (image path, caption, latents vs) modele uygun tensörlere çevirir.

**BatchTensors Tipi:**

```python
@dataclass
class BatchTensors:
    latents: torch.Tensor       # [B, C, H, W]
    timesteps: torch.Tensor     # [B]
    encoder_hidden_states: torch.Tensor  # [B, seq_len, hidden_dim]
    # NOT: noise alanı YOK - noise scheduler tarafından üretilir
```

**CRITICAL RULE:** `prepare()` noise üretmez. Engine loop'unda sıra:

1. `batch_tensors = adapter.prepare(raw_batch, config)`
2. `noise = scheduler.sample_noise(batch_tensors.latents.shape, device, dtype, generator)`
3. `pred_dict = adapter.forward(batch_tensors.latents, batch_tensors.timesteps, batch_tensors.encoder_hidden_states, ...)`

- `forward(latents, timesteps, encoder_hidden_states, tile_config: Optional[TileConfig] = None) -> Dict[str, torch.Tensor]`
  - Forward pass.
  
  **Args:**
  - latents: [B, C, H, W] latent tensor
  - timesteps: [B] timestep tensor
  - encoder_hidden_states: [B, seq_len, hidden_dim] text encoder outputs
  - tile_config: Tiling config (if tiling enabled)
  
  **Returns:**
  ```python
  {
      "pred": torch.Tensor,  # [B, C, H, W] predicted noise/v-pred
      "extra": Optional[Dict[str, Any]]  # Auxiliary outputs
  }
  ```

- `compute_loss(pred_dict: Dict[str, torch.Tensor], target: torch.Tensor, timesteps: torch.Tensor, config: Dict[str, Any]) -> torch.Tensor`
  - Loss hesaplar.
  
  **Args:**
  - pred_dict: forward() return değeri ({"pred": tensor, "extra": dict})
  - target: [B, C, H, W] ground truth noise (eps mode) or v-pred (v-pred mode)
  - timesteps: [B] timestep tensor
  - config: Training config dict
  
  **Returns:**
  - Scalar loss tensor (shape: [])
  
  **Logic:**
  - pred_dict["pred"] ile target arasında MSE/MAE/Huber loss
  - config.training.loss_type: "mse" | "mae" | "huber"
  - SNR weighting opsiyonel: config.training.snr_gamma

```python
class BatchTensors(TypedDict):
    latents: torch.Tensor
    timesteps: torch.Tensor
    encoder_hidden_states: torch.Tensor
    extra: Dict[str, Any]  # opsiyonel
```

🔧 **PATCH-004 — prepare() extra Alanı (ISSUE-004)**

`extra` alanı aşağıdaki amaçlarla kullanılır:
- scheduler / sampler ek metadata
- adapter'ın ihtiyaç duyduğu shape bilgileri
- advanced loss yardımcı değişkenler

Boş olabilir. Engine kullanmak zorunda değildir.

Engine & Adapter artık aynı tipi kullanır.

**BatchTensors.extra Alanı:**

`extra` içinde izin verilen anahtarlar:
- `scheduler_meta`: scheduler ile ilgili küçük metadata (örn. `{"timesteps_shape": [...]}`)
- `loss_aux`: loss hesaplamasında kullanılan yardımcı tensörler (örn. SNR ağırlıkları)
- `debug_tags`: string etiket listesi

Engine, `extra` alanını sadece:
- `loss_aux` ve `debug_tags` için okur

Diğer anahtarlar engine açısından transparent kabul edilir (adapter iç kullanımına bırakılır).

**🔧 PATCH-V3.003 — BatchTensors.extra Kullanım Netleştirme:**

Engine davranışı:
- `extra.loss_aux` → `compute_loss(batch, aux=loss_aux)`
- `extra.debug_tags` → `log.debug({"tags": debug_tags})`
- `extra.scheduler_meta` → `scheduler.step(meta=scheduler_meta)`

- `forward(latents, timesteps, noise, tile_config=None, config=None) -> Dict[str, torch.Tensor]`
  - Sadece model tahminlerini döndürür.
  - Örn: `{"model_pred": pred, "sigma": sigma}`
  - **'loss' alanı içeremez.**
  - **Zorunlu alanlar:**
    - `"model_pred": torch.Tensor` (veya modele özel tahmin alanları)
  - **Opsiyonel alanlar:**
    - `"attention_maps": Any`
    - `"debug": Dict[str, Any]`

🔧 **PATCH-002 — forward() Parametre Tutarlılığı (ISSUE-002)**

`forward()` metodunun parametreleri zorunluluk durumu:

- `tile_config`:
  - varsayılan: `None`
  - `None` → tiling devre dışı

- `config`:
  - varsayılan: `None`
  - `None` → adapter default loss/evaluation config kullanılır

- `encode_text(captions: List[str]) -> torch.Tensor`
  - Caption'ları encoder_hidden_states'e çevirir.
  - Model tipine göre (CLIP, T5, Dual Encoder) farklı çalışır.
  - Döndürülen tensor shape: `[B, seq_len, hidden_dim]`

- `compute_loss(pred_dict, latents, noise, timesteps, config) -> torch.Tensor`
  - Loss hesaplamasının tek yetkili fonksiyonu.
  - SD15/SDXL/SD3 farklılıkları burada soyutlanır.
  - `pred_dict`: forward()'dan dönen dict

🔧 **PATCH-005 — compute_loss() Config Şeması (ISSUE-005)**

`compute_loss()` için zorunlu config alanları:

```python
loss_type: "mse" | "l1" | "v-pred" | "eps"
snr_gamma: float  # opsiyonel
shift: float      # opsiyonel
v_pred: bool
weighting: "none" | "min-snr" | "log-snr"
```

Bu alanlar `base_config` altında tanımlanmıştır.

##### UNET Forward

- `unet_forward(latents, t, encoder_hidden_states)` - UNet normal forward
- `unet_forward_tiled(self, latents: torch.Tensor, timesteps: torch.Tensor, encoder_hidden_states: torch.Tensor, tile_config: "TileConfig", **kwargs) -> torch.Tensor` - Tiling aktifken zorunlu. Engine OOM riskine göre bu yöntemi otomatik çağırır.
  - **EXPLICIT KURAL:** Adapter.unet_forward_tiled yalnızca bu imza ile tanımlanabilir, başka bir varyasyon kullanılmayacaktır.

🔧 **PATCH-008 — unet_forward_tiled(kwargs) Netleştirme (ISSUE-008)**

`kwargs` aşağıdakilerden yalnızca birini içerebilir:
- `guidance_scale` (float)
- `conditioning_scale` (float)

Bunun dışındaki tüm anahtarlar reddedilir.

**TileConfig Yapısı:**

```python
@dataclass
class TileConfig:
    enabled: bool
    tile_size: int          # Tile boyutu (örn: 64)
    overlap: int            # Overlap piksel sayısı (örn: 8)
    min_tile_size: int = 32 # Minimum tile size
    
    def get_tile_coords(self, height: int, width: int) -> List[Tuple[int, int, int, int]]:
        """
        Image/latent boyutuna göre tile koordinatlarını döndürür.
        
        Returns:
            [(y1, y2, x1, x2), ...] tile coordinate listesi
        """
```

**Tile stitching (decode için):**

```python
def stitch_tiles(tiles: List[torch.Tensor], coords: List[Tuple[int, int, int, int]], 
                 overlap: int, output_shape: Tuple[int, int], sigma: Optional[float] = None) -> torch.Tensor:
    """
    Tile'ları birleştirir (overlap bölgelerinde gaussian blend).
    
    Args:
        tiles: [N, C, tile_h, tile_w] tile tensors
        coords: [(y1, y2, x1, x2), ...] her tile için koordinatlar
        overlap: Overlap piksel sayısı
        output_shape: (H, W) final output shape
        sigma: Gaussian kernel sigma (None ise overlap / 3 kullanılır)
        
    Returns:
        [C, H, W] stitched output
        
    Algorithm:
    1. Empty canvas oluştur: [C, H, W]
    2. Gaussian weight mask oluştur:
       - kernel_size = overlap
       - sigma = sigma or (overlap / 3)
       - 2D gaussian: exp(-((x-cx)^2 + (y-cy)^2) / (2*sigma^2))
    3. Her tile için:
       - Tile'ı koordinatlara yerleştir
       - Overlap bölgede weighted average al (gaussian mask ile)
    4. Final output'u döndür
    """
```

##### VAE & Latent İşlemleri

- `vae_encode(image) -> torch.Tensor` - Girdi görüntüyü latent'e dönüştürür
- `vae_decode(latents) -> torch.Tensor` - Latent'leri gerçek piksele çevirir

- `encode_vae_tiled(images: torch.Tensor, tile_config: TileConfig) -> torch.Tensor`
  - images: [B, 3, H, W], float32, 0-1
  - returns: latents [B, C, h, w], dtype=self.dtype, device=self.device

- `decode_vae_tiled(latents: torch.Tensor, tile_config: TileConfig) -> torch.Tensor`
  - latents: [B, C, h, w], dtype=self.dtype
  - returns: images [B, 3, H, W], float32, 0-1 aralığında

##### Precision & Tiling & Freeze

- `set_precision(self, dtype: torch.dtype) -> None` - fp32 / fp16 / bf16 / fp8 geçişinde çağrılır.
  - **KURAL:** dtype yalnızca torch.dtype olabilir. Geçerli değerler: torch.float32, torch.bfloat16, torch.float16, torch.uint8 (FP8)
- `apply_tiling(self, tile_config: TileConfig) -> None` - Adapter içinde tiling modunu etkinleştirir.

- `freeze_blocks(self, block_config: FreezeConfig) -> None`
  - Belirtilen block index'lerini trainable=False yapar.
  - Listelerde verilmeyen block'lar freeze edilmez.

**FreezeConfig Tipi:**

```python
from typing import TypedDict, List

class FreezeConfig(TypedDict, total=False):
    down_blocks: List[int]   # ör: [0, 1, 2]
    mid_blocks: List[int]    # ör: [0]
    up_blocks: List[int]     # ör: [0, 1, 2, 3]
```

- `get_trainable_parameters(self) -> list[Parameter]`
  - torch.nn.Parameter objelerinin listesini döndürür.
  - Bu liste optimizer oluşturmak için doğrudan kullanılabilir.

##### Adapter Report

- `adapter_report() -> Dict[str, Any]` - Zorunlu alanlar:
  - `"unet_time_ms": float`
  - `"vae_time_ms": float`
  - `"gpu_mem_max_mb": int` - Step boyunca GPU'da ölçülen en yüksek değer
  - `"gpu_mem_peak_mb": int` - UNet forward sırasında sadece peak değer

##### Checkpoint

- `load_pretrained(self, weights_path: str, config: Dict[str, Any]) -> None`
  - Önceden eğitilmiş ağırlıkları yükler, optimizer state içermez.

- `save_checkpoint(self, path: str, extra_metadata: Dict[str, Any]) -> None`
  - Adapter state_dict + EMA state + ekstra metadata'yı (ör. step, epoch) belirtilen path'e kaydeder.
  - **Format:** SafeTensors (`.safetensors`) veya PyTorch native (`.pt`)
  - **State dict yapısı:**
    ```python
    {
        "unet_state": Dict,           # UNet state_dict
        "text_encoder_state": Dict,   # Text encoder state_dict (yoksa None)
        "vae_state": Dict,            # VAE state_dict (fine-tuning varsa)
        "lora_state": Dict,           # LoRA parametreleri (yoksa None)
        "metadata": {
            "step": int,
            "epoch": int,
            "loss": float,
            "config_hash": str,
            ...extra_metadata
        }
    }
    ```
  - Checkpoint `path/adapter.pt` olarak kaydedilir

- `load_checkpoint(self, path: str) -> Dict[str, Any]`
  - Kaydedilen checkpoint'i yükler, ekstra metadata'yı bir dict olarak döndürür.
  - **Resume sequence:**
    1. Checkpoint'ten state_dict yüklenir
    2. `unet_state`, `text_encoder_state`, `vae_state` model'e load edilir
    3. Eğer `lora_state` varsa, LoRA weights otomatik inject edilir
    4. Metadata dict olarak döndürülür: `{"step": int, "epoch": int, "config_hash": str, ...}`
  - **Not:** `load_checkpoint()` sonrası LoRA injection tamamlanmış olarak gelir, `lora_injector.inject()` tekrar çağrılmaz

##### EMA

- `update_ema(ema_config)`
- `swap_to_ema()`
- `swap_from_ema()`

> **Not:** Bu interface `base_adapter.py` içinde "abstract base" olarak tanımlanmış kabul edilmeli; sd15/sdxl/sd3 adapter'ları bunu uygular.

---

### EK-02 — Precision Sistemi & Adapter Entegrasyonu

`precision_manager.py` ile adapter arasındaki zorunlu protokol:

#### 1️⃣ Precision Geçiş Sırası

Varsayılan downgrade sırası:

1. fp32
2. bf16
3. fp16
4. fp8

**Hedef:** Önce bf16, sonra fp16, en son fp8 denenir.

#### 2️⃣ Precision Manager Davranışı ve API

**Precision Manager Zorunlu Interface:**

```python
class PrecisionManager:
    def __init__(self, config: Dict[str, Any]):
        """
        Config:
        - precision_order: List[str] = ["fp32", "bf16", "fp16", "fp8"]
        - autocast_enabled: bool = True
        """
        
    def select_initial_precision(self, gpu_capability: float, model_type: str, config: Dict[str, Any]) -> str:
        """
        Run başında initial precision seçer.
        
        Args:
            gpu_capability: GPU compute capability (örn: 8.6)
            model_type: "sd15" | "sdxl" | "sd3"
            config: User config (precision override için)
            
        Returns:
            "fp32" | "bf16" | "fp16" | "fp8"
            
        Logic:
        - gpu_capability < 7.0 → "fp32"
        - gpu_capability >= 7.0 and bf16 supported → "bf16"
        - gpu_capability >= 8.9 and model != "sd3" → "fp8"
        - SD3 → "bf16" (fp8 desteklemez)
        - config.training.precision override varsa önceliklidir
        """
        
    def downgrade_precision(self) -> torch.dtype:
        """
        Mevcut precision'dan bir alt seviyeye geçer.
        
        Returns:
            torch.dtype: Yeni precision tipi
            
        Raises:
            RuntimeError: fp8'den daha düşük precision yoksa
        """
        
    def str_to_dtype(self, prec_str: str) -> torch.dtype:
        """
        String precision'ı torch.dtype'a çevirir.
        
        Args:
            prec_str: "fp32" | "bf16" | "fp16" | "fp8"
            
        Returns:
            torch.dtype
        """
        
    def dtype_to_str(self, dtype: torch.dtype) -> str:
        """torch.dtype'ı string'e çevirir."""
        
    def downgrade(self, current_precision: str) -> str:
        """
        Mevcut precision'dan bir seviye aşağıya iner.
        
        Args:
            current_precision: Mevcut precision ("fp32" | "bf16" | "fp16" | "fp8")
            
        Returns:
            Bir sonraki düşük precision string'i
            
        Logic:
        - fp32 → bf16
        - bf16 → fp16
        - fp16 → fp8
        - fp8 → ERROR (daha düşük yok)
        """
        
    def get_current_precision(self) -> torch.dtype:
        """Mevcut aktif precision'ı döndürür."""
```

**Her run başında:**

- `precision_manager.select_initial_precision(vram_profile, model_type)`
- Sonucu: `target_dtype` (ör. `torch.bfloat16`)

**Precision değişmesi gerektiğinde:**

- `precision_manager.downgrade_precision()` → yeni dtype
- Sonra: `adapter.set_precision(new_dtype)`

**Autocast standardı:**

- **SD15 / SDXL:**
  - `forward → torch.autocast(device_type="cuda", dtype=target_dtype)`
- **SD3 / karmaşık modeller:**
  - bazı TE/UNet kısımları fp32'de kalabilir (config ile belirlenir: `keep_fp32_layers`).

**SD3 fp32_forced_blocks Formatı:**

`config.unet.fp32_forced_blocks`:
- Tip: `List[str]`
- Her string, adapter tarafından bilinen bir block adını temsil eder
- Örn: `"input_blocks.0"`, `"mid_block"`, `"output_blocks.5"`

SD3 adapter:
- Precision downgrade uygulanırken bu listedeki blokları her zaman fp32'de bırakır

---

### EK-03 — Tiling API Standardı

Tiling üç seviyede tanımlanır:

- **Config seviyesinde:**
  - `config.training.tiling.enabled: bool`
  - `config.training.tiling.overlap: int`
  - `config.training.tiling.tile_size: int`
- **Resource manager seviyesi:**
  - OOM riskine göre tiling açıp kapatır.
- **Adapter seviyesi:**
  - Tile forward + stitching uygular.

#### 1️⃣ TileConfig Yapısı

`utils/tiling.py` içinde resmi tip:

```python
from typing import TypedDict

class TileConfig(TypedDict):
    tile_size: int            # ör: 1024
    overlap: int              # ör: 64
    padding_mode: str         # "reflect" | "constant"
    strategy: str             # "grid" | "sliding"
```

Bir `TileConfig` nesnesi (veya dict) şu alanları içermeli:

- `tile_size: int`
- `overlap: int`
- `padding_mode: str` (ör: "reflect")
- `strategy: str` ("grid" | "sliding")

🔧 **PATCH-007 — TileConfig Strategy Açıklaması (ISSUE-007)**

`strategy`:
- `"grid"` → kare/parça bölme, bağımsız tile'lar
- `"sliding"` → overlap ile kayan pencereler

**Ek bilgi:** sliding tile daha fazla VRAM harcar ama kalite daha yüksektir.

**TileConfig.strategy Seçim Kuralları:**

`strategy`:
- `"grid"` (varsayılan)
- `"sliding"`

Resource manager seçim kuralı:
- Kullanıcı config'inde `tiling.strategy` belirlenmişse, her zaman o kullanılır
- Belirlenmemişse:
  - VRAM >= 16GB ise `sliding`
  - Aksi halde `grid` seçilir

#### 2️⃣ Adapter ile Entegrasyon

Adapter'ın desteklemesi gereken ek metodlar:

- `unet_forward_tiled(self, latents: torch.Tensor, timesteps: torch.Tensor, encoder_hidden_states: torch.Tensor, tile_config: "TileConfig", **kwargs) -> torch.Tensor`
  - **EXPLICIT KURAL:** Adapter.unet_forward_tiled yalnızca bu imza ile tanımlanabilir, başka bir varyasyon kullanılmayacaktır.
- `encode_vae_tiled(images, tile_config)`
- `decode_vae_tiled(latents, tile_config)`

**Engine, şu mantıkla çalışır:**

- Eğer `config.training.tiling.enabled`:
  - `adapter.unet_forward_tiled(...)` çağrılır
- Değilse:
  - normal `forward()` kullanılır.

---

### EK-04 — State Machine & Stability Manager Protokolü

#### 0️⃣ State Machine Core API

```python
from enum import Enum
from typing import Dict, Any, Optional

class TrainingState(Enum):
    INIT = "INIT"
    WARMUP = "WARMUP"
    TRAINING = "TRAINING"
    OOM_RECOVERY = "OOM_RECOVERY"
    DEGRADED_TRAINING = "DEGRADED_TRAINING"
    ERROR_FATAL = "ERROR_FATAL"

class StateMachine:
    def __init__(self, config: Dict[str, Any]):
        """
        State machine for training lifecycle.
        
        Config:
        - oom_recovery_max_attempts: int = 3
        - clean_steps_threshold: int = 3
        """
        
    def get_current_state(self) -> TrainingState:
        """Mevcut state'i döndürür."""
        
    def transition(self, event: str, context: Dict[str, Any]) -> TrainingState:
        """
        Olay tetiklendinde state geçişi yapar.
        
        Args:
            event: "oom_detected" | "recovery_success" | "fatal_error" | "warmup_complete" | ...
            context: Geçiş için gerekli context bilgileri
            
        Returns:
            Yeni state
            
        Validation:
        - Invalid transition kontrolü yapar (örn: INIT → ERROR_FATAL direkt)
        - Valid transition → yeni state döner, internal state güncellenir
        - Invalid transition → mevcut state döner, log yazar, değişiklik olmaz
        
        Transition validation rules:
        - INIT → only WARMUP (event: warmup_complete, otomatik geçiş)
        - WARMUP → only TRAINING (event: training_start, warmup_steps tamamlandığında)
        - TRAINING → OOM_RECOVERY, DEGRADED_TRAINING, ERROR_FATAL
        - OOM_RECOVERY → TRAINING, DEGRADED_TRAINING, ERROR_FATAL
        - DEGRADED_TRAINING → TRAINING, ERROR_FATAL
        - ERROR_FATAL → terminal state (no transitions out)
        
        Warmup Completion Kriteri:
        - warmup_steps = config.training.warmup_steps (default: 100)
        - Engine, warmup_steps sayısına ulaştığında "training_start" event'ini trigger eder
        - State machine otomatik olarak WARMUP → TRAINING geçişi yapar
        """
        
    def get_next_state(self, event: str, context: Optional[Dict[str, Any]] = None) -> "TrainingState":
        """
        State geçişini hesaplar ama uygulamaz (read-only preview).
        
        Args:
            event: "oom_detected" | "recovery_success" | ...
            context: Geçiş context'i
            
        Returns:
            Sonraki state (internal state değişmez)
            
        Note: transition() bu metodu çağırır ve sonucu internal state'e uygular.
        """
        
    def can_transition(self, from_state: TrainingState, to_state: TrainingState) -> bool:
        """Geçiş mümkün mü kontrol eder."""
        
    def on_transition(self, prev_state: TrainingState, next_state: TrainingState) -> None:
        """
        State değiştiğinde çağrılır. Sayaç resetleme vs burada yapılır.
        """
        
    def get_counters(self) -> Dict[str, int]:
        """
        Returns:
            {
                "oom_attempts": int,
                "clean_steps_in_recovery": int
            }
        """
        
    def reset_counters(self) -> None:
        """Tüm sayaçları resetler."""
```

#### 1️⃣ State'ler (zaten tanımlı)

- INIT
- WARMUP
- TRAINING
- OOM_RECOVERY
- DEGRADED_TRAINING
- ERROR_FATAL

#### 2️⃣ Kritik Geçiş Kuralları

**Transition Tablosu:**

| From → To | Action |
|-----------|--------|
| INIT → TRAINING | START_TRAINING |
| TRAINING → OOM_RECOVERY | ENTER_OOM_RECOVERY |
| OOM_RECOVERY → TRAINING | CONTINUE |
| TRAINING → DEGRADED_TRAINING | APPLY_DEGRADED_MODE |
| Any → ERROR_FATAL | ERROR_FATAL |

**Detaylı Kurallar:**

- **INIT → WARMUP**
  - Config valid + sandbox hazır.

- **WARMUP → TRAINING**
  - En az 1 mini-step başarılı (no OOM).

- **TRAINING → OOM_RECOVERY**
  - Step sırasında OOM yakalanır.
  - **OOM Recovery Koordinasyonu:**
    - ResourceManager OOM tespit ettiğinde → StateMachine'e `oom_detected=True` olarak raporlar
    - StateMachine → Engine'e `Action.ENTER_OOM_RECOVERY` gönderir
    - Engine bu durumda ConfigOptimizer adımlarını uygular
    - **Şema:**
      ```
      Engine.step()
        → resource_manager.post_step()
          → oom_detected
            → state_machine.next()
              → Action.ENTER_OOM_RECOVERY
                → engine.apply_oom_reduction()
      ```

- **OOM_RECOVERY → TRAINING**
  - `clean_steps_in_recovery >= 3` ise → TRAINING'e geri dön.
  - Her sorunsuz step'te `clean_steps_in_recovery += 1`, OOM olduğunda 0'a resetlenir.

- **OOM_RECOVERY → DEGRADED_TRAINING**
  - kurtarma başarılı ama config ciddi düşürülmüşse
  - (resolution base config'e göre %50'den fazla düşmüş veya microbatch == 1,
  - vae_offload in ["cpu","disk"]) → DEGRADED_TRAINING state'ine geçilir.

- **OOM_RECOVERY → ERROR_FATAL**
  - Eğer `oom_attempts >= 3` ve son deneme de OOM ile biterse → ERROR_FATAL

🔧 **PATCH-009 — OOM_RECOVERY Çıkış Kuralları (ISSUE-009)**

Öncelik sırası:
1. Eğer config düşürülmüşse → DEGRADED_TRAINING
2. Eğer `clean_steps_in_recovery >= 3` ise → TRAINING

🔧 **PATCH-010 — "Sorunsuz Step" Kaynağı (ISSUE-010)**

**Sayac Tanımları:**

- `oom_attempts`: OOM_RECOVERY fazında denenmiş farklı config setlerinin sayısı.
- `clean_steps_in_recovery`: OOM_RECOVERY state'indeyken üst üste gelen sorunsuz step sayısı.

"Sorunsuz step" tanımı:
- `step_success == True` (Engine tarafından set edilir)
- `oom_triggered == False` (resource_manager tarafından set edilir)
- loss NaN/Inf değil
- state != ERROR_FATAL

StateMachine bu iki değeri `engine_status` içinden okur.

**Kurallar:**

- TRAINING → OOM_RECOVERY:
    `oom_attempts = 0`
    `clean_steps_in_recovery = 0`

- OOM_RECOVERY sırasında her fallback denemesinde:
    `oom_attempts += 1` (grad_accum↓, microbatch↓, resolution↓, precision↓, offload, freeze kombinasyonlarından her yeni kombinasyon bir "attempt" sayılır)

**OOM_RECOVERY Sayaç Reset Kuralları:**

`oom_attempts`:
- OOM_RECOVERY içinde her OOM denemesinde +1 artar
- State OOM_RECOVERY dışına çıktığında 0'a resetlenir

`clean_steps_in_recovery`:
- OOM_RECOVERY içindeyken sorunsuz her step'te +1 artar
- Yeni OOM olduğunda 0'a resetlenir
- State TRAINING veya DEGRADED_TRAINING'e çıkıldığında 0'a resetlenir

**🔧 PATCH-V3.004 — OOM Sayaç Resetleme Zamanlaması:**

Sayaç reset koşulu:
```
StateMachine.on_transition(prev, next):
    eğer next ∈ {TRAINING, DEGRADED_TRAINING} ise:
        oom_attempts = 0
        clean_steps_in_recovery = 0
```

Reset transition atomiktir ve state değiştiği anda uygulanır.

#### 3️⃣ Stability Manager Görevleri ve API

`stability_manager.py` şu eşikleri kullanır:

- `loss_spike_threshold` (ör. son X step ortalamasının 2–3 katı)
- `nan_inf_detection` (gradient / loss NaN/Inf kontrolü)
- `retry_limit_per_phase` (örn. 3)

**Stability Manager Zorunlu Metodları:**

```python
class StabilityManager:
    def __init__(self, config: Dict[str, Any]):
        """
        Config içinde:
        - loss_spike_threshold: float (default 2.5)
        - nan_inf_detection: bool (default True)
        - retry_limit_per_phase: int (default 3)
        """
        
    def update(self, step_report: Dict[str, Any], adapter_report: Dict[str, Any]) -> Dict[str, Any]:
        """
        Her step sonunda engine tarafından çağrılır.
        
        Args:
            step_report: resource_manager.post_step'den gelen rapor
            adapter_report: adapter.adapter_report()'dan gelen rapor
            
        Returns:
            {
                "action": "none" | "reduce_lr" | "swap_to_ema" | "precision_downgrade",
                "reason": str,
                "severity": "low" | "medium" | "high"
            }
            
        Engine davranışı:
        - action == "none" → hiçbir şey yapılmaz
        - action == "reduce_lr" → optimizer.param_groups[0]['lr'] *= 0.5
        - action == "swap_to_ema" → adapter.swap_to_ema() çağrılır
        - action == "precision_downgrade" → resource_manager.trigger_precision_downgrade()
        
        StabilityManager sadece öneri yapar, engine bu önerileri uygular.
        """
        
    def check_loss_spike(self, current_loss: float) -> bool:
        """Loss spike tespit eder."""
        
    def check_nan_inf(self, loss: torch.Tensor, gradients: Dict[str, torch.Tensor]) -> bool:
        """
        NaN/Inf kontrolü yapar.
        
        State Transition Kuralları:
        - NaN/Inf tespit edildiğinde önce precision downgrade denenir (fp32 → bf16 → fp16)
        - Eğer precision zaten en düşük seviyedeyse (fp16) → DEGRADED_TRAINING
        - 3 consecutive step NaN/Inf devam ederse → ERROR_FATAL
        - StabilityManager içinde nan_inf_counter sayacı tutulur
        
        Returns:
            True if NaN/Inf detected, False otherwise
        """
        
    def reset(self) -> None:
        """İç state'i resetler (yeni run başında)."""
```

**Belirli senaryolarda:**

- loss spike → LR düşür veya son ema'ya dön
- sürekli NaN → precision downgrade
- çok sık OOM → resolution/tiling devreye girer.

---

### EK-05 — Config Merge Sırası (Deterministik, Sabit)

Config merge net ve deterministik olmalı. Sıra:

1. **Model Defaults:**
   - `config/defaults/{sd15, sdxl, sd3}.yaml`

2. **VRAM Profil Layer:**
   - `config/profiles/{low, mid, high}_vram.yaml`

3. **User Config Layer:**
   - `config/user_configs/*.yaml`

4. **Pattern / Autotune Layer** (opsiyonel):
   - `experiments/patterns.py` + `autotune.py` önerileri

**Config Merge Algoritması (Pseudo-code):**

```python
def merge_configs(model_type: str, vram_profile: str, user_config_path: str, autotune_enabled: bool) -> Dict[str, Any]:
    """
    Tüm config katmanlarını belirtilen sırada birleştirir.
    """
    # Layer 1: Model defaults
    final_config = load_yaml(f"config/defaults/{model_type}.yaml")
    
    # Layer 2: VRAM profile
    vram_config = load_yaml(f"config/profiles/{vram_profile}_vram.yaml")
    final_config = deep_merge(final_config, vram_config)  # vram_config override eder
    
    # Layer 3: User config
    user_config = load_yaml(user_config_path)
    final_config = deep_merge(final_config, user_config)  # user_config override eder
    
    # Layer 4: Pattern / Autotune layer (opsiyonel)
    if autotune_enabled:
        user_run_id = final_config.get("run_id") or generate_run_id()
        autotune_suggestions = autotune.suggest(user_run_id, final_config)
        
        # Autotune merge kuralları:
        # - optimizer.* → override
        # - scheduler.* → override
        # - training.batch_size → override
        # - training.resolution → override
        # - training.gradient_accumulation → override
        # - training.precision → SKIP (kullanıcı açıkça belirtmişse dokunma)
        
        if "precision" in final_config.get("training", {}) and final_config["training"]["precision"] != "auto":
            autotune_suggestions.get("training", {}).pop("precision", None)
        
        final_config = deep_merge(final_config, autotune_suggestions)  # autotune override eder
    
    return final_config

def deep_merge(base: Dict, override: Dict) -> Dict:
    """
    İki dict'i deep merge eder. override içindeki değerler her zaman kazanır.
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result
```

**Override kuralı (son kazanır):**

- Aynı anahtar birden fazla layer'da tanımlıysa:
  - en son uygulanan layer kazanır.

**Özel kural:**

- Kullanıcı config her zaman defaults & profile üstündedir.

**Pattern/Autotune Layer kuralları:**

- Pattern/Autotune Layer yalnızca user_config içinde `autotune.apply = true` olduğunda devreye girer. Aksi halde layer consider edilir ama override yapılmaz.
- **MODE A: Suggestion** (`config.autotune.mode = "suggest"`) → Yalnızca rapora yazar, override ETMEZ.
- **MODE B: Override** (`config.autotune.mode = "override"`) → User Config üzerini otomatik düzenler, 4. katman en yüksek öncelikli olur.
- **MODE C: Mixed** (`config.autotune.mode = "mixed"`) → Sadece belirli alanları override eder.

🔧 **PATCH-011 — Autotune Layer Karar Ağacı (ISSUE-011)**

Yeni karar diyagramı:

```
if autotune.apply == false:
    hiçbir zaman override olmaz
    mode == "suggest" → yalnızca rapor

if autotune.apply == true:
    mode == "override" → direkt override
    mode == "mixed"    → sadece kritik parametreleri override
```

**Autotune Mixed Mode Kritik Parametreler:**

`autotune.mode = "mixed"` iken:

**Override edilebilen kritik parametreler:**
- `batch_size`
- `microbatch`
- `resolution`
- `tiling.enabled`

**Aşağıdaki parametreler override edilmez:**
- `learning_rate`
- `optimizer_type`
- `scheduler_type`

**WebSocket Stream Formatı:**

```json
{
  "version": "1.0",
  "type": "training_step" | "vram_update" | "state_change",
  "timestamp": 1234567890.123,
  "data": { ... }
}
```

**Version compatibility:**
- Client'lar "version" field'ını kontrol etmeli
- Backend breaking change durumunda version'ı bump etmeli
- Unsupported version → client reconnect with error

---

### EK-06 — Distributed Training Auto-Config & Fallback

#### 1️⃣ Strateji Seçimi

`distributed/strategies.py` içinde:

- `select_strategy(config, num_gpus, vram_per_gpu):`

**Distributed Strategy Interface (Minimum Gereksinimler):**

```python
class DistStrategy(ABC):
    @abstractmethod
    def setup(self, model: torch.nn.Module) -> None: ...

    @abstractmethod
    def wrap(self, model: torch.nn.Module) -> torch.nn.Module: ...

    @abstractmethod
    def backward(self, loss: torch.Tensor) -> None: ...

    @abstractmethod
    def optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        """
        Gerekirse gradient sync ve step() çağrılarını içerir.
        Single-device stratejide çağrı doğrudan optimizer.step() olabilir.
        """
```

🔧 **PATCH-012 — DistStrategy.optimizer_step Açıklaması (ISSUE-012)**

`optimizer_step` mantığı:

- **single-device:**
  - sadece `optimizer.step()`

- **DDP:**
  - `optimizer.step()` + `gradient_sync()`

- **ZeRO:**
  - stage'e göre shard update

**ZeRO Stage Farkları:**

`optimizer_step` davranışı:

| Stage | Davranış |
|-------|----------|
| ZeRO-1 | Gradients shard edilmez, optimizer state shard edilir. `optimizer.step()` kolektif olarak çağrılır. |
| ZeRO-2 | Gradients shard edilir, optimizer state shard edilir. Adım öncesi gradient all-reduce yapılır. |
| ZeRO-3 | Model parametreleri de shard edilir. `optimizer_step`, parametre fetch + update + release döngüsünü içerir. |

#### 2️⃣ Distributed Training Checkpoint Format & Optimizer State Handling

**Checkpoint Resume Sırasında Optimizer State Yükleme:**

Distributed training'de checkpoint resume işlemi optimizer state'inin doğru şekilde yüklenmesini gerektirir. Her strateji için farklı davranış:

**Single-Device / DDP:**
- Optimizer state tam olarak kaydedilir ve yüklenir
- `checkpoint["optimizer_state_dict"]` standart PyTorch formatındadır
- Resume sırasında `optimizer.load_state_dict(checkpoint["optimizer_state_dict"])`

**ZeRO-1:**
- Optimizer state shard edilmiş şekilde kaydedilir
- Her rank kendi optimizer state shard'ını `checkpoint_rank{rank}.pt` dosyasına yazar
- Resume sırasında her rank kendi shard'ını yükler

**ZeRO-2:**
- Optimizer state ve gradient shard edilmiş şekilde kaydedilir
- Checkpoint format ZeRO-1 ile aynı (her rank ayrı dosya)
- Gradient buffer state'leri de checkpoint'e dahil edilir

**ZeRO-3:**
- Model parametreleri, optimizer state ve gradients shard edilir
- Checkpoint format: her rank için `checkpoint_rank{rank}.pt`
- Resume sırasında:
  1. Her rank kendi parameter shard'ını yükler
  2. Her rank kendi optimizer state shard'ını yükler
  3. Model wrapper (DeepSpeed/FSDP) state reconstruction yapar

**Checkpoint Format (ZeRO-2/3):**

```python
# checkpoint_rank0.pt
{
    "model_state_dict": {...},           # Bu rank'ın parameter shard'ı
    "optimizer_state_dict": {...},       # Bu rank'ın optimizer state shard'ı
    "rank": 0,
    "world_size": 4,
    "zero_stage": 2,
    "step": 1000
}
```

**Resume Logic (ZeRO-2/3):**

```python
def load_distributed_checkpoint(checkpoint_dir, rank, world_size, strategy):
    ckpt_path = os.path.join(checkpoint_dir, f"checkpoint_rank{rank}.pt")
    checkpoint = torch.load(ckpt_path)
    
    if strategy == "zero2" or strategy == "zero3":
        # ZeRO optimizer state reconstruction
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        if strategy == "zero3":
            # FSDP/DeepSpeed model reconstruction
            model.load_state_dict(checkpoint["model_state_dict"])
    
    return checkpoint["step"]
```

**Gradient Accumulation in Distributed Training:**

Gradient accumulation davranışı distributed strategy'ye göre değişir:

- **DDP:** Gradient accumulation local'dir. Her rank kendi gradient'lerini accumulate eder, sync yalnızca `grad_accum` tamamlandığında yapılır.
- **ZeRO-1/2/3:** Gradient accumulation DeepSpeed/FSDP tarafından otomatik yönetilir. `gradient_accumulation_steps` config değeri wrapper'a aktarılır.
- **FSDP:** `gradient_accumulation_steps` FSDP config'ine verilir, sync frekansı otomatik ayarlanır.

Her stage için ayrı sınıf: `ZeroStage1Strategy`, `ZeroStage2Strategy`, `ZeroStage3Strategy`.

**Engine loop içinde:**

```python
for batch in dataloader:
    # 1. Pre-step: Resource strategy al
    resource_strategy = resource_manager.pre_step()
    
    # 2. Resource strategy uygula
    if resource_strategy["tiling_enabled"]:
        tile_config = create_tile_config(resource_strategy)
    else:
        tile_config = None
    
    # 3. Forward pass
    pred_dict = adapter.forward(latents, timesteps, noise, tile_config=tile_config)
    loss = adapter.compute_loss(pred_dict, latents, noise, timesteps, config)
    
    # 4. Backward + optimizer step
    loss.backward()
    optimizer.step()
    
    # 5. Post-step: Report oluştur
    step_report = {
        "step_success": True,
        "oom_triggered": False,
        "gpu_mem_peak_mb": torch.cuda.max_memory_allocated() // (1024**2),
        "gpu_mem_used_mb": torch.cuda.memory_allocated() // (1024**2),
        "step_time_ms": step_time * 1000
    }
    resource_manager.post_step(step_report)
```

#### 2️⃣ Fallback Davranışı

Distributed başlatılamazsa (init error, NCCL vs):

- log: "distributed_init_failed"
- otomatik fallback: Single GPU moduna
- state: `DEGRADED_TRAINING` (ama çalışmaya devam)

#### 3️⃣ Distributed Training + Gradient Accumulation

**Gradient Accumulation Davranışı:**

Distributed training ile gradient accumulation birlikte kullanıldığında:

- **Her GPU kendi local accumulation'ını yapar**
- Gradient sync **sadece accumulation step'inin sonunda** yapılır
- Microbatch + gradient accumulation + distributed birlikte çalıştığında:
  1. Her GPU kendi microbatch'lerini işler
  2. Gradientler local olarak accumulate edilir
  3. `accumulation_steps` tamamlandığında gradient sync tetiklenir
  4. Tüm GPU'larda sync edilen gradientler ile optimizer.step() çağrılır

**Örnek:**
```python
accumulation_steps = 4
for i, batch in enumerate(dataloader):
    loss = model(batch)
    loss = loss / accumulation_steps  # Scale loss
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        # Accumulation tamamlandı, gradient sync yap
        dist_strategy.optimizer_step(optimizer)  # Bu step'te sync yapılır
        optimizer.zero_grad()
```

**Önemli Not:**
- DDP: `no_sync()` context manager ile intermediate step'lerde sync disable edilir
- ZeRO: Her stage kendi accumulation logic'ini handle eder
- FSDP: Shard gather/scatter sadece sync step'inde yapılır

---

### EK-07 — Sandbox Runner Çakışmasının Çözümü

**Kural:** `sandbox_runner.py` sadece bir yerde olacak.

**Doğru yer:**

```
runtime/
  sandbox_runner.py   # TEK KONUM (FINAL)
```

**`env/` klasöründe `sandbox_runner.py` OLMAYACAK.**

`env/` sadece:

- `env_checker.py`
- `mock_devices.py`
- `installer_simulator.py`
- `profile_report.py`

içerecek.

#### overlay_fs.py Metodları

`runtime/overlay_fs.py` şu metodları sağlar:

- `mount_overlay(base_dir, upper_dir, work_dir)` - Overlay filesystem'i mount eder
- `unmount_overlay()` - Overlay filesystem'i unmount eder
- `commit_upper_layer()` - Upper layer değişikliklerini kalıcı hale getirir

🔧 **PATCH-014 — commit_upper_layer() Detayı (ISSUE-014)**

`commit_upper_layer()`:
- upper → base merge edilir
- yalnızca persistent modda çalışır
- hata durumunda rollback yapılır

**Sandbox modlarına göre overlay kullanımı:**

- **clean:**
  - `overlay_fs.mount_overlay(base_dir=base_image, upper_dir=tmp_run, work_dir=tmp_work)`
  - run bitince `overlay_fs.unmount_overlay()`
  - `commit_upper_layer()` çağrılmaz.

- **persistent:**
  - ilk sandbox-make sırasında base_dir + persistent_upper mount edilir.
  - her run sonunda `commit_upper_layer()` çağrılır, paketler kalıcı olur.

- **layered:**
  - base_dir (read-only) + project_layer + run_layer şeklinde 3 seviyeli overlay kullanılır.
  - run sonunda sadece run_layer temizlenir, project_layer commit edilir.

**overlay_fs.commit_upper_layer() Rollback:**

Commit süreci:
1. Üst katman için hafif bir snapshot/manifest oluşturulur
2. Değişiklikler alt tabakaya taşınır

Başarısız olursa:
- Manifest'e göre üst katman durumu eski haline getirilir (rollback)
- Exception loglanır ve `OverlayCommitError` fırlatılır

Rollback başarısız olursa:
- Sandbox "bozulmuş" kabul edilir
- Sonraki run'da yeniden oluşturulması zorunludur

**🔧 PATCH-V3.005 — overlay_fs Rollback Manifest Tanımı:**

Manifest formatı (JSON):
```json
{
    "created": "ISO8601",
    "files": [
        {"path": "bin/train.py", "checksum": "sha256:..."},
        {"path": "config/base.yaml", "checksum": "sha256:..."}
    ]
}
```

Rollback algoritması:
1. `manifest.files` içindeki her path için:
   - Üst katmandaki dosyayı sil
2. Checksum tutmuyorsa alt katmandan geri yükle

---

### EK-08 — API Backend Data Protokolü

`api/server.py` ve `api/websocket_stream.py` için:

#### 1️⃣ Run Kimliği

Her eğitim:

- `run_id` (UUID4 formatında string, örn: `"550e8400-e29b-41d4-a716-446655440000"`)
- `experiments/registry.py`'ye kayıt
- `logging/json_logger.py` içinde `run_id` alanı
- CLI'de `neko resume <run_id>` argümanı olarak kullanılır

#### 2️⃣ WebSocket Mesaj Formatı

`websocket_stream.py` her N adımda JSON gönderir:

```json
{
  "run_id": "uuid",
  "step": 1234,
  "epoch": 2,
  "loss": 0.1234,
  "lr": 0.00005,
  "vram_used_mb": 7421,
  "state": "TRAINING",
  "samples": [
    {
      "type": "image",
      "tag": "preview",
      "path": "sandbox_root/logs/run_id/step_1234_preview.png"
    }
  ]
}
```

**Not:** WebSocket "samples" alanı object listesi kullanır. run_summary.json ise string listesi kullanır. Bu iki format ayrıdır ve farklı kullanım amaçları içindir:
- WebSocket: anlık stream / UI preview
- run_summary: kalıcı rapor üretimi

**samples Dönüşümü:**

WebSocket tarafında samples:

```json
[
  {"type": "image", "tag": "preview", "path": "samples/run123/img_001.png"},
  {"type": "image", "tag": "final", "path": "samples/run123/img_002.png"}
]
```

`run_summary.py` içinde dönüşüm:

samples listesi → sadece path alanlarından oluşan string listesi:

```json
"samples": [
  "samples/run123/img_001.png",
  "samples/run123/img_002.png"
]
```

---

### EK-09 — run_summary.py Resmi Şeması

Bir run bittiğinde `run_summary.json` oluşturulur:

**Zorunlu alanlar:**

```json
{
  "run_id": "uuid",
  "model_type": "sdxl",
  "config_hash": "sha256",
  "dataset_hash": "sha256",
  "start_time": "ISO8601",
  "end_time": "ISO8601",
  "duration_sec": 12345,
  "best_epoch": 7,
  "best_metrics": {
    "loss": 0.123,
    "clip_score": 0.88,
    "aesthetic": 0.76
  },
  "vram": {
    "avg_mb": 7200,
    "max_mb": 7800
  },
  "samples": [
    "logs/<run_id>/sample_epoch7_0.png",
    "logs/<run_id>/sample_epoch7_1.png"
  ]
}
```

🔧 **PATCH-016 — samples Format Uyumu (ISSUE-016)**

**WebSocket → object list (tip & path)**
**run_summary → sadece path string listesi**

Dönüşüm `run_summary.py` içinde yapılır.

**Not:** run_summary.json içindeki "samples" alanı relative path listesi kullanır. Bu path'ler sandbox_root'a göre relative'dir. report_generator.py, bu relative path'leri kullanarak hem HTML hem PDF rapora görselleri gömer.

---

### EK-10 — problem_registry.py Şeması

🔧 **PATCH-017 — error_type Enumlaştırma (ISSUE-017)**

Her hata için bir kayıt:

```json
{
  "timestamp": "ISO8601",
  "run_id": "uuid",
  "phase": "INIT | TRAINING | OOM_RECOVERY | EVAL",
  "error_type": "OOM | NAN_LOSS | CONFIG_ERROR | DIST_INIT_FAIL | UNKNOWN",
  "message": "str",
  "stack_trace": "str",
  "config_hash": "sha256",
  "vram_snapshot_mb": 7800
}
```

`error_type` artık Enum'dır:
- OOM
- NAN_LOSS
- CONFIG_ERROR
- DIST_INIT_FAIL
- UNKNOWN

**error_type Enum Genişletme:**

`error_type` enum'u şu değerleri içerir:
- OOM
- NAN_LOSS
- CONFIG_ERROR
- DIST_INIT_FAIL
- UNKNOWN
- CUSTOM

Plugin'ler özel hata tipleri kaydetmek istediğinde:
- `CUSTOM` kullanılır
- Ayrıntılı tip, `extra` alanında `{"custom_type": "MY_PLUGIN_ERROR"}` olarak taşınır

**🔧 PATCH-V3.006 — CUSTOM error_type Şeması:**

CUSTOM error_type için allowed schema:
```python
extra: {
    "custom_type": str (zorunlu),
    "message": str (opsiyonel),
    "payload": dict[str, any] (opsiyonel)
}
```

Validation kuralları:
- `custom_type` boş olamaz
- `payload` dict olmalı

---

### EK-11 — report_generator.py Girdi/Çıktı Tanımı

🔧 **PATCH-018 — report_generator Çağrı Noktası (ISSUE-018)**

Rapor üretimi engine tarafından tetiklenmez.

CLI komutu:
```bash
neko report <run_id>
```

**Girdi:**

- `run_summary.json`
- `json_logger` step logları
- örnek görseller
- evaluation çıktıları (clip_score, aesthetic)

**Çıktı:**

- `report.html`
- `report.pdf`

**Rapor içeriği:**

- Run bilgileri (config, dataset, süre)
- Loss & LR grafikleri
- VRAM grafik
- Evaluation metrikleri tablosu
- Örnek görseller galerisi
- Overfit & style drift özet cümleleri

---

### EK-12 — auto_caption.py Pipeline Karar Ağacı

🔧 **PATCH-019 — Auto Caption İzin Mekanizması (ISSUE-019)**

**Seçim Mantığı:**

- Eğer image tag'leri var (booru style):
  - WD14 sadece tag refine için.
- Eğer caption yok:
  - SD15 için: BLIP → NED (isteğe bağlı refine)
  - SDXL/SD3 için: büyük BLIP modeli tercih.

**Config:**

- `config.data.caption.backend:`
  - `"wd14" | "blip" | "ned" | "blip_ned_combo"`

- `config.data.caption.allow_download: bool`
  - `true` → internetten indir
  - `false` → hata fırlat

**auto_caption.allow_download Default:**

`auto_caption.allow_download` için default:
- Eğer config'te belirtilmemişse `false` kabul edilir
- Model indirme yapmak için kullanıcı bilinçli olarak `true` ayarlamalıdır

**Model Yükleme:**

auto_caption içindeki tüm modeller (WD14, BLIP, NED) daima sandbox içinde yüklenir:

- `HF_HOME = sandbox_root/cache`
- `TRANSFORMERS_CACHE = sandbox_root/cache/hf`
- Modeller sandbox dışındaki global cache'i kullanmaz.

Model yol çözümü:
- Önce `sandbox_root/cache` altına bakılır
- Bulunmazsa internetten indirilir (izin verilmişse) ve HF_HOME içine kaydedilir.

---

### EK-13 — gpu_augment.py Fallback Kuralları

🔧 **PATCH-020 — gpu_augment Fallback Eşikleri (ISSUE-020)**

GPU_augment OFF tetiklenme koşulları:
- `vram_usage > 95%`
- `temp > config.gpu.max_temp`
- `step_time > baseline * 1.8`

GPU aşırı ısınıyor / VRAM baskılanıyor / hız çok düşüyorsa:

- `gpu_augment` → OFF
- `augmentation.py` (CPU) → ON

Bu karar `stability_manager` + `benchmarks` ile verilir.

**gpu_augment Baseline:**

`baseline_step_time`:
- İlk 10 step'in step sürelerinin medyanı alınarak hesaplanır
- GPU augment açıkken hesaplanır

**Fallback tetikleme:**

`current_step_time > baseline_step_time * 1.8` koşulu en az 3 ardışık step için sağlanırsa, GPU augment kapatılır.

---

### EK-14 — Adapter Bazlı Ek Kurallar (sd15/sdxl/sd3)

#### sd15_adapter

- Single encoder CLIP
- Klasik UNet, v-pred opsiyonel
- CFG standardı

#### sdxl_adapter

- Dual encoder (`text_encoder1`, `text_encoder2`)
- Refiner destekli pipeline (opsiyonel)
- Daha büyük VAE & UNet

🔧 **PATCH-021 — SDXL Refiner Aktivasyonu (ISSUE-021)**

`config.model.use_refiner: bool`
- `true` → sdxl_adapter refiner'ı yükler

**SDXL Refiner Kullanımı:**

Config:

```yaml
model:
  use_refiner: true
  refiner_ckpt: "sdxl_refiner.safetensors"
```

**Kullanım:**

- Refiner sadece inference / eval aşamasında kullanılır
- Training sırasında refiner UNet'i eğitilmez; sadece ana UNet eğitilir

**Inference pipeline:**

1. Base UNet ile ana sampling
2. Son birkaç adımda refiner UNet ile detay iyileştirme

#### sd3_adapter

- T5 tabanlı text encoder
- Gelişmiş scheduler yapısı
- Bazı bölümler fp32'de tutulabilir (config).

---

### EK-15 — smart_bucket.py Davranışı

🔧 **PATCH-022 — smart_bucket Çağrı Noktası (ISSUE-022)**

`smart_bucket.py` yalnızca `dataset.init()` sırasında çağrılır.
Sonuçlar `dataset.bucket_info` içinde saklanır.

**smart_bucket Cache Süresi:**

**Bucket hesaplaması:**
- `dataset.init()` sırasında 1 kez çalışır
- Sonuçlar `sandbox_root/cache/buckets_<dataset_hash>.json` içinde saklanır

**Yeni epoch:**
- Aynı `dataset_hash` için bucket bilgisi tekrar kullanılır, yeniden hesaplanmaz
- Dataset değiştiyse (hash farklıysa) bucket yeniden hesaplanır

**Aspect ratio clustering:**

- Desteklenen AR target listesi:
  - `[1:1, 3:2, 4:3, 16:9, 9:16]` benzeri
- Resim, en yakın AR bucket'a atanır.
- Her bucket için ayrı resolution seti (örn. kısa kenar sabit, uzun kenar orantılı).

---

### EK-16 — patterns.py Pattern Öğrenme Mantığı

**Her başarılı run'dan:**

- Model tipi
- VRAM seviyesi
- Dataset tipi (örn. characters, backgrounds, mixed)
- Ana hyperleri (lr, batch, res, precision, optimizer)

alınır, bir "pattern" objesi kaydedilir.

**Pattern retrieval:**

Yeni run için:

- aynı `model_type` + benzer `vram` + benzer `dataset_type`
- → en iyi `clip_score`/`aesthetic` skoruna sahip N pattern getirilir

🔧 **PATCH-023 — pattern retrieval Netleştirme (ISSUE-023)**

`dataset_type` benzerliği şu şekilde hesaplanır:
- same family → 1.0
- benzer aspect distribution → 0.8
- farklı family → 0.0
- eşik: >= 0.7

**Pattern Retrieval "Family" Tanımı:**

Her pattern kaydı için:
- `model_family`: `"sd15"` | `"sdxl"` | `"sd3"`
- `dataset_family`: serbest string, örn. `"anime"`, `"photoreal"`

**"same family":**
- `model_family` ve `dataset_family` her ikisi de eşitse 1.0 benzerlik katkısı verir
- Sadece biri eşitse 0.5 katkı verir

**🔧 PATCH-V3.007 — dataset_family Normalizasyonu:**

Standart family listesi:
- `"anime"`
- `"photoreal"`
- `"mixed"`
- `"3d"`
- `"stylized"`

Normalization:
```python
dataset_family = dataset_family.strip().lower()
```

---

### EK-17 — autotune.py Arama Uzayı

**Tunable parametreler:**

- `learning_rate` (örn. 1e-5 – 1e-3)
- `batch_size` (1 – 16)
- `grad_accum` (1 – 32)
- `resolution` (512 – 1024, bucket bazlı)
- `cfg_scale` (4 – 12)

**Optimizasyon:**

- basit bayes veya random search
- metrik: `val_loss` veya `aesthetic`/`clip` kombinasyonu

**Pattern Matching Algoritması:**

```python
def suggest_pattern(self, context: Dict[str, Any]) -> Dict[str, Any]:
    """
    Context'e göre en iyi pattern'i önerir.
    
    Matching kriterleri (öncelik sırasıyla):
    1. model_type exact match
    2. dataset_family exact match
    3. VRAM range match
    4. Historical success rate (registry'den)
    
    Args:
        context:
            - model_type: str
            - dataset_family: str
            - vram_gb: float
            
    Returns:
        Best matching pattern config
    """
    candidates = []
    
    for pattern in pattern_pool:
        score = 0
        
        # Model type match (weight: 40%)
        if pattern.model_type == context["model_type"]:
            score += 0.4
        
        # Dataset family match (weight: 30%)
        if pattern.dataset_family == context["dataset_family"]:
            score += 0.3
        
        # VRAM range match (weight: 20%)
        if pattern.vram_min <= context["vram_gb"] <= pattern.vram_max:
            score += 0.2
        
        # Historical success (weight: 10%)
        score += pattern.success_rate * 0.1
        
        candidates.append((score, pattern))
    
    # En yüksek score'a sahip pattern'i döndür
    best_pattern = max(candidates, key=lambda x: x[0])[1]
    return best_pattern.config
```

---

### EK-18 — wizard.py Davranışı

Wizard şu adımları izler:

1. VRAM ölç (`profile` veya `env_checker` üzerinden)
2. `low`/`mid`/`high` profil seçer
3. Kullanıcıya sorar:
   - model: `sd15` / `sdxl` / `sd3`
   - dataset tipi: `characters` / `backgrounds` / `mixed`
4. `patterns` + `autotune` kullanarak öneri config oluşturur.

**Sonuç:** `config/user_configs/xxx.yaml`

---

### EK-19 — Büyük Dataset'lerde Streaming Davranışı

Dataset boyutu büyükse:

- Webdataset moduna geçilebilir (config ile)
- Pre-fetch length ve `num_workers` autotune ile ayarlanır
- Disk I/O `benchmarks.py` ile profillenir

**WebDataset + Latent Cache Entegrasyonu:**

- **WebDataset streaming modunda latent cache DEVRE DIŞIDIR**
- Sebep: Stream'ler sequential erişim sağlar, random access cache mantığı ile uyumsuz
- WebDataset kullanıldığında:
  - `config.data.latent_cache.enabled` otomatik olarak `false`'a set edilir
  - Her batch için `adapter.encode_vae(images)` runtime'da çağrılır
  - Bu davranış `data/webdataset_loader.py` tarafından handle edilir
- Normal (non-streaming) dataset'lerde latent cache kullanılabilir

---

### EK-20 — CLI Argüman Standardı (Çizgisiz İsim + Basit Parametre)

**Komut isimleri:**

- `train`
- `resume`
- `diagnose`
- `profile`
- `installdry`
- `traindry`
- `patterns`
- `report`
- `eval`
- `sandbox-clean`
- `sandbox-make`

**Örnek argüman kuralları:**

```bash
neko train <config.yaml> [--sandbox] [--mode=persistent|ephemeral|layered]
neko resume <run_id>
neko diagnose [--level=basic|deep]
neko profile <config> [--steps=N]
neko report <run_id>
neko patterns <config>
neko eval <checkpoint> [--dataset=PATH] [--metrics=fid|lpips|all]
neko sandbox-clean
neko sandbox-make [--mode=persistent|ephemeral]
neko traindry <config.yaml>
neko installdry
```

---

### EK-21 — Engine ↔ Scheduler ↔ Resource Manager Bağlantı Protokolü

Bu üç modülün çalışması sistemin kalbi:

- `engine.py`
- `scheduler.py`
- `resource_manager.py`

Bunlar birlikte bir training orchestration loop oluşturuyor.

#### 0️⃣ Engine Core API

`core/engine.py` zorunlu interface:

```python
class Engine:
    def __init__(self, config: Dict[str, Any], adapter, optimizer, scheduler, resource_manager, state_machine):
        """
        Ana eğitim motoru.
        
        Args:
            config: Merged final config
            adapter: Model adapter instance
            optimizer: torch.optim.Optimizer
            scheduler: BaseScheduler instance (LR scheduler değil, noise scheduler)
            resource_manager: ResourceManager instance
            state_machine: StateMachine instance
        """
        
    def init(self) -> Dict[str, Any]:
        """
        Engine'i başlatır, run_id üretir, initial checks yapar.
        
        Returns:
            {
                "run_id": str,
                "engine_status": Dict[str, Any],
                "init_success": bool
            }
        """
        
    def train_step(self, batch: Dict[str, Any], global_step: int) -> Dict[str, Any]:
        """
        Tek bir training step gerçekleştirir.
        
        Args:
            batch: Dataloader'dan gelen batch
            global_step: Global step sayacı
            
        Returns:
            {
                "loss": float,
                "step_success": bool,
                "oom_triggered": bool,
                "gpu_mem_peak_mb": int,
                "step_time_ms": float
            }
        """
        
    def resume(self, checkpoint_path: str) -> Dict[str, Any]:
        """
        Checkpoint'ten devam eder.
        
        Args:
            checkpoint_path: Checkpoint dosya yolu
            
        Returns:
            {
                "resume_success": bool,
                "last_step": int,
                "last_epoch": int
            }
        """
        
    def save_checkpoint(self, path: str, step: int, epoch: int) -> None:
        """Checkpoint kaydeder."""
        
    def get_status(self) -> Dict[str, Any]:
        """
        Mevcut engine durumunu döndürür.
        
        Returns:
            engine_status dict
        """
```

#### 1️⃣ Engine → Scheduler Protokolü

Engine her step'te çağırır:

```python
timestep = scheduler.get_timestep(global_step, latents.shape[0], latents.device)
noise = scheduler.sample_noise(latents)

pred = adapter.forward(
    latents=latents,
    timesteps=timestep,
    noise=noise,
    tile_config=tile_config,
    config=config
)

loss = adapter.compute_loss(
    pred,
    latents,
    noise,
    timestep,
    config
)
```

**Zorunlu scheduler metotları:**

```python
class BaseScheduler(ABC):
    @abstractmethod
    def get_timestep(self, step: int, batch_size: int, device: torch.device) -> torch.Tensor:
        """
        global_step'e göre bir timestep tensorü döndürür.
        Shape: [batch_size], dtype: torch.int64 veya modelin timestep tipi.
        """

    @abstractmethod
    def sample_noise(self, shape: Tuple[int, ...], device: torch.device, dtype: torch.dtype, 
                     generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """
        Latent ile aynı boyutta Gaussian noise üretir.
        """

    @abstractmethod
    def get_noise_schedule(self, total_steps: int) -> List[float]:
        """
        Tüm eğitim için noise schedule listesi döner (beta/alpha değerleri).
        Engine loop başlangıcında veya profiling sırasında çağrılır.
        """

    @abstractmethod
    def update(self, loss: torch.Tensor, optimizer: torch.optim.Optimizer) -> None:
        """
        Noise sample eder.
        
        Args:
            shape: [B, C, H, W] noise shape
            device: Target device
            dtype: Target dtype
            generator: Random generator (reproducibility için)
            
        Returns:
            [B, C, H, W] noise tensor (randn sampled)
            
        Note: Farklı scheduler'lar farklı noise distribution kullanabilir
        (örn: DDPM → standard normal, rectified flow → uniform)
        """

    @abstractmethod
    def update(self, scheduler_state: Dict[str, Any]) -> None:
        """Eğitim ilerledikçe internal state güncellemesi."""

    @abstractmethod
    def reset(self) -> None:
        """Scheduler state'ini resetler."""

    @abstractmethod
    def notify_precision_change(self, new_dtype: torch.dtype) -> None:
        """
        Precision değiştiğinde çağrılır.
        FP8 desteklemeyen scheduler'lar new_dtype == torch.uint8
        durumunda hiçbir şey yapmayabilir.
        """
```

**Engine çağrısı:**

```python
timestep = scheduler.get_timestep(global_step, latents.shape[0], latents.device)
noise = scheduler.sample_noise(latents)
```

Tüm scheduler tipleri (DDIM, Euler, Heun, Flow, SD3 özel scheduler) aynı base interface ile çalışacak.

**Not:** Bu blueprint'te scheduler ve sampler farklı yapılardır; scheduler eğitim içindir, sampler inference içindir. Eğitim boyunca SAMPLER asla kullanılmaz. İnference boyunca SCHEDULER asla kullanılmaz.

#### 2️⃣ Engine → Resource Manager Protokolü

**Resource Manager Zorunlu API:**

```python
class ResourceManager:
    def __init__(self, config: Dict[str, Any], precision_manager, state_machine):
        """
        VRAM ve kaynak yönetimi.
        
        Args:
            config: Merged config
            precision_manager: PrecisionManager instance
            state_machine: StateMachine instance
        """
        
    def pre_step(self) -> Dict[str, Any]:
        """
        Her step öncesi çağrılır, mevcut kaynak stratejisini döndürür.
        
        Returns:
            {
                "precision": str,
                "tiling_enabled": bool,
                "microbatch": int,
                "grad_accum": int,
                "resolution": Optional[tuple[int, int]],
                "freeze_blocks": Optional[FreezeConfig],
                "vae_offload": Optional[str],
                "extra": Dict[str, Any]
            }
        """
        
    def post_step(self, report: Dict[str, Any]) -> None:
        """
        Step sonrası raporlama ve adaptasyon.
        
        Args:
            report: {
                "step_success": bool,
                "oom_triggered": bool,
                "gpu_mem_peak_mb": int,
                "gpu_mem_used_mb": int,
                "step_time_ms": float
            }
        """
        
    def trigger_oom_recovery(self) -> None:
        """OOM durumunda çağrılır, fallback chain başlatır."""
        
    def reset(self) -> None:
        """Yeni run başında iç state'i resetler."""
```

Resource Manager, her step'in başında çalışır:

```python
resource_manager.pre_step() -> Dict[str, Any]
```

**Döndüğü şey (PRECISE DICT ŞEMASI):**

```python
{
  "precision": str,                        # "fp32" | "bf16" | "fp16" | "fp8"
  "tiling_enabled": bool,
  "microbatch": int,
  "grad_accum": int,
  "resolution": Optional[tuple[int, int]],
  "freeze_blocks": Optional[FreezeConfig],
  "vae_offload": Optional[str],           # "none" | "cpu" | "disk"
  "extra": Dict[str, Any]
}
```

**Engine → PrecisionManager → Adapter → Scheduler sırası:**

```python
prec_str = pre["precision"]
dtype = precision_manager.str_to_dtype(prec_str)
adapter.set_precision(dtype)
scheduler.notify_precision_change(dtype)
```

Engine bu output'u doğrudan adapter'a aktarır.

**Resource Manager zorunlu metod imzaları:**

- `pre_step() -> Dict[str, Any]`
- `post_step(report: Dict[str, Any]) -> None`

**post_step report şeması:**

```python
{
  "step_success": bool,           # OOM yok, NaN/Inf yok, loss hesaplandı
  "oom_triggered": bool,         # Step sırasında OOM yakalandı mı
  "gpu_mem_peak_mb": int,        # Bu step süresince görülen en yüksek VRAM
  "gpu_mem_used_mb": int,        # Step sonunda anlık VRAM
  "step_time_ms": float
}
```

**adapter_report() alan anlamları:**

```python
{
  "unet_time_ms": float,         # sadece UNet forward süresi
  "vae_time_ms": float,          # encode+decode toplam süresi
  "gpu_mem_max_mb": int,         # Training loop boyunca adapter'in bildiği maksimum VRAM
  "gpu_mem_peak_mb": int         # Sadece UNet forward sırasında peak
}
```

ResourceManager, `gpu_mem_peak_mb`/`gpu_mem_used_mb` için `utils.vram_probe` kullanır; adapter_report ayrı "ince" metrik sağlar.

#### 3️⃣ Resource Manager Geri Bildirim Döngüsü (Feedback Loop)

**Step sonunda:**

```python
resource_manager.post_step({
    "step_success": True,
    "oom_triggered": False,
    "gpu_mem_peak_mb": peak_vram,
    "gpu_mem_used_mb": current_vram,
    "step_time_ms": time_ms
})
```

**Eğer VRAM + OOM + time + nan → eşik aşılırsa:**

- precision düşürme
- resolution düşürme
- microbatch azaltma
- grad_accum arttırma
- tiling açma
- cpu offload

otomatik tetiklenir.

Bu kural tüm modeller için zorunludur.

#### 4️⃣ Engine ↔ State Machine

**engine_status: Dict[str, Any] (Kesin Şema)**

```python
{
    "step_success": bool,              # Step başarılı mı
    "oom_count": int,                  # Toplam OOM sayısı
    "precision_downgraded": bool,      # Precision reduce edildi mi
    "warmup_complete": bool,           # WU bitti mi
    "current_state": str,               # INIT/WARMUP/TRAINING/...
    "gpu_mem_peak": int,                # MB
    "gpu_mem_used": int,                # MB
    "step_time_ms": float
}
```

**Engine şu koşulları state'e raporlar:**

- step başarısız → `OOM_RECOVERY` (Action.ENTER_OOM_RECOVERY)
- precision downgrade sonrası kötüleşme → `DEGRADED_TRAINING` (Action.APPLY_DEGRADED_MODE)
- üst üste 3 OOM → `ERROR_FATAL` (Action.ERROR_FATAL)
- warmup iyi → `TRAINING` (Action.START_TRAINING)

**State Machine her step'te şöyle bir karar üretir:**

```python
action = state_machine.next(engine_status)
```

**Action enum:**

```python
class Action(Enum):
    START_TRAINING = 1
    CONTINUE = 2
    ENTER_OOM_RECOVERY = 3
    APPLY_PRECISION_DOWNGRADE = 4
    APPLY_DEGRADED_MODE = 5
    ERROR_FATAL = 6
    RETRY_STEP = 7
    RESTART_OPTIMIZER = 8
    RELOAD_EMA = 9
    LOWER_LR = 10
    RESUME_FROM_SNAPSHOT = 11
```

**Not:** Blueprint içindeki tüm "Action.OOM_RECOVERY" referansları artık `Action.ENTER_OOM_RECOVERY` olarak geçer.

**Engine bu action'ı uygular:**

- retry step
- restart optimizer
- reload exponential moving average
- lower lr
- resume from snapshot

#### 5️⃣ Scheduler ↔ Precision Manager

**Precision değiştiğinde:**

```python
scheduler.notify_precision_change(new_dtype)
```

Bazı scheduler'lar (ör. SD3 flow scheduler):

- fp8 desteklemez → fallback edilmelidir.

#### 6️⃣ Adapter ↔ Resource Manager

**Adapter, resource manager'ın kararlarını aynen uygular:**

- precision değiştir
- tiling aç
- VAE CPU offload kullan
- freeze blocks yap
- microbatch moduna geç
- noise mode değiştir

**adapter_report() Çağrı Noktası:**

Engine her training step sonunda şu sırayla çalışır:

1. `loss.backward()`
2. `optimizer_step()`
3. `adapter_report = adapter.adapter_report()`
4. `resource_manager.post_step(step_report)`
5. `stability_manager.update(step_report, adapter_report)`

`adapter_report()` sadece training sırasında çağrılır; eval-only modlarda çağrı opsiyoneldir.

**Geri bildirim döngüsünde adapter şunu raporlar:**

```python
adapter_report = adapter.adapter_report()
# Zorunlu alanlar:
{
   "unet_time_ms": float,
   "vae_time_ms": float,
   "gpu_mem_max_mb": int,
   "gpu_mem_peak_mb": int
}
```

Resource manager bunu alıp yeniden ayar yapar.

**ENGINE STATE FIELD bağlama:**

`engine_status.current_state`, state_machine'in mevcut state'ini yansıtır.
Çift state yönetimi yoktur; kaynak tek state_machine'dir.

**engine_status ve adapter_report() Eval Davranışı:**

`engine_status`:
- İlk oluşturma sorumluluğu `core/engine.py`'dedir
- `state_machine`, sadece `engine_status["current_state"]` alanını ve state'e bağlı sayaçları günceller

`adapter_report()`:
- **Default:** Sadece training sırasında çağrılır
- Eval modunda çağrılmak istenirse:
  - Config: `eval.collect_vram_stats = true` olmalıdır
  - Bu durumda eval sırasında da `adapter_report()` çağrılır ve VRAM metrikleri eval log'una eklenir

---

## 📝 Notlar

- Bu plan, sistemin tamamlanmış ve final versiyonunu hedeflemektedir
- Tüm modüller birbirinden bağımsız ve modüler olarak tasarlanmıştır
- Model bağımsızlığı garantisi sayesinde yeni model aileleri kolayca eklenebilir
- VRAM adaptif sistem sayesinde düşük VRAM'lı sistemlerde de çalışabilir
- Plugin sistemi ile özelleştirme kolaylaştırılmıştır
- **Sandbox Runtime** sayesinde ana sistem hiç etkilenmez, tam izolasyon sağlanır
- **Self-test & Auto-repro** ile hata ayıklama ve performans optimizasyonu otomatikleştirilmiştir
- **Performans Otomasyonu** ile optimum ayarlar otomatik belirlenir
- **CLI komutları** kısa ve çizgisiz olarak tasarlanmıştır (kullanıcı dostu)

