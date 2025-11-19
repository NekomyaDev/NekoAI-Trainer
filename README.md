# NekoAI Trainer

Bu depo `Plan.md` dosyasında tanımlanan NEKO Trainer mimarisinin referans bir uygulamasını içerir. Kod tabanı, tam izole sandbox runtime, katmanlı konfigürasyon sistemi ve state-machine tabanlı eğitim motoru için temel bir iskelet sağlar.

## Özellikler

- Typer tabanlı CLI (`neko`) ile planlanan tüm komutlar (`train`, `traindry`, `resume`, `prepare-cache`, `diagnose`, `profile`, `installdry`, `report`, `eval`, `sandboxmake`, `sandboxclean`).
- `neko_trainer/sandbox` modülü sandbox dizin yapısını (`bin`, `lib`, `cache`, `logs`, `configs`, `snapshots`) otomatik olarak oluşturur ve modlara göre (`clean`, `persistent`, `layered`) manifest üretir.
- `neko_trainer/config/loader.py` katmanlı config birleşimini (Model Defaults → VRAM Profile → User Config → Pattern) uygular.
- `core/engine.py` + `core/state_machine.py` planın öngördüğü state machine ve `Action` enumunu içerir, JSON logları üretir.
- `reports/run_summary.py`, websocket protokolü ve run registry gibi ek modüller plan eklerinde verilen şemaları takip eder.

## Hızlı Başlangıç

```bash
pip install -e .
neko train --config-path example.config.yaml --mode persistent
```

Yukarıdaki komut sandbox dizinini `.neko_sandbox/` altında oluşturur, sahte bir eğitim koşusu simüle eder ve `logs/<run_id>/run_summary.json` dosyasını üretir.

## Konfigürasyon

`example.config.yaml` dosyası temel bir kullanıcı konfigürasyon örneği sunar. VRAM profil dosyaları JSON formatındadır, `--vram-profile path/to/profile.json` ile geçilebilir.
