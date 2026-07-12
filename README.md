# LSTM-MPC Portfolio Pipeline Revision

Repositori ini adalah versi revisi dan pembersihan dari pipeline skripsi untuk prediksi return saham LQ45 dengan LSTM dan optimasi portofolio.

## Status

Kode ini sudah diarahkan mengikuti audit metodologis utama:

- Target LSTM memakai log-return harian.
- Rekonstruksi harga memakai `exp(cumsum(log_return))`.
- Inferensi forward memakai latest 60-day window tanpa membutuhkan target masa depan.
- Seleksi model forward memakai metric validation jika tersedia.
- Split training memakai chronological date split dengan embargo saat periode data mencukupi.
- Optimizer portofolio memakai covariance, turnover penalty, dan opsi cash.
- MPC output menambahkan common-universe audit, baseline pembanding, transaction cost, dan lot rounding.
- Walk-forward scaffold tersedia untuk tabel prediksi multi-origin.
- File legacy dan duplikasi modul lama sudah dibersihkan.

Kode ini belum mengklaim MPC receding-horizon penuh. Optimizer saat ini lebih tepat disebut constrained mean-variance portfolio optimization dengan cash dan turnover penalty.

## Struktur

```text
main_torch.py                  # entry point training dan forward prediction LSTM
config.py                      # konfigurasi global LSTM dan protokol split
utils/preprocess_sentimen.py   # preprocessing, return, sequence audit, split, latest-window
utils/train_optuna_sentimen.py # training per ticker, fitur, horizon
utils/predict_sentimen_torch.py# seleksi model dan forward prediction
utils/optuna.py                # tuning dan training helper

MPC/main.py                    # entry point optimasi portofolio
MPC/config.py                  # konfigurasi portofolio dan eksekusi
MPC/optimizer/mpc.py           # optimizer portofolio
MPC/evaluation/backtest.py     # evaluasi realized portfolio
MPC/walk_forward.py            # scaffold walk-forward untuk prediksi multi-origin
MPC/utils/*                    # loader, baseline, execution, universe, risk, plotting, save output

tests/test_core_pipeline.py    # smoke tests untuk fondasi pipeline
```

## Protokol Data

Konfigurasi utama ada di `config.py`:

- Data historis: `2015-03-02` sampai `2025-02-28`
- Tanggal keputusan pertama: `2025-03-03`
- Train end: `2022-12-31`
- Validation end: `2024-06-30`
- Test end: `2025-02-28`
- Embargo antar split: `22` hari kalender
- Input window: `60` hari bursa
- Horizon default: `22` dan `44` hari

Jika split tanggal menghasilkan train/validation kosong untuk saham tertentu, kode fallback ke ratio split dan menandai mode sebagai `ratio_fallback`.

## Cara Cek Cepat

```powershell
python -m compileall .
python tests\test_core_pipeline.py
```

## Training LSTM

Contoh pilot 2 saham dan 1 subset fitur:

```powershell
python main_torch.py train-each --data_dir ..\Data\Saham --out_dir models_pilot --tickers BBCA BBRI --subset OHLVC_LAG OHLVC_LAG_SENT --sentiment_path ..\Data\Sentimen\daily_sentiment_final.csv
```

Saran audit: jalankan pilot kecil dulu sebelum full rerun.

## Forward Prediction

```powershell
python main_torch.py predict-forward --summary_file models_pilot\ALL_training_results.xlsx --data_dir ..\Data\Saham --sentiment_path ..\Data\Sentimen\daily_sentiment_final.csv --out_dir predictions_forward_pilot --horizons 22
```

## Portfolio Optimization

Jalankan dari folder `MPC`. Output Excel akan berisi sheet utama, `Summary`, `universe_audit`, `baselines`, dan `execution`:

```powershell
cd MPC
python main.py --capital 100000000 --out-dir mpc_results
```

## Catatan Akademik

Hasil lama tidak boleh langsung dipakai sebagai hasil final setelah revisi kode ini. Eksperimen perlu dijalankan ulang, minimal pilot terlebih dahulu, lalu full rerun jika pemeriksaan split, latest-window, cumulative return, dan optimizer sudah lolos.

Baseline, transaction cost, dan lot rounding sudah tersedia untuk audit ekonomi awal. Walk-forward/receding-horizon penuh tetap membutuhkan prediksi historis multi-origin, bukan hanya satu file forward prediction terbaru.
