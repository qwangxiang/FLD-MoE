# Dataset

`dataset.csv` contains anonymized 15-minute day-ahead electricity spot market observations from a provincial market in China covering **2025-01-01 to 2026-04-30**. The file is UTF-8 with BOM and comprises **46,560 rows** across **485 complete calendar days** (96 intervals per day), provided in raw form without resampling, interpolation, column removal, or pre-normalization.

## Column Schema

Original Chinese column headers are preserved in `dataset.csv` to maintain exact compatibility with the feature pipeline:

| Column | Description | Unit |
| --- | --- | --- |
| `时间` | Local timestamp, 15-minute interval, timezone-naive | — |
| `日前电价(元/MWh)` | Day-ahead electricity price (target) | CNY/MWh |
| `新能源预测(MW)` | Day-ahead renewable generation forecast (wind + solar) | MW |
| `风电预测(MW)` | Day-ahead wind power forecast | MW |
| `光伏预测(MW)` | Day-ahead solar power forecast | MW |
| `负荷预测(MW)` | Day-ahead system load forecast | MW |
| `联络线预测(MW)` | Day-ahead tie-line power forecast | MW |
| `发电总出力预测(MW)` | Day-ahead total generation forecast | MW |
| `非市场机组预测出力(MW)` | Day-ahead non-market unit output forecast | MW |
| `水电预测(MW)` | Day-ahead hydropower forecast | MW |
| `2米气温_01` – `_04` | 2-m temperature forecasts at four anonymized locations | °C |
| `2米露点温度_01` – `_04` | 2-m dew-point temperature forecasts at four anonymized locations | °C |
| `100米风速_01` – `_04` | 100-m wind speed forecasts at four anonymized locations | m/s |
| `短波总辐射_01` – `_04` | Shortwave radiation forecasts at four anonymized locations | W/m² |

## Validation & Reproducibility

At runtime, the loader strictly verifies column names and ordering, finiteness, complete 96-interval calendar days, 15-minute continuity, and compliance with the prevailing administrative price limits (`[40, 1000]` CNY/MWh in 2025; `[0, 1000]` CNY/MWh in 2026). No missing values are silently imputed or reordered. Each training run records the SHA-256 digest of `dataset.csv` in `run.json`.

## License

This anonymized dataset is released under the [MIT License](../LICENSE), the same license as the repository.
