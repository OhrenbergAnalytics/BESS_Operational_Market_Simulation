# Demo data: sources

All files are prepared for the model (canonical series in parquet, one-second and four-second arrays as `.npy` with a
`.json` sidecar that holds the UTC start of the grid). They cover the local days 21.04.2025 to 18.05.2025: four weeks of
history for the forecasts, then the simulated week 12.05. to 18.05.2025.

| File | Content | Source |
|---|---|---|
| `public_series.parquet` | FCR capacity price per 4-h block (`fcr_price_de`), aFRR capacity marginal and average price per 4-h block and direction (`afrr_cap_*`) | regelleistung.net, Datacenter, tendering files (RESULT_OVERVIEW_CAPACITY_MARKET_FCR / _aFRR) |
| `public_series.parquet` | imbalance price reBAP per quarter hour (`rebap_long`, `rebap_short`) | netztransparenz.de, Ausgleichsenergiepreis reBAP |
| `frequency_1s.npy` | grid frequency, one value per second | netztransparenz.de, Daten Regelreserve, sekündliche Daten |
| `afrr_setpoint_1s.npy` | German aFRR setpoint (SRL_Soll), MW per second | netztransparenz.de, Daten Regelreserve, sekündliche Daten |
| `afrr_merit_order/` | merit order of the anonymous German aFRR energy bids per quarter hour (price key, cumulative MW) | regelleistung.net, Datacenter (RESULT_LIST_ANONYM_ENERGY_MARKET_aFRR) |
| `afrr_cbmp_4s.npy` | aFRR cross-border marginal prices (PICASSO), up and down, every 4 s, German area | ENTSO-E Transparency Platform |
| `synthetic_epex_series.parquet` | **synthetic** day-ahead (hourly) and intraday auction IDA1-3 (15 min) prices | generated, not market data |
| `synthetic_idc_trades/` | **synthetic** continuous intraday trades per delivery day | generated, not market data |

The real day-ahead, intraday auction and continuous intraday data are licensed by EPEX SPOT
(https://webshop.eex-group.com/epex-spot-public-market-data) and cannot be shared. `configs/epex_template.yaml`
shows how to run the model with your own EPEX SPOT files.

Please respect the terms of use of the data providers when you reuse these files.
