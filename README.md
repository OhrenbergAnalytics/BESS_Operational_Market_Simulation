# Operational market simulation of a BESS

Open-source simulation of a battery energy storage system (BESS) that trades on historical German energy and reserve
markets like a real market participant. The simulated BESS decides at each gate with the information published until
then, bids under the actual market rules, and physically delivers what it has sold. The result is the revenue an
operator can realise, as opposed to the revenue potential reported by revenue indices.

Markets: frequency containment reserve (FCR), automatic frequency restoration reserve (aFRR, capacity and energy),
day-ahead auction, intraday auctions IDA1-3, continuous intraday trading, imbalance settlement (reBAP).

This repository accompanies the paper *Open-source operational market simulation for battery energy storage systems:
realisable revenue compared with revenue indices* (Ohrenberg and Dietrich, Technische Universität Berlin).

## Quick start

```
python -m venv .venv
.venv\Scripts\python -m pip install -e .          # Windows   (Linux/macOS: .venv/bin/python -m pip install -e .)
.venv\Scripts\python main.py
```

`main.py` simulates one week (12. to 18. May 2025) of a 1 MW / 2 MWh BESS with the baseline strategy and then opens
an interactive dashboard in the browser. The simulation solves about 125 optimisation problems, one per market gate,
and takes about 20 minutes on a laptop. A progress bar in the terminal shows the share done and the remaining time. `python main.py --dashboard-only` rebuilds
the dashboard from the last run.

## What the dashboard shows

![Dashboard of the demo week](docs/dashboard.png)

* KPIs of the week: net result, revenue by market, equivalent full cycles per day against the warranty limit, aFRR
  energy delivered, imbalance volume
* revenue by market and day, total by market
* for the selected day, on one time axis: state of charge, traded schedule and grid power with the reserve held,
  traded position by market, FCR and aFRR activation, aFRR capacity bids against the German auction result, and the
  revenue of the day by market. Hovering over a chart lists all values of that quarter hour, including prices and the
  own aFRR energy bids.

## Data

`data/demo` holds prepared data for the simulated week plus four weeks of history for the forecasts:

* **real public data**: FCR and aFRR capacity results and the anonymous aFRR energy bids (regelleistung.net), grid
  frequency, German aFRR setpoint and the imbalance price reBAP (netztransparenz.de), aFRR cross-border marginal
  prices (ENTSO-E)
* **synthetic data** for the day-ahead auction, the intraday auctions and continuous intraday trading. The real data
  are licensed by EPEX SPOT and cannot be shared, so revenues from these markets in the demo are not real.

Sources and file layout: [data/demo/SOURCES.md](data/demo/SOURCES.md).

### Running with real EPEX SPOT data

With access to EPEX SPOT market data, the same model runs on the real energy markets. Follow the steps in
[configs/epex_template.yaml](configs/epex_template.yaml) and run `python main.py --config configs/epex_template.yaml`.
Markets without data can also be removed from the `market` block of the configuration, the strategy then trades only
in the remaining markets.

## Configuration

Everything is set in YAML ([configs/demo.yaml](configs/demo.yaml)): period, asset and warranty
([configs/assets](configs/assets), [configs/warranty](configs/warranty)), data, market rules and strategy. Values can
carry a status and a note, entries marked `status: assumption` are listed in the manifest of every run. Each run writes
`results/<experiment>/<variant>/` with telemetry per quarter hour, fills, cash flows, solver decisions, cycles per day
and a manifest with all assumptions and KPIs.

## Structure

```
src/besslab/
  adapters/      readers for provider files and the prepared data, synthetic data generators
  data/          versioned time-series store, strategies only see data published before the decision time
  markets/       auction, capacity (FCR, aFRR), continuous intraday market, versioned market rules
  strategies/    decision model (one MILP for every gate, HiGHS solver), cycle budget
  forecasting/   price, activation and capacity bid forecasts
  controllers/   reserve delivery at one-second resolution
  plant/         BESS model and cycle counting from physical flows
  settlement/    cash flows and imbalance settlement
  engine/        event loop in quarter-hour steps
  evaluation/    KPIs and dashboards
main.py          demo run and dashboard
tests/           test suite on synthetic data (pip install -e .[dev], then pytest)
```

## Licence

Code: MIT, see [LICENSE](LICENSE). The data in `data/demo` remain subject to the terms of use of their sources.
