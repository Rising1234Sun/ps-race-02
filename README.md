# ps-race-02

Competition entry for `predicted-stocks-race-01`.

## Layout

- `main.py`: offline sandbox entrypoint that copies `PREDICTED.json` to `/output/PREDICTED.json`.
- `PREDICTED.json`: signed bind-by-receipt record.
- `python/bind.py`: bind-by-receipt helper.
- `python/quotes.py`: external US equities market data fetcher.
- `python/strategy.py`: intraday signal and portfolio sizing module.
- `python/bot.py`: live execution runner.
