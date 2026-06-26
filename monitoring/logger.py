import json
import logging
import logging.handlers
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional


class JsonFormatter(logging.Formatter):
    def __init__(self, extra_fields: Optional[Dict] = None):
        super().__init__()
        self.extra_fields = extra_fields or {}

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, 'regime'):
            log_entry['regime'] = record.regime
        if hasattr(record, 'probability'):
            log_entry['probability'] = record.probability
        if hasattr(record, 'equity'):
            log_entry['equity'] = record.equity
        if hasattr(record, 'positions'):
            log_entry['positions'] = record.positions
        if hasattr(record, 'daily_pnl'):
            log_entry['daily_pnl'] = record.daily_pnl
        if hasattr(record, 'symbol'):
            log_entry['symbol'] = record.symbol
        if hasattr(record, 'order_id'):
            log_entry['order_id'] = record.order_id
        log_entry.update(self.extra_fields)
        return json.dumps(log_entry, default=str)


class StructuredLogger:
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)

        self._loggers = {}

        configs = {
            'main':   {'file': 'main.log',   'level': logging.INFO},
            'trades': {'file': 'trades.log', 'level': logging.INFO},
            'alerts': {'file': 'alerts.log', 'level': logging.WARNING},
            'regime': {'file': 'regime.log', 'level': logging.INFO},
        }

        for name, cfg in configs.items():
            logger = logging.getLogger(f'structured.{name}')
            logger.setLevel(cfg['level'])
            logger.handlers.clear()
            handler = logging.handlers.RotatingFileHandler(
                self.log_dir / cfg['file'],
                maxBytes=10 * 1024 * 1024,
                backupCount=30,
                encoding='utf-8'
            )
            handler.setFormatter(JsonFormatter())
            handler.setLevel(cfg['level'])
            logger.addHandler(handler)
            logger.propagate = False
            self._loggers[name] = logger

    def _log(self, name: str, level: int, message: str, **kwargs):
        logger = self._loggers.get(name)
        if not logger:
            return
        record = logger.makeRecord(
            logger.name, level, '', 0, message, (), None
        )
        for k, v in kwargs.items():
            setattr(record, k, v)
        logger.handle(record)

    def main(self, message: str, **kwargs):
        self._log('main', logging.INFO, message, **kwargs)

    def trade(self, symbol: str, action: str, quantity: float, price: float, order_id: str = None, **kwargs):
        self._log('trades', logging.INFO,
                  f"{action.upper()} {quantity} {symbol} @ {price:.2f}",
                  symbol=symbol, **kwargs)

    def alert(self, message: str, **kwargs):
        self._log('alerts', logging.WARNING, message, **kwargs)

    def regime_change(self, old_regime, new_regime, probability: float, **kwargs):
        self._log('regime', logging.INFO,
                  f"Regime change: {old_regime} -> {new_regime} (p={probability:.2f})",
                  regime=new_regime, probability=probability, **kwargs)

    def error(self, message: str, **kwargs):
        self._log('main', logging.ERROR, message, **kwargs)

    def warning(self, message: str, **kwargs):
        self._log('main', logging.WARNING, message, **kwargs)
