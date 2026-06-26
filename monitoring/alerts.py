import asyncio
import logging
import smtplib
import json
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from typing import Dict, Optional, Callable
from pathlib import Path

logger = logging.getLogger(__name__)


class AlertManager:
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self._rate_limits = {}
        self._rate_window = timedelta(minutes=15)
        self.handlers = []

        self._setup_handlers()

    def _setup_handlers(self):
        self.handlers.append(ConsoleHandler())

        log_dir = Path(self.config.get('log_dir', 'logs'))
        log_dir.mkdir(exist_ok=True)
        self.handlers.append(LogFileHandler(str(log_dir / 'alerts.log')))

        email_cfg = self.config.get('email')
        if email_cfg and email_cfg.get('enabled'):
            self.handlers.append(EmailHandler(
                smtp_host=email_cfg.get('smtp_host', 'localhost'),
                smtp_port=email_cfg.get('smtp_port', 587),
                username=email_cfg.get('username'),
                password=email_cfg.get('password'),
                from_addr=email_cfg.get('from_addr'),
                to_addrs=email_cfg.get('to_addrs', []),
                use_tls=email_cfg.get('use_tls', True),
            ))

        webhook_cfg = self.config.get('webhook')
        if webhook_cfg and webhook_cfg.get('enabled'):
            self.handlers.append(WebhookHandler(
                url=webhook_cfg.get('url'),
                headers=webhook_cfg.get('headers', {}),
            ))

    def _check_rate_limit(self, event_type: str) -> bool:
        now = datetime.now()
        last = self._rate_limits.get(event_type)
        if last and (now - last) < self._rate_window:
            return False
        self._rate_limits[event_type] = now
        return True

    async def send(self, event_type: str, message: str, severity: str = 'info', **kwargs):
        if not self._check_rate_limit(event_type):
            return

        alert = {
            'type': event_type,
            'severity': severity,
            'message': message,
            'timestamp': datetime.now().isoformat(),
            **kwargs
        }

        for handler in self.handlers:
            try:
                if asyncio.iscoroutinefunction(handler.handle):
                    await handler.handle(alert)
                else:
                    handler.handle(alert)
            except Exception as e:
                logger.error(f"Alert handler {type(handler).__name__} failed: {e}")

    async def regime_change(self, old_regime, new_regime, **kwargs):
        await self.send(
            'regime_change',
            f"Regime change: {old_regime} -> {new_regime}",
            severity='info',
            old_regime=old_regime,
            new_regime=new_regime,
            **kwargs
        )

    async def circuit_breaker(self, active: bool, threshold: int = None, **kwargs):
        status = "ACTIVATED" if active else "RESET"
        msg = f"Circuit breaker {status}"
        if threshold:
            msg += f" (threshold: {threshold})"
        await self.send('circuit_breaker', msg, severity='warning' if active else 'info', **kwargs)

    async def large_pnl(self, pnl: float, threshold: float, **kwargs):
        await self.send(
            'large_pnl',
            f"Large P&L: ${pnl:+.2f} (threshold: ${threshold:.2f})",
            severity='warning',
            pnl=pnl,
            pnl_threshold=threshold,
            **kwargs
        )

    async def data_feed_down(self, **kwargs):
        await self.send('data_feed_down', "Data feed connection lost", severity='critical', **kwargs)

    async def data_feed_recovered(self, **kwargs):
        await self.send('data_feed_recovered', "Data feed connection restored", severity='info', **kwargs)

    async def api_lost(self, api_name: str = 'Alpaca', **kwargs):
        await self.send('api_lost', f"{api_name} API connection lost", severity='critical', **kwargs)

    async def api_recovered(self, api_name: str = 'Alpaca', **kwargs):
        await self.send('api_recovered', f"{api_name} API connection restored", severity='info', **kwargs)

    async def hmm_retrained(self, days_old: int = None, **kwargs):
        msg = "HMM model retrained"
        if days_old is not None:
            msg += f" (previous model was {days_old} days old)"
        await self.send('hmm_retrained', msg, severity='info', **kwargs)

    async def flicker_exceeded(self, flicker_rate: float, threshold: float, **kwargs):
        await self.send(
            'flicker_exceeded',
            f"Flicker rate {flicker_rate:.2f} exceeded threshold {threshold:.2f}",
            severity='warning',
            flicker_rate=flicker_rate,
            flicker_threshold=threshold,
            **kwargs
        )

    async def error(self, message: str, **kwargs):
        await self.send('error', message, severity='error', **kwargs)

    async def critical(self, message: str, **kwargs):
        await self.send('critical', message, severity='critical', **kwargs)


class BaseHandler:
    def handle(self, alert: Dict):
        raise NotImplementedError


class ConsoleHandler(BaseHandler):
    def handle(self, alert: Dict):
        icon = {'info': 'ℹ️', 'warning': '⚠️', 'error': '❌', 'critical': '🚨'}
        level = alert.get('severity', 'info')
        print(f"{icon.get(level, 'ℹ️')} [{alert['type']}] {alert['message']}")


class LogFileHandler(BaseHandler):
    def __init__(self, filepath: str):
        self.filepath = filepath
        self._ensure_file()

    def _ensure_file(self):
        Path(self.filepath).parent.mkdir(exist_ok=True)
        if not Path(self.filepath).exists():
            Path(self.filepath).touch()

    def handle(self, alert: Dict):
        with open(self.filepath, 'a', encoding='utf-8') as f:
            f.write(json.dumps(alert, default=str) + '\n')


class EmailHandler(BaseHandler):
    def __init__(self, smtp_host: str, smtp_port: int,
                 username: str = None, password: str = None,
                 from_addr: str = None, to_addrs: list = None,
                 use_tls: bool = True):
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.username = username
        self.password = password
        self.from_addr = from_addr
        self.to_addrs = to_addrs or []
        self.use_tls = use_tls

    def handle(self, alert: Dict):
        if not self.to_addrs:
            return
        try:
            msg = MIMEText(
                f"Type: {alert['type']}\n"
                f"Severity: {alert['severity']}\n"
                f"Message: {alert['message']}\n"
                f"Time: {alert['timestamp']}\n"
            )
            msg['Subject'] = f"[Trading Alert] {alert['type']} - {alert['severity']}"
            msg['From'] = self.from_addr
            msg['To'] = ', '.join(self.to_addrs)

            with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
                if self.use_tls:
                    server.starttls()
                if self.username and self.password:
                    server.login(self.username, self.password)
                server.send_message(msg)
        except Exception as e:
            logger.error(f"Email alert failed: {e}")


class WebhookHandler(BaseHandler):
    def __init__(self, url: str, headers: Dict = None):
        self.url = url
        self.headers = headers or {}

    def handle(self, alert: Dict):
        try:
            import requests
            requests.post(
                self.url,
                json=alert,
                headers={**self.headers, 'Content-Type': 'application/json'},
                timeout=10
            )
        except ImportError:
            logger.warning("requests library not available for webhook alerts")
        except Exception as e:
            logger.error(f"Webhook alert failed: {e}")
