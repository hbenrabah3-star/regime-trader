import asyncio
from datetime import datetime
from typing import Dict, List, Optional

from rich.align import Align
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text


class Dashboard:
    def __init__(self, refresh_interval: float = 5.0):
        self.refresh_interval = refresh_interval
        self.console = Console()
        self.layout = Layout()

        self.regime_data = {
            'regime': 'N/A',
            'probability': 0.0,
            'stability_bars': 0,
            'flicker': 0,
            'uncertainty': False,
        }
        self.portfolio_data = {
            'equity': 0.0,
            'daily_pnl': 0.0,
            'daily_pnl_pct': 0.0,
            'allocation': 0.0,
            'leverage': 1.0,
        }
        self.positions_data = []
        self.recent_signals = []
        self.risk_data = {
            'daily_dd': 0.0,
            'max_daily_dd': 3.0,
            'from_peak_dd': 0.0,
            'max_from_peak': 10.0,
        }
        self.system_data = {
            'data_feed': 'N/A',
            'api_latency': 0,
            'hmm_age': 'N/A',
            'mode': 'N/A',
        }
        self.max_signals = 5

    def update_regime(self, regime, probability: float, stability_bars: int, flicker: float, uncertainty: bool):
        self.regime_data.update({
            'regime': regime,
            'probability': probability,
            'stability_bars': stability_bars,
            'flicker': flicker,
            'uncertainty': uncertainty,
        })

    def update_portfolio(self, equity: float, daily_pnl: float, allocation: float, leverage: float):
        daily_pnl_pct = (daily_pnl / (equity - daily_pnl)) * 100 if (equity - daily_pnl) != 0 else 0.0
        self.portfolio_data.update({
            'equity': equity,
            'daily_pnl': daily_pnl,
            'daily_pnl_pct': daily_pnl_pct,
            'allocation': allocation,
            'leverage': leverage,
        })

    def update_positions(self, positions: List[Dict]):
        self.positions_data = positions

    def add_signal(self, signal: Dict):
        self.recent_signals.insert(0, signal)
        if len(self.recent_signals) > self.max_signals:
            self.recent_signals.pop()

    def update_risk(self, daily_dd: float, from_peak_dd: float):
        self.risk_data.update({
            'daily_dd': daily_dd,
            'from_peak_dd': from_peak_dd,
        })

    def update_system(self, data_feed: str, api_latency: int, hmm_age: str, mode: str):
        self.system_data.update({
            'data_feed': data_feed,
            'api_latency': api_latency,
            'hmm_age': hmm_age,
            'mode': mode,
        })

    def _build_regime_panel(self) -> Panel:
        r = self.regime_data
        text = Text()
        text.append(f"Regime: ", style="bold")
        regime_str = str(r['regime'])
        regime_style = "green" if not r['uncertainty'] else "yellow"
        text.append(f"{regime_str} ", style=regime_style)
        text.append(f"({r['probability']*100:.0f}%)", style="cyan")
        text.append("\n")
        text.append(f"Stability: {r['stability_bars']} bars", style="white")
        text.append(f"  |  Flicker: {r['flicker']}/{20}", style="dim")
        if r['uncertainty']:
            text.append("  ⚠️", style="yellow bold")
        return Panel(text, title="REGIME", border_style="cyan")

    def _color_for_pnl(self, pnl: float) -> str:
        return "green" if pnl >= 0 else "red"

    def _build_portfolio_panel(self) -> Panel:
        p = self.portfolio_data
        text = Text()
        text.append(f"Equity: ", style="bold")
        text.append(f"${p['equity']:,.0f}", style="white")
        text.append("\n")
        text.append(f"Daily: ", style="bold")
        pnl_color = self._color_for_pnl(p['daily_pnl'])
        text.append(f"${p['daily_pnl']:+,.0f} ", style=pnl_color)
        text.append(f"({p['daily_pnl_pct']:+.2f}%)", style=pnl_color)
        text.append("\n")
        text.append(f"Allocation: ", style="bold")
        text.append(f"{p['allocation']*100:.0f}%", style="blue")
        text.append(f"  |  Leverage: ", style="bold")
        text.append(f"{p['leverage']:.2f}x", style="magenta")
        return Panel(text, title="PORTFOLIO", border_style="green")

    def _build_positions_panel(self) -> Panel:
        if not self.positions_data:
            return Panel("No open positions", title="POSITIONS", border_style="blue")

        table = Table.grid(padding=(0, 1))
        table.add_column(style="bold")
        table.add_column(style="bold")
        table.add_column(justify="right")
        table.add_column(justify="right", style="dim")
        table.add_column(justify="right", style="dim")
        table.add_column(justify="right", style="dim")

        for pos in self.positions_data[:10]:
            symbol = pos.get('symbol', '?')
            side = pos.get('side', '?')
            price = pos.get('current_price', 0)
            pnl_pct = pos.get('unrealized_pl_pct', 0)
            stop = pos.get('stop_price', 0)
            hours = pos.get('hold_hours', 0)

            side_color = "green" if side.upper() == 'LONG' else "red"
            pnl_color = self._color_for_pnl(pnl_pct)

            table.add_row(
                Text(symbol, style="bold"),
                Text(side.upper(), style=side_color),
                f"${price:,.2f}",
                Text(f"{pnl_pct:+.1f}%", style=pnl_color),
                f"Stop: ${stop:,.0f}" if stop else "",
                f"{int(hours)}h" if hours else "",
            )

        return Panel(table, title="POSITIONS", border_style="blue")

    def _build_signals_panel(self) -> Panel:
        if not self.recent_signals:
            return Panel("No signals yet", title="RECENT SIGNALS", border_style="yellow")

        table = Table.grid(padding=(0, 1))
        table.add_column(style="dim")
        table.add_column(style="bold")
        table.add_column()
        table.add_column(style="dim")

        for sig in self.recent_signals:
            ts = sig.get('time', '')
            symbol = sig.get('symbol', '?')
            desc = sig.get('description', '')
            tag = sig.get('tag', '')

            table.add_row(ts, Text(symbol, style="bold"), desc, tag)

        return Panel(table, title="RECENT SIGNALS", border_style="yellow")

    def _build_risk_panel(self) -> Panel:
        r = self.risk_data
        text = Text()

        text.append(f"Daily DD: ", style="bold")
        dd_ratio = r['daily_dd'] / r['max_daily_dd'] if r['max_daily_dd'] > 0 else 0
        text.append(f"{r['daily_dd']:.1f}%/{r['max_daily_dd']:.0f}%", style="white")
        text.append("\n")
        bar1 = ProgressBar(total=r['max_daily_dd'], completed=min(r['daily_dd'], r['max_daily_dd']), width=20)
        text.append(bar1)
        text.append("\n")

        text.append(f"From Peak: ", style="bold")
        peak_ratio = r['from_peak_dd'] / r['max_from_peak'] if r['max_from_peak'] > 0 else 0
        peak_color = "green" if peak_ratio < 0.5 else ("yellow" if peak_ratio < 0.75 else "red")
        text.append(f"{r['from_peak_dd']:.1f}%/{r['max_from_peak']:.0f}%", style=peak_color)
        text.append("\n")
        bar2 = ProgressBar(total=r['max_from_peak'], completed=min(r['from_peak_dd'], r['max_from_peak']), width=20)
        text.append(bar2)

        return Panel(text, title="RISK STATUS", border_style="red")

    def _build_system_panel(self) -> Panel:
        s = self.system_data
        text = Text()

        feed_status = "🟢" if s['data_feed'] == 'connected' else "🔴"
        text.append(f"Data: {feed_status} ", style="bold")
        text.append(f"| API: {s['api_latency']}ms ", style="dim")
        text.append(f"| HMM: {s['hmm_age']} ", style="dim")
        text.append(f"| {s['mode'].upper()}", style="cyan bold")

        return Panel(text, title="SYSTEM", border_style="magenta")

    def _build_layout(self) -> Layout:
        layout = Layout()
        layout.split_column(
            Layout(name="top", size=6),
            Layout(name="middle", size=12),
            Layout(name="bottom", size=6),
        )
        layout["top"].split_row(
            Layout(self._build_regime_panel()),
            Layout(self._build_portfolio_panel()),
            Layout(self._build_system_panel()),
        )
        layout["middle"].split_row(
            Layout(self._build_positions_panel()),
            Layout(self._build_signals_panel()),
        )
        layout["bottom"].split_row(
            Layout(self._build_risk_panel()),
        )
        return layout

    async def refresh_loop(self):
        with Live(self._build_layout(), console=self.console, refresh_per_second=1 / self.refresh_interval, screen=True) as live:
            while True:
                live.update(self._build_layout())
                await asyncio.sleep(self.refresh_interval)

    def run_blocking(self):
        import time
        try:
            with Live(self._build_layout(), console=self.console, refresh_per_second=1 / self.refresh_interval, screen=True) as live:
                while True:
                    live.update(self._build_layout())
                    time.sleep(self.refresh_interval)
        except KeyboardInterrupt:
            pass
