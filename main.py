import asyncio
import argparse
import json
import logging
import signal
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional, List

import alpaca_trade_api as tradeapi
import pandas as pd
import numpy as np

from config_loader import ConfigLoader
from data_ingestion.websocket_manager import WebSocketManager
from data_ingestion.market_data import MarketData
from models.hmm_regime_detector import HMMRegimeDetector
from strategies.strategy_orchestrator import StrategyOrchestrator
from risk_management.risk_manager import RiskManager
from execution.position_tracker import PositionTracker
from execution.order_manager import OrderManager
from execution.order_executor import OrderExecutor
from monitoring.logger import StructuredLogger
from monitoring.alerts import AlertManager
from monitoring.dashboard import Dashboard

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('trading_system.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class TradingSystem:

    def __init__(self, config_path: str = "config/config.yaml", mode: str = "live"):
        self.config = ConfigLoader(config_path).load()
        self.mode = mode
        self.alpaca_api = None
        self.websocket_manager = None
        self.market_data = None
        self.hmm_detector = None
        self.strategy_orchestrator = None
        self.risk_manager = None
        self.position_tracker = None
        self.order_manager = None
        self.order_executor = None

        self.structured_logger = StructuredLogger()
        self.alert_manager = AlertManager(self.config.get('alerts', {}))
        self.dashboard = Dashboard()

        self.is_running = False
        self.bar_buffer = []
        self.regime_state = None
        self.regime_counter = 0
        self.flicker_rate = 0
        self.uncertainty_mode = False
        self.last_regime = None
        self.data_feed_active = True

        self.circuit_breaker_active = False
        self.circuit_breaker_counter = 0
        self.circuit_breaker_threshold = self.config.get('risk', {}).get('circuit_breaker_threshold', 5)
        self.circuit_breaker_reset_time = None

        self.bar_interval = self.config.get('trading', {}).get('bar_interval', 5)
        self.window_size = self.config.get('features', {}).get('window_size', 20)
        self.symbols = self.config.get('symbols', ['SPY', 'QQQ', 'AAPL', 'MSFT'])

        self.snapshot_file = Path("state_snapshot.json")
        self.model_dir = Path.home() / "trading_models"
        self.model_dir.mkdir(exist_ok=True)

        self.session_stats = {
            'start_time': datetime.now(),
            'total_signals': 0,
            'approved_signals': 0,
            'modified_signals': 0,
            'rejected_signals': 0,
            'total_orders': 0,
            'errors': 0,
            'bars_processed': 0,
            'regime_changes': 0,
        }

        self.last_retrain_check = datetime.now()
        self.last_retrain_date = None
        self.daily_pnl = 0.0
        self.peak_equity = 0.0

        logger.info(f"Trading system initialized - Mode: {mode}")

    def load_snapshot(self) -> Optional[Dict]:
        if self.snapshot_file.exists():
            try:
                with open(self.snapshot_file, 'r') as f:
                    snapshot = json.load(f)
                logger.info(f"Snapshot loaded: {snapshot.get('timestamp', 'unknown')}")
                return snapshot
            except Exception as e:
                logger.error(f"Failed to load snapshot: {e}")
        return None

    def save_snapshot(self):
        snapshot = {
            "timestamp": datetime.now().isoformat(),
            "regime_state": self.regime_state,
            "regime_counter": self.regime_counter,
            "flicker_rate": self.flicker_rate,
            "uncertainty_mode": self.uncertainty_mode,
            "circuit_breaker_active": self.circuit_breaker_active,
            "positions": self.position_tracker.get_all_positions() if self.position_tracker else {},
            "session_stats": self.session_stats,
            "last_retrain_date": self.last_retrain_date.isoformat() if self.last_retrain_date else None,
            "daily_pnl": self.daily_pnl,
            "peak_equity": self.peak_equity,
        }
        try:
            with open(self.snapshot_file, 'w') as f:
                json.dump(snapshot, f, indent=2)
            logger.info("Snapshot saved")
        except Exception as e:
            logger.error(f"Failed to save snapshot: {e}")

    def startup(self):
        """STARTUP (8 steps)"""
        logger.info("--- STARTUP ---")

        # 1. Load config, connect to Alpaca, verify account
        logger.info("1. Connecting to Alpaca...")
        self.alpaca_api = tradeapi.REST(
            self.config['alpaca']['api_key'],
            self.config['alpaca']['secret_key'],
            base_url=self.config['alpaca']['base_url']
        )
        account = self.alpaca_api.get_account()
        logger.info(f"Account: {account.account_number} - Status: {account.status}")
        logger.info(f"Equity: ${float(account.equity):.2f}")
        logger.info(f"Buying Power: ${float(account.buying_power):.2f}")

        # 2. Check market hours
        logger.info("2. Checking market hours...")
        calendar = self.alpaca_api.get_calendar(start=datetime.now().date(), end=datetime.now().date())
        if not calendar:
            logger.info("Market closed today (holiday) - Shutting down")
            sys.exit(0)
        clock = self.alpaca_api.get_clock()
        if not clock.is_open:
            if clock.next_open:
                wait_seconds = (clock.next_open - clock.current_time).total_seconds()
                logger.info(f"Market closed. Next open in {wait_seconds/60:.1f} minutes")
                sys.exit(0)
        logger.info(f"Market open. Current time: {clock.timestamp}")

        # 3. Load or train HMM
        logger.info("3. Initializing HMM regime detector...")
        self.hmm_detector = HMMRegimeDetector(
            n_states=self.config.get('hmm', {}).get('n_states', 4),
            model_dir=str(self.model_dir)
        )
        model_path = self.model_dir / "hmm_model.pkl"
        should_retrain = True
        if model_path.exists():
            model_age = datetime.now() - datetime.fromtimestamp(model_path.stat().st_mtime)
            if model_age < timedelta(days=7):
                should_retrain = False
                logger.info(f"HMM model found, age: {model_age.days} days")
            else:
                logger.info(f"HMM model too old ({model_age.days} days > 7 days)")
        if should_retrain:
            logger.info("Training HMM model...")
            self.hmm_detector.retrain(self.alpaca_api)
            self.last_retrain_date = datetime.now()
            asyncio.create_task(self.alert_manager.hmm_retrained())
        else:
            logger.info("Loading existing HMM model...")
            self.hmm_detector.load_model()
            if model_path.exists():
                self.last_retrain_date = datetime.fromtimestamp(model_path.stat().st_mtime)

        # 4. Initialize RiskManager with current portfolio
        logger.info("4. Initializing RiskManager...")
        self.risk_manager = RiskManager(
            initial_capital=float(account.equity),
            max_position_size=self.config.get('risk', {}).get('max_position_size', 0.2),
            max_portfolio_risk=self.config.get('risk', {}).get('max_portfolio_risk', 0.02),
            stop_loss=self.config.get('risk', {}).get('stop_loss', 0.02),
            take_profit=self.config.get('risk', {}).get('take_profit', 0.05)
        )

        # 5. Initialize PositionTracker and sync
        logger.info("5. Initializing PositionTracker...")
        self.position_tracker = PositionTracker(self.alpaca_api)
        self.position_tracker.sync_positions()

        # 6. Check for state_snapshot.json (recovery)
        logger.info("6. Checking for state snapshot...")
        snapshot = self.load_snapshot()
        if snapshot:
            self.regime_state = snapshot.get('regime_state')
            self.regime_counter = snapshot.get('regime_counter', 0)
            self.flicker_rate = snapshot.get('flicker_rate', 0)
            self.uncertainty_mode = snapshot.get('uncertainty_mode', False)
            self.circuit_breaker_active = snapshot.get('circuit_breaker_active', False)
            logger.info(f"State restored: regime={self.regime_state}, counter={self.regime_counter}")

        # 7. Start WebSocket data feeds
        logger.info("7. Starting WebSocket data feeds...")
        self.market_data = MarketData(self.alpaca_api, self.bar_interval)
        self.websocket_manager = WebSocketManager(
            api_key=self.config['alpaca']['api_key'],
            secret_key=self.config['alpaca']['secret_key'],
            market_data=self.market_data,
            on_bar=self.on_new_bar,
            on_error=self._on_websocket_error,
        )

        # Initialize StrategyOrchestrator
        self.strategy_orchestrator = StrategyOrchestrator(
            self.alpaca_api,
            self.position_tracker,
            self.config
        )

        # Initialize OrderManager and OrderExecutor
        self.order_manager = OrderManager(self.alpaca_api)
        self.order_executor = OrderExecutor(self.alpaca_api)

        self.peak_equity = float(account.equity)

        # 8. Print system state
        logger.info("--- SYSTEM ONLINE ---")
        logger.info(f"Bars: {self.bar_interval} minutes")
        logger.info(f"Symbols tracked: {self.symbols}")
        logger.info(f"Active strategies: {list(self.config.get('strategies', {}).keys())}")

        self.is_running = True

    async def on_new_bar(self, symbol: str, bar: Dict):
        """Callback on each new bar from WebSocket"""
        try:
            if not self.data_feed_active:
                return

            self.bar_buffer.append({
                'symbol': symbol,
                'timestamp': bar['timestamp'],
                'open': bar['open'],
                'high': bar['high'],
                'low': bar['low'],
                'close': bar['close'],
                'volume': bar['volume']
            })

            max_buffer = self.window_size * len(self.symbols)
            if len(self.bar_buffer) > max_buffer:
                self.bar_buffer = self.bar_buffer[-max_buffer:]

            await self.main_loop()

        except Exception as e:
            logger.error(f"Error in on_new_bar: {e}", exc_info=True)
            self.session_stats['errors'] += 1
            self.structured_logger.error(f"Error in on_new_bar: {e}")
            traceback.print_exc()
            self.save_snapshot()
            await self.alert_manager.error(f"Critical error in on_new_bar: {str(e)}")

    async def main_loop(self):
        """Main loop executed on each 5-min bar (11 steps)"""
        logger.debug("--- MAIN LOOP ---")

        try:
            # 1. New bar already available via on_new_bar callback

            # 2. Compute features (rolling window, no future data)
            logger.debug("2. Computing features...")
            features_df = self.compute_features()
            if features_df is None or len(features_df) < self.window_size:
                logger.debug("Not enough data to compute features")
                return

            # 3. HMM prediction (forward algorithm only)
            logger.debug("3. HMM prediction...")
            try:
                current_regime, regime_probs = self.hmm_detector.predict_regime(features_df.iloc[-1].values)
            except Exception as e:
                logger.error(f"HMM error: {e} - holding current regime")
                current_regime = self.regime_state or 0
                regime_probs = np.array([0.25, 0.25, 0.25, 0.25])
                self.session_stats['errors'] += 1

            # 4. Regime stability check (3-bar persistence)
            logger.debug("4. Regime stability check...")
            stable_regime = self.check_regime_stability(current_regime)
            if stable_regime is not None and stable_regime != self.last_regime:
                if self.last_regime is not None:
                    self.session_stats['regime_changes'] += 1
                    logger.info(f"Regime change: {self.last_regime} -> {stable_regime}")
                    self.structured_logger.regime_change(
                        self.last_regime, stable_regime,
                        float(regime_probs[stable_regime]) if regime_probs is not None else 0.0
                    )
                    asyncio.create_task(
                        self.alert_manager.regime_change(self.last_regime, stable_regime)
                    )
                self.last_regime = stable_regime

            # 5. Flicker rate check / uncertainty mode
            logger.debug("5. Flicker rate check...")
            self.flicker_rate = self.calculate_flicker_rate(regime_probs)
            flicker_threshold = self.config.get('hmm', {}).get('flicker_threshold', 0.3)
            was_uncertainty = self.uncertainty_mode
            self.uncertainty_mode = self.flicker_rate > flicker_threshold
            if self.uncertainty_mode and not was_uncertainty:
                asyncio.create_task(
                    self.alert_manager.flicker_exceeded(self.flicker_rate, flicker_threshold)
                )
            if self.uncertainty_mode:
                logger.warning(f"Uncertainty mode active - Flicker rate: {self.flicker_rate:.2f}")

            # 6. StrategyOrchestrator: target allocations per symbol
            logger.debug("6. Computing target allocations...")
            if stable_regime is not None:
                signals = self.strategy_orchestrator.get_target_allocations(
                    current_regime=stable_regime,
                    uncertainty_mode=self.uncertainty_mode,
                    features=features_df
                )
            else:
                logger.debug("Unstable regime - No signals generated")
                signals = {}

            # 7. For each signal: risk_manager.validate_signal()
            logger.debug("7. Validating signals...")
            if not self.circuit_breaker_active and self.data_feed_active:
                for symbol, signal in signals.items():
                    self.session_stats['total_signals'] += 1
                    validated_signal = self.risk_manager.validate_signal(signal)

                    if validated_signal:
                        status = validated_signal.get('status')
                        if status == 'approved':
                            self.session_stats['approved_signals'] += 1
                            self.dashboard.add_signal({
                                'time': datetime.now().strftime('%H:%M'),
                                'symbol': symbol,
                                'description': f"Order {validated_signal.get('action')} {validated_signal.get('quantity')}",
                                'tag': 'approved',
                            })
                            if self.mode != 'dry-run':
                                success = await self.execute_signal_with_retry(validated_signal)
                                if success:
                                    self.session_stats['total_orders'] += 1
                                    self.structured_logger.trade(
                                        symbol, validated_signal.get('action'),
                                        validated_signal.get('quantity'), 0
                                    )
                        elif status == 'modified':
                            self.session_stats['modified_signals'] += 1
                            logger.info(f"Signal modified for {symbol}: {validated_signal}")
                            self.dashboard.add_signal({
                                'time': datetime.now().strftime('%H:%M'),
                                'symbol': symbol,
                                'description': f"Modified: {validated_signal.get('reason', '')}",
                                'tag': 'modified',
                            })
                            if self.mode != 'dry-run':
                                await self.execute_signal_with_retry(validated_signal)
                        else:
                            self.session_stats['rejected_signals'] += 1
                            logger.info(f"Signal rejected for {symbol}: {validated_signal.get('reason', 'Unknown')}")
                            self.circuit_breaker_counter += 1
                            self.dashboard.add_signal({
                                'time': datetime.now().strftime('%H:%M'),
                                'symbol': symbol,
                                'description': f"Rejected: {validated_signal.get('reason', '')}",
                                'tag': 'rejected',
                            })
            else:
                logger.warning("Circuit breaker active or data feed down - Signals paused")

            # 8. Update trailing stops per regime
            logger.debug("8. Updating trailing stops...")
            if stable_regime is not None:
                self.update_trailing_stops(stable_regime)

            # 9. Circuit breaker check
            logger.debug("9. Circuit breaker check...")
            self.check_circuit_breaker()

            # 10. Dashboard refresh
            logger.debug("10. Refreshing dashboard...")
            self.refresh_dashboard()

            # 11. Weekly: retrain HMM
            logger.debug("11. Weekly retrain check...")
            await self.check_weekly_retrain()

            self.session_stats['bars_processed'] += 1
            self.structured_logger.main(
                f"Bar processed | regime={stable_regime} | signals={len(signals)}",
                regime=stable_regime,
                positions=len(self.position_tracker.get_all_positions() if self.position_tracker else {}),
            )
            if self.session_stats['bars_processed'] % 10 == 0:
                self.save_snapshot()

        except Exception as e:
            logger.error(f"Error in main_loop: {e}", exc_info=True)
            self.session_stats['errors'] += 1
            self.structured_logger.error(f"Error in main_loop: {e}")
            traceback.print_exc()
            self.save_snapshot()
            await self.alert_manager.error(f"Critical error in main_loop: {str(e)}")

        logger.debug("--- MAIN LOOP COMPLETE ---")

    def compute_features(self) -> Optional[pd.DataFrame]:
        if len(self.bar_buffer) < self.window_size:
            return None

        df = pd.DataFrame(self.bar_buffer)

        features_list = []
        for symbol in df['symbol'].unique():
            symbol_df = df[df['symbol'] == symbol].sort_values('timestamp')
            if len(symbol_df) < self.window_size:
                continue

            returns = symbol_df['close'].pct_change()
            features = {
                'symbol': symbol,
                'returns': returns.iloc[-1] if len(returns) > 0 else 0,
                'volatility': returns.rolling(self.window_size).std().iloc[-1] or 0.01,
                'rsi': self.calculate_rsi(symbol_df['close'], 14),
                'volume_ratio': (
                    symbol_df['volume'].iloc[-1] / symbol_df['volume'].rolling(20).mean().iloc[-1]
                    if len(symbol_df) >= 20 else 1.0
                ),
                'spread': (symbol_df['high'].iloc[-1] - symbol_df['low'].iloc[-1]) / symbol_df['close'].iloc[-1],
                'momentum': (symbol_df['close'].iloc[-1] / symbol_df['close'].iloc[-5] - 1) if len(symbol_df) >= 5 else 0
            }
            features_list.append(features)

        if not features_list:
            return None

        return pd.DataFrame(features_list)

    def calculate_rsi(self, prices: pd.Series, period: int = 14) -> float:
        if len(prices) < period + 1:
            return 50.0
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        if loss.iloc[-1] == 0:
            return 100.0
        rs = gain.iloc[-1] / loss.iloc[-1]
        return 100 - (100 / (1 + rs))

    def check_regime_stability(self, current_regime: int) -> Optional[int]:
        if current_regime == self.regime_state:
            self.regime_counter += 1
        else:
            self.regime_state = current_regime
            self.regime_counter = 1
        if self.regime_counter >= 3:
            return current_regime
        return None

    def calculate_flicker_rate(self, regime_probs: np.ndarray) -> float:
        if regime_probs is None or len(regime_probs) == 0:
            return 0.0
        probs = np.array(regime_probs, dtype=float)
        if probs.sum() == 0:
            return 0.0
        probs = probs / probs.sum()
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        max_entropy = np.log(len(probs))
        return entropy / max_entropy if max_entropy > 0 else 0.0

    async def execute_signal_with_retry(self, signal: Dict) -> bool:
        """Alpaca API: 3 retries, exponential backoff"""
        max_retries = 3
        base_delay = 1

        for attempt in range(max_retries):
            try:
                symbol = signal['symbol']
                action = signal['action']

                if self.mode == 'dry-run':
                    logger.info(f"[DRY-RUN] {action.upper()} {signal.get('quantity')} {symbol}")
                    return True

                if action in ('buy', 'sell'):
                    logger.info(f"EXECUTING: {action.upper()} {signal.get('quantity')} {symbol}")
                    result = await self.order_executor.submit_order(signal)
                    if result:
                        self.structured_logger.trade(
                            symbol, action,
                            signal.get('quantity'), 0,
                            order_id=result.get('order_id')
                        )
                    return result is not None
                else:
                    logger.debug(f"HOLD signal for {symbol}")
                    return True

            except Exception as e:
                if attempt < max_retries - 1:
                    delay = base_delay * (2 ** attempt)
                    logger.warning(f"Attempt {attempt+1}/{max_retries} failed for {signal.get('symbol')}: {e}")
                    logger.info(f"Retrying in {delay}s...")
                    await asyncio.sleep(delay)
                else:
                    logger.error(f"Failed after {max_retries} attempts for {signal.get('symbol')}: {e}")
                    self.session_stats['errors'] += 1
                    return False

        return False

    def update_trailing_stops(self, regime: int):
        try:
            positions = self.position_tracker.get_all_positions()
            for symbol, position in positions.items():
                qty = abs(float(position.get('qty', 0)))
                if qty > 0:
                    trailing_percent = self.config.get('risk', {}).get('trailing_stops', {}).get(
                        f'regime_{regime}', 0.02
                    )
                    current_price = self.market_data.get_current_price(symbol)
                    avg_entry = float(position.get('avg_entry_price', 0))
                    if current_price and avg_entry > 0:
                        if float(position.get('qty', 0)) > 0:
                            stop_price = current_price * (1 - trailing_percent)
                        else:
                            stop_price = current_price * (1 + trailing_percent)
                        logger.debug(f"Trailing stop updated for {symbol}: {stop_price:.2f}")
                        self.order_manager.update_stop_loss(symbol, stop_price)
        except Exception as e:
            logger.error(f"Failed to update trailing stops: {e}")

    def check_circuit_breaker(self):
        if self.circuit_breaker_active:
            if self.circuit_breaker_reset_time and datetime.now() >= self.circuit_breaker_reset_time:
                self.circuit_breaker_active = False
                self.circuit_breaker_counter = 0
                logger.info("Circuit breaker reset")
                self.structured_logger.alert("Circuit breaker reset")
                asyncio.create_task(self.alert_manager.circuit_breaker(active=False))
            return
        if self.circuit_breaker_counter >= self.circuit_breaker_threshold:
            self.circuit_breaker_active = True
            self.circuit_breaker_reset_time = datetime.now() + timedelta(minutes=30)
            logger.warning(f"Circuit breaker activated! {self.circuit_breaker_threshold} consecutive rejections")
            self.structured_logger.alert(
                f"Circuit breaker activated (threshold: {self.circuit_breaker_threshold})"
            )
            asyncio.create_task(
                self.alert_manager.circuit_breaker(active=True, threshold=self.circuit_breaker_threshold)
            )

    def refresh_dashboard(self):
        elapsed = (datetime.now() - self.session_stats['start_time']).total_seconds() / 60
        logger.info(
            f"Dashboard: {elapsed:.1f}min | Signals: {self.session_stats['total_signals']} "
            f"(approved={self.session_stats['approved_signals']} "
            f"modified={self.session_stats['modified_signals']} "
            f"rejected={self.session_stats['rejected_signals']}) "
            f"Orders: {self.session_stats['total_orders']} | Errors: {self.session_stats['errors']} | "
            f"Regime: {self.regime_state} | Uncertainty: {self.uncertainty_mode}"
        )

        self.dashboard.update_regime(
            regime=self.regime_state,
            probability=0.0,
            stability_bars=self.regime_counter,
            flicker=self.flicker_rate,
            uncertainty=self.uncertainty_mode,
        )
        equity = self._get_current_equity()
        if equity > self.peak_equity:
            self.peak_equity = equity
        self.dashboard.update_portfolio(
            equity=equity,
            daily_pnl=self.daily_pnl,
            allocation=0.0,
            leverage=1.0,
        )
        positions = self._get_dashboard_positions()
        self.dashboard.update_positions(positions)
        daily_dd = abs(min(self.daily_pnl, 0)) / max(equity, 1)
        from_peak_dd = (self.peak_equity - equity) / max(self.peak_equity, 1)
        self.dashboard.update_risk(daily_dd=daily_dd * 100, from_peak_dd=from_peak_dd * 100)

    def _get_current_equity(self) -> float:
        if not self.alpaca_api:
            return 0.0
        try:
            account = self.alpaca_api.get_account()
            return float(account.equity)
        except Exception:
            return 0.0

    def _get_dashboard_positions(self) -> list:
        if not self.position_tracker:
            return []
        try:
            positions = self.position_tracker.get_all_positions()
            result = []
            for symbol, pos in positions.items():
                qty = float(pos.get('qty', 0))
                if qty == 0:
                    continue
                current_price = self.market_data.get_current_price(symbol) if self.market_data else 0
                avg_entry = float(pos.get('avg_entry_price', 0) or 0)
                pnl_pct = ((current_price - avg_entry) / avg_entry * 100) if avg_entry > 0 else 0
                result.append({
                    'symbol': symbol,
                    'side': 'LONG' if qty > 0 else 'SHORT',
                    'current_price': current_price,
                    'unrealized_pl_pct': pnl_pct,
                    'stop_price': float(pos.get('stop_price', 0) or 0),
                    'hold_hours': 0,
                })
            return result
        except Exception:
            return []

    async def check_weekly_retrain(self):
        days_since = (datetime.now() - self.last_retrain_check).days
        if days_since >= 7:
            logger.info("Weekly HMM retrain in progress...")
            try:
                self.hmm_detector.retrain(self.alpaca_api)
                self.last_retrain_check = datetime.now()
                self.last_retrain_date = datetime.now()
                logger.info("Weekly HMM retrain complete")
                self.structured_logger.main("Weekly HMM retrain complete")
                asyncio.create_task(self.alert_manager.hmm_retrained(days_old=days_since))
            except Exception as e:
                logger.error(f"Weekly retrain failed: {e}")
                self.structured_logger.error(f"Weekly retrain failed: {e}")
                asyncio.create_task(self.alert_manager.error(f"Weekly retrain failed: {str(e)}"))

    async def run(self):
        try:
            self.startup()

            if self.mode not in ['train-only', 'backtest']:
                await self.websocket_manager.connect()
                self.data_feed_active = True
                self.dashboard.update_system(
                    data_feed='connected',
                    api_latency=0,
                    hmm_age=self._hmm_age_str(),
                    mode=self.mode,
                )
                logger.info("WebSocket connected")

            while self.is_running:
                await asyncio.sleep(1)

        except KeyboardInterrupt:
            logger.info("Shutdown requested by user")
        except Exception as e:
            logger.error(f"Fatal error in main loop: {e}", exc_info=True)
            self.structured_logger.error(f"Fatal error: {e}")
            traceback.print_exc()
            self.save_snapshot()
            await self.alert_manager.critical(f"Fatal error: {str(e)}")
        finally:
            await self.shutdown()

    def _hmm_age_str(self) -> str:
        if not self.last_retrain_date:
            return 'never'
        days = (datetime.now() - self.last_retrain_date).days
        if days == 0:
            return 'today'
        return f'{days}d ago'

    async def shutdown(self):
        """SHUTDOWN: close WebSocket, keep positions, save state, print summary"""
        logger.info("--- SHUTDOWN ---")
        self.is_running = False

        if self.websocket_manager:
            await self.websocket_manager.disconnect()
            self.data_feed_active = False

        logger.info("Positions preserved with stops in place")
        self.save_snapshot()

        self.structured_logger.main(
            "System shutdown",
            regime=self.regime_state,
            positions=len(self.position_tracker.get_all_positions() if self.position_tracker else {}),
        )

        elapsed = (datetime.now() - self.session_stats['start_time']).total_seconds() / 60
        logger.info("=== SESSION SUMMARY ===")
        logger.info(f"Duration: {elapsed:.1f} minutes")
        logger.info(f"Bars processed: {self.session_stats['bars_processed']}")
        logger.info(f"Total signals: {self.session_stats['total_signals']}")
        logger.info(f"  Approved: {self.session_stats['approved_signals']}")
        logger.info(f"  Modified: {self.session_stats['modified_signals']}")
        logger.info(f"  Rejected: {self.session_stats['rejected_signals']}")
        logger.info(f"Orders executed: {self.session_stats['total_orders']}")
        logger.info(f"Errors: {self.session_stats['errors']}")
        logger.info(f"Regime changes: {self.session_stats['regime_changes']}")
        logger.info(f"Final regime: {self.regime_state}")
        logger.info("=== END OF SESSION ===")
        logger.info("System shut down cleanly")

    def _on_websocket_error(self, error: Exception):
        logger.error(f"WebSocket error: {error}")
        self.data_feed_active = False
        self.session_stats['errors'] += 1
        self.structured_logger.error(f"WebSocket error: {error}")
        asyncio.create_task(self.alert_manager.data_feed_down())
        asyncio.create_task(self._reconnect_websocket())

    async def _reconnect_websocket(self):
        await asyncio.sleep(5)
        try:
            logger.info("Attempting WebSocket reconnection...")
            if self.websocket_manager:
                await self.websocket_manager.disconnect()
                await self.websocket_manager.connect()
                self.data_feed_active = True
                logger.info("WebSocket reconnected")
                self.structured_logger.main("WebSocket reconnected")
                asyncio.create_task(self.alert_manager.data_feed_recovered())
        except Exception as e:
            logger.error(f"WebSocket reconnection failed: {e}")
            asyncio.create_task(self._reconnect_websocket())


def run_dry_run(config_path: str):
    logger.info("=== DRY RUN MODE ===")
    system = TradingSystem(config_path, mode="dry-run")
    asyncio.run(system.run())


def run_backtest(config_path: str):
    logger.info("=== BACKTEST MODE ===")
    from backtesting.backtester import Backtester
    backtester = Backtester(config_path)
    results = backtester.run_walk_forward()
    logger.info(f"Backtest results: {results}")
    return results


def run_train_only(config_path: str):
    logger.info("=== TRAIN ONLY MODE ===")
    system = TradingSystem(config_path)
    system.startup()
    logger.info("HMM training complete, exiting...")
    sys.exit(0)


def run_stress_test(config_path: str):
    logger.info("=== STRESS TEST MODE ===")
    from testing.stress_tester import StressTester
    tester = StressTester(config_path)
    results = tester.run_all_tests()
    logger.info(f"Stress test results: {results}")
    return results


def run_compare(config_path: str):
    logger.info("=== COMPARE MODE ===")
    from benchmarking.benchmark import Benchmark
    benchmark = Benchmark(config_path)
    results = benchmark.run_comparisons()
    logger.info(f"Comparison results: {results}")
    return results


def run_dashboard(config_path: str):
    logger.info("=== DASHBOARD MODE ===")
    from dashboard.dashboard import Dashboard
    dashboard = Dashboard(config_path)
    dashboard.run()

def run_monitor(config_path: str):
    logger.info("=== MONITOR MODE ===")
    from monitoring.dashboard import Dashboard
    live_dashboard = Dashboard(refresh_interval=5.0)

    system = TradingSystem(config_path, mode="monitor")
    system.startup()

    import threading
    thread = threading.Thread(target=live_dashboard.run_blocking, daemon=True)
    thread.start()

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(system.run())
    except KeyboardInterrupt:
        pass


def signal_handler(sig, frame):
    logger.info(f"Signal {sig} received, shutting down...")
    sys.exit(0)


def main():
    parser = argparse.ArgumentParser(description="Algorithmic Trading System")
    parser.add_argument("--dry-run", action="store_true", help="Full pipeline, no orders")
    parser.add_argument("--backtest", action="store_true", help="Walk-forward backtester")
    parser.add_argument("--train-only", action="store_true", help="Train HMM and exit")
    parser.add_argument("--stress-test", action="store_true", help="Run stress tests")
    parser.add_argument("--compare", action="store_true", help="Benchmark comparisons")
    parser.add_argument("--dashboard", action="store_true", help="Show dashboard for running instance")
    parser.add_argument("--monitor", action="store_true", help="Run with live monitoring dashboard")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config file")

    args = parser.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    if args.dry_run:
        run_dry_run(args.config)
    elif args.backtest:
        run_backtest(args.config)
    elif args.train_only:
        run_train_only(args.config)
    elif args.stress_test:
        run_stress_test(args.config)
    elif args.compare:
        run_compare(args.config)
    elif args.dashboard:
        run_dashboard(args.config)
    elif args.monitor:
        run_monitor(args.config)
    else:
        system = TradingSystem(args.config, mode="live")
        try:
            asyncio.run(system.run())
        except KeyboardInterrupt:
            logger.info("Shutdown requested")


if __name__ == "__main__":
    main()
