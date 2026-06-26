import logging
from typing import Dict, Optional
from execution.order_manager import OrderManager
from execution.position_tracker import PositionTracker

logger = logging.getLogger(__name__)

class OrderExecutor:
    def __init__(self, alpaca_api, position_tracker: PositionTracker):
        self.alpaca_api = alpaca_api
        self.position_tracker = position_tracker
        self.order_manager = OrderManager(alpaca_api)

    async def submit_order(self, signal: Dict) -> Optional[Dict]:
        try:
            symbol = signal['symbol']
            action = signal['action']
            quantity = signal['quantity']
            order_type = signal.get('order_type', 'market')
            time_in_force = signal.get('time_in_force', 'day')
            
            logger.info(f"Soumission ordre: {action.upper()} {quantity} {symbol}")
            
            if action == 'buy':
                order = self.order_manager.place_order(symbol, quantity, 'buy', order_type, time_in_force)
            elif action == 'sell':
                order = self.order_manager.place_order(symbol, quantity, 'sell', order_type, time_in_force)
            else:
                return None
            
            if order:
                self.position_tracker.sync_positions()
                return {
                    'order_id': order.id,
                    'symbol': order.symbol,
                    'side': order.side,
                    'qty': order.qty,
                    'status': order.status
                }
            return None
        except Exception as e:
            logger.error(f"Erreur submit_order: {e}")
            return None
