#!/usr/bin/env python3
"""Standalone, fail-closed options research / paper-alert runner. See `docs`."""
from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import random
import re
import sqlite3
import statistics
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
from zoneinfo import ZoneInfo

ET = ZoneInfo('America/New_York')
UTC = dt.timezone.utc
REQUIREMENTS = 'PyYAML>=6,<7\nwebsocket-client>=1.8,<2\nyfinance>=0.2.65,<2\nexchange-calendars>=4.11,<5\n'
REQUIREMENTS += 'pandas>=2\nrequests>=2,<3\npyarrow>=14\n'
DEFAULT = {
    'symbols': [], 'account_size': 0, 'risk_fraction': .01,
    'max_risk_fraction': .01, 'max_open_risk': .04, 'bar_seconds': 60,
    'profile': 'moderate', 'preference': 'both', 'time_stop_minutes': 20,
    'max_positions': 5, 'max_sector': 2, 'max_direction': 3, 'daily_loss_R': 3,
    'stale_seconds': 60, 'allow_extended': False, 'allow_event_trades': False,
    'allow_zero_dte': False, 'swing_style': False, 'allow_near_expiry_carry': False,
    'premium_loss_cap': .45, 'commission': .65, 'slippage_half_spreads': 1.0,
    'target_R': 2.0, 'partial_R': 1.5, 'partial_fraction': .5, 'trail_R': 1.5,
    'trail_atr': 1.5, 'min_dte': 2, 'max_dte': 45, 'delta_min': .55,
    'delta_max': .70, 'min_oi': 500, 'min_option_volume': 100,
    'max_spread_fraction': .10, 'cheap_max_spread': .10,
    'iv_history_days': 252, 'min_iv_history': 60, 'long_iv_rank_max': 40,
    'credit_iv_rank_min': 50, 'credit_overlay': False,
    'risk_free_rate': None, 'dividend_yields': {}, 'sectors': {},
    'quote_cache_seconds': 900, 'market_max_age_seconds': 1200,
    'warmup_sessions': 5, 'warmup_max_pages': 250,
    'history_provider': 'yfinance', 'finnhub_symbol_limit': 50,
    'events_file': None, 'market_file': None, 'history_file': None,
    'data_dir': 'intraday_options_run', 'telegram': False,
    'console_color': True,
    'messenger': False, 'messenger_api_version': None, 'messenger_window_file': None,
    'messenger_alert_ttl_seconds': 120,
    'project_sources': {'enabled': False, 'root': None, 'refresh_daily': True,
                        'refresh_earnings': True, 'daily_price_basis': 'adjusted',
                        'daily_dirs': ['data/raw', 'data/processed'],
                        'report_root': 'data/reports/sp500_swing',
                        'universe_file': 'data/universe/sp500_current.csv'},
    'strategies': {
        'ORB': {'enabled': True, 'cooldown_seconds': 600, 'max_per_day': 2, 'relvol': 1.3},
        'TrendPullback': {'enabled': True, 'cooldown_seconds': 600, 'max_per_day': 3, 'relvol': 1.0},
        'VWAPMeanReversion': {'enabled': True, 'cooldown_seconds': 600, 'max_per_day': 2, 'extension_atr': 2, 'adx_max': 20},
        'SqueezeBreakout': {'enabled': True, 'cooldown_seconds': 600, 'max_per_day': 2, 'relvol': 1.3, 'range_bars': 20},
    },
}


def stamp(value):
    if isinstance(value, dt.datetime):
        result = value
    elif isinstance(value, (int, float)):
        result = dt.datetime.fromtimestamp(value, UTC)
    else:
        result = dt.datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if result.tzinfo is None:
        raise ValueError('Timezone-aware timestamp required')
    return result.astimezone(UTC)


def iso(value):
    return stamp(value).isoformat()


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def merge(a, b):
    out = copy.deepcopy(a)
    for key, value in b.items():
        if key not in out:
            raise ValueError(f'Unknown config key: {key}')
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out[key], dict) and out[key] else value
    return out


def config(path=None, validate=True):
    c = copy.deepcopy(DEFAULT)
    if path:
        import yaml
        raw = yaml.safe_load(Path(path).read_text())
        if not isinstance(raw, dict):
            raise ValueError('Config must be a YAML mapping')
        c = merge(c, raw)
    if c['project_sources']['enabled']:
        root = project_root(c)
        c['project_sources']['root'] = str(root)
        for key, name in [('history_file', 'history.json'), ('market_file', 'market.json'), ('events_file', 'events.json')]:
            c[key] = str(root / (c[key] or f'data/intraday_options/inputs/{name}'))
        c['data_dir'] = str(root / c['data_dir'])
        if c['messenger_window_file']:
            c['messenger_window_file'] = str(root / c['messenger_window_file'])
        # Explicit YAML sector assignments take precedence over the existing universe.
        c['sectors'] = {**project_sectors(c), **c['sectors']}
    if not validate:
        return c
    if not c['symbols'] or len(set(c['symbols'])) != len(c['symbols']) or len(c['symbols']) > 50:
        raise ValueError('Supply 1–50 unique symbols')
    if any(not isinstance(s, str) or not s or s != s.upper() for s in c['symbols']):
        raise ValueError('Symbols must be uppercase strings')
    if not finite(c['account_size']) or c['account_size'] <= 0:
        raise ValueError('Supply a positive account_size')
    if c['bar_seconds'] not in (1, 5, 30, 60):
        raise ValueError('bar_seconds must be 1, 5, 30, or 60')
    if not 0 < c['risk_fraction'] <= c['max_risk_fraction'] <= .01:
        raise ValueError('risk_fraction <= max_risk_fraction <= 0.01 required')
    if not 0 < c['max_open_risk'] <= .04:
        raise ValueError('max_open_risk must be in (0, .04]')
    for key, limit in [('max_positions', 5), ('max_sector', 2), ('max_direction', 3)]:
        if not isinstance(c[key], int) or not 1 <= c[key] <= limit:
            raise ValueError(f'{key} must be an integer in 1..{limit}')
    if c['profile'] not in ('conservative', 'moderate', 'aggressive') or c['preference'] not in ('momentum', 'momentum/ORB', 'mean-reversion', 'both'):
        raise ValueError('Invalid profile or preference')
    if not .4 <= c['premium_loss_cap'] <= .5 or c['slippage_half_spreads'] < 1 or c['commission'] < 0:
        raise ValueError('Invalid premium loss cap / costs')
    for key in ('time_stop_minutes', 'stale_seconds', 'target_R', 'trail_atr', 'quote_cache_seconds', 'market_max_age_seconds'):
        if not finite(c[key]) or c[key] <= 0:
            raise ValueError(f'{key} must be positive')
    if c['stale_seconds'] > 60 or not 0 < c['daily_loss_R'] <= 3:
        raise ValueError('Staleness <= 60 seconds and loss breaker <= 3R required')
    if not 0 < c['partial_fraction'] < 1 or not 1 <= c['partial_R'] < c['target_R']:
        raise ValueError('Partial target must be between 1R and final target')
    if not .55 <= c['delta_min'] <= c['delta_max'] <= .70:
        raise ValueError('Long-option delta band must be within .55–.70')
    if c['min_oi'] < 500 or c['min_option_volume'] < 100:
        raise ValueError('OI >= 500 and volume >= 100 required')
    if not 0 < c['max_spread_fraction'] <= .1 or not 0 < c['cheap_max_spread'] <= .1:
        raise ValueError('Spread checks cannot exceed 10% / $0.10')
    for name, params in c['strategies'].items():
        if params['cooldown_seconds'] < 600 or not isinstance(params['max_per_day'], int) or params['max_per_day'] < 1:
            raise ValueError(f'{name}: cooldown >= 600 and positive daily cap required')
        if any(not finite(value) or value <= 0 for key, value in params.items() if key not in ('enabled',)):
            raise ValueError(f'{name}: parameters must be positive numbers')
    if c['risk_free_rate'] is not None and (not finite(c['risk_free_rate']) or not -.1 < c['risk_free_rate'] < .5):
        raise ValueError('risk_free_rate must be a decimal annual rate, or null')
    if any(not finite(v) or not 0 <= v < .5 for v in c['dividend_yields'].values()):
        raise ValueError('Dividend yields must be decimal annual yields in [0, .5)')
    if any(not isinstance(v, str) or not v.strip() for v in c['sectors'].values()):
        raise ValueError('Sector labels cannot be empty')
    if not isinstance(c['min_iv_history'], int) or c['min_iv_history'] < 20 or c['iv_history_days'] < c['min_iv_history']:
        raise ValueError('Require at least 20 distinct prior IV samples within history window')
    if c['min_dte'] < 2 or c['max_dte'] < max(c['min_dte'], 7 if c['swing_style'] else 2):
        raise ValueError('Invalid minimum/maximum DTE')
    if c['warmup_sessions'] < 5 or c['warmup_max_pages'] < 1:
        raise ValueError('At least five warmup sessions and a positive page budget required')
    if c['history_provider'] != 'yfinance':
        raise ValueError('Only yfinance history is supported; this is a signals-only runner')
    if c['project_sources']['daily_price_basis'] not in ('adjusted', 'quoted'):
        raise ValueError('daily_price_basis must be adjusted or quoted')
    if not 0 < c['messenger_alert_ttl_seconds'] <= 300:
        raise ValueError('Messenger alert TTL must be within 1–300 seconds')
    return c


class Sessions:
    """Explicit historical schedule in tests/replay; XNYS calendar for live."""
    def __init__(self, explicit=None):
        self.explicit = explicit
        self.cache = {}
        if explicit is None:
            import exchange_calendars as xc
            self.calendar = xc.get_calendar('XNYS')

    def bounds(self, when):
        day = stamp(when).astimezone(ET).date().isoformat()
        if day not in self.cache:
            if self.explicit is not None:
                row = self.explicit.get(day)
                self.cache[day] = (stamp(row[0]), stamp(row[1])) if row else None
            else:
                if self.calendar.is_session(day):
                    self.cache[day] = (stamp(self.calendar.session_open(day).to_pydatetime()),
                                       stamp(self.calendar.session_close(day).to_pydatetime()))
                else:
                    self.cache[day] = None
        return self.cache[day]

    def regular(self, when):
        bounds = self.bounds(when)
        return bool(bounds and bounds[0] <= stamp(when) < bounds[1])

    def deadlines(self, when):
        bounds = self.bounds(when)
        if not bounds:
            return None
        op, cl = bounds
        return op + dt.timedelta(minutes=15), cl - dt.timedelta(minutes=30), cl - dt.timedelta(minutes=15)


@dataclass
class Tick:
    symbol: str
    ts: str
    price: float
    volume: float
    source: str = 'recorded'
    trade_id: str = ''
    conditions: list = field(default_factory=list)


@dataclass
class Bar:
    symbol: str
    ts: str  # start, inclusive; available only at ts + seconds
    seconds: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    pv: float  # observed trade price*size sum; historical bars use provider VWAP*volume
    source: str = 'recorded'

    @property
    def end(self):
        return stamp(self.ts) + dt.timedelta(seconds=self.seconds)

    def valid(self):
        nums = [self.open, self.high, self.low, self.close, self.volume, self.pv]
        return (all(finite(x) for x in nums) and self.seconds > 0 and self.low > 0
                and self.high >= max(self.open, self.close) >= min(self.open, self.close) >= self.low
                and self.volume > 0 and self.low * self.volume - 1e-5 <= self.pv <= self.high * self.volume + 1e-5)


class BarBuilder:
    def __init__(self, seconds):
        self.seconds = seconds
        self.pending = {}
        self.watermark = {}
        self.seen = set()
        self.keys = deque()

    def accept(self, t):
        if not finite(t.price) or t.price <= 0 or not finite(t.volume) or t.volume <= 0:
            return False, 'invalid tick'
        ts = stamp(t.ts).timestamp()
        key = (t.source, t.symbol, t.trade_id) if t.trade_id else (t.source, t.symbol, t.ts, t.price, t.volume, tuple(t.conditions))
        if key in self.seen:
            return False, 'duplicate tick'
        if ts < self.watermark.get(t.symbol, -math.inf):
            return False, 'late/out-of-order tick'
        self.seen.add(key)
        self.keys.append(key)
        if len(self.keys) > 100000:
            self.seen.remove(self.keys.popleft())
        self.watermark[t.symbol] = ts
        return True, ''

    def flush(self, when):
        done = []
        for symbol, b in list(self.pending.items()):
            if b.end <= stamp(when):
                done.append(b)
                self.watermark[symbol] = max(self.watermark.get(symbol, 0), b.end.timestamp())
                del self.pending[symbol]
        return sorted(done, key=lambda b: (b.end, b.symbol))

    def add(self, t):
        start = math.floor(stamp(t.ts).timestamp() / self.seconds) * self.seconds
        b = self.pending.get(t.symbol)
        if b is None:
            self.pending[t.symbol] = Bar(t.symbol, iso(start), self.seconds, t.price, t.price, t.price,
                                         t.price, t.volume, t.price * t.volume, t.source)
        else:
            b.high, b.low, b.close = max(b.high, t.price), min(b.low, t.price), t.price
            b.volume += t.volume
            b.pv += t.price * t.volume


def ema(values, n):
    if not values:
        return []
    result = [float(values[0])]
    a = 2 / (n + 1)
    for x in values[1:]:
        result.append(a * x + (1 - a) * result[-1])
    return result


def wilder(values, n):
    if len(values) < n:
        return []
    out = [statistics.fmean(values[:n])]
    for value in values[n:]:
        out.append((out[-1] * (n - 1) + value) / n)
    return out


def rsi(values, n=14):
    if len(values) < n + 1:
        return None
    changes = [b - a for a, b in zip(values, values[1:])]
    gain = wilder([max(x, 0) for x in changes], n)[-1]
    loss = wilder([max(-x, 0) for x in changes], n)[-1]
    return 50.0 if gain == loss == 0 else 100.0 if loss == 0 else 100 - 100 / (1 + gain / loss)


def macd(values):
    dif = [a - b for a, b in zip(ema(values, 12), ema(values, 26))]
    sig = ema(dif, 9)
    return dif[-1], dif[-1] - sig[-1]


def atr_adx(bars, n=14):
    tr, plus, minus = [], [], []
    for a, b in zip(bars, bars[1:]):
        tr.append(max(b.high - b.low, abs(b.high - a.close), abs(b.low - a.close)))
        up, down = b.high - a.high, a.low - b.low
        plus.append(up if up > down and up > 0 else 0)
        minus.append(down if down > up and down > 0 else 0)
    av = wilder(tr, n)
    p, m = wilder(plus, n), wilder(minus, n)
    dx = [100 * abs(x - y) / (x + y) if x + y else 0 for x, y in zip(p, m)]
    ax = wilder(dx, n)
    return (av[-1] if av else None, ax[-1] if ax else None)


def bandwidth(values):
    mean = statistics.fmean(values[-20:])
    return 4 * statistics.pstdev(values[-20:]) / mean


def daily_context(rows, spy_rows, as_of):
    """Only completed daily bars; returns no result for insufficient evidence."""
    today = stamp(as_of).astimezone(ET).date()
    rows = sorted((r for r in rows if dt.date.fromisoformat(r['date']) < today), key=lambda r: r['date'])
    spy = {r['date']: r['close'] for r in spy_rows if dt.date.fromisoformat(r['date']) < today}
    if len(rows) < 253 or len({r['date'] for r in rows}) != len(rows):
        raise ValueError('DATA MISSING: need 253 distinct completed daily bars for 12M returns')
    for r in rows:
        if not all(finite(r[k]) and r[k] > 0 for k in ('open', 'high', 'low', 'close')):
            raise ValueError('DATA MISSING: invalid daily prices')
    c = [r['close'] for r in rows]
    sma50, sma200 = statistics.fmean(c[-50:]), statistics.fmean(c[-200:])
    slope = sma200 / statistics.fmean(c[-205:-5]) - 1
    low, high = min(r['low'] for r in rows[-252:]), max(r['high'] for r in rows[-252:])
    weekly = {}
    # Exclude current ISO week: a Wednesday partial week is not a weekly close.
    week_now = today.isocalendar()[:2]
    for r in rows:
        week = dt.date.fromisoformat(r['date']).isocalendar()[:2]
        if week < week_now:
            weekly[week] = r['close']
    wc = list(weekly.values())
    if len(wc) < 35 or any(rows[i]['date'] not in spy for i in (-1, -127, -253)):
        raise ValueError('DATA MISSING: weekly or aligned SPY history')
    ret6, ret12 = c[-1] / c[-127] - 1, c[-1] / c[-253] - 1
    rs6 = ret6 - (spy[rows[-1]['date']] / spy[rows[-127]['date']] - 1)
    rs12 = ret12 - (spy[rows[-1]['date']] / spy[rows[-253]['date']] - 1)
    state = 'LT_UP' if c[-1] > sma50 > sma200 and slope > 0 else 'LT_DOWN' if c[-1] < sma50 < sma200 and slope < 0 else 'LT_SIDEWAYS'
    widths = [bandwidth(c[:i]) for i in range(len(c) - 20, len(c) + 1)]
    returns = [math.log(b / a) for a, b in zip(c[-21:], c[-20:])]
    return {'as_of': iso(as_of), 'session_date': today.isoformat(), 'last_daily_date': rows[-1]['date'],
            'lt': state, 'close': c[-1], 'sma50': sma50, 'sma200': sma200, 'sma200_slope_5d': slope,
            'cross': 'GOLDEN' if sma50 > sma200 else 'DEATH', 'range_52w_percentile': 100 * (c[-1] - low) / (high - low) if high > low else 50,
            'return_6m': ret6, 'return_12m': ret12, 'relative_strength_6m': rs6, 'relative_strength_12m': rs12,
            'weekly_rsi14': rsi(wc), 'weekly_macd': macd(wc)[0], 'weekly_macd_hist': macd(wc)[1],
            'daily_squeeze_20d': widths[-1] <= min(widths[:-1]),
            'realized_vol': statistics.stdev(returns) * math.sqrt(252),
            'prior_high': rows[-1]['high'], 'prior_low': rows[-1]['low'], 'prior_close': c[-1]}


class Features:
    def __init__(self):
        self.bars = defaultdict(lambda: deque(maxlen=512))
        self.session = {}

    def update(self, b, sessions):
        hist = self.bars[b.symbol]
        if hist and b.ts <= hist[-1].ts:
            return None
        if hist and hist[-1].source != b.source:
            hist.clear()
            self.session.pop(b.symbol, None)
        hist.append(b)
        day = stamp(b.ts).astimezone(ET).date().isoformat()
        s = self.session.get(b.symbol)
        if not s or s['date'] != day:
            s = {'date': day, 'pv': 0, 'volume': 0, 'or_high': None, 'or_low': None,
                 'or_buckets': set(), 'first': b.open, 'session_bars': 0}
            self.session[b.symbol] = s
        if sessions.regular(b.ts):
            s['pv'] += b.pv
            s['volume'] += b.volume
            s['session_bars'] += 1
            op, _ = sessions.bounds(b.ts)
            if b.end <= op + dt.timedelta(minutes=15):
                s['or_high'] = max(s['or_high'] or b.high, b.high)
                s['or_low'] = min(s['or_low'] or b.low, b.low)
                s['or_buckets'].add(b.ts)
        if len(hist) < 40 or not s['volume']:
            return None
        h = list(hist)
        c = [x.close for x in h]
        e9, e21 = ema(c, 9)[-1], ema(c, 21)[-1]
        atr, adx = atr_adx(h)
        rv = b.volume / statistics.fmean(x.volume for x in h[-21:-1])
        vw = s['pv'] / s['volume']
        r = rsi(c)
        state = 'ST_UP' if b.close > vw and e9 > e21 else 'ST_DOWN' if b.close < vw and e9 < e21 else 'ST_SIDEWAYS'
        if (state == 'ST_UP' and r > 80) or (state == 'ST_DOWN' and r < 20):
            state = 'REVERSAL_RISK'
        return {'price': b.close, 'prev_close': h[-2].close, 'ema9': e9, 'ema21': e21, 'vwap': vw,
                'rsi': r, 'macd_hist': macd(c)[1], 'atr': atr, 'adx': adx, 'bandwidth': bandwidth(c),
                'relvol': rv, 'volume_rising': b.volume > h[-2].volume, 'st': state,
                'or_high': s['or_high'], 'or_low': s['or_low'],
                'or_complete': len(s['or_buckets']) == 900 // b.seconds,
                'session_open': s['first'], 'bar_low': b.low, 'bar_high': b.high,
                'history': h, 'ts': iso(b.end)}


@dataclass
class Setup:
    strategy: str
    direction: int
    entry: float
    stop: float
    target: float
    reasons: list
    invalidation: str
    invalidation_level: float | None = None


class Strategy:
    name = ''

    def __init__(self, c):
        self.c, self.p = c, c['strategies'][self.name]

    def setup(self, f, d, direction, reasons, invalidation, target=None, invalidation_level=None):
        risk = f['atr'] * {'conservative': 1.5, 'moderate': 1.25, 'aggressive': 1.0}[self.c['profile']]
        if risk <= 0:
            return None
        target = target if target is not None else f['price'] + direction * self.c['target_R'] * risk
        if direction * (target - f['price']) < self.c['target_R'] * risk - 1e-9:
            return None
        return Setup(self.name, direction, f['price'], f['price'] - direction * risk, target,
                     reasons + [d['lt'], f['st']], invalidation, invalidation_level)

    @staticmethod
    def aligned(f, d, direction):
        return d['lt'] == ('LT_UP' if direction > 0 else 'LT_DOWN') and f['st'] == ('ST_UP' if direction > 0 else 'ST_DOWN')


class ORB(Strategy):
    name = 'ORB'

    def evaluate(self, f, d):
        if not f['or_complete'] or f['relvol'] <= self.p['relvol']:
            return None
        for sign, level in [(1, f['or_high']), (-1, f['or_low'])]:
            if self.aligned(f, d, sign) and sign * (f['price'] - level) > 0 and sign * (f['prev_close'] - level) <= 0:
                return self.setup(f, d, sign, ['OR breakout', 'VWAP and EMA aligned', f"RelVol {f['relvol']:.2f}x"],
                                  f'bar close back {"below" if sign > 0 else "above"} OR level {level:.2f}', invalidation_level=level)


class TrendPullback(Strategy):
    name = 'TrendPullback'

    def evaluate(self, f, d):
        if not f['volume_rising'] or f['relvol'] <= self.p['relvol']:
            return None
        for sign in (1, -1):
            if not self.aligned(f, d, sign):
                continue
            for level in (f['ema21'], f['vwap']):
                touched = f['bar_low'] <= level if sign > 0 else f['bar_high'] >= level
                if touched and sign * (f['price'] - level) > 0:
                    return self.setup(f, d, sign, ['EMA21/VWAP touch and reclaim', 'rising volume'],
                                      f'bar close loses reclaimed reference level {level:.2f}', invalidation_level=level)


class VWAPMeanReversion(Strategy):
    name = 'VWAPMeanReversion'

    def evaluate(self, f, d):
        if f['adx'] >= self.p['adx_max'] or d['lt'] != 'LT_SIDEWAYS':
            return None
        extension = f['price'] - f['vwap']
        if abs(extension) > self.p['extension_atr'] * f['atr']:
            sign = -1 if extension > 0 else 1
            return self.setup(f, d, sign, ['sideways LT / ADX < 20', 'VWAP extension > 2 ATR'],
                              'ADX >= 20 at next close or underlying stop breached', target=f['vwap'])


class SqueezeBreakout(Strategy):
    name = 'SqueezeBreakout'

    def evaluate(self, f, d):
        if not d['daily_squeeze_20d'] or f['relvol'] <= self.p['relvol']:
            return None
        prior = f['history'][-self.p['range_bars'] - 1:-1]
        if len(prior) != self.p['range_bars']:
            return None
        for sign, level in [(1, max(b.high for b in prior)), (-1, min(b.low for b in prior))]:
            if self.aligned(f, d, sign) and sign * (f['price'] - level) > 0:
                return self.setup(f, d, sign, ['prior daily bandwidth at 20-session low', 'volume-confirmed intraday range break'],
                                  f'bar close back inside prior range at {level:.2f}', invalidation_level=level)


def bs_delta(spot, strike, iv, dte, rate, dividend, kind):
    """European Black–Scholes estimate, NOT a vendor Greek / American exercise model."""
    t = max(dte / 365, 1 / (365 * 24))
    d1 = (math.log(spot / strike) + (rate - dividend + iv * iv / 2) * t) / (iv * math.sqrt(t))
    nd = .5 * (1 + math.erf(d1 / math.sqrt(2)))
    return math.exp(-dividend * t) * (nd if kind == 'CALL' else nd - 1)


def iv_stats(history, now, iv, c):
    day = stamp(now).astimezone(ET).date().isoformat()
    by_day = {r['date']: r['iv'] for r in history if r['date'] < day and finite(r['iv']) and r['iv'] > 0
              and ('available_at' not in r or stamp(r['available_at']) <= stamp(now))}
    values = [by_day[k] for k in sorted(by_day)[-c['iv_history_days']:]]
    if len(values) < c['min_iv_history'] or max(values) == min(values):
        raise ValueError('DATA MISSING: insufficient nonconstant daily ATM IV history')
    return (100 * (iv - min(values)) / (max(values) - min(values)),
            100 * sum(v <= iv for v in values) / len(values))


def liquid(q, now, c):
    for key in ('bid', 'ask', 'strike', 'iv', 'open_interest', 'volume'):
        if not finite(q.get(key)):
            return False
    if q['bid'] <= 0 or q['ask'] < q['bid'] or q['strike'] <= 0 or q['iv'] <= 0:
        return False
    mid = (q['bid'] + q['ask']) / 2
    limit = c['cheap_max_spread'] if mid < 1 else c['max_spread_fraction'] * mid
    age = (stamp(now) - stamp(q['available_at'])).total_seconds()
    dte = (dt.date.fromisoformat(q['expiry']) - stamp(now).astimezone(ET).date()).days
    minimum = max(c['min_dte'], 7 if c['swing_style'] else 2)
    allowed_dte = minimum <= dte <= c['max_dte'] or (c['allow_zero_dte'] and dte == 0)
    return (0 <= age <= c['quote_cache_seconds'] and q['ask'] - q['bid'] <= limit + 1e-9
            and q['open_interest'] >= c['min_oi'] and q['volume'] >= c['min_option_volume']
            and allowed_dte and q.get('contract') and q.get('multiplier', 100) == 100)


class CreditSpreadOverlay:
    """Same-expiry vertical only, sell at bid / buy at ask, risk = width - credit."""
    @staticmethod
    def choose(quotes, direction, now, c):
        kind = 'PUT' if direction > 0 else 'CALL'
        qs = [q for q in quotes if q['type'] == kind and liquid(q, now, c)]
        pairs = []
        for short in qs:
            if not .2 <= abs(short['delta']) <= .4:
                continue
            for long in qs:
                if long['expiry'] != short['expiry'] or direction * (short['strike'] - long['strike']) <= 0:
                    continue
                width = abs(short['strike'] - long['strike'])
                half_spread = sum(q['ask'] - q['bid'] for q in (short, long)) / 2 * c['slippage_half_spreads']
                credit = short['bid'] - long['ask'] - half_spread * (1 - 1 / c['slippage_half_spreads'])
                net_delta = long['delta'] - short['delta']
                if 0 < credit < width and direction * net_delta > 0:
                    pairs.append({'kind': 'SPREAD', 'legs': [dict(short, action='SELL'), dict(long, action='BUY')],
                                  'premium': credit, 'delta': net_delta, 'max_loss': width - credit,
                                  'width': width, 'half_spread': half_spread,
                                  'iv': short['iv'], 'dte': (dt.date.fromisoformat(short['expiry']) - stamp(now).astimezone(ET).date()).days})
        return min(pairs, key=lambda p: p['max_loss']) if pairs else None


def select_contract(symbol, direction, spot, quotes, iv_history, now, c):
    valid = []
    for raw in quotes:
        if raw.get('symbol') != symbol or not liquid(raw, now, c):
            continue
        q = dict(raw)
        dte = (dt.date.fromisoformat(q['expiry']) - stamp(now).astimezone(ET).date()).days
        if not finite(q.get('delta')):
            if c['risk_free_rate'] is None or symbol not in c['dividend_yields']:
                continue
            q['delta'] = bs_delta(spot, q['strike'], q['iv'], dte, c['risk_free_rate'], c['dividend_yields'][symbol], q['type'])
            q['delta_source'] = 'Black-Scholes ESTIMATE (American exercise/dividends not modeled)'
        else:
            q['delta_source'] = q.get('delta_source', 'recorded Greek')
        if (q['type'] == 'CALL' and not 0 < q['delta'] <= 1) or (q['type'] == 'PUT' and not -1 <= q['delta'] < 0):
            continue
        valid.append(q)
    if not valid:
        raise ValueError('DATA MISSING: no liquid contracts / delta inputs')
    # History convention: nearest-to-30-DTE, nearest-ATM pair/contract; independent of chosen directional contract.
    atm = min(valid, key=lambda q: (abs((dt.date.fromisoformat(q['expiry']) - stamp(now).astimezone(ET).date()).days - 30), abs(q['strike'] - spot)))
    rank, percentile = iv_stats(iv_history, now, atm['iv'], c)
    if rank > c['credit_iv_rank_min'] and c['credit_overlay']:
        selected = CreditSpreadOverlay.choose(valid, direction, now, c)
    elif rank < c['long_iv_rank_max']:
        candidates = [q for q in valid if q['type'] == ('CALL' if direction > 0 else 'PUT') and c['delta_min'] <= abs(q['delta']) <= c['delta_max']]
        if not candidates:
            raise ValueError('DATA MISSING: no liquid contract in delta / DTE band')
        q = min(candidates, key=lambda q: (abs(abs(q['delta']) - .625), q['ask'] - q['bid']))
        slip = (q['ask'] - q['bid']) / 2 * c['slippage_half_spreads']
        premium = (q['bid'] + q['ask']) / 2 + slip
        selected = {'kind': q['type'], 'legs': [dict(q, action='BUY')], 'premium': premium,
                    'delta': q['delta'], 'max_loss': premium, 'half_spread': slip,
                    'iv': q['iv'], 'dte': (dt.date.fromisoformat(q['expiry']) - stamp(now).astimezone(ET).date()).days}
    else:
        raise ValueError(f'VOLATILITY FILTER: IV rank {rank:.1f}; no enabled buying/credit regime')
    if not selected:
        raise ValueError('DATA MISSING: no defined-risk credit pair')
    selected.update(iv_rank=rank, iv_percentile=percentile,
                    expected_move=spot * selected['iv'] * math.sqrt(max(selected['dte'], 0) / 365),
                    quote_label='DELAYED / timestamp of bid-ask unavailable from Yahoo; retrieval age only')
    return selected


def size_position(c, option, underlying_risk, spike, positions):
    legs = len(option['legs'])
    cost = 2 * c['commission'] * legs
    premium_stop = min(abs(option['delta']) * underlying_risk, c['premium_loss_cap'] * option['premium'])
    per_contract = (option['max_loss'] if option['kind'] == 'SPREAD' else min(option['max_loss'], premium_stop + 2 * option['half_spread'])) * 100 + cost
    budget = c['account_size'] * c['risk_fraction'] * (.5 if spike else 1)
    n = math.floor((budget + 1e-9) / per_contract)
    # The portfolio ceiling reserves full premium / vertical maximum loss, including costs.
    reserved = sum(p['remaining'] * p['max_loss_per_contract'] for p in positions)
    worst = option['max_loss'] * 100 + cost
    n = min(n, max(0, math.floor((c['account_size'] * c['max_open_risk'] - reserved) / worst)))
    return n, per_contract, worst, premium_stop, budget


class Store:
    """SQLite is canonical. State and events commit together; CSVs are derived exports."""
    def __init__(self, directory, fingerprint, quiet=False, console_color=True):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.directory / 'session.sqlite3')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript('CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, body TEXT);'
                             'CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, ts TEXT, kind TEXT, symbol TEXT, body TEXT, sent INTEGER DEFAULT 0);'
                             'CREATE TABLE IF NOT EXISTS bars (symbol TEXT, ts TEXT, body TEXT, PRIMARY KEY(symbol,ts));'
                             'CREATE TABLE IF NOT EXISTS ticks (id INTEGER PRIMARY KEY, ts TEXT, body TEXT);'
                             'CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT);')
        old = self.db.execute("SELECT value FROM metadata WHERE key='config'").fetchone()
        if old and old[0] != fingerprint:
            state_row = self.db.execute('SELECT body FROM state WHERE id=1').fetchone()
            positions = json.loads(state_row[0]).get('positions', []) if state_row else []
            if positions:
                self.db.close()
                raise ValueError('Material config/mode differs from saved session with open positions; restore the original config or use a separate data_dir')
            # No position can be affected. Keep the complete audit trail but
            # advance the checkpoint so a normal stop/start or a cosmetic
            # configuration edit does not strand the session.
            self.db.execute("UPDATE metadata SET value=? WHERE key='config'", (fingerprint,))
            self.db.execute("INSERT OR REPLACE INTO metadata VALUES ('config_migrated_at',?)", (iso(dt.datetime.now(UTC)),))
        else:
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('config',?)", (fingerprint,))
        self.db.commit()
        self.quiet = quiet
        self.console_color = console_color

    def terminal_message(self, event):
        message = event.get('message', json.dumps(event))
        # Keep persisted / network messages free of control sequences. Terminal
        # color is applied only to actionable signal output in an interactive TTY.
        if not self.console_color or not sys.stdout.isatty() or event.get('kind') != 'SIGNAL':
            return message
        direction = event.get('signal', {}).get('direction')
        color = '\033[92m' if direction == 1 else '\033[91m' if direction == -1 else ''
        return f'{color}{message}\033[0m' if color else message

    def load(self):
        row = self.db.execute('SELECT body FROM state WHERE id=1').fetchone()
        return json.loads(row[0]) if row else None

    def commit(self, state, events=(), bars=(), ticks=()):
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO state VALUES (1,?)', (json.dumps(state, allow_nan=False),))
            for b in bars:
                self.db.execute('INSERT OR IGNORE INTO bars VALUES (?,?,?)', (b.symbol, b.ts, json.dumps(asdict(b), allow_nan=False)))
            for t in ticks:
                self.db.execute('INSERT INTO ticks(ts,body) VALUES (?,?)', (t.ts, json.dumps(asdict(t), allow_nan=False)))
            for e in events:
                audit_only = e['kind'] in ('EVIDENCE_SNAPSHOT', 'CONTEXT_SNAPSHOT', 'CHAIN_SNAPSHOT')
                self.db.execute('INSERT INTO events(ts,kind,symbol,body,sent) VALUES (?,?,?,?,?)',
                                (e['ts'], e['kind'], e.get('symbol', ''), json.dumps(e, allow_nan=False), int(audit_only)))
        if not self.quiet:
            for e in events:
                if e['kind'] not in ('EVIDENCE_SNAPSHOT', 'CONTEXT_SNAPSHOT'):
                    print(self.terminal_message(e), flush=True)

    def export(self):
        for name, query in [('events', 'SELECT id,ts,kind,symbol,body FROM events'),
                            ('bars', 'SELECT symbol,ts,body FROM bars'), ('ticks', 'SELECT id,ts,body FROM ticks')]:
            target = self.directory / f'{name}.csv'
            tmp = target.with_suffix('.tmp')
            cursor = self.db.execute(query)
            with tmp.open('w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([x[0] for x in cursor.description])
                writer.writerows(cursor)
            tmp.replace(target)


def fresh_market(m, now, c):
    keys = ('vix', 'vix_prior_close', 'vix_front', 'vix_second')
    if not m or not m.get('source') or any(not finite(m.get(k)) or m[k] <= 0 for k in keys):
        raise ValueError('DATA MISSING: VIX level / prior close / front and second futures')
    age = (stamp(now) - stamp(m['available_at'])).total_seconds()
    if not 0 <= age <= c['market_max_age_seconds']:
        raise ValueError('DATA MISSING: market regime snapshot stale or from future')
    if m.get('spy_trend') not in ('LT_UP', 'LT_DOWN', 'LT_SIDEWAYS') or m.get('qqq_trend') not in ('LT_UP', 'LT_DOWN', 'LT_SIDEWAYS'):
        raise ValueError('DATA MISSING: SPY / QQQ trends')
    change = m['vix'] / m['vix_prior_close'] - 1
    backward = m['vix_front'] > m['vix_second']
    state = 'RISK_OFF' if m['vix'] >= 30 or backward or m['spy_trend'] == m['qqq_trend'] == 'LT_DOWN' else 'RISK_ON' if m['spy_trend'] == m['qqq_trend'] == 'LT_UP' and m['vix'] < 25 else 'NEUTRAL'
    return state, change > .15


def event_block(calendar, symbol, now, c):
    if c['allow_event_trades']:
        return None
    day = stamp(now).astimezone(ET).date().isoformat()
    coverage = calendar.get('coverage', {})
    # Coverage is explicit evidence, not inferred from a provider returning an empty list.
    for kind in ('earnings', 'ex_dividend', 'economic'):
        item = coverage.get(kind, {})
        if not item.get('source') or not item.get('start', '9999') <= day <= item.get('end', '0000'):
            return 'DATA MISSING: verified ' + kind + ' calendar coverage'
        if kind != 'economic' and symbol not in item.get('symbols', []):
            return 'DATA MISSING: corporate calendar coverage for ' + symbol
        if stamp(item['available_at']) > stamp(now):
            return 'DATA MISSING: future calendar coverage'
    for event in calendar.get('events', []):
        if event.get('symbol', '*') not in (symbol, '*'):
            continue
        if stamp(event['available_at']) > stamp(now):
            continue
        if event['kind'] in ('earnings', 'ex_dividend') and event['date'] == day:
            return 'BLOCKED: ' + event['kind'] + ' event day'
        if event['kind'] == 'economic' and event.get('impact') == 'high' and abs((stamp(event['ts']) - stamp(now)).total_seconds()) <= 1800:
            return 'BLOCKED: high-impact event within 30 minutes'
    return None


def signal_text(s):
    option = s['option']
    contracts = '; '.join(f"{q['action']} {q['contract']} {q['expiry']} {q['strike']:g}{q['type'][0]} bid/ask {q['bid']:.2f}/{q['ask']:.2f}, delta {q['delta']:.3f} ({q['delta_source']}), IV {q['iv']:.1%}" for q in option['legs'])
    action = 'PROPOSE ' + ('BULL PUT' if s['direction'] > 0 else 'BEAR CALL') + ' SPREAD' if option['kind'] == 'SPREAD' else 'BUY ' + option['kind']
    return (f"{stamp(s['ts']).astimezone(ET).isoformat()} SIGNAL {action} {s['symbol']} | Strategy: {s['strategy']} | Score {s['score']} (rule score, not probability)\n"
            f" Underlying: entry {s['entry']:.2f}, stop {s['stop']:.2f}, target {s['target']:.2f} ({s['rr']:.2f}R)\n"
            f" Contract: {contracts}; DTE {option['dte']}; ~${option['premium']:.2f} {'credit' if option['kind'] == 'SPREAD' else 'debit'} (DELAYED)\n"
            f" Size: {s['size']} contracts (planned risk ${s['planned_risk']:.2f}, reserved max loss ${s['maximum_risk']:.2f}) | Move stop to BE at {s['breakeven']:.2f}\n"
            f" Premium stop distance ~${s['premium_stop']:.2f}; first partial at {s['partial_target']:.2f}; trail {s['trail_atr']} ATR after {s['trail_R']}R\n"
            f" IV rank {option['iv_rank']:.1f}, percentile {option['iv_percentile']:.1f}; IV/RV {s['iv_vs_rv']:.2f}; expected move ±{option['expected_move']:.2f}\n"
            f" Why: {', '.join(s['reasons'])}\n Invalidation: {s['invalidation']}\n PAPER ONLY: delayed quotes and delta-based P&L estimates; verify live executable quotes.")


class Engine:
    def __init__(self, c, sessions, store, mode='paper'):
        self.c, self.sessions, self.store, self.mode = c, sessions, store, mode
        self.builder = BarBuilder(c['bar_seconds'])
        self.features = Features()
        self.daily, self.chains, self.iv_history, self.market, self.calendar = {}, {}, {}, {}, {}
        self.strategies = [ORB(c), TrendPullback(c), VWAPMeanReversion(c), SqueezeBreakout(c)]
        self.state = store.load() or {'positions': [], 'closed': [], 'cooldowns': {}, 'counts': {}, 'day': '',
                                    'day_pnl': 0., 'halted': False, 'signals': 0, 'errors': 0, 'last_ticks': {}, 'summaries': []}
        self.events = []
        self.last_notice = {}
        # Rebuild indicators from persisted bars, including today's VWAP/OR.
        records = store.db.execute('SELECT body FROM bars ORDER BY ts,symbol').fetchall()
        for (raw,) in records:
            b = Bar(**json.loads(raw))
            self.features.update(b, sessions)
            self.builder.watermark[b.symbol] = max(self.builder.watermark.get(b.symbol, 0), b.end.timestamp())
        for symbol, raw in self.state.get('pending_bars', {}).items():
            self.builder.pending[symbol] = Bar(**raw)
        for symbol, raw in self.state['last_ticks'].items():
            self.builder.watermark[symbol] = max(self.builder.watermark.get(symbol, 0), stamp(raw['ts']).timestamp())
        for (raw,) in store.db.execute('SELECT body FROM ticks ORDER BY id DESC LIMIT 100000').fetchall():
            t = Tick(**json.loads(raw))
            key = (t.source, t.symbol, t.trade_id) if t.trade_id else (t.source, t.symbol, t.ts, t.price, t.volume, tuple(t.conditions))
            if key not in self.builder.seen:
                self.builder.seen.add(key)
                self.builder.keys.append(key)

    def emit(self, kind, now, symbol='', **payload):
        self.events.append(dict(ts=iso(now), kind=kind, symbol=symbol, **payload))

    def notice(self, now, symbol, message):
        key = (symbol, message)
        if (stamp(now) - self.last_notice.get(key, dt.datetime.min.replace(tzinfo=UTC))).total_seconds() < 60:
            return
        self.last_notice[key] = stamp(now)
        self.state['errors'] += 1
        self.emit('DATA_QUALITY', now, symbol, message=f'{iso(now)} {symbol} {message}')

    def data_error(self, now, symbol, message):
        self.state['errors'] += 1
        self.emit('DATA_ERROR', now, symbol, message=f'{iso(now)} {symbol} DATA_ERROR: {message}')

    def commit(self, bars=(), ticks=()):
        self.state['pending_bars'] = {s: asdict(b) for s, b in self.builder.pending.items()}
        self.store.commit(self.state, self.events, bars, ticks)
        self.events = []

    def day(self, now):
        day = stamp(now).astimezone(ET).date().isoformat()
        if self.state['day'] != day:
            if self.state['day']:
                self.summary(now)
            self.state.update(day=day, day_pnl=0., halted=False, signals=0, errors=0, counts={})

    def summary(self, now):
        day = self.state['day']
        if not day or day in self.state['summaries']:
            return
        trades = [p for p in self.state['closed'] if stamp(p['exit_ts']).astimezone(ET).date().isoformat() == day]
        rs = [p['pnl'] / p['initial_risk'] for p in trades]
        self.emit('SUMMARY', now, message=f'EOD {day} PAPER / DELTA MODEL: signals={self.state["signals"]}, closed={len(rs)}, win_rate={sum(r > 0 for r in rs) / len(rs) if rs else None}, average_R={statistics.fmean(rs) if rs else None}, best_R={max(rs) if rs else None}, worst_R={min(rs) if rs else None}, estimated_PnL={self.state["day_pnl"]:.2f}, data_quality_issues={self.state["errors"]}, unresolved={len(self.state["positions"])}')
        self.state['summaries'].append(day)

    def gate(self, symbol, now, require_tick=True):
        limits = self.sessions.deadlines(now)
        if not limits or not limits[0] <= stamp(now) < limits[1]:
            return 'BLOCKED: outside entry window'
        if self.state['halted']:
            return 'BLOCKED: daily -3R circuit breaker'
        if require_tick:
            last = self.state['last_ticks'].get(symbol)
            if not last or not 0 <= (stamp(now) - stamp(last['ts'])).total_seconds() <= self.c['stale_seconds']:
                return 'DATA MISSING: stale feed'
        if symbol not in self.c['sectors']:
            return 'DATA MISSING: sector classification'
        d = self.daily.get(symbol)
        if not d or d['session_date'] != stamp(now).astimezone(ET).date().isoformat() or stamp(d['as_of']) > stamp(now):
            return 'DATA MISSING: current daily context'
        try:
            block = event_block(self.calendar, symbol, now, self.c)
        except (ValueError, KeyError, TypeError):
            return 'DATA MISSING: malformed event calendar'
        if block:
            return block
        try:
            fresh_market(self.market, now, self.c)
        except (ValueError, KeyError, TypeError) as exc:
            return str(exc)
        return None

    def on_bar(self, b, warmup=False):
        if not b.valid():
            self.notice(b.end, b.symbol, 'DATA MISSING: invalid OHLCV / VWAP bar')
            return
        f = self.features.update(b, self.sessions)
        if warmup:
            return
        now = b.end
        self.day(now)
        for p in list(self.state['positions']):
            if p['symbol'] == b.symbol:
                p['atr'] = f['atr'] if f else p['atr']
                invalid = (f and p['strategy'] == 'VWAPMeanReversion' and f['adx'] >= 20) or (p.get('invalidation_level') is not None and p['direction'] * (b.close - p['invalidation_level']) < 0)
                if invalid:
                    if p['active']:
                        self.exit(p, b.close, now, 'INVALIDATED', p['remaining'])
                    else:
                        self.state['positions'].remove(p)
                        self.emit('CANCEL', now, b.symbol, message='CANCEL: setup invalidated before paper entry')
        blocked = self.gate(b.symbol, now, require_tick=self.mode != 'backtest')
        if blocked or not f:
            self.notice(now, b.symbol, blocked or 'DATA MISSING: indicator warmup')
            return
        d = self.daily[b.symbol]
        f['gap_pct'] = f['session_open'] / d['prior_close'] - 1
        # Feed changes invalidate comparisons until an entire indicator window is homogeneous.
        if len({x.source for x in f['history'][-40:]}) > 1:
            self.notice(now, b.symbol, 'DATA MISSING: mixed feeds; warming 40 same-source bars')
            return
        recent = f['history'][-40:]
        if any(stamp(a.ts).astimezone(ET).date() == stamp(z.ts).astimezone(ET).date() and a.end != stamp(z.ts) for a, z in zip(recent, recent[1:])):
            self.notice(now, b.symbol, 'DATA MISSING: gaps in last 40 indicator bars')
            return
        for strategy in self.strategies:
            if not strategy.p['enabled']:
                continue
            mr = strategy.name == 'VWAPMeanReversion'
            if self.c['preference'] in ('momentum', 'momentum/ORB') and mr or self.c['preference'] == 'mean-reversion' and not mr:
                continue
            key = f'{b.symbol}:{strategy.name}'
            if self.state['counts'].get(key, 0) >= strategy.p['max_per_day']:
                continue
            last = self.state['cooldowns'].get(key)
            if last and (stamp(now) - stamp(last)).total_seconds() < strategy.p['cooldown_seconds']:
                continue
            setup = strategy.evaluate(f, d)
            if setup:
                self.propose(b.symbol, setup, f, d, now, key)

    def propose(self, symbol, setup, f, d, now, key):
        positions = self.state['positions']
        if any(p['symbol'] == symbol for p in positions):
            return
        sector = self.c['sectors'][symbol]
        if len(positions) >= self.c['max_positions'] or sum(p['sector'] == sector for p in positions) >= self.c['max_sector'] or sum(p['direction'] == setup.direction for p in positions) >= self.c['max_direction']:
            self.notice(now, symbol, 'BLOCKED: portfolio concentration limit')
            return
        try:
            regime, spike = fresh_market(self.market, now, self.c)
            option = select_contract(symbol, setup.direction, setup.entry, self.chains.get(symbol, []), self.iv_history.get(symbol, []), now, self.c)
        except (ValueError, KeyError, TypeError) as exc:
            self.notice(now, symbol, str(exc))
            return
        distance = abs(setup.entry - setup.stop)
        n, loss, maximum, premium_stop, budget = size_position(self.c, option, distance, spike, positions)
        if premium_stop <= 2 * option['half_spread'] + 2 * self.c['commission'] * len(option['legs']) / 100:
            self.notice(now, symbol, 'BLOCKED: round-trip option costs consume premium stop distance')
            return
        aligned = Strategy.aligned(f, d, setup.direction)
        regime_fit = (setup.direction > 0 and regime == 'RISK_ON') or (setup.direction < 0 and regime == 'RISK_OFF')
        parts = {'trend_alignment': 30 if aligned else 10, 'volume_volatility': (15 if f['relvol'] > 1.3 else 5) + 10,
                 'liquidity': 20, 'regime_fit': 15 if regime_fit else 8 if regime == 'NEUTRAL' else 0, 'reward_risk': 10}
        s = dict(asdict(setup), ts=iso(now), symbol=symbol, option=option, size=n, planned_risk=n * loss,
                 maximum_risk=n * maximum, budget=budget, premium_stop=premium_stop,
                 score=sum(parts.values()), score_components=parts, breakeven=setup.entry + setup.direction * distance,
                 partial_target=setup.entry + setup.direction * self.c['partial_R'] * distance,
                 trail_atr=self.c['trail_atr'], trail_R=self.c['trail_R'],
                 rr=abs(setup.target - setup.entry) / distance, iv_vs_rv=option['iv'] / d['realized_vol'] if d['realized_vol'] > 0 else 0,
                 indicator_context={k: v for k, v in f.items() if k != 'history'}, daily_context=d,
                 mode=self.mode, reasons=setup.reasons + [regime, 'liquidity passed', 'IV filter passed'] + (['VIX spike: budget halved'] if spike else []) + (['EVENT TRADE OPT-IN'] if self.c['allow_event_trades'] else []))
        self.emit('SIGNAL', now, symbol, signal=s, message=signal_text(s))
        self.state['cooldowns'][key] = iso(now)
        self.state['counts'][key] = self.state['counts'].get(key, 0) + 1
        self.state['signals'] += 1
        if n == 0:
            return
        p = dict(s, sector=sector, remaining=n, initial_risk=n * loss, max_loss_per_contract=maximum,
                 pnl=0., best_R=0., atr=f['atr'], initial_distance=distance, partial=False, moved=False,
                 active=False, exit_requested=False, last_price=setup.entry)
        # Proposal becomes an explicit PAPER entry only on the next observed tick/bar open.
        self.state['positions'].append(p)

    def activate(self, p, price, now):
        if self.gate(p['symbol'], now, require_tick=self.mode != 'backtest') or (stamp(now) - stamp(p['ts'])).total_seconds() > self.c['stale_seconds'] or abs(price - p['entry']) > .25 * p['initial_distance']:
            self.state['positions'].remove(p)
            self.emit('CANCEL', now, p['symbol'], message=f'CANCEL {p["symbol"]}: setup stale, blocked, or entry drift >0.25R')
            return False
        # Re-anchor to actual next underlying observation; premium adjusted by explicitly modeled delta.
        shift = price - p['entry']
        debit_change = p['option']['delta'] * shift
        opt = p['option']
        opt['premium'] += -debit_change if opt['kind'] == 'SPREAD' else debit_change
        if opt['premium'] <= 0 or (opt['kind'] == 'SPREAD' and opt['premium'] >= opt['width']):
            self.state['positions'].remove(p)
            self.emit('CANCEL', now, p['symbol'], message='CANCEL: invalid modeled entry premium')
            return False
        opt['max_loss'] = opt['width'] - opt['premium'] if opt['kind'] == 'SPREAD' else opt['premium']
        others = [x for x in self.state['positions'] if x is not p]
        _, spike = fresh_market(self.market, now, self.c)
        n, loss, maximum, premium_stop, _ = size_position(self.c, opt, p['initial_distance'], spike, others)
        n = min(n, p['size'])
        if n == 0 or premium_stop <= 2 * opt['half_spread'] + 2 * self.c['commission'] * len(opt['legs']) / 100:
            self.state['positions'].remove(p)
            self.emit('CANCEL', now, p['symbol'], message='CANCEL: zero affordable contracts or costs consume stop distance at entry')
            return False
        for key in ('stop', 'target', 'breakeven', 'partial_target'):
            p[key] += shift
        p.update(entry=price, size=n, remaining=n, initial_risk=n * loss, max_loss_per_contract=maximum,
                 premium_stop=premium_stop, active=True, entry_ts=iso(now), last_price=price)
        self.emit('ENTRY', now, p['symbol'], message=f'ENTRY PAPER {p["symbol"]} {n} contracts; underlying {price:.2f}, stop {p["stop"]:.2f}, target {p["target"]:.2f}; premium {opt["premium"]:.2f} ESTIMATED from DELAYED quote')
        return True

    def pnl_per_contract(self, p, price):
        opt = p['option']
        # Entry is already worse than mid by half_spread. Model liquidation from
        # that original mid, crossing the spread AGAIN on exit, not from the ask.
        change = opt['delta'] * (price - p['entry']) - 2 * opt['half_spread']
        if opt['kind'] == 'SPREAD':
            change = min(opt['premium'], max(-opt['max_loss'], change))
        else:
            change = max(-opt['premium'], change)
        return change * 100 - 2 * self.c['commission'] * len(opt['legs'])

    def exit(self, p, price, now, reason, count):
        pnl = self.pnl_per_contract(p, price) * count
        p['pnl'] += pnl
        self.state['day_pnl'] += pnl
        p['remaining'] -= count
        self.emit(reason, now, p['symbol'], message=f'{reason} PAPER {p["symbol"]} underlying {price:.2f}; {count} contracts, modeled P&L ${pnl:.2f} (DELAYED entry, fixed-delta approximation)', pnl=pnl)
        if p['remaining'] == 0:
            self.state['positions'].remove(p)
            p.update(exit_ts=iso(now), exit_reason=reason)
            self.state['closed'].append(p)
        self.breaker(now)

    def breaker(self, now):
        marked = sum(min(0, self.pnl_per_contract(p, p['last_price']) * p['remaining']) for p in self.state['positions'] if p['active'])
        if self.state['day_pnl'] + marked <= -self.c['daily_loss_R'] * self.c['account_size'] * self.c['risk_fraction']:
            if not self.state['halted']:
                self.emit('CIRCUIT_BREAKER', now, message='CIRCUIT_BREAKER: estimated realized + open losses <= daily limit; suppress entries')
            self.state['halted'] = True

    def manage(self, symbol, price, now):
        for p in list(self.state['positions']):
            if p['symbol'] != symbol:
                continue
            if not p['active']:
                if stamp(now) < stamp(p['ts']):
                    continue
                if not self.activate(p, price, now):
                    continue
            p['last_price'] = price
            sign, risk = p['direction'], p['initial_distance']
            r = sign * (price - p['entry']) / risk
            p['best_R'] = max(p['best_R'], r)
            limits = self.sessions.deadlines(now)
            expired_session = stamp(p['entry_ts']).astimezone(ET).date() < stamp(now).astimezone(ET).date()
            timed_out = (stamp(now) - stamp(p['entry_ts'])).total_seconds() >= self.c['time_stop_minutes'] * 60 and p['best_R'] < .5
            premium_loss = -p['option']['delta'] * (price - p['entry']) + 2 * p['option']['half_spread']
            reason = ('STOP_HIT' if sign * (price - p['stop']) <= 0 or premium_loss >= p['premium_stop'] else
                      'TARGET_HIT' if sign * (price - p['target']) >= 0 else
                      'TIME_EXIT' if expired_session or timed_out or p['exit_requested'] or (limits and stamp(now) >= limits[2]) else None)
            if reason:
                self.exit(p, price, now, reason, p['remaining'])
                continue
            if r >= 1 and not p['moved']:
                p['stop'], p['moved'] = p['entry'], True
                self.emit('MOVE_STOP', now, symbol, message=f'MOVE_STOP {symbol}: underlying stop to entry {p["entry"]:.2f}; option costs remain')
            if r >= self.c['partial_R'] and not p['partial']:
                count = math.floor(p['size'] * self.c['partial_fraction'])
                p['partial'] = True
                if count and count < p['remaining']:
                    self.exit(p, price, now, 'PARTIAL_TARGET', count)
                else:
                    self.emit('PARTIAL_TARGET', now, symbol, message=f'PARTIAL_TARGET {symbol}: reached; only one contract, no fractional sale')
            if r >= self.c['trail_R']:
                trail = price - sign * self.c['trail_atr'] * p['atr']
                if sign * (trail - p['stop']) > .01:
                    p['stop'] = trail
                    self.emit('TRAILING_STOP', now, symbol, message=f'TRAILING_STOP {symbol}: {trail:.2f}')
        self.breaker(now)

    def tick(self, t):
        now = stamp(t.ts)
        if t.symbol not in self.c['symbols']:
            return
        if not self.c['allow_extended'] and not self.sessions.regular(now):
            return
        accepted, why = self.builder.accept(t)
        if not accepted:
            if why != 'duplicate tick':
                # Finnhub can batch trades in non-monotonic transport order.
                # A late print cannot safely revise a closed bar or emitted alert,
                # so discard it, but do not mistake it for a missing feed.
                self.notice(now, t.symbol, 'DATA QUALITY: out-of-order tick discarded')
                self.commit()
            return
        self.day(now)
        bars = self.builder.flush(now)
        for b in bars:
            self.on_bar(b)
        self.state['last_ticks'][t.symbol] = asdict(t)
        self.manage(t.symbol, t.price, now)
        self.builder.add(t)
        self.commit(bars, [t])

    def heartbeat(self, now):
        self.day(now)
        bars = self.builder.flush(now)
        for b in bars:
            self.on_bar(b)
        limits = self.sessions.deadlines(now)
        if self.sessions.regular(now):
            for symbol in self.c['symbols']:
                last = self.state['last_ticks'].get(symbol)
                if not last:
                    began = stamp(self.state.get('feed_started_at', now))
                    if (stamp(now) - began).total_seconds() > self.c['stale_seconds']:
                        self.notice(now, symbol, 'DATA MISSING: no first accepted tick after 60s / feed stale')
                elif (stamp(now) - stamp(last['ts'])).total_seconds() > self.c['stale_seconds']:
                    self.notice(now, symbol, 'DATA MISSING: no accepted ticks >60s / feed stale')
        for p in list(self.state['positions']):
            if not p['active']:
                if (stamp(now) - stamp(p['ts'])).total_seconds() > self.c['stale_seconds']:
                    self.state['positions'].remove(p)
                    self.emit('CANCEL', now, p['symbol'], message='CANCEL: no timely entry observation')
                continue
            timeout = p['best_R'] < .5 and (stamp(now) - stamp(p['entry_ts'])).total_seconds() >= self.c['time_stop_minutes'] * 60
            old = stamp(p['entry_ts']).astimezone(ET).date() < stamp(now).astimezone(ET).date()
            if (old or timeout or limits and stamp(now) >= limits[2]) and not p['exit_requested']:
                p['exit_requested'] = True
                self.emit('TIME_EXIT', now, p['symbol'], message=f'TIME_EXIT / FLATTEN ALERT {p["symbol"]}: close position; waiting for fresh observation, no assumed fill')
        if limits and stamp(now) >= self.sessions.bounds(now)[1]:
            self.summary(now)
        self.commit(bars)


class HTTP:
    """Bounded retries, no secrets in error text; paced per provider."""
    def __init__(self, interval=.35, budget=None, error_log=None):
        self.interval, self.budget = interval, budget
        self.last, self.used = 0., 0
        self.error_log = error_log or (lambda text: print(text, file=sys.stderr, flush=True))

    def get(self, url, params=None, headers=None):
        if params:
            url += '?' + urllib.parse.urlencode(params)
        for attempt in range(4):
            if self.budget is not None and self.used >= self.budget:
                raise ValueError('DATA MISSING: provider request budget exhausted')
            time.sleep(max(0, self.interval - (time.monotonic() - self.last)))
            self.last, self.used = time.monotonic(), self.used + 1
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=20) as response:
                    body = json.load(response)
                if isinstance(body, dict) and body.get('status') == 'error':
                    raise ValueError('Provider returned an error; code=' + str(body.get('code', 'unknown')))
                return body
            except urllib.error.HTTPError as exc:
                self.error_log(f'DATA_ERROR HTTP {exc.code}; attempt {attempt + 1}')
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                    raise ValueError(f'DATA MISSING: provider HTTP {exc.code}') from None
                retry = exc.headers.get('Retry-After', '')
                time.sleep(min(60, float(retry) if retry.isdigit() else 2 ** attempt + random.random()))
            except (urllib.error.URLError, TimeoutError):
                self.error_log(f'DATA_ERROR provider connection; attempt {attempt + 1}')
                if attempt == 3:
                    raise ValueError('DATA MISSING: provider connection failed') from None
                time.sleep(2 ** attempt)


class HistoryProvider:
    """Unofficial Yahoo history adapter for a signals-only system.

    It has no brokerage, account, order, or execution capability. Daily data is
    used for context; one-minute bars are delayed warm-up data only. Finnhub is
    the sole live tick connection.
    """
    def __init__(self, c, sessions):
        self.c, self.sessions = c, sessions

    def daily(self, symbol, now):
        import yfinance as yf
        end = stamp(now).astimezone(ET).date().isoformat()
        frame = yf.Ticker(symbol).history(start=(stamp(now) - dt.timedelta(days=800)).date().isoformat(),
                                          end=end, auto_adjust=True, actions=False, prepost=False)
        return normalize_daily(frame, now)

    def intraday(self, symbol, now):
        """Use actual one-minute Yahoo bars; never invent sub-minute warmup data."""
        if self.c['bar_seconds'] != 60:
            raise ValueError('DATA MISSING: Yahoo offers no usable sub-minute warmup; wait for 40 live Finnhub bars')
        import yfinance as yf
        now = stamp(now)
        completed = stamp(math.floor(now.timestamp() / 60) * 60)
        # Yahoo limits 1m history; seven calendar days usually yields five completed US sessions.
        frame = yf.Ticker(symbol).history(start=(now - dt.timedelta(days=7)).date().isoformat(),
                                          end=(now + dt.timedelta(days=1)).date().isoformat(),
                                          interval='1m', auto_adjust=False, actions=False, prepost=False)
        result = []
        for timestamp, row in frame.iterrows():
            start = stamp(timestamp.to_pydatetime())
            volume = float(row['Volume'])
            if start >= completed or not self.sessions.regular(start) or not finite(volume) or volume <= 0:
                continue
            values = [float(row[key]) for key in ('Open', 'High', 'Low', 'Close')]
            if all(finite(value) and value > 0 for value in values):
                result.append(Bar(symbol, iso(start), 60, *values, volume, float(row['Close']) * volume, 'yahoo-delayed-1m'))
        result = [b for b in result if self.sessions.regular(b.ts) and b.end <= completed and b.valid()]
        prior_days = sorted({stamp(b.ts).astimezone(ET).date() for b in result if stamp(b.ts).astimezone(ET).date() < now.astimezone(ET).date()})
        if len(prior_days) < self.c['warmup_sessions']:
            raise ValueError('DATA MISSING: fewer than five intraday warmup sessions')
        start_day = prior_days[-self.c['warmup_sessions']]
        return [b for b in result if stamp(b.ts).astimezone(ET).date() >= start_day]


def regular_conditions(conditions, provider='finnhub'):
    # Finnhub's condition-code semantics are not a complete SIP sale-condition
    # map. Preserve them on Tick for audit instead of silently rejecting a print
    # based on an incomplete local allowlist. Session, monotonicity, price and
    # positive-volume validation happen elsewhere.
    return True


def load_json(path):
    with Path(path).open() as file:
        return json.load(file)


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def project_root(c):
    explicit = c['project_sources'].get('root')
    if explicit:
        return Path(explicit).expanduser().resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / 'src/trading/research/market_data.py').is_file():
            return parent
    raise ValueError('Set project_sources.root to the existing trading project')


def project_sectors(c):
    path = project_root(c) / c['project_sources']['universe_file']
    if not path.exists():
        return {}
    with path.open(newline='') as file:
        return {r['ticker'].strip().upper(): r['sector'].strip() for r in csv.DictReader(file)
                if r.get('ticker') and r.get('sector')}


def project_status(c):
    root = project_root(c)
    daily_files = sorted({str(p.relative_to(root)) for folder in c['project_sources']['daily_dirs']
                          for pattern in ('*.parquet', '*.csv') for p in (root / folder).glob(pattern)})
    reports = sorted((root / c['project_sources']['report_root']).glob('*/metadata/run_metadata.json'))
    return {'root': str(root), 'daily_ohlcv_files': daily_files, 'sector_count': len(project_sectors(c)),
            'latest_report': str(reports[-1].parent.parent) if reports else None,
            'daily_downloader': 'trading.research.market_data.MarketDataService (2y via existing scanner)',
            'earnings_downloader': 'trading.research.legacy_scanner.SP500SwingScanner.upcoming_earnings',
            'gaps': ['Daily OHLC cannot replace intraday trades/bars or historical option IV.',
                     'Reports are snapshots, not the full two-year daily series.',
                     'Earnings flags are not complete earnings/ex-dividend/economic coverage.',
                     'No VIX front/second futures curve is supplied by the stock scanner.']}


def normalize_daily(frame, now):
    """Convert actual dated OHLCV only; never build history out of indicator reports."""
    import pandas as pd
    frame = frame.copy()
    frame.columns = [str(k).lower() for k in frame.columns]
    if 'date' in frame.columns:
        frame = frame.set_index('date')
    if not isinstance(frame.index, pd.DatetimeIndex):
        if pd.api.types.is_numeric_dtype(frame.index.dtype):
            raise ValueError('Daily history needs a Date column or DatetimeIndex')
        frame.index = pd.to_datetime(frame.index, errors='raise')
    today = stamp(now).astimezone(ET).date()
    rows = []
    for date, r in frame.sort_index().iterrows():
        day = date.tz_convert(ET).date() if date.tzinfo else date.date()
        if day >= today:
            continue
        row = {'date': day.isoformat(), **{key: float(r[key]) for key in ('open', 'high', 'low', 'close', 'volume')}}
        if (not all(finite(row[k]) for k in ('open', 'high', 'low', 'close', 'volume'))
                or row['low'] <= 0 or row['volume'] < 0
                or not row['low'] <= min(row['open'], row['close']) <= max(row['open'], row['close']) <= row['high']):
            raise ValueError('Invalid dated daily OHLCV')
        rows.append(row)
    if len(rows) < 253 or len({r['date'] for r in rows}) != len(rows):
        raise ValueError('Need 253 distinct completed daily bars')
    return rows


def existing_scanner(c, now):
    """Reuse existing provider code without running its universe/report/portfolio pipeline."""
    source = str(project_root(c) / 'src')
    if source not in sys.path:
        sys.path.insert(0, source)
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        from trading.research.legacy_scanner import ScannerConfig, SP500SwingScanner
        import yfinance as yf
        cache = Path(c['data_dir']) / 'yahoo-cache'
        cache.mkdir(parents=True, exist_ok=True)
        yf.set_tz_cache_location(str(cache))
        scanner = SP500SwingScanner(ScannerConfig(history_period='2y', log_file=None, log_level='WARNING'))
        scanner.now = stamp(now).astimezone(ET)
        return scanner
    finally:
        sys.dont_write_bytecode = old_bytecode


def close_scanner(scanner):
    """Release optional resources exposed by whichever scanner version exists.

    The project's scanner has changed across revisions: some versions own a
    requests session and/or logging handlers, while others own neither.
    Cleanup must never stop live signal startup.
    """
    closer = getattr(getattr(scanner, 'http', None), 'close', None)
    if callable(closer):
        try:
            closer()
        except Exception:
            pass
    logger = getattr(scanner, 'log', None)
    for handler in list(getattr(logger, 'handlers', ())):
        try:
            logger.removeHandler(handler)
            handler.close()
        except Exception:
            pass


def prepare_project_inputs(c, now, refresh=False, sessions=None):
    """Build three input files; missing evidence remains explicitly missing.

    Existing data/reports, raw data, scanner source and portfolio files are read-only.
    External complete calendars / futures quotes already in output files survive refresh.
    """
    root = project_root(c)
    symbols = list(dict.fromkeys(['SPY', 'QQQ'] + c['symbols']))
    paths = {key: Path(c[key]) if c[key] else root / 'data/intraday_options/inputs' / name
             for key, name in [('history_file', 'history.json'), ('market_file', 'market.json'), ('events_file', 'events.json')]}
    paths = {k: p if p.is_absolute() else root / p for k, p in paths.items()}
    # Enforce that the bridge cannot overwrite an old report or source file by misconfiguration.
    if len(set(p.resolve() for p in paths.values())) != 3 or any(p.suffix != '.json' for p in paths.values()):
        raise ValueError('history_file, market_file, events_file must be three distinct JSON paths')
    protected = [root / 'src', root / 'data/reports', root / 'data/portfolio', root / 'data/universe']
    if any(p.resolve().is_relative_to(folder.resolve()) for p in paths.values() for folder in protected):
        raise ValueError('Generated input files cannot overwrite source, research reports, universe, or portfolio data')
    history = load_json(paths['history_file']) if paths['history_file'].exists() else {}
    history.setdefault('daily', {})
    history.setdefault('bars', [])
    history.setdefault('iv_history', {})
    provenance = history.setdefault('daily_sources', {})
    errors = []
    basis = c['project_sources']['daily_price_basis']
    for symbol in symbols:
        # Symbols are filenames here, so reject directory traversal even before live config validation.
        if not re.fullmatch(r'[A-Z0-9^.=-]+', symbol):
            raise ValueError('Invalid local-history ticker')
        for folder in c['project_sources']['daily_dirs']:
            found = False
            for suffix in ('.parquet', '.csv'):
                path = root / folder / (symbol + suffix)
                if not path.exists():
                    continue
                try:
                    import pandas as pd
                    frame = pd.read_parquet(path) if suffix == '.parquet' else pd.read_csv(path)
                    rows = normalize_daily(frame, now)
                    existing = history['daily'].get(symbol, [])
                    if not existing or rows[-1]['date'] >= existing[-1]['date']:
                        history['daily'][symbol] = rows
                        provenance[symbol] = {'source': str(path), 'price_basis': basis, 'loaded_at': iso(now)}
                    found = True
                    break
                except Exception as exc:
                    errors.append(f'{symbol}: local daily import: {safe_error(exc)}')
            if found:
                break
    scanner = None
    try:
        if refresh:
            scanner = existing_scanner(c, now)
            old_bytecode = sys.dont_write_bytecode
            sys.dont_write_bytecode = True
            try:
                from trading.research.market_data import MarketDataService
                provider = MarketDataService(scanner)
                downloaded = provider.download_adjusted(symbols) if basis == 'adjusted' else provider.download(symbols)
            finally:
                sys.dont_write_bytecode = old_bytecode
            for symbol, frame in downloaded.items():
                try:
                    history['daily'][symbol] = normalize_daily(frame, now)
                    provenance[symbol] = {'source': 'existing MarketDataService / Yahoo Finance (2y)', 'price_basis': basis, 'loaded_at': iso(now)}
                except Exception as exc:
                    errors.append(f'{symbol}: downloaded daily import: {safe_error(exc)}')
            errors.extend(scanner.errors)
    except Exception as exc:
        errors.append('Existing downloader failed: ' + safe_error(exc))
    contexts = {}
    prior_day = None
    if sessions:
        previous = stamp(now) - dt.timedelta(days=1)
        for _ in range(15):
            if sessions.bounds(previous):
                prior_day = previous.astimezone(ET).date().isoformat()
                break
            previous -= dt.timedelta(days=1)
    for symbol in symbols:
        try:
            ctx = daily_context(history['daily'][symbol], history['daily']['SPY'], now)
            if prior_day and ctx['last_daily_date'] != prior_day:
                raise ValueError('daily history does not end on previous trading session')
            if (stamp(now).astimezone(ET).date() - dt.date.fromisoformat(ctx['last_daily_date'])).days > 5:
                raise ValueError('daily history is stale')
            contexts[symbol] = ctx
        except Exception as exc:
            errors.append(f'{symbol}: DATA MISSING daily context: {safe_error(exc)}')
    history.update(prepared_at=iso(now), prepared_by='intraday_options project bridge')
    local_iv = Path(c['data_dir']) / 'iv-history.json'
    if local_iv.exists():
        for symbol, records in load_json(local_iv).items():
            saved = {r['date']: r for r in history['iv_history'].get(symbol, [])}
            saved.update({r['date']: r for r in records})
            history['iv_history'][symbol] = list(saved.values())
    market = load_json(paths['market_file']) if paths['market_file'].exists() else {}
    for symbol, key in [('SPY', 'spy_trend'), ('QQQ', 'qqq_trend')]:
        if symbol in contexts:
            market[key] = contexts[symbol]['lt']
            market[key + '_as_of'] = contexts[symbol]['last_daily_date']
        else:
            market.pop(key, None)
            market.pop(key + '_as_of', None)
    # Preserve live VIX/futures values AND original quote timestamps. A daily refresh
    # must never freshen old volatility quotes or substitute a stock risk_on flag.
    market['prepared_at'] = iso(now)
    market['daily_context_source'] = 'completed daily OHLC / existing project bridge'
    missing_market = [k for k in ('vix', 'vix_prior_close', 'vix_front', 'vix_second', 'available_at', 'source', 'spy_trend', 'qqq_trend') if not market.get(k)]
    market['data_missing'] = missing_market
    calendar = load_json(paths['events_file']) if paths['events_file'].exists() else {'coverage': {}, 'events': []}
    known = {(r.get('kind'), r.get('symbol'), r.get('date'), r.get('ts')) for r in calendar['events']}
    def add_earnings(symbol, date, source, available):
        if symbol not in c['symbols'] or not date:
            return
        try:
            date = dt.date.fromisoformat(str(date)[:10]).isoformat()
        except ValueError:
            errors.append(symbol + ': unusable earnings date')
            return
        key = ('earnings', symbol, date, None)
        if key not in known:
            calendar['events'].append({'kind': 'earnings', 'symbol': symbol, 'date': date,
                                       'source': source, 'available_at': iso(available)})
            known.add(key)
    report_paths = sorted((root / c['project_sources']['report_root']).glob('*/candidates/enriched_shortlist.csv'))
    if report_paths:
        report_path = report_paths[-1]
        with report_path.open(newline='') as file:
            for r in csv.DictReader(file):
                add_earnings(r.get('ticker'), r.get('earnings_date'), str(report_path), now)
    if refresh and c['project_sources']['refresh_earnings'] and os.getenv('FINNHUB_API_KEY'):
        try:
            scanner = scanner or existing_scanner(c, now)
            dates, available = scanner.upcoming_earnings()
            if not available:
                errors.append('DATA MISSING: Finnhub earnings calendar unavailable')
            for symbol, date in dates.items():
                add_earnings(symbol, date, 'existing scanner / Finnhub earnings calendar', now)
            # A successful response or an absent ticker does not certify full coverage.
        except Exception as exc:
            errors.append('Earnings refresh failed: ' + safe_error(exc))
    if scanner:
        close_scanner(scanner)
    calendar['prepared_at'] = iso(now)
    calendar['coverage_note'] = 'Imported positive earnings dates only. Missing/NOT_LISTED_VERIFY_IR is not verified no-event coverage. Ex-dividend and macro coverage must be supplied.'
    calendar.setdefault('coverage', {})
    for key, value in [('history_file', history), ('market_file', market), ('events_file', calendar)]:
        paths[key].parent.mkdir(parents=True, exist_ok=True)
        write_json(paths[key], value)
    return {'files': {k: str(p) for k, p in paths.items()},
            'daily_bars': {s: len(history['daily'].get(s, [])) for s in symbols},
            'contexts_ready': sorted(contexts), 'market_missing': missing_market,
            'intraday_bars': len(history['bars']), 'iv_samples': {s: len(history['iv_history'].get(s, [])) for s in c['symbols']},
            'calendar_coverage_categories': sorted(calendar['coverage']), 'known_events': len(calendar['events']),
            'errors': errors, 'note': 'Prepared files are partial evidence, not authorization to trade. All live gates remain enabled.'}


def warmup(engine, now):
    c = engine.c
    root = engine.store.directory
    today = stamp(now).astimezone(ET).date().isoformat()
    cache_path = root / f'daily-{today}.json'
    if c['history_file']:
        history = load_json(c['history_file'])
    else:
        history = load_json(cache_path) if cache_path.exists() else {'daily': {}, 'iv_history': {}}
    provider = HistoryProvider(c, engine.sessions)
    for symbol in list(dict.fromkeys(['SPY', 'QQQ'] + c['symbols'])):
        try:
            if symbol not in history['daily']:
                history['daily'][symbol] = provider.daily(symbol, now)
        except Exception as exc:
            engine.notice(now, symbol, 'DATA MISSING: daily warmup: ' + safe_error(exc))
    for symbol in c['symbols']:
        try:
            rows = history['daily'][symbol]
            context = daily_context(rows, history['daily']['SPY'], now)
            # A suspended/delisted instrument must not pass on a year of stale history.
            prior = stamp(now) - dt.timedelta(days=1)
            while not engine.sessions.bounds(prior):
                prior -= dt.timedelta(days=1)
            if context['last_daily_date'] != prior.astimezone(ET).date().isoformat():
                raise ValueError('last daily bar is not the previous trading session')
            engine.daily[symbol] = context
            if c['history_file']:
                bars = [Bar(**r) for r in history.get('bars', []) if r['symbol'] == symbol and stamp(r['ts']) + dt.timedelta(seconds=r['seconds']) <= stamp(now)]
                days = {stamp(b.ts).astimezone(ET).date() for b in bars if stamp(b.ts).astimezone(ET).date() < stamp(now).astimezone(ET).date()}
                if len(days) < c['warmup_sessions'] or any(b.seconds != c['bar_seconds'] for b in bars):
                    engine.notice(now, symbol, 'DATA MISSING: local intraday warmup; requesting delayed Yahoo one-minute bars')
                    bars = provider.intraday(symbol, now)
            else:
                bars = provider.intraday(symbol, now)
            for b in bars:
                engine.on_bar(b, warmup=True)
            engine.commit(bars)
        except Exception as exc:
            engine.daily.pop(symbol, None)
            engine.notice(now, symbol, 'DATA MISSING: warmup: ' + safe_error(exc))
        iv_file = root / 'iv-history.json'
        local_iv = load_json(iv_file) if iv_file.exists() else {}
        engine.iv_history[symbol] = history.get('iv_history', {}).get(symbol, []) + local_iv.get(symbol, [])
    if not c['history_file']:
        write_json(cache_path, history)
    # Persist evidence separately from transient indicator state, once per trading day.
    write_json(root / f'context-{today}.json', engine.daily)
    bounds = engine.sessions.bounds(now)
    engine.emit('CONTEXT_SNAPSHOT', now, contexts=engine.daily, iv_history=engine.iv_history,
                session_date=today, session_bounds=[iso(b) for b in bounds] if bounds else None)
    engine.commit()


def safe_error(exc):
    # Network exceptions can embed authenticated URLs: never log str(exc) for arbitrary exceptions.
    return str(exc) if isinstance(exc, (ValueError, KeyError, ImportError)) else type(exc).__name__


class LiveFeeds:
    """Independent reader threads; only the engine thread mutates trading state."""
    def __init__(self, c, output, stop):
        self.c, self.output, self.stop = c, output, stop
        self.sockets = []

    def post(self, kind, data):
        # Backpressure does not silently discard prices. Overflow emits a fatal data gap.
        try:
            self.output.put((kind, data), timeout=2)
        except queue.Full:
            self.stop.set()
            print('DATA MISSING: input queue overflow; stopping to avoid silent data loss', file=sys.stderr)

    def run(self):
        import websocket
        backoff = 1
        while not self.stop.is_set():
            ws = None
            began = time.monotonic()
            try:
                token = os.environ['FINNHUB_API_KEY']
                url = 'wss://ws.finnhub.io?token=' + urllib.parse.quote(token, safe='')
                ws = websocket.create_connection(url, timeout=10, enable_multithread=True)
                self.sockets.append(ws)
                for symbol in self.c['symbols']:
                    ws.send(json.dumps({'type': 'subscribe', 'symbol': symbol}))
                last_message, last_ping = time.monotonic(), time.monotonic()
                while not self.stop.is_set():
                    if time.monotonic() - last_ping > 20:
                        ws.ping()
                        last_ping = time.monotonic()
                    try:
                        payload = ws.recv()
                    except websocket.WebSocketTimeoutException:
                        if time.monotonic() - last_message > 60:
                            raise ValueError('stream heartbeat timeout')
                        continue
                    if not payload:
                        raise ValueError('stream disconnected')
                    last_message = time.monotonic()
                    parsed = json.loads(payload)
                    messages = [parsed] if isinstance(parsed, dict) else parsed
                    for message in messages:
                        if message.get('type') == 'error':
                            raise ValueError('provider rejected stream/subscription; inspect account entitlements')
                        if message.get('type') == 'trade':
                            # Finnhub documents condition codes but does not
                            # promise a complete SIP sale-condition mapping.
                            # Keep regular-session prints and preserve conditions
                            # as provenance; a narrow guessed allowlist caused
                            # legitimate free-tier ticks to be discarded.
                            for r in sorted(message.get('data', []), key=lambda item: item.get('t', 0)):
                                self.post('tick', Tick(r['s'], iso(r['t'] / 1000), r['p'], r['v'], 'finnhub', '', r.get('c', [])))
                if time.monotonic() - began > 60:
                    backoff = 1
            except Exception as exc:
                self.post('error', f'finnhub: {safe_error(exc)}; reconnecting')
            finally:
                if ws:
                    ws.close()
                    if ws in self.sockets:
                        self.sockets.remove(ws)
            if time.monotonic() - began > 60:
                backoff = 1
            self.stop.wait(min(60, backoff) + random.random())
            backoff = min(60, backoff * 2)


class YahooChains:
    def __init__(self, c, output, stop):
        self.c, self.output, self.stop = c, output, stop

    def run(self):
        try:
            import yfinance as yf
            yf.set_tz_cache_location(str(Path(self.c['data_dir']) / 'yahoo-cache'))
        except ImportError as exc:
            self.output.put(('error', safe_error(exc)))
            return
        while not self.stop.is_set():
            began = time.monotonic()
            for symbol in self.c['symbols']:
                if self.stop.is_set():
                    return
                try:
                    ticker = yf.Ticker(symbol)
                    day = dt.datetime.now(ET).date()
                    minimum = max(self.c['min_dte'], 7 if self.c['swing_style'] else 2)
                    expiries = [e for e in ticker.options if minimum <= (dt.date.fromisoformat(e) - day).days <= self.c['max_dte'] or self.c['allow_zero_dte'] and (dt.date.fromisoformat(e) - day).days == 0]
                    # Include both nearest eligible expiry and a stable 30D IV sample.
                    chosen = list(dict.fromkeys(expiries[:1] + sorted(expiries, key=lambda e: abs((dt.date.fromisoformat(e) - day).days - 30))[:1]))
                    quotes = []
                    for expiry in chosen:
                        chain = ticker.option_chain(expiry)
                        for kind, frame in [('CALL', chain.calls), ('PUT', chain.puts)]:
                            for _, r in frame.iterrows():
                                quotes.append({'symbol': symbol, 'contract': str(r['contractSymbol']), 'expiry': expiry, 'type': kind,
                                               'strike': float(r['strike']), 'bid': float(r['bid']), 'ask': float(r['ask']),
                                               'open_interest': float(r['openInterest']), 'volume': float(r['volume']),
                                               'iv': float(r['impliedVolatility']), 'available_at': iso(dt.datetime.now(UTC)),
                                               'multiplier': 100 if r.get('contractSize') == 'REGULAR' else 0,
                                               'quote_source': 'Yahoo/yfinance DELAYED; bid/ask timestamp unavailable'})
                        self.stop.wait(1)
                    if not quotes:
                        raise ValueError('empty options chain')
                    # Drop NaNs without pretending they are zero liquidity.
                    quotes = [q for q in quotes if all(finite(q[k]) for k in ('strike', 'bid', 'ask', 'open_interest', 'volume', 'iv'))]
                    self.output.put(('chain', (symbol, quotes)), timeout=5)
                except Exception as exc:
                    self.output.put(('error', f'{symbol}: Yahoo chain {safe_error(exc)}'), timeout=5)
                    self.stop.wait(10)
                self.stop.wait(2)
            self.stop.wait(max(1, self.c['quote_cache_seconds'] * .8 - (time.monotonic() - began)))


class MessengerOutbox:
    """Optional Page-to-PSID alerts within a verified 24-hour inbound-message window.

    Delivery progress is independent of Telegram and durable per message chunk.
    This adapter never fabricates a recipient interaction or uses policy tags.
    """
    ALERT_KINDS = ('SIGNAL', 'ENTRY', 'CANCEL', 'MOVE_STOP', 'PARTIAL_TARGET', 'TARGET_HIT',
                   'STOP_HIT', 'TRAILING_STOP', 'TIME_EXIT', 'INVALIDATED', 'CIRCUIT_BREAKER', 'SUMMARY')

    def __init__(self, c, stop):
        self.c, self.stop = c, stop

    def credentials(self):
        values = [os.getenv(k, '') for k in ('MESSENGER_PAGE_ACCESS_TOKEN', 'MESSENGER_PAGE_ID', 'MESSENGER_RECIPIENT_PSID')]
        if not all(values) or not re.fullmatch(r'v\d+\.\d+', self.c['messenger_api_version'] or ''):
            raise ValueError('Messenger needs Page access token, Page ID, recipient PSID, and messenger_api_version')
        if not values[1].isdigit() or not values[2].isdigit():
            raise ValueError('Messenger Page ID and recipient PSID must be numeric IDs')
        return values

    def window_open(self, now):
        _, page, recipient = self.credentials()
        path = self.c['messenger_window_file']
        if not path:
            return False
        try:
            record = load_json(path)
            return (str(record['page_id']) == page and str(record['recipient_psid']) == recipient
                    and record.get('source') == 'verified_messenger_webhook'
                    and 0 <= (stamp(now) - stamp(record['last_inbound_at'])).total_seconds() < 86400)
        except (ValueError, TypeError, KeyError, OSError):
            return False

    def send_chunk(self, text, now):
        if not self.window_open(now):
            raise ValueError('Messenger window is missing, mismatched, or expired')
        token, page, recipient = self.credentials()
        payload = {'recipient': {'id': recipient}, 'messaging_type': 'UPDATE', 'message': {'text': text}}
        request = urllib.request.Request(
            f'https://graph.facebook.com/{self.c["messenger_api_version"]}/{page}/messages',
            data=json.dumps(payload).encode(), headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=15) as response:
            body = json.load(response)
        if not body.get('message_id') or str(body.get('recipient_id')) != recipient:
            raise ValueError('Messenger did not confirm delivery acceptance for configured recipient')

    def run(self):
        self.credentials()
        db = sqlite3.connect(Path(self.c['data_dir']) / 'session.sqlite3', timeout=20)
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS messenger_delivery (event_id INTEGER PRIMARY KEY, part INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL, detail TEXT)')
        try:
            while not self.stop.is_set():
                rows = db.execute("SELECT e.id,e.ts,e.body,COALESCE(d.part,0) FROM events e LEFT JOIN messenger_delivery d ON d.event_id=e.id WHERE (d.status IS NULL OR d.status='pending') AND e.kind IN (" + ','.join('?' for _ in self.ALERT_KINDS) + ') ORDER BY e.id LIMIT 30', self.ALERT_KINDS).fetchall()
                for event_id, ts, raw, part in rows:
                    now = dt.datetime.now(UTC)
                    age = (now - stamp(ts)).total_seconds()
                    if not 0 <= age <= self.c['messenger_alert_ttl_seconds']:
                        with db:
                            db.execute('INSERT OR REPLACE INTO messenger_delivery VALUES (?,?,?,?)', (event_id, part, 'expired', 'stale alert suppressed'))
                        continue
                    if not self.window_open(now):
                        # Do not flood delivery logs on every poll of a closed window.
                        with db:
                            db.execute('INSERT OR IGNORE INTO messenger_delivery VALUES (?,?,?,?)', (event_id, part, 'pending', 'waiting for valid 24-hour window'))
                        continue
                    text = f'[{event_id}] ' + json.loads(raw)['message']
                    chunks = [text[i:i + 900] for i in range(0, len(text), 900)]
                    try:
                        while part < len(chunks) and not self.stop.is_set():
                            current = dt.datetime.now(UTC)
                            if (current - stamp(ts)).total_seconds() > self.c['messenger_alert_ttl_seconds']:
                                break
                            self.send_chunk(chunks[part], current)
                            part += 1
                            with db:
                                db.execute('INSERT OR REPLACE INTO messenger_delivery VALUES (?,?,?,NULL)', (event_id, part, 'sent' if part == len(chunks) else 'pending'))
                            self.stop.wait(1.1)
                    except Exception as exc:
                        code = exc.code if isinstance(exc, urllib.error.HTTPError) else None
                        permanent = code is not None and 400 <= code < 500 and code != 429
                        detail = f'HTTP {code}' if code else type(exc).__name__
                        with db:
                            db.execute('INSERT OR REPLACE INTO messenger_delivery VALUES (?,?,?,?)', (event_id, part, 'failed' if permanent else 'pending', detail))
                        with (Path(self.c['data_dir']) / 'messenger-errors.csv').open('a', newline='') as file:
                            csv.writer(file).writerow([iso(current), event_id, detail])
                        wait = 30
                        if isinstance(exc, urllib.error.HTTPError):
                            retry = exc.headers.get('Retry-After', '')
                            if retry.isdigit():
                                wait = max(wait, int(retry))
                        self.stop.wait(wait)
                        break
                self.stop.wait(2)
        finally:
            db.close()


class TelegramOutbox:
    """Durable at-least-once alerts; duplicates after uncertain HTTP acknowledgments carry event IDs."""
    def __init__(self, directory, stop):
        self.directory, self.stop = directory, stop

    def run(self):
        token, chat = os.getenv('TELEGRAM_BOT_TOKEN'), os.getenv('TELEGRAM_CHAT_ID')
        if not token or not chat:
            print('DATA_ERROR Telegram credentials missing', file=sys.stderr)
            return
        db = sqlite3.connect(Path(self.directory) / 'session.sqlite3', timeout=20)
        while not self.stop.is_set():
            rows = db.execute('SELECT id,body FROM events WHERE sent=0 ORDER BY id LIMIT 10').fetchall()
            for event_id, raw in rows:
                try:
                    e = json.loads(raw)
                    text = f'[{event_id}] ' + e.get('message', raw)
                    # Signal formatter stays below limit in ordinary use. Never silently truncate a signal.
                    for start in range(0, len(text), 3800):
                        payload = json.dumps({'chat_id': chat, 'text': text[start:start + 3800]}).encode()
                        request = urllib.request.Request(f'https://api.telegram.org/bot{token}/sendMessage', data=payload, headers={'Content-Type': 'application/json'})
                        with urllib.request.urlopen(request, timeout=15) as response:
                            body = json.load(response)
                        if not body.get('ok'):
                            raise ValueError('Telegram rejected alert')
                        self.stop.wait(1.1)
                    with db:
                        db.execute('UPDATE events SET sent=1 WHERE id=?', (event_id,))
                except Exception as exc:
                    # Separate delivery-error log avoids recursively feeding a failed outbox.
                    with (Path(self.directory) / 'telegram-errors.csv').open('a', newline='') as file:
                        csv.writer(file).writerow([iso(dt.datetime.now(UTC)), event_id, type(exc).__name__])
                    self.stop.wait(30)
                    break
            self.stop.wait(2)
        db.close()


def remember_iv(engine, symbol, quotes, now):
    # One sample per symbol/session. Never replace a previous date with future information.
    last = engine.state['last_ticks'].get(symbol)
    if not last:
        return
    valid = [q for q in quotes if liquid(q, now, engine.c)]
    if not valid:
        return
    q = min(valid, key=lambda q: (abs((dt.date.fromisoformat(q['expiry']) - stamp(now).astimezone(ET).date()).days - 30), abs(q['strike'] - last['price'])))
    day = stamp(now).astimezone(ET).date().isoformat()
    existing = engine.iv_history.setdefault(symbol, [])
    if not any(r['date'] == day for r in existing):
        existing.append({'date': day, 'iv': q['iv'], 'source': 'Yahoo DELAYED near-30D ATM; one sample/session'})
        write_json(engine.store.directory / 'iv-history.json', engine.iv_history)


def live_session_fingerprint(c):
    """Fingerprint behavior that can affect an active paper position.

    Alert destinations, console colour, cache locations, sources and input-file
    paths do not alter a saved position's underlying stop/target. Excluding them
    permits an ordinary restart after those operational settings change.
    """
    operational = {'data_dir', 'console_color', 'telegram', 'messenger',
                   'messenger_api_version', 'messenger_window_file',
                   'messenger_alert_ttl_seconds', 'events_file', 'market_file',
                   'history_file', 'project_sources', 'history_provider',
                   'finnhub_symbol_limit', 'quote_cache_seconds',
                   'market_max_age_seconds'}
    material = {key: value for key, value in c.items() if key not in operational}
    return hashlib.sha256(json.dumps({'mode': 'live-paper', 'config': material}, sort_keys=True).encode()).hexdigest()


def run_live(c):
    if not os.getenv('FINNHUB_API_KEY'):
        raise ValueError('Set FINNHUB_API_KEY in the environment')
    if len(c['symbols']) > c['finnhub_symbol_limit']:
        raise ValueError('Watchlist exceeds configured Finnhub entitlement')
    if c['telegram'] and (not os.getenv('TELEGRAM_BOT_TOKEN') or not os.getenv('TELEGRAM_CHAT_ID')):
        raise ValueError('Telegram enabled but environment credentials missing')
    if c['messenger']:
        MessengerOutbox(c, threading.Event()).credentials()
    sessions = Sessions()
    fingerprint = live_session_fingerprint(c)
    store = Store(c['data_dir'], fingerprint, console_color=c['console_color'])
    engine = Engine(c, sessions, store)
    # Reset the startup grace period on every process start, even after a state
    # restore. A stream has a full stale interval to deliver its first tick.
    engine.state['feed_started_at'] = iso(dt.datetime.now(UTC))
    engine.commit()
    stop, inbox = threading.Event(), queue.Queue(maxsize=100000)
    # Stream buffering starts before slow warmup so there is no silent opening gap.
    feeds = LiveFeeds(c, inbox, stop)
    threads = [threading.Thread(target=feeds.run, daemon=True)]
    threads.append(threading.Thread(target=YahooChains(c, inbox, stop).run, daemon=True))
    if c['telegram']:
        threads.append(threading.Thread(target=TelegramOutbox(c['data_dir'], stop).run, daemon=True))
    if c['messenger']:
        threads.append(threading.Thread(target=MessengerOutbox(c, stop).run, daemon=True))
    for thread in threads:
        thread.start()
    warmup_day, last_export, last_files, last_heartbeat = '', 0., 0., 0.
    evidence_hashes = {}
    try:
        while not stop.is_set():
            now = dt.datetime.now(UTC)
            day = now.astimezone(ET).date().isoformat()
            if day != warmup_day:
                if c['project_sources']['enabled']:
                    result = prepare_project_inputs(c, now, refresh=c['project_sources']['refresh_daily'], sessions=sessions)
                    for error in result['errors']:
                        engine.data_error(now, '*', error)
                warmup(engine, now)
                warmup_day = day
            if time.monotonic() - last_files >= 5:
                for key, attr in [('events_file', 'calendar'), ('market_file', 'market')]:
                    try:
                        if not c[key]:
                            raise ValueError('file not configured')
                        evidence = load_json(c[key])
                        setattr(engine, attr, evidence)
                        digest = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
                        if evidence_hashes.get(key) != digest:
                            engine.emit('EVIDENCE_SNAPSHOT', now, evidence_kind=attr, evidence=evidence)
                            evidence_hashes[key] = digest
                    except Exception as exc:
                        setattr(engine, attr, {})
                        engine.notice(now, '*', f'DATA MISSING: {key}: {safe_error(exc)}')
                last_files = time.monotonic()
            try:
                kind, data = inbox.get(timeout=.2)
                now = dt.datetime.now(UTC)
                if kind == 'error':
                    engine.data_error(now, '*', data)
                elif kind == 'chain':
                    symbol, quotes = data
                    engine.chains[symbol] = quotes
                    remember_iv(engine, symbol, quotes, now)
                    engine.emit('CHAIN_SNAPSHOT', now, symbol, quotes=quotes, message=f'CHAIN_SNAPSHOT {symbol}: {len(quotes)} DELAYED contracts cached')
                elif kind == 'tick':
                    t = data
                    lag = (now - stamp(t.ts)).total_seconds()
                    if not -2 <= lag <= c['stale_seconds']:
                        engine.data_error(now, t.symbol, 'DATA MISSING: late/future transport timestamp')
                        continue
                    engine.tick(t)
            except queue.Empty:
                pass
            if time.monotonic() - last_heartbeat >= 1:
                # A small lateness allowance prevents closing a bucket before ordinary network latency.
                engine.heartbeat(dt.datetime.now(UTC) - dt.timedelta(seconds=2))
                last_heartbeat = time.monotonic()
            if time.monotonic() - last_export >= 10:
                engine.commit()
                store.export()
                last_export = time.monotonic()
    except KeyboardInterrupt:
        engine.emit('SHUTDOWN', dt.datetime.now(UTC), message='SHUTDOWN: paper state persisted; unresolved positions retained')
    finally:
        stop.set()
        for ws in list(feeds.sockets):
            ws.close()
        engine.commit()
        store.export()
        store.db.close()


def set_evidence(engine, bundle, now):
    """Apply only snapshots which were available by simulated wall-clock time."""
    eligible = lambda row: max(stamp(row['available_at']), stamp(row.get('recorded_at', row['available_at']))) <= stamp(now)
    def latest(rows):
        rows = [r for r in rows if eligible(r)]
        return max(rows, key=lambda r: stamp(r['available_at'])) if rows else None
    for symbol in engine.c['symbols']:
        rows = [r for r in bundle.get('daily_contexts', []) if r['symbol'] == symbol and eligible(r)]
        if rows:
            engine.daily[symbol] = max(rows, key=lambda r: stamp(r['available_at']))['context']
        q = latest([r for r in bundle.get('chains', []) if r['symbol'] == symbol])
        engine.chains[symbol] = q['quotes'] if q else []
    engine.iv_history = bundle.get('iv_history', {})
    engine.market = latest(bundle.get('markets', [])) or {}
    cal = latest(bundle.get('calendars', []))
    engine.calendar = cal['calendar'] if cal else {}


def historical_bar(engine, b, include_open=True):
    """OHLC-only mode: conservative adverse-first bounds, never claims actual tick order."""
    if include_open:
        engine.day(b.ts)
        engine.manage(b.symbol, b.open, b.ts)
    # Worst extremum first for each position; favorable tail cannot retrospectively avoid a stop.
    for p in list(engine.state['positions']):
        if p['symbol'] != b.symbol or not p['active']:
            continue
        adverse = b.low if p['direction'] > 0 else b.high
        favorable = b.high if p['direction'] > 0 else b.low
        engine.manage(b.symbol, adverse, b.end - dt.timedelta(microseconds=3))
        if p in engine.state['positions']:
            engine.manage(b.symbol, favorable, b.end - dt.timedelta(microseconds=2))
        if p in engine.state['positions']:
            engine.manage(b.symbol, b.close, b.end - dt.timedelta(microseconds=1))
    engine.on_bar(b)
    engine.commit([b])


def report(engine):
    closed = engine.state['closed']
    rs = [p['pnl'] / p['initial_risk'] for p in closed]
    equity, peak, drawdown = 0., 0., 0.
    # Includes partial exits in true event order, rather than sorting final position totals.
    for (raw,) in engine.store.db.execute('SELECT body FROM events ORDER BY id'):
        e = json.loads(raw)
        equity += e.get('pnl', 0)
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    def stats(rows):
        values = [p['pnl'] / p['initial_risk'] for p in rows]
        return {'trades': len(values), 'win_rate': sum(v > 0 for v in values) / len(values) if values else None,
                'expectancy_R': statistics.fmean(values) if values else None, 'pnl_estimate': sum(p['pnl'] for p in rows)}
    return dict(stats(closed), max_realized_drawdown_dollars=drawdown,
                max_realized_drawdown_fraction=drawdown / engine.c['account_size'],
                per_strategy={s.name: stats([p for p in closed if p['strategy'] == s.name]) for s in engine.strategies},
                unresolved_positions=len(engine.state['positions']),
                limitations='PAPER FIXED-DELTA PROXY, not actual option returns. Costs include >= half spread per side and commissions. OHLC paths are conservative bounds, not historical ticks. No future quotes used. Free/delayed data backtests can overstate live performance. Realized drawdown excludes unrealized intrabar losses.')


def run_replay(c, bundle, mode, directory, quiet=False):
    sessions = Sessions(bundle['sessions'])
    store = Store(directory, hashlib.sha256(json.dumps({'mode': mode, 'config': c}, sort_keys=True).encode()).hexdigest(), quiet)
    if store.db.execute('SELECT COUNT(*) FROM events').fetchone()[0]:
        raise ValueError('Replay/backtest output must be a fresh directory')
    engine = Engine(c, sessions, store, mode)
    data = bundle.get('ticks' if mode == 'replay' else 'bars', [])
    if not data:
        raise ValueError('DATA MISSING: replay requires ticks; backtest requires bars')
    data = sorted(data, key=lambda r: (stamp(r['ts']), r['symbol']))
    first = stamp(data[0]['ts'])
    for row in sorted(bundle.get('warmup_bars', []), key=lambda r: (stamp(r['ts']), r['symbol'])):
        b = Bar(**row)
        if b.end > first or b.seconds != c['bar_seconds']:
            raise ValueError('Future/wrong-resolution warmup bar')
        engine.on_bar(b, warmup=True)
        engine.commit([b])
    if mode == 'replay':
        for row in data:
            now = stamp(row['ts'])
            set_evidence(engine, bundle, now)
            engine.heartbeat(now)
            engine.tick(Tick(**row))
    else:
        timeline = []
        last_end = {}
        for row in data:
            b = Bar(**row)
            if b.seconds != c['bar_seconds'] or not b.valid():
                raise ValueError('Invalid or wrong-resolution historical bar')
            if b.symbol in last_end and stamp(b.ts) < last_end[b.symbol]:
                raise ValueError('Overlapping / duplicate historical bars')
            last_end[b.symbol] = b.end
            timeline.extend([(stamp(b.ts), 1, b.symbol, b), (b.end, 0, b.symbol, b)])
        # Global close-before-open chronology prevents symbol A's next-bar P&L
        # from affecting symbol B's entry decision at an earlier simulated time.
        for now, phase, symbol, b in sorted(timeline, key=lambda x: x[:3]):
            set_evidence(engine, bundle, now)
            engine.day(now)
            if phase == 1:
                engine.manage(symbol, b.open, now)
                engine.commit()
            else:
                historical_bar(engine, b, include_open=False)
    final = stamp(data[-1]['ts']) + dt.timedelta(seconds=c['bar_seconds'])
    engine.heartbeat(final)
    engine.summary(final)
    engine.commit()
    store.export()
    result = report(engine)
    write_json(Path(directory) / 'report.json', result)
    store.db.close()
    return result


def export_replay(database, output):
    """Export an as-observed recording; never fetch current replacements for missing evidence."""
    db = sqlite3.connect(f'file:{Path(database).resolve()}?mode=ro', uri=True)
    try:
        ticks = [json.loads(r[0]) for r in db.execute('SELECT body FROM ticks ORDER BY ts,id')]
        bars = [json.loads(r[0]) for r in db.execute('SELECT body FROM bars ORDER BY ts,symbol')]
        if not ticks:
            raise ValueError('DATA MISSING: database contains no recorded ticks')
        first = min(stamp(t['ts']) for t in ticks)
        result = {'sessions': {}, 'ticks': ticks, 'bars': [], 'warmup_bars': [], 'daily_contexts': [],
                  'chains': [], 'iv_history': {}, 'markets': [], 'calendars': []}
        for b in bars:
            target = 'warmup_bars' if stamp(b['ts']) + dt.timedelta(seconds=b['seconds']) <= first else 'bars'
            result[target].append(b)
        for (raw,) in db.execute('SELECT body FROM events ORDER BY id'):
            e = json.loads(raw)
            if e['kind'] == 'CONTEXT_SNAPSHOT':
                if e['session_bounds']:
                    result['sessions'][e['session_date']] = e['session_bounds']
                for symbol, context in e['contexts'].items():
                    result['daily_contexts'].append({'symbol': symbol, 'available_at': e['ts'], 'context': context})
                for symbol, history in e['iv_history'].items():
                    # Future dates are filtered by iv_stats; historical samples remain immutable.
                    existing = {r['date']: r for r in result['iv_history'].get(symbol, [])}
                    for row in history:
                        first_known = max(stamp(e['ts']), stamp(row.get('available_at', e['ts'])))
                        existing.setdefault(row['date'], dict(row, available_at=iso(first_known)))
                    result['iv_history'][symbol] = list(existing.values())
            elif e['kind'] == 'CHAIN_SNAPSHOT':
                result['chains'].append({'symbol': e['symbol'], 'available_at': e['ts'], 'quotes': e['quotes']})
            elif e['kind'] == 'EVIDENCE_SNAPSHOT':
                if e['evidence_kind'] == 'market':
                    result['markets'].append(dict(e['evidence'], recorded_at=e['ts']))
                elif e['evidence_kind'] == 'calendar':
                    result['calendars'].append({'available_at': e['ts'], 'calendar': e['evidence']})
        if not result['sessions']:
            raise ValueError('DATA MISSING: recorded exchange-session schedule')
        write_json(output, result)
    finally:
        db.close()


README = r'''# Intraday options paper-alert system

This is analytical tooling, not financial advice. Options can lose 100% of premium.
There is no broker order endpoint. ENTRY and EXIT are PAPER observations, never
broker fills. Stops are alerts, not guarantees. Paper trade 2–4 weeks before
considering real capital. Free/delayed data backtests can overstate performance.

## Architecture

```mermaid
flowchart LR
  F[Finnhub live trades / recorded ticks] --> Q[Bounded queue]
  Q --> V[Validate / dedupe / session / staleness]
  V --> B[Observed-only bar builder]
  B --> I[VWAP / EMA / RSI / MACD / ADX / ATR / BB]
  D[Completed daily bars / as-of calendars / VIX futures / IV history] --> S
  I --> S[ORB / Pullback / Mean reversion / Squeeze]
  S --> O[Delayed chain / estimated Greeks / defined-risk overlay]
  O --> R[Risk / concentration / daily breaker]
  R --> P[Pending paper entry]
  V --> M[Tick position manager]
  P --> M
  M --> A[Console / durable Telegram outbox]
  R --> A
  A --> DB[(SQLite / CSV / restart state)]
```

## Setup

Python 3.11+; no dependencies for docs, demo, replay, backtest, or built-in tests.
YAML configuration needs PyYAML. Live mode additionally needs websocket-client,
yfinance, and exchange-calendars. These are intentionally isolated from the
existing project's modules and dependency files.

    python intraday_options.py requirements
    python intraday_options.py requirements > /tmp/intraday-options-requirements.txt
    python -m pip install -r /tmp/intraday-options-requirements.txt
    python intraday_options.py docs
    python intraday_options.py test
    python intraday_options.py demo --output /tmp/options-demo
    python intraday_options.py config-template
    python intraday_options.py preflight --config intraday_options.yaml
    python intraday_options.py live --config intraday_options.yaml
    python intraday_options.py export-replay --input intraday_options_run/session.sqlite3 --output /tmp/recording.json

Edit intraday_options.yaml. Set symbols, account_size, sector classifications,
risk_free_rate, dividend_yields, events_file and market_file. Empty values block
live startup/signals; no account size, yields, calendar or VIX is invented.
Risk and strategy parameters, 1/5/30/60-second bars, time stop and output directory
are editable. Risk fraction is capped at 1%; open worst-case exposure at 4%.
Conservative/moderate/aggressive profiles use 1.5/1.25/1 ATR underlying stops.
All profiles retain the liquidity checks and hard portfolio limits.

Environment variables (do not place secrets in YAML or source):
FINNHUB_API_KEY for live trade ticks; TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID
when telegram: true. No Alpaca or other broker credentials are read or used.
Telegram messages are explicitly authorized by enabling this config option.
The runner does not install a scheduler: keep `live` running on an awake host.
It refreshes daily context on each ET date rollover, uses XNYS holidays/early
closes, and waits through closed periods. Start before 09:30 ET for full OR/VWAP.
Entry cutoff is close minus 30 minutes; flatten alert close minus 15 minutes
(15:30 / 15:45 normally). No position is intentionally carried, even when an
expiry opt-in is set. swing_style changes minimum DTE only, not holding period.

## Required evidence files

### Reuse this project's existing scripts and folders

The editable config now enables `project_sources`. Paths resolve from the
detected repository root (or explicit project_sources.root), so running from
src/intraday_options or the repository root works consistently. A source refresh
reads existing files and calls existing data methods; it does not run the full
scanner or rewrite its reports, stock portfolio, universe, or source files.

From the repository root:

    .venv/bin/python -B src/intraday_options/intraday_options.py data-status --config src/intraday_options/intraday_options.yaml
    .venv/bin/python -B src/intraday_options/intraday_options.py prepare-data --config src/intraday_options/intraday_options.yaml --refresh

Set `symbols` in YAML first, or pass `--symbols AAPL,MSFT` to prepare-data for
an explicit one-run override. An empty watchlist prepares SPY/QQQ only, never
chooses tradable symbols or account size for you. Without --refresh, preparation
uses saved inputs and local files only. Live mode refreshes daily automatically
when project_sources.refresh_daily is true; prepare-data itself sends no alerts.

- history.json imports data/raw/<SYMBOL>.parquet or .csv, then data/processed,
  accepting Date+OHLCV rows only. Indicator report snapshots cannot create the
  missing 253+ daily observations. Missing intraday history uses Yahoo's delayed
  one-minute bars only when bar_seconds is 60; sub-minute modes wait for 40 live
  Finnhub bars and suppress signals meanwhile. A refresh calls
  existing MarketDataService.download_adjusted / download with history_period=2y.
  Default adjusted basis matches trading.market_data.download_stock_data.
  Set daily_price_basis consistently with your local files; do not mix adjusted
  and unadjusted histories. pandas/pyarrow support these imports.
- market.json derives SPY/QQQ daily trends from those completed daily bars. It
  preserves externally supplied VIX/front/second futures quotes and their
  original available_at timestamp. It does not turn an old report's RISK_ON flag
  into live volatility data or substitute VIX index variants for futures.
- events.json imports positive earnings dates from the latest enriched_shortlist
  CSV, and optionally the existing Finnhub upcoming_earnings method when its key
  is present. NOT_LISTED_VERIFY_IR, a blank date, or a successful request never
  establishes complete calendar coverage. Existing explicit coverage survives
  refresh; missing ex-dividend/macro coverage remains blocked.
- Sectors load from data/universe/sp500_current.csv; explicit YAML values win.
  Existing iv-history.json samples in the runner data_dir are reused. Daily
  stock volatility is not a replacement for historical option IV.

Outputs go to data/intraday_options/inputs/{history,market,events}.json. They can
be partial; read the printed missing-data report before relying on them. Live
mode still verifies daily dates against XNYS and checks every risk/data gate.

### Optional Facebook Messenger delivery

`messenger: false` by default. This uses Meta's official Page Send API, not a
personal-account browser login. You need a Meta app with pages_messaging, a
Facebook Page, a Page access token, and the recipient's Page-scoped ID (PSID).
Choose a supported messenger_api_version from your Meta app; no version is
guessed. Keep credentials in environment variables:

    MESSENGER_PAGE_ACCESS_TOKEN
    MESSENGER_PAGE_ID
    MESSENGER_RECIPIENT_PSID

The recipient must actually interact with the Page. This implementation supports
only the standard 24-hour inbound-message window. It does not use policy tags,
special permissions, or any claimed exception for financial alerts. Your trusted
webhook receiver must verify Meta's webhook signature and update
messenger_window_file atomically with the real latest inbound timestamp:

    {"page_id":"YOUR_PAGE_ID", "recipient_psid":"RECIPIENT_PSID",
     "source":"verified_messenger_webhook", "last_inbound_at":"ACTUAL_OFFSET_AWARE_TIMESTAMP"}

No public webhook server is installed here. Do not advance the timestamp without
a real inbound message. A missing, future, mismatched or expired window blocks
delivery; Meta remains the final authority on app/recipient eligibility. A Page
may need additional access/review for your deployment.

The Messenger queue tracks delivery separately from Telegram, records chunk
progress, redacts token/error details, retries transient failures, and expires
alerts after 120 seconds rather than sending stale entries later. HTTP acceptance
does not mean the recipient read the message. Uncertain acknowledgements can
still duplicate a chunk. Enable messenger only after configuring the actual Page
and recipient; enabling it authorizes the runner's future live alerts. No message
is sent by tests, data-status, or prepare-data.

Official reference: https://www.postman.com/meta/messenger-platform-api/documentation/iyp204x/messenger-platform-api

`events_file`: verified calendar coverage, including explicit coverage when no
events exist. Yahoo empty/missing calendars are NOT treated as an all-clear.
Prepare from your calendar source; refresh coverage before the session. A date-only
earnings/ex-dividend event blocks the entire day. High-impact macro events block
±30 minutes. allow_event_trades explicitly bypasses these calendar gates and
marks signals EVENT TRADE. This runner loads calendars; it cannot guarantee a
complete free automated economic-events feed.

    {
      "coverage": {
        "earnings": {"source":"YOUR VERIFIED SOURCE", "start":"2026-09-28", "end":"2026-09-28", "symbols":["AAPL"], "available_at":"2026-09-28T08:00:00-04:00"},
        "ex_dividend": {"source":"YOUR VERIFIED SOURCE", "start":"2026-09-28", "end":"2026-09-28", "symbols":["AAPL"], "available_at":"2026-09-28T08:00:00-04:00"},
        "economic": {"source":"YOUR VERIFIED SOURCE", "start":"2026-09-28", "end":"2026-09-28", "available_at":"2026-09-28T08:00:00-04:00"}
      },
      "events": []
    }

Events: `kind: earnings|ex_dividend`, `symbol`, `date`, `available_at`; or
`kind: economic`, `symbol: "*"`, `impact: high`, timezone-aware `ts`,
`available_at`. All timestamps are offset-aware. Future evidence is rejected.

`market_file`: a timestamped snapshot from your licensed/readable source with
available_at, source, vix, vix_prior_close, vix_front, vix_second, spy_trend,
qqq_trend. Prices must be positive and trends LT_UP/LT_DOWN/LT_SIDEWAYS.
front/second are actual VIX futures prices, not VIX9D/VIX3M index substitutes.
Update atomically at least every market_max_age_seconds (default 1200). No free
VIX futures entitlement is assumed. Missing/stale regime data blocks entries.
RISK_OFF = VIX >=30, backwardation, or both indices LT_DOWN. RISK_ON = both
LT_UP and VIX <25, absent those risk-off conditions; otherwise NEUTRAL.
VIX >15% above prior close halves risk budget. These thresholds are heuristics.

`history_file` (optional imported daily/intraday evidence):
`{"daily":{"AAPL":[...],"SPY":[...],"QQQ":[...]},"bars":[...],"iv_history":{"AAPL":[...]}}`.
Daily rows: date, open, high, low, close, volume; at least 253 distinct completed
trading dates, consistent split adjustment. Bar schema below. Need five prior
sessions at configured resolution. SPY dates must match return comparison dates.
IV history rows: date, iv (decimal), source. Use the same nearest-30D/ATM sampling
convention; 60 distinct prior daily IV samples required by default, up to 252.
Do not seed history with today's IV repeated into the past. Cold-start systems
block options until enough valid IV history is imported or accumulated.

## Provider verification and limitations (checked 2026-09-28)

- Finnhub: https://finnhub.io/docs/api/websocket-trades documents one connection
  per key, millisecond trade timestamps, batched trades and HTTP 429 handling.
  API docs state an overall 30 requests/second ceiling on top of plan limits.
  https://finnhub.io/pricing could not substantiate an exact free 50-symbol
  entitlement in its readable content. `finnhub_symbol_limit: 50` is a user
  assumption, not a verified promise; lower it to your dashboard entitlement.
- Twelve Data https://twelvedata.com/pricing lists 8 credits/minute, 800/day on
  Basic; per-symbol endpoint weights matter. It is NOT used by this implementation
  (the runner uses Finnhub live trades and Yahoo-based history only).
- yfinance https://ranaroussi.github.io/yfinance/ supplies unofficial Yahoo
  options chains; no reliable exact quote delay or bid/ask timestamp is assumed.
  All quotes are labeled DELAYED; 15 minutes is not guaranteed. Retrieval age is
  tracked, not misrepresented as exchange quote age. OI/volume may be stale.
  Delta is usually absent: user-supplied rate/dividend yield and chain IV feed a
  labeled Black–Scholes estimate, ignoring American exercise and discrete
  dividends. No order is sent on these quotes. Split-adjusted/nonstandard option
  contracts are rejected. Chains are paced, cached, and refreshed in a worker.
- Session bars use observed trades only; no empty-bar interpolation. A 40-bar
  same-session gap suppresses signals until it rolls out. Missing seconds are
  common in thin feeds. Yahoo one-minute bars warm only the 60-second mode and
  are treated as delayed; no minute data is upsampled to fabricate smaller bars.
  A one-year history cannot provide
  253 sessions reliably, so daily download requests 400 calendar days.
- Finnhub has no stable trade ID in the documented payload. Exact tuple dedupe
  may discard genuinely identical prints. Late ticks are logged/rejected, not
  silently used to revise emitted signals. Trade-condition allowlists are
  conservative, not a full SIP consolidation implementation; indicators can
  differ from vendor bars. Yahoo warm-up bars are not interchangeable with live
  Finnhub trades, so the engine requires 40 homogeneous live bars before signals.
- Squeeze rule uses the *last completed daily* BB(20,2) bandwidth at a 20-session
  low, then a volume-confirmed break of the prior intraday range. It does not
  claim five days of intraday data establishes a 20-day intraday bandwidth low.
- The confidence value is an additive rule-quality score, not an empirically
  calibrated probability. Momentum strategies require strict LT/ST agreement;
  mean reversion permits opposing short-term direction only in sideways LT/ADX.
- Stops can gap; modeled premium stops, liquidity and full-risk caps cannot
  guarantee realized losses. Portfolio open risk reserves full debit or vertical
  max loss plus commissions. Long sizing starts with floor(budget / estimated
  loss at stop), then applies that portfolio ceiling. Spreads reserve max loss.
  The daily breaker uses fixed-delta estimated realized P&L plus open losses in
  dollars / one configured account risk unit, and latches until the next ET day.
  It cannot substitute for a broker-realized P&L feed.

## Replay and backtest

    python intraday_options.py replay --config intraday_options.yaml --input recording.json --output /tmp/replay-01
    python intraday_options.py backtest --config intraday_options.yaml --input historical.json --output /tmp/backtest-01

Input JSON bundle (see `demo --export-input /tmp/synthetic.json` for a complete,
explicitly SYNTHETIC example; never use that example as market evidence):

- sessions: mapping ET date -> [ISO market open, ISO market close], including
  early closes. All symbol bars/ticks share one globally sorted event clock.
- ticks: {symbol, ts, price, volume, source, trade_id, conditions}. All but the
  first four have defaults. Replay consumes exactly this observed tick path.
- bars: {symbol, ts, seconds, open, high, low, close, volume, pv, source}; ts is
  bar START, pv is sum(trade price*volume) or vendor VWAP*volume. A missing VWAP
  cannot be silently replaced by typical price. Bars are used by backtest mode.
- warmup_bars: same schema, strictly completed before first simulated event.
- daily_contexts: [{symbol, available_at, context: daily_context(...) output}].
  Compute from completed historical daily data at each historical session start;
  never use current fundamentals or today's context in historical sessions.
- chains: [{symbol, available_at, quotes:[...]}]. Each quote needs symbol,
  contract, expiry, type CALL/PUT, strike, bid, ask, open_interest, volume, iv,
  available_at, and optionally delta/delta_source/multiplier (100 default).
  Historical bid/ask snapshots must have their historical availability time.
- iv_history: mapping symbol -> prior daily IV rows. Current/future dates filtered.
- markets: timestamped regime snapshots in market_file schema.
- calendars: [{available_at, calendar: events_file schema}].

Historical quotes are NOT fetched from current Yahoo chains: Yahoo does not
provide the historical chain series needed here. Missing as-of quotes suppress
trades. Backtest enters at the next observed bar open; cannot buy at the signal
bar's already-known close. It applies adverse OHLC extremum first for open
positions, including gaps at the observed open. This is a conservative path
bound, explicitly not fabricated historical ticks. Replay and backtest share
the indicator/strategy/risk/position engine; only observation adapters differ.
OHLC cannot recover tick ordering; use recorded ticks for management validation.

Costs: long entry mid + >=half spread; modeled exit less >=half spread;
round-trip per-leg commissions. Credit entry sell bid / buy ask, with extra
slippage if configured, and modeled adverse exit spread. Fixed entry delta
maps underlying movement into ESTIMATED premium changes. No theta, changing IV,
gamma, exercise/assignment, fills or market impact model is claimed. Reports
contain win rate, expectancy R, realized maximum drawdown and per-strategy
metrics. Missing sample -> null, not zero performance. Unresolved positions are
reported, not force-filled at an invented closing price. These are strategy
diagnostics, NOT a validated options-performance backtest.

SQLite persists raw accepted ticks, bars, signals, management, delivery status,
cooldowns, daily breaker and open/pending paper positions atomically. CSVs refresh
every 10 seconds and at shutdown (events.csv has typed JSON payloads). A restart
rebuilds VWAP/OR from bars and restores the pending bar and dedupe window. Use
the same config/output directory; mismatches fail rather than corrupt risk.
Only one live process may use a data_dir. An OS file lock enforces that.
Telegram delivery is at-least-once with event IDs; uncertain network acks may
duplicate a message. Time exits fire from the wall clock even if ticks stop:
the position stays unresolved until a new observation, never marked as filled
at a stale price. Console/data/Telegram errors are logged; secrets are redacted.
When `console_color: true` and stdout is an interactive terminal, CALL/bull-put
signals print green and PUT/bear-call signals print red. Stored, replayed, CSV,
Telegram, and Messenger text stays uncolored.
`export-replay` packages recorded ticks, bars, session schedules, daily contexts,
and as-observed option/calendar/regime snapshots into a replay JSON bundle.
It never supplements a recording with today's evidence. Feed recovery and
wall-clock heartbeat timing can still differ from an offline timestamp replay.

`test` runs embedded unittest cases without modifying project files. `demo`
uses entirely synthetic data in a separate output directory and is a wiring
test only. Live credentials/entitlements, real calendars and paper performance
must be validated separately. No live session or multiweek paper record is
claimed by this deliverable.
'''


def synthetic_bundle():
    """Deterministic test fixture, deliberately unrelated to any listed security."""
    day = '2026-09-28'
    start = stamp(day + 'T09:30:00-04:00')
    context = {'as_of': iso(start - dt.timedelta(minutes=1)), 'session_date': day, 'lt': 'LT_UP',
               'daily_squeeze_20d': True, 'realized_vol': .2, 'prior_close': 99., 'prior_high': 100., 'prior_low': 98.}
    c = copy.deepcopy(DEFAULT)
    c.update(symbols=['SYNTH'], account_size=100000, sectors={'SYNTH': 'synthetic'}, time_stop_minutes=5)
    quotes = []
    for kind, strike, delta in [('CALL', 99, .6), ('PUT', 101, -.6)]:
        quotes.append(dict(symbol='SYNTH', contract=f'SYNTH-TEST-{kind}', expiry='2026-10-09', type=kind,
                           strike=strike, bid=2., ask=2.10, open_interest=1000., volume=300., iv=.22,
                           delta=delta, delta_source='SYNTHETIC fixture', available_at=iso(start), multiplier=100))
    coverage = {kind: {'source': 'SYNTHETIC TEST ONLY', 'start': day, 'end': day, 'symbols': ['SYNTH'], 'available_at': iso(start)} for kind in ('earnings', 'ex_dividend', 'economic')}
    bundle = {'synthetic': True, 'sessions': {day: [iso(start), day + 'T16:00:00-04:00']},
              'daily_contexts': [{'symbol': 'SYNTH', 'available_at': iso(start), 'context': context}],
              'iv_history': {'SYNTH': [{'date': (dt.date(2026, 6, 1) + dt.timedelta(days=i)).isoformat(), 'iv': .2 + i * .003, 'source': 'SYNTHETIC'} for i in range(70)]},
              'chains': [], 'markets': [], 'calendars': [{'available_at': iso(start), 'calendar': {'coverage': coverage, 'events': []}}],
              'ticks': [], 'bars': []}
    for minute in range(90):
        ts = start + dt.timedelta(minutes=minute)
        if minute < 45:
            base = 100 + .025 * math.sin(minute)
        elif minute < 65:
            base = 100.1 + (minute - 45) * .025
        else:
            base = 100.6 - (minute - 65) * .03
        prices = [base, base - .12, base + .08, base + .01]
        vol = 500 if minute >= 45 else 100
        for offset, price in zip((0, 15, 30, 59), prices):
            bundle['ticks'].append(asdict(Tick('SYNTH', iso(ts + dt.timedelta(seconds=offset)), price, vol, 'SYNTHETIC', f'{minute}-{offset}')))
        bundle['bars'].append(asdict(Bar('SYNTH', iso(ts), 60, prices[0], max(prices), min(prices), prices[-1], 4 * vol, sum(prices) * vol, 'SYNTHETIC')))
        if minute % 10 == 0:
            qs = [dict(q, available_at=iso(ts)) for q in quotes]
            bundle['chains'].append({'symbol': 'SYNTH', 'available_at': iso(ts), 'quotes': qs})
            bundle['markets'].append(dict(available_at=iso(ts), source='SYNTHETIC', vix=18., vix_prior_close=18., vix_front=19., vix_second=20., spy_trend='LT_UP', qqq_trend='LT_UP'))
    return c, bundle


class TestCore(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='intraday-options-test-')
        self.c, self.bundle = synthetic_bundle()
        self.now = stamp('2026-09-28T10:20:00-04:00')
        self.store = Store(self.temp.name, 'test', quiet=True)
        self.e = Engine(self.c, Sessions(self.bundle['sessions']), self.store)
        set_evidence(self.e, self.bundle, self.now)
        self.e.day(self.now)

    def tearDown(self):
        self.store.db.close()
        self.temp.cleanup()

    def f(self):
        return dict(price=101., prev_close=99.9, ema9=100.5, ema21=100., vwap=100., atr=.4,
                    relvol=1.8, volume_rising=True, st='ST_UP', adx=25., or_complete=True,
                    or_high=100., or_low=99., bar_low=99.95, bar_high=101.1,
                    history=[Bar('SYNTH', iso(self.now - dt.timedelta(minutes=i)), 60, 99., 100., 98., 99., 100., 9900., 'SYNTHETIC') for i in range(25, 0, -1)])

    def position(self, direction=1, size=4):
        f = self.f()
        d = self.e.daily['SYNTH']
        setup = Setup('ORB', direction, 101., 101. - direction, 101. + 2 * direction, ['test'], 'test')
        self.e.state['last_ticks']['SYNTH'] = asdict(Tick('SYNTH', iso(self.now), 101., 100))
        self.e.propose('SYNTH', setup, f, d, self.now, 'SYNTH:ORB')
        p = self.e.state['positions'][0]
        self.assertTrue(self.e.activate(p, 101., self.now))
        p['size'] = p['remaining'] = size
        return p

    def test_indicators(self):
        self.assertEqual(rsi([1.] * 40), 50.)
        self.assertEqual(rsi(list(range(1, 41))), 100.)
        self.assertEqual(rsi(list(range(40, 0, -1))), 0.)
        self.assertAlmostEqual(ema([1., 2., 3.], 3)[-1], 2.25)
        self.assertEqual(macd([2.] * 40), (0., 0.))
        bars = [Bar('X', iso(self.now + dt.timedelta(minutes=i)), 60, 10, 11, 9, 10, 1, 10) for i in range(40)]
        self.assertEqual(atr_adx(bars), (2., 0.))
        self.assertEqual(bandwidth([3.] * 20), 0.)

    def test_bar_dedupe_gap_and_late(self):
        b = BarBuilder(5)
        t = Tick('X', iso(self.now), 100., 2., trade_id='a')
        self.assertTrue(b.accept(t)[0]); b.add(t)
        self.assertFalse(b.accept(t)[0])
        result = b.flush(self.now + dt.timedelta(seconds=20))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].pv, 200.)
        self.assertFalse(b.accept(Tick('X', iso(self.now), 99., 2., trade_id='b'))[0])
        self.assertEqual(b.flush(self.now + dt.timedelta(minutes=1)), [])

    def test_finnhub_unknown_conditions_are_not_filtered(self):
        # Finnhub condition-code semantics are provider-specific. The session,
        # price, volume, and timestamp validators remain the safety boundary.
        self.assertTrue(regular_conditions(['12', 'Z']))

    def test_terminal_signal_color_is_not_persisted_or_sent(self):
        from unittest.mock import patch
        call = {'kind': 'SIGNAL', 'message': 'SIGNAL BUY CALL SYNTH', 'signal': {'direction': 1}}
        put = {'kind': 'SIGNAL', 'message': 'SIGNAL BUY PUT SYNTH', 'signal': {'direction': -1}}
        plain = {'kind': 'ENTRY', 'message': 'ENTRY SYNTH'}
        with patch.object(sys.stdout, 'isatty', return_value=True):
            self.assertEqual(self.store.terminal_message(call), '\033[92mSIGNAL BUY CALL SYNTH\033[0m')
            self.assertEqual(self.store.terminal_message(put), '\033[91mSIGNAL BUY PUT SYNTH\033[0m')
            self.assertEqual(self.store.terminal_message(plain), 'ENTRY SYNTH')
        with patch.object(sys.stdout, 'isatty', return_value=False):
            self.assertEqual(self.store.terminal_message(call), 'SIGNAL BUY CALL SYNTH')

    def test_first_tick_stale_grace_period(self):
        self.e.state['feed_started_at'] = iso(self.now)
        self.e.heartbeat(self.now + dt.timedelta(seconds=59))
        count = self.store.db.execute("SELECT COUNT(*) FROM events WHERE body LIKE '%first accepted%'").fetchone()[0]
        self.assertEqual(count, 0)
        self.e.heartbeat(self.now + dt.timedelta(seconds=61))
        count = self.store.db.execute("SELECT COUNT(*) FROM events WHERE body LIKE '%first accepted%'").fetchone()[0]
        self.assertEqual(count, 1)

    def test_session_vwap_reset(self):
        f = Features()
        b = Bar('SYNTH', '2026-09-28T13:30:00+00:00', 60, 10, 12, 9, 11, 2, 21)
        f.update(b, self.e.sessions)
        self.assertEqual(f.session['SYNTH']['pv'] / f.session['SYNTH']['volume'], 10.5)
        self.assertEqual(f.session['SYNTH']['or_high'], 12)

    def test_strategy_rules(self):
        f, d = self.f(), self.e.daily['SYNTH']
        self.assertEqual(ORB(self.c).evaluate(f, d).direction, 1)
        self.assertIsNone(ORB(self.c).evaluate(dict(f, relvol=1.3), d))
        self.assertIsNone(ORB(self.c).evaluate(f, dict(d, lt='LT_DOWN')))
        self.assertIsNotNone(TrendPullback(self.c).evaluate(f, d))
        self.assertIsNone(TrendPullback(self.c).evaluate(dict(f, volume_rising=False), d))
        self.assertIsNotNone(SqueezeBreakout(self.c).evaluate(f, d))
        self.assertIsNone(SqueezeBreakout(self.c).evaluate(f, dict(d, daily_squeeze_20d=False)))
        mr = VWAPMeanReversion(self.c).evaluate(dict(f, price=102, adx=15, atr=.4), dict(d, lt='LT_SIDEWAYS'))
        self.assertEqual(mr.direction, -1)
        self.assertEqual(mr.target, 100)

    def test_contract_selection_and_sizing(self):
        opt = select_contract('SYNTH', 1, 101., self.e.chains['SYNTH'], self.e.iv_history['SYNTH'], self.now, self.c)
        self.assertEqual(opt['kind'], 'CALL')
        self.assertAlmostEqual(opt['premium'], 2.10)
        n, loss, maximum, stop, budget = size_position(self.c, opt, 1., False, [])
        self.assertEqual(n, min(int(budget / loss), int(self.c['account_size'] * .04 / maximum)))
        self.assertLessEqual(n * loss, budget)
        small = dict(self.c, account_size=10.)
        self.assertEqual(size_position(small, opt, 1., False, [])[0], 0)
        self.assertEqual(size_position(self.c, opt, 1., True, [])[4], budget / 2)
        invalid = [dict(q, ask=10.) for q in self.e.chains['SYNTH']]
        with self.assertRaises(ValueError):
            select_contract('SYNTH', 1, 101, invalid, self.e.iv_history['SYNTH'], self.now, self.c)

    def test_no_future_chain_or_iv(self):
        future = [dict(q, available_at=iso(self.now + dt.timedelta(seconds=1))) for q in self.e.chains['SYNTH']]
        with self.assertRaises(ValueError):
            select_contract('SYNTH', 1, 101, future, self.e.iv_history['SYNTH'], self.now, self.c)
        with self.assertRaises(ValueError):
            iv_stats([{'date': '2026-09-29', 'iv': .2}] * 100, self.now, .2, self.c)
        set_evidence(self.e, self.bundle, '2026-09-28T09:00:00-04:00')
        self.assertEqual(self.e.chains['SYNTH'], [])

    def test_management_stop_target_partial_and_be(self):
        p = self.position()
        self.e.manage('SYNTH', 102., self.now + dt.timedelta(seconds=1))
        self.assertEqual(p['stop'], 101.)
        self.e.manage('SYNTH', 102.6, self.now + dt.timedelta(seconds=2))
        self.assertTrue(p['partial'])
        self.assertEqual(p['remaining'], 2)
        self.assertGreater(p['stop'], 101.)
        self.e.manage('SYNTH', 103., self.now + dt.timedelta(seconds=3))
        self.assertEqual(len(self.e.state['positions']), 0)
        self.assertEqual(self.e.state['closed'][0]['exit_reason'], 'TARGET_HIT')

    def test_put_and_gap_stop(self):
        p = self.position(direction=-1)
        self.e.manage('SYNTH', 104., self.now + dt.timedelta(seconds=1))
        self.assertEqual(self.e.state['closed'][0]['exit_reason'], 'STOP_HIT')
        self.assertLess(p['pnl'], 0)

    def test_flat_price_pays_full_round_trip_spread(self):
        p = self.position()
        self.assertAlmostEqual(self.e.pnl_per_contract(p, p['entry']), -11.30)

    def test_no_tick_flatten_keeps_unresolved_position(self):
        p = self.position()
        self.e.heartbeat('2026-09-28T15:45:00-04:00')
        self.assertTrue(p['exit_requested'])
        self.assertEqual(p['remaining'], 4)
        self.assertFalse(self.e.state['closed'])

    def test_calendar_gates_and_stale_market(self):
        self.assertIsNone(event_block(self.e.calendar, 'SYNTH', self.now, self.c))
        self.assertIn('DATA MISSING', event_block({}, 'SYNTH', self.now, self.c))
        cal = copy.deepcopy(self.e.calendar)
        cal['events'].append(dict(kind='economic', symbol='*', impact='high', ts=iso(self.now), available_at=iso(self.now)))
        self.assertIn('BLOCKED', event_block(cal, 'SYNTH', self.now, self.c))
        with self.assertRaises(ValueError):
            fresh_market(self.e.market, self.now + dt.timedelta(hours=1), self.c)

    def test_restart_preserves_positions_and_breaker(self):
        self.position()
        self.e.state['day_pnl'] = -3000
        self.e.breaker(self.now)
        self.e.commit()
        restored = Engine(self.c, self.e.sessions, self.store)
        self.assertTrue(restored.state['halted'])
        self.assertEqual(len(restored.state['positions']), 1)
        self.assertIn('BLOCKED', restored.gate('SYNTH', self.now))

    def test_empty_session_accepts_new_checkpoint_on_restart(self):
        directory = Path(self.temp.name) / 'empty-restart'
        first = Store(directory, 'before', quiet=True)
        first.commit({'positions': [], 'day': '2026-09-28'})
        first.db.close()
        restarted = Store(directory, 'after', quiet=True)
        self.assertEqual(restarted.load()['positions'], [])
        self.assertEqual(restarted.db.execute("SELECT value FROM metadata WHERE key='config'").fetchone()[0], 'after')
        self.assertIsNotNone(restarted.db.execute("SELECT value FROM metadata WHERE key='config_migrated_at'").fetchone())
        restarted.db.close()

    def test_open_position_rejects_material_checkpoint_change(self):
        directory = Path(self.temp.name) / 'active-restart'
        first = Store(directory, 'before', quiet=True)
        first.commit({'positions': [{'symbol': 'SYNTH'}], 'day': '2026-09-28'})
        first.db.close()
        with self.assertRaisesRegex(ValueError, 'with open positions'):
            Store(directory, 'after', quiet=True)

    def test_live_fingerprint_ignores_operational_settings(self):
        baseline = live_session_fingerprint(self.c)
        operational = copy.deepcopy(self.c)
        operational.update(data_dir='/tmp/another-run', console_color=False, telegram=True,
                           history_provider='yfinance', quote_cache_seconds=30)
        operational['project_sources']['root'] = '/tmp/another-project'
        self.assertEqual(live_session_fingerprint(operational), baseline)
        material = copy.deepcopy(self.c)
        material['risk_fraction'] /= 2
        self.assertNotEqual(live_session_fingerprint(material), baseline)

    def test_daily_context_no_lookahead(self):
        rows = []
        start = dt.date(2025, 6, 1)
        for i in range(480):
            day = start + dt.timedelta(days=i)
            if day.weekday() < 5 and day < self.now.astimezone(ET).date():
                p = 100. + len(rows) * .1
                rows.append(dict(date=day.isoformat(), open=p, high=p + 1, low=p - 1, close=p))
        d = daily_context(rows, rows, self.now)
        changed = rows + [dict(date='2026-09-29', open=9999, high=10000, low=9998, close=9999)]
        self.assertEqual(d, daily_context(changed, changed, self.now))
        self.assertEqual(d['lt'], 'LT_UP')
        self.assertEqual(d['relative_strength_12m'], 0.)

    def test_concentration_and_cooldown_state(self):
        self.position()
        self.assertEqual(self.e.state['counts']['SYNTH:ORB'], 1)
        before = self.e.state['signals']
        self.e.propose('SYNTH', Setup('ORB', 1, 101., 100., 103., [], ''), self.f(), self.e.daily['SYNTH'], self.now, 'SYNTH:ORB')
        self.assertEqual(self.e.state['signals'], before)

    def test_credit_is_defined_risk(self):
        base = self.e.chains['SYNTH'][1]
        quotes = [dict(base, strike=100., bid=1.9, ask=2., delta=-.30), dict(base, strike=99., bid=1.5, ask=1.6, delta=-.2)]
        opt = CreditSpreadOverlay.choose(quotes, 1, self.now, self.c)
        self.assertIsNotNone(opt)
        self.assertAlmostEqual(opt['max_loss'], .7)
        self.assertEqual([q['action'] for q in opt['legs']], ['SELL', 'BUY'])

    def test_synthetic_replay_and_backtest(self):
        for mode in ('replay', 'backtest'):
            output = Path(self.temp.name) / mode
            result = run_replay(self.c, self.bundle, mode, output, quiet=True)
            self.assertGreater(result['trades'], 0, result)
            self.assertTrue((output / 'report.json').exists())
            self.assertIn('FIXED-DELTA', result['limitations'])

    def test_config_partial_strategy_override(self):
        c = merge(DEFAULT, {'strategies': {'ORB': {'relvol': 2.0}}})
        self.assertEqual(c['strategies']['ORB']['cooldown_seconds'], 600)
        self.assertEqual(c['strategies']['ORB']['relvol'], 2.0)
        self.assertEqual(len(c['strategies']), 4)
        with self.assertRaises(ValueError):
            merge(DEFAULT, {'strategies': {'ORB': {'typo': True}}})

    def test_daily_risk_breaker_and_reset(self):
        self.e.state['day_pnl'] = -self.c['account_size'] * self.c['risk_fraction'] * 3
        self.e.breaker(self.now)
        self.assertTrue(self.e.state['halted'])
        self.e.state['day_pnl'] = 1000
        self.e.breaker(self.now)
        self.assertTrue(self.e.state['halted'])
        self.e.day(self.now + dt.timedelta(days=1))
        self.assertFalse(self.e.state['halted'])

    def test_full_portfolio_reservation(self):
        opt = select_contract('SYNTH', 1, 101, self.e.chains['SYNTH'], self.e.iv_history['SYNTH'], self.now, self.c)
        other = [{'remaining': 1, 'max_loss_per_contract': self.c['account_size'] * .04}]
        self.assertEqual(size_position(self.c, opt, 1, False, other)[0], 0)

    def test_entry_drift_cancels_without_fill(self):
        setup = Setup('ORB', 1, 101., 100., 103., [], '')
        self.e.state['last_ticks']['SYNTH'] = asdict(Tick('SYNTH', iso(self.now), 101., 10))
        self.e.propose('SYNTH', setup, self.f(), self.e.daily['SYNTH'], self.now, 'SYNTH:ORB')
        p = self.e.state['positions'][0]
        self.assertFalse(p['active'])
        self.assertFalse(self.e.activate(p, 103., self.now + dt.timedelta(seconds=1)))
        self.assertFalse(self.e.state['closed'])

    def test_time_stop_and_cutoffs(self):
        self.position()
        self.e.manage('SYNTH', 101., self.now + dt.timedelta(minutes=6))
        self.assertEqual(self.e.state['closed'][0]['exit_reason'], 'TIME_EXIT')
        self.assertIn('outside entry window', self.e.gate('SYNTH', '2026-09-28T09:44:59-04:00'))
        self.assertIn('outside entry window', self.e.gate('SYNTH', '2026-09-28T15:30:00-04:00'))
        self.assertFalse(self.e.sessions.regular('2026-09-27T10:00:00-04:00'))
        early = Sessions({'2026-11-27': ['2026-11-27T09:30:00-05:00', '2026-11-27T13:00:00-05:00']})
        self.assertEqual(early.deadlines('2026-11-27T12:00:00-05:00')[2].astimezone(ET).strftime('%H:%M'), '12:45')

    def test_feed_switch_rebuild_is_deterministic(self):
        f = Features()
        a = Bar('SYNTH', '2026-09-28T13:30:00+00:00', 60, 100, 100, 100, 100, 10, 1000, 'finnhub')
        b = dataclasses.replace(a, ts='2026-09-28T13:31:00+00:00', source='yahoo-delayed-1m', volume=1, pv=100)
        f.update(a, self.e.sessions)
        f.update(b, self.e.sessions)
        self.assertEqual(len(f.bars['SYNTH']), 1)
        self.assertEqual(f.session['SYNTH']['volume'], 1)
        self.assertEqual(len(f.session['SYNTH']['or_buckets']), 1)

    def test_restart_pending_bar_and_dedupe(self):
        t = Tick('SYNTH', iso(self.now), 101., 100., trade_id='unique')
        self.e.tick(t)
        restored = Engine(self.c, self.e.sessions, self.store)
        self.assertEqual(restored.builder.pending['SYNTH'].volume, 100.)
        self.assertFalse(restored.builder.accept(t)[0])

    def test_backtest_global_time_order(self):
        from unittest.mock import patch
        c, bundle = synthetic_bundle()
        c['symbols'] = ['SYNTH', 'SECOND']
        bundle['bars'] = [dict(bundle['bars'][0], symbol=s) for s in c['symbols']]
        calls = []
        original = Engine.manage
        def traced(engine, symbol, price, now):
            calls.append((stamp(now), symbol))
            return original(engine, symbol, price, now)
        with patch.object(Engine, 'manage', traced):
            run_replay(c, bundle, 'backtest', Path(self.temp.name) / 'global', quiet=True)
        self.assertEqual(calls[0][0], calls[1][0])
        self.assertEqual({calls[0][1], calls[1][1]}, {'SYNTH', 'SECOND'})

    def test_missing_evidence_suppresses_signals(self):
        c, bundle = synthetic_bundle()
        bundle['chains'] = []
        result = run_replay(c, bundle, 'replay', Path(self.temp.name) / 'missing', quiet=True)
        self.assertEqual(result['trades'], 0)
        db = sqlite3.connect(Path(self.temp.name) / 'missing' / 'session.sqlite3')
        self.assertEqual(db.execute("SELECT COUNT(*) FROM events WHERE kind='SIGNAL'").fetchone()[0], 0)
        self.assertGreater(db.execute("SELECT COUNT(*) FROM events WHERE kind='DATA_QUALITY'").fetchone()[0], 0)
        db.close()

    def test_export_preserves_as_observed_evidence(self):
        bounds = self.e.sessions.bounds(self.now)
        self.e.emit('CONTEXT_SNAPSHOT', self.now, contexts=self.e.daily, iv_history=self.e.iv_history,
                    session_date='2026-09-28', session_bounds=[iso(b) for b in bounds])
        self.e.emit('EVIDENCE_SNAPSHOT', self.now, evidence_kind='market', evidence=self.e.market)
        self.e.emit('EVIDENCE_SNAPSHOT', self.now, evidence_kind='calendar', evidence=self.e.calendar)
        self.e.emit('CHAIN_SNAPSHOT', self.now, 'SYNTH', quotes=self.e.chains['SYNTH'])
        self.e.tick(Tick('SYNTH', iso(self.now), 101., 100., trade_id='a'))
        target = Path(self.temp.name) / 'recording.json'
        export_replay(Path(self.temp.name) / 'session.sqlite3', target)
        result = load_json(target)
        self.assertEqual(len(result['ticks']), 1)
        self.assertEqual(len(result['chains']), 1)
        self.assertEqual(len(result['markets']), 1)
        self.assertEqual(result['iv_history']['SYNTH'][0]['available_at'], iso(self.now))
        with self.assertRaises(ValueError):
            iv_stats(result['iv_history']['SYNTH'], self.now - dt.timedelta(seconds=1), .22, self.c)

    def project_config(self):
        c = copy.deepcopy(self.c)
        c['project_sources']['root'] = self.temp.name
        c['data_dir'] = str(Path(self.temp.name) / 'run')
        for key, name in [('history_file', 'history.json'), ('market_file', 'market.json'), ('events_file', 'events.json')]:
            c[key] = str(Path(self.temp.name) / 'inputs' / name)
        return c

    def test_project_missing_inputs_do_not_become_clearance(self):
        c = self.project_config()
        result = prepare_project_inputs(c, self.now)
        self.assertEqual(result['daily_bars']['SYNTH'], 0)
        self.assertIn('vix_front', result['market_missing'])
        self.assertEqual(load_json(c['events_file'])['coverage'], {})
        self.assertEqual(result['intraday_bars'], 0)

    def test_scanner_cleanup_allows_versions_without_http(self):
        class ScannerWithoutHttp:
            pass
        close_scanner(ScannerWithoutHttp())
        closed = []
        class Session:
            def close(self):
                closed.append(True)
        class ScannerWithHttp:
            http = Session()
        close_scanner(ScannerWithHttp())
        self.assertEqual(closed, [True])

    def test_project_preserves_volatility_timestamp_and_calendar(self):
        c = self.project_config()
        Path(c['market_file']).parent.mkdir(parents=True)
        old = iso(self.now - dt.timedelta(hours=4))
        write_json(c['market_file'], dict(self.e.market, available_at=old))
        write_json(c['events_file'], self.e.calendar)
        prepare_project_inputs(c, self.now)
        market = load_json(c['market_file'])
        self.assertEqual(market['available_at'], old)
        self.assertEqual(market['vix_front'], self.e.market['vix_front'])
        self.assertEqual(load_json(c['events_file'])['coverage'], self.e.calendar['coverage'])
        with self.assertRaises(ValueError):
            fresh_market(market, self.now, self.c)

    def test_project_imports_positive_earnings_only(self):
        c = self.project_config()
        report = Path(self.temp.name) / 'data/reports/sp500_swing/2026-09-27/candidates/enriched_shortlist.csv'
        report.parent.mkdir(parents=True)
        report.write_text('ticker,earnings_date,earnings_check\nSYNTH,2026-09-28,UPCOMING_WITHIN_7D\nSECOND,,NOT_LISTED_VERIFY_IR\n')
        prepare_project_inputs(c, self.now)
        calendar = load_json(c['events_file'])
        self.assertEqual(len(calendar['events']), 1)
        self.assertEqual(calendar['events'][0]['symbol'], 'SYNTH')
        self.assertFalse(calendar['coverage'])

    def test_project_imports_real_dated_ohlcv_layout(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest('pandas optional for local OHLC import; run with project .venv')
        c = self.project_config()
        directory = Path(self.temp.name) / 'data/raw'
        directory.mkdir(parents=True)
        dates = pd.bdate_range(end='2026-09-29', periods=400)
        frame = pd.DataFrame({'Date': dates, 'Open': 100., 'High': 102., 'Low': 99., 'Close': 101., 'Volume': 1000.})
        for symbol in ('SYNTH', 'SPY', 'QQQ'):
            frame.to_csv(directory / f'{symbol}.csv', index=False)
        result = prepare_project_inputs(c, self.now)
        self.assertEqual(set(result['contexts_ready']), {'SYNTH', 'SPY', 'QQQ'})
        history = load_json(c['history_file'])
        self.assertEqual(history['daily']['SYNTH'][-1]['date'], '2026-09-25')
        self.assertEqual(history['bars'], [])
        self.assertEqual(load_json(c['market_file'])['spy_trend'], 'LT_SIDEWAYS')

    def test_history_file_still_fetches_missing_intraday(self):
        from unittest.mock import patch
        c = self.project_config()
        Path(c['history_file']).parent.mkdir(parents=True)
        write_json(c['history_file'], {'daily': {s: [] for s in ('SYNTH', 'SPY', 'QQQ')}, 'bars': []})
        self.e.c = c
        self.e.sessions.explicit['2026-09-25'] = ['2026-09-25T09:30:00-04:00', '2026-09-25T16:00:00-04:00']
        d = dict(self.e.daily['SYNTH'], last_daily_date='2026-09-25')
        with patch.object(HistoryProvider, 'intraday', return_value=[]) as download, patch.dict(globals(), daily_context=lambda *args: d):
            warmup(self.e, self.now)
        download.assert_called_once_with('SYNTH', self.now)
        self.assertIn('SYNTH', self.e.daily)

    def test_messenger_window_and_request_without_network(self):
        from unittest.mock import patch, MagicMock
        c = self.project_config()
        c.update(messenger_api_version='v99.0', messenger_window_file=str(Path(self.temp.name) / 'window.json'))
        # v99.0 is a deliberately non-live test version; no API request is executed.
        record = {'page_id': '123', 'recipient_psid': '456', 'source': 'verified_messenger_webhook', 'last_inbound_at': iso(self.now)}
        write_json(c['messenger_window_file'], record)
        env = {'MESSENGER_PAGE_ACCESS_TOKEN': 'FAKE-TEST-TOKEN', 'MESSENGER_PAGE_ID': '123', 'MESSENGER_RECIPIENT_PSID': '456'}
        with patch.dict(os.environ, env):
            sender = MessengerOutbox(c, threading.Event())
            self.assertTrue(sender.window_open(self.now))
            self.assertFalse(sender.window_open(self.now + dt.timedelta(hours=24)))
            self.assertFalse(sender.window_open(self.now - dt.timedelta(seconds=1)))
            response = MagicMock()
            response.__enter__.return_value.read.return_value = b'{"message_id":"test","recipient_id":"456"}'
            with patch.object(urllib.request, 'urlopen', return_value=response) as post:
                sender.send_chunk('PAPER TEST', self.now)
            request = post.call_args.args[0]
            self.assertEqual(json.loads(request.data)['recipient']['id'], '456')
            self.assertEqual(json.loads(request.data)['messaging_type'], 'UPDATE')
            self.assertNotIn('FAKE-TEST-TOKEN', request.full_url)
            with patch.object(urllib.request, 'urlopen') as forbidden:
                with self.assertRaises(ValueError):
                    sender.send_chunk('PAPER TEST', self.now + dt.timedelta(hours=25))
                forbidden.assert_not_called()


class RunLock:
    def __init__(self, directory):
        self.directory = Path(directory)

    def __enter__(self):
        import fcntl
        self.directory.mkdir(parents=True, exist_ok=True)
        self.file = (self.directory / '.runner.lock').open('a')
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.file.close()
            raise ValueError('Another runner owns this data_dir') from None
        return self

    def __exit__(self, *args):
        self.file.close()


def yaml_template():
    import yaml
    return '# Editable paper-alert configuration. Fractions: 0.01 = 1%. Secrets belong in environment variables.\n' + yaml.safe_dump(DEFAULT, sort_keys=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['docs', 'requirements', 'config-template', 'test', 'demo', 'preflight', 'live', 'replay', 'backtest', 'export-replay', 'data-status', 'prepare-data'])
    parser.add_argument('--config')
    parser.add_argument('--input')
    parser.add_argument('--output')
    parser.add_argument('--export-input')
    parser.add_argument('--refresh', action='store_true', help='prepare-data: call the existing Yahoo/Finnhub download methods')
    parser.add_argument('--symbols', help='prepare-data only: comma-separated watchlist override; does not change YAML')
    args = parser.parse_args(argv)
    if args.command == 'docs':
        print(README)
    elif args.command == 'requirements':
        print(REQUIREMENTS, end='')
    elif args.command == 'config-template':
        print(yaml_template(), end='')
    elif args.command == 'test':
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestCore))
        return 0 if result.wasSuccessful() else 1
    elif args.command in ('data-status', 'prepare-data'):
        c = config(args.config, validate=False)
        if args.symbols:
            c['symbols'] = list(dict.fromkeys(s.strip().upper() for s in args.symbols.split(',') if s.strip()))
        if len(c['symbols']) > 50:
            raise ValueError('Maximum 50 watchlist symbols')
        if args.command == 'data-status':
            result = project_status(c)
        else:
            with RunLock(c['data_dir']):
                result = prepare_project_inputs(c, dt.datetime.now(UTC), refresh=args.refresh)
        print(json.dumps(result, indent=2))
    elif args.command == 'export-replay':
        if not args.input or not args.output:
            parser.error('export-replay requires --input session.sqlite3 and --output recording.json')
        export_replay(args.input, args.output)
        print('Replay evidence exported to ' + str(Path(args.output).resolve()))
    elif args.command == 'demo':
        if not args.output:
            parser.error('demo requires --output (a fresh directory)')
        c, bundle = synthetic_bundle()
        print('SYNTHETIC FIXTURE ONLY — not market data or strategy validation')
        if args.export_input:
            write_json(args.export_input, bundle)
        with RunLock(args.output):
            print(json.dumps(run_replay(c, bundle, 'replay', args.output), indent=2))
    else:
        c = config(args.config)
        if args.command == 'preflight':
            checks = {'watchlist_count': len(c['symbols']), 'account_size': c['account_size'],
                      'finnhub_key_present': bool(os.getenv('FINNHUB_API_KEY')),
                      'broker_keys_used': False,
                      'events_file_exists': bool(c['events_file'] and Path(c['events_file']).is_file()),
                      'market_file_exists': bool(c['market_file'] and Path(c['market_file']).is_file()),
                      'delta_inputs_configured': c['risk_free_rate'] is not None and all(s in c['dividend_yields'] for s in c['symbols']),
                      'sectors_configured': all(s in c['sectors'] for s in c['symbols']),
                      'messenger_enabled': c['messenger'],
                      'messenger_window_open': MessengerOutbox(c, threading.Event()).window_open(dt.datetime.now(UTC)) if c['messenger'] else False,
                      'note': 'Configuration-only check; no credentials printed or provider entitlement verified. Live warmup still required.'}
            print(json.dumps(checks, indent=2))
        elif args.command == 'live':
            with RunLock(c['data_dir']):
                run_live(c)
        else:
            if not args.input or not args.output:
                parser.error('replay/backtest require --input and --output')
            with RunLock(args.output):
                print(json.dumps(run_replay(c, load_json(args.input), args.command, args.output), indent=2))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, ImportError, KeyError, OSError) as error:
        print('ERROR: ' + safe_error(error), file=sys.stderr)
        sys.exit(2)
