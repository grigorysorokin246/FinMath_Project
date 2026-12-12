"""Financial and experimental configuration.
"""
from dataclasses import dataclass
from pathlib import Path
import math
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_FILE = PROJECT_ROOT / 'results' / 'tables' / 'calibration_reference_values.csv'


@dataclass(frozen=True)
class EmpiricalReferences:
    mean_daily_log_return: float
    annualized_volatility: float
    absolute_return_acf_1: float
    median_vix_annual: float
    mean_risk_free_rate: float


def load_empirical_references(path=REFERENCE_FILE):
    df = pd.read_csv(path)
    if df['metric'].duplicated().any():
        raise ValueError('Duplicate calibration reference metrics.')
    values = df.set_index('metric')['value']
    required = EmpiricalReferences.__dataclass_fields__
    refs = EmpiricalReferences(**{key: float(values.loc[key]) for key in required})
    if not all(math.isfinite(getattr(refs, key)) for key in required):
        raise ValueError('Non-finite empirical reference.')
    if refs.annualized_volatility <= 0 or refs.median_vix_annual <= 0:
        raise ValueError('Volatility references must be positive.')
    if abs(refs.absolute_return_acf_1) > 1:
        raise ValueError('Invalid autocorrelation reference.')
    return refs


@dataclass(frozen=True)
class ModelConfig:
    risk_free_rate: float
    initial_annual_volatility: float
    fundamentalists: int = 70
    momentum_traders: int = 50
    noise_traders: int = 40
    put_writers: int = 40
    initial_price: float = 100.0
    trading_days: int = 252
    maturity_days: int = 21
    strike_to_spot: float = 1.0
    margin_coefficient: float = 0.15
    margin_floor: float = 0.10
    ewma_decay: float = 0.94
    steps: int = 2000
    burn_in: int = 250

    @property
    def n_agents(self):
        return self.fundamentalists + self.momentum_traders + self.noise_traders + self.put_writers

    @property
    def maturity_years(self):
        return self.maturity_days / self.trading_days


@dataclass(frozen=True)
class ExperimentConfig:
    margin_levels: tuple = (0.10, 0.15, 0.20, 0.25, 0.30)
    replications: int = 50
    alpha: float = 0.05
    es_tail_probability: float = 0.05
    calibration_seed: int = 20261201
    experiment_seed: int = 20261202
    bootstrap_seed: int = 20261203
    bootstrap_replications: int = 5000


def make_baseline(references=None):
    refs = load_empirical_references() if references is None else references
    return ModelConfig(risk_free_rate=refs.mean_risk_free_rate,
                       initial_annual_volatility=refs.median_vix_annual)


@dataclass(frozen=True)
class MarketConfig(ModelConfig):
    """Provisional behavioral parameters; not calibrated yet."""
    fundamental_drift: float = 0.00048083
    fundamental_daily_volatility: float = 0.012
    fundamental_strength: float = 1.8
    momentum_strength: float = 0.65
    momentum_lookback: int = 5
    noise_strength: float = 0.35
    price_impact: float = 0.80
    trader_initial_units: float = 2.0
    trader_initial_cash: float = 200.0
    trader_stock_fraction: float = 0.50
    trader_rebalance_speed: float = 0.08
    writer_initial_units: float = 2.0
    writer_initial_cash: float = 38.0
    writer_cash_dispersion: float = 0.10
    writer_stock_fraction: float = 0.85
    writer_cash_buffer_fraction: float | None = None
    writer_rebalance_speed: float = 0.05
    heterogeneity: float = 0.20
    max_order_fraction: float = 0.75


def make_market_config(references=None):
    from dataclasses import asdict
    refs = load_empirical_references() if references is None else references
    return MarketConfig(**asdict(make_baseline(refs)),
                        fundamental_drift=refs.mean_daily_log_return)
