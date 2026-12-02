"""Train-derived hardware/noise calibration and explicit date access."""
import json
import numpy as np
from .environment import VoltageControl

def interval(day, hour=23, quarter=2, episode_limit=480, history=1):
    start = int(day) * 480 + int(hour) * 20 + int(quarter)
    # Include the history and next-observation margin read by MAPDN.
    return start, start + int(episode_limit) + int(history) + 1

class SplitVoltageControl(VoltageControl):
    """Restrict constructor/reset/manual_reset to one explicit split.

    Equipment capacity and noise statistics are estimated from TRAIN rows only,
    identically for every policy and evaluation split. No future data statistics.
    """
    def __init__(self, config, protocol, split, log=None):
        self.protocol = protocol
        self.split = split
        self.allowed = tuple(protocol[split + '_days'])
        self.sampler = np.random.default_rng(protocol['seed'])
        self.access_log = log
        self.accesses = []
        self._active_day = None
        super().__init__(config)

    def _set_reactive_power_boundary(self):
        self.time_delta = int((self.pv_data.index[1]-self.pv_data.index[0]).total_seconds()/60)
        if self.time_delta != 3:
            raise ValueError('Frozen protocol requires three-minute source data')
        indices = np.concatenate([np.arange(*interval(d, self.protocol['hour'], self.protocol['quarter']))
                                  for d in self.protocol['train_days']])
        for frame in (self.pv_data, self.active_demand_data, self.reactive_demand_data):
            if int(indices.max()) >= len(frame):
                raise ValueError('Train intervals exceed source data')
        pv = self.pv_data.iloc[indices].to_numpy()
        self.factor = 1.2
        self.p_max = pv.max(axis=0); self.s_max = self.factor * self.p_max
        self.pv_std = pv.std(axis=0) / 100
        self.active_demand_std = self.active_demand_data.iloc[indices].to_numpy().std(axis=0) / 100
        self.reactive_demand_std = self.reactive_demand_data.iloc[indices].to_numpy().std(axis=0) / 100

    def reset(self, reset_time=True):
        day = int(self.sampler.choice(self.allowed)) if reset_time or self._active_day is None else self._active_day
        return self.manual_reset(day, self.protocol['hour'], self.protocol['quarter'])

    def manual_reset(self, day, hour, interval):
        if int(day) not in self.allowed or hour != self.protocol['hour'] or interval != self.protocol['quarter']:
            raise ValueError(f'Forbidden time access: {self.split} day={day}, hour={hour}, interval={interval}')
        self._active_day = int(day)
        result = super().manual_reset(day, hour, interval)
        record = dict(split=self.split, day=int(day), hour=hour, interval=interval)
        self.accesses.append(record)
        if self.access_log:
            with open(self.access_log, 'a', encoding='utf-8') as f:
                f.write(json.dumps(record) + '\n')
        return result
