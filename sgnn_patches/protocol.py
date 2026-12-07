# -*- coding: utf-8 -*-
# TASK03: split protocol helper (new file, not in the released code).
# P1 = released protocol: random 70/30 split of the labelled transactions inside every time step,
#      addresses assigned through their transactions, train/test periods from train_st..test_et.
# P2 = temporal protocol: every labelled node of a time step belongs to the period of that time step
#      (train p2_train_st..p2_train_et, validation p2_val_st..p2_val_et, test p2_test_st..p2_test_et).
# The protocol is read from config/dataset.conf ([Elliptic++] protocol). The environment variable
# SGNN_PROTOCOL (P1 or P2), if set, overrides the config value, so both protocols can be built
# from the same code without editing the config file.
import os

from utils.config_utils import get_config

VALID_PROTOCOLS = ('P1', 'P2')
VALID_SELECTION_RULES = ('test_loss', 'val_loss')


def get_protocol():
    # returns 'P1' or 'P2'
    dataset_config = get_config('dataset')
    protocol = os.environ.get('SGNN_PROTOCOL', dataset_config['Elliptic++'].get('protocol', 'P1')).strip().upper()
    if protocol not in VALID_PROTOCOLS:
        raise ValueError(f'unknown protocol {protocol}, expected one of {VALID_PROTOCOLS}')
    return protocol


def get_periods():
    # returns {'train': (st, et), 'val': (st, et) or None, 'test': (st, et)}; time steps are 1-based and inclusive
    dataset_config = get_config('dataset')['Elliptic++']
    if get_protocol() == 'P1':
        val_st, val_et = int(dataset_config['val_st']), int(dataset_config['val_et'])
        return {'train': (int(dataset_config['train_st']), int(dataset_config['train_et'])),
                'val': (val_st, val_et) if val_st > 0 and val_et >= val_st else None,
                'test': (int(dataset_config['test_st']), int(dataset_config['test_et']))}
    periods = {'train': (int(dataset_config['p2_train_st']), int(dataset_config['p2_train_et'])),
               'val': (int(dataset_config['p2_val_st']), int(dataset_config['p2_val_et'])),
               'test': (int(dataset_config['p2_test_st']), int(dataset_config['p2_test_et']))}
    # the three P2 periods must not overlap and must be in time order
    assert periods['train'][1] < periods['val'][0] <= periods['val'][1] < periods['test'][0], periods
    return periods


def get_period_of_step(time_step):
    # time_step is 1-based; returns 'train', 'val', 'test' or None (only meaningful for P2)
    for name, period in get_periods().items():
        if period is not None and period[0] <= time_step <= period[1]:
            return name
    return None


def get_model_selection():
    # P1 has no validation period, so only the released rule (minimum test loss) is possible there.
    # P2 uses the rule given by [Elliptic++] p2_model_selection (val_loss by default).
    if get_protocol() == 'P1' or get_periods()['val'] is None:
        return 'test_loss'
    rule = get_config('dataset')['Elliptic++'].get('p2_model_selection', 'val_loss').strip()
    if rule not in VALID_SELECTION_RULES:
        raise ValueError(f'unknown model selection rule {rule}, expected one of {VALID_SELECTION_RULES}')
    return rule


def slice_by_period(loader, period):
    # loader holds all time steps in order (index 0 = time step 1); returns the steps of the period
    if period is None:
        return []
    return loader[period[0] - 1:period[1]]
