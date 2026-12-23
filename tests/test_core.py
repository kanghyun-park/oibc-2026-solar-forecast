"""대회 데이터 없이 돌아가는 검사. 가상의 발전소 4곳만 사용한다."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))


@pytest.fixture(scope='module')
def core(tmp_path_factory):
    data = tmp_path_factory.mktemp('data')
    pd.DataFrame(
        {'site_id': ['s1', 's2', 's3', 's4'], 'capacity_kw': [100.0, 100.0, 100.0, 100.0], 'lat': 36.0, 'lon': 127.5}
    ).to_csv(data / 'sites.csv', index=False)
    os.environ['OIBC_DATA'] = str(data)
    import core as module

    return module


def test_time_index_is_hour_ending_kst(core):
    t = core.T('2025-06-01 13:00')
    assert core.kst_hour(t) == 13
    assert core.kst_hour(core.T('2025-06-02 00:00')) == 24
    # 자정에 끝나는 시간은 전날 납품분이다.
    assert core.dday(core.T('2025-06-02 00:00')) == core.dday(t)


def test_solar_is_dark_at_night_and_high_at_noon(core):
    t = np.array([core.T('2025-06-21 02:00'), core.T('2025-06-21 13:00')])
    cz, elevation, _, _, ghi = core.solar(t, 36.0, 127.5)
    assert ghi[0] == 0 and cz[0] < 0
    assert 75 < elevation[1] < 78 and ghi[1] > 900


def test_penalty_nets_errors_inside_a_group(core):
    noon, morning = core.T('2025-06-01 13:00'), core.T('2025-06-01 09:00')
    comp = pd.Series({'s1': 'G1', 's2': 'G1', 's3': 'G2', 's4': 'G2'})
    df = pd.DataFrame(
        {
            'site_id': ['s1', 's2', 's3', 's4', 's3'],
            't': [noon, noon, noon, noon, morning],
            'pred': [60.0, 40.0, 50.0, 50.0, 30.0],
            'energy': [50.0, 50.0, 40.0, 50.0, 20.0],
        }
    )
    smp = pd.Series({noon: 100.0, morning: 100.0})
    # G1 은 +10 과 -10 이 상쇄되어 0원, G2 는 정오 10kWh(3배)와 오전 10kWh(1배)
    assert core.penalty(df, comp, smp) == pytest.approx(0.1 * 100 * (3 * 10 + 1 * 10))


def test_outage_day_is_flagged_only_for_the_stopped_site(core):
    hours = np.arange(core.T('2025-05-01 09:00'), core.T('2025-05-01 17:00') + 1)
    df = pd.DataFrame(
        [{'site_id': s, 't': t, 'energy': 0.0 if s == 's4' else 60.0} for s in ('s1', 's2', 's3', 's4') for t in hours]
    )
    flagged = df[core.outage_days(df)].site_id.unique().tolist()
    assert flagged == ['s4']


def test_validation_folds_never_overlap_training(core):
    for name in core.FOLDS:
        cut, start, end = core.fold_bounds(name)
        assert cut < start < end
