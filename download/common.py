"""내려받기 스크립트가 함께 쓰는 경로, 권역, 인증키."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# 우리나라 지형만 보고 미리 정한 고정 권역(위도 하한, 상한, 경도 하한, 상한). 발전소 위치는 쓰지 않았다.
REGIONS = {
    'cap': (36.9, 38.0, 126.3, 127.6),
    'gw': (37.0, 38.6, 127.6, 129.4),
    'cc': (35.9, 37.0, 126.2, 128.0),
    'hn': (34.2, 35.9, 126.0, 127.6),
    'gb': (35.6, 37.0, 128.0, 129.6),
    'gn': (34.5, 35.6, 127.6, 129.4),
}


def key(name):
    """인증키는 코드에 적지 않고 환경 변수에서 읽는다."""
    value = os.environ.get(name, '').strip()
    if not value:
        raise SystemExit(f'환경 변수 {name} 에 인증키를 넣어 주세요.')
    return value
