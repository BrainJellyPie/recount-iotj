"""Folders, data sets, and method names that all scripts share."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('RECOUNT_DATA', ROOT / 'data'))
RESULTS = Path(os.environ.get('RECOUNT_RESULTS', ROOT / 'results'))

DATASETS = ['motor', 'smartphone', 'indoor', 'gas', 'activity']

# Names of the methods. 'device:' rules receive all signed updates, 'sketch:' rules judge the devices by their sketches,
# and names without a prefix combine gateway models, except for NormBound (sketches), RECOUNT, and RECOUNT+ (with clean data).
GATEWAY = ['FedAvg', 'Median', 'TrimmedMean', 'MultiKrum', 'Bulyan', 'RFA', 'CenteredClip', 'FLAME', 'Bucketing', 'DnC', 'NNM', 'TwoLevel']
ROBUST = [r for r in GATEWAY if r != 'FedAvg']
FIVE = ['Median', 'MultiKrum', 'NNM', 'FLAME', 'RFA']
HIERARCHICAL = ['SHFL', 'RHFL', 'FedAegis']
DEVICE = ['device:' + r for r in ('RFA', 'MultiKrum', 'NNM', 'FLAME', 'SignGuard', 'MultiMetrics', 'FoolsGold', 'LASA', 'AlignIns', 'CenteredClip')]
SKETCH = ['NormBound', 'sketch:FLAME', 'sketch:MultiKrum', 'sketch:RFA', 'sketch:FoolsGold']
WITH_CLEAN_DATA = ['RECOUNT+', 'device:FLTrust', 'sketch:FLTrust']
STRONG = ['sketch:FLAME', 'device:AlignIns', 'device:FLAME', 'device:LASA']


def independent(method):
    """True if the model of the method does not depend on the assignment."""
    return method.startswith(('device:', 'sketch:', 'RECOUNT')) or method == 'NormBound'
