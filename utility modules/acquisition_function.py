from emukit.core.interfaces import IModel
from emukit.bayesian_optimization.acquisitions import ExpectedImprovement, MaxValueEntropySearch, NegativeLowerConfidenceBound
from emukit.core import ParameterSpace

def acquisition_func(model: IModel, acquisition: str = 'ei', space: ParameterSpace=None):
    assert acquisition in ['ei', 'mves', 'nlcb']
    
    # activate chosen acquistion function
    if acquisition == 'ei':
        acquisition = ExpectedImprovement(model)
    elif acquisition == 'mves':
        acquisition = MaxValueEntropySearch(model, space)
    elif acquisition == 'nlcb':
        acquisition = NegativeLowerConfidenceBound(model)
    return acquisition