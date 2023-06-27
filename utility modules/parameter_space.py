import numpy as np
from emukit.core import ParameterSpace, ContinuousParameter
from sklearn.preprocessing import MinMaxScaler

def param_space(function, dim, use_scaler: bool = False):
    """This function produces a ParameterSpace object for optimization of a desired function in a chosen dimension.

    Some functions have limited options for the dimension
    ...

    Args:
        function: The objective function from which the parameter space is requested. Has to be one of the following:
            'sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'powell', 'zakharov', 'power_sum', 'easom',
            'michalewicz', 'dixon_price', 'rosenbrock'.
        dim: The number of dimensions of the function. This has limited options for some functions:
            easom: dim = 2
            trid, dixon_price, rosenbrock: d >= 2
            powell : dim a multiple of 4

        Returns:
            - a ParameterSpace object
            - if use_scaler = True, the appropriate scaler is returned as well 
    """

    assert function in ['sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'powell', 'zakharov',
                        'power_sum', 'easom', 'michalewicz', 'dixon_price', 'rosenbrock']
    if function == 'sphere':
        arg = []
        lb = -5.12  
        ub = 5.12
    elif function == 'trid':
        assert dim >= 2
        arg = []
        lb = -dim**2  
        ub = dim**2
    elif function == 'ackley':
        arg = []
        lb = -32.768  
        ub = 32.768
    elif function == 'griewank':
        arg = []
        lb = -600  
        ub = 600
    elif function == 'styblinski_tang':
        arg = []
        lb = -5  
        ub = 5
    elif function == 'powell':
        assert dim % 4 == 0
        arg = []
        lb = -4  
        ub = 5
    elif function == 'zakharov':
        arg = []
        lb = -5  
        ub = 10
    elif function == 'power_sum':
        arg = []
        lb = 0  
        ub = dim
    elif function == 'easom':
        assert dim == 2
        arg = []
        lb = -100
        ub = 100
    elif function == 'michalewicz':
        arg = []
        lb = 0
        ub = np.pi
    elif function == 'dixon_price':
        assert dim >= 2
        arg = []
        lb = -10
        ub = 10
    elif function == 'rosenbrock':
        assert dim >= 2
        arg = []
        lb = -5     # bounds might be restricted to [-2.048, 2.048]
        ub = 10
        
    if use_scaler:
        scaler = MinMaxScaler()
        scaler.fit(np.repeat(np.array([[lb], [ub]]), dim, axis=1))
        lb, ub = 0, 1
    for i in range(dim):
        arg.append(ContinuousParameter('x{}'.format(i+1), lb, ub))
    if use_scaler:
        return ParameterSpace(arg), scaler
    else:
        return ParameterSpace(arg)
        
