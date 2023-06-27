import numpy as np
from numbers import Number

def zakharov(x):
    """Zakharov function from https://www.sfu.ca/~ssurjano/zakharov.html
    
    The Zakharov function has no minima except the global one. The function is defined as:

    .. math:: \sum_{i=1}^{d} x_{i}^2+\left ( \sum_{i=1}^{d} 0.5ix_{i} \right )^2+\left ( \sum_{i=1}^{d} 0.5ix_{i} \right )^4

    The function is usually evaluated on the hypercude x_{i} \in [-5, 10] for all i=1,...,d.

    The global minimum is at x*=(0,...,0)
    
    Args:
        x: NumPy array of shape (N,d), where N is the number of records and d is the number of factors.

    Returns:
        np.array/float: NumPy array of shape (N,) where for each record the sphere function was calculated or float if N=1.
    """
    if isinstance(x, list) or isinstance(x, tuple):
        x = np.array(x)
    elif isinstance(x, Number):
        print(type(x))
        return x**2 + (0.5*x)**2 + (0.5*x)**4
        
    if len(x.shape) > 1:
        n = x.shape[0]
        d = x.shape[1]
        sum_terms = np.zeros(n)
        for j in range(n):
            for i in range(d):
                sum_terms[j] += (0.5*(i+1)*x[j, i])
        return np.sum(x**2, axis=1)+sum_terms**2+sum_terms**4
    else:
        d = x.shape[0]
        sum_term = 0
        for i in range(d):
            sum_term += (0.5*(i+1)*x[i])
        return np.sum(x**2)+sum_term**2+sum_term**4
    
def power_sum(x, b = [8,18,44,114]):
    """Power sum function from https://www.sfu.ca/~ssurjano/powersum.html
    
    The Power sum function is defined as:

    .. math:: \sum_{i=1}^{d} \left [ \left ( \sum_{j=1}^{d} x_{j}^{i} \right ) -b_{i} \right ]^2

    The function is usually evaluated on the hypercube x_{i} \in [0,d] for all i=0,...,d.

    The global minimum is at x* = (1,2,3,4) for b = (8,18,44,114).

    Args:
        x: NumPy array of shape (N,d), where N is the number of records and d is the number of factors.
        b: list-like item of length d. This is a parameter vector. One vector is used for evaluation of all N records in x.
            In 4 dimensions (d=4), recommended values are b=(8,18,44,114).

    Returns:
        np.array/float: NumPy array of shape (N,) where for each record the sphere function was calculated or float if N=1.
    """
    if isinstance(b, list) or isinstance(b, tuple):
        b = np.array(b)
    if isinstance(x, list) or isinstance(x, tuple):
        x = np.array(x)
    elif isinstance(x, Number):
        assert isinstance(b, Number), "parameter b must be of same type and dimension as x"
        print(type(x))
        return (x-b)**2
        
    if len(x.shape) > 1:
        n = x.shape[0]
        d = x.shape[1]
        assert b.shape[0] == d, "dimension of b must be the same as dimension of input elements"
        results = np.zeros(n)
        for k in range(n):
            for i in range(d):
                inner_sum = 0
                for j in range(d):
                    inner_sum += x[k, j]**(i+1)
                results[k] += (inner_sum-b[i])**2
        return results
    else:
        d = x.shape[0]
        assert b.shape[0] == d, "dimension of b must be the same as dimension of input elements"
        result = 0
        for i in range(d):
            inner_sum = 0
            for j in range(d):
                inner_sum += x[j]**(i+1)
            result += (inner_sum-b[i])**2
        return result