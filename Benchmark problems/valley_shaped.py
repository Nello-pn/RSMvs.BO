import numpy as np

def dixon_price(x):
    """Dixon-Price function from https://www.sfu.ca/~ssurjano/dixonpr.html
    
    The function has d>=2 dimensions and is defined as:

    .. math:: \left ( x_1-1 \right )^2+\sum_{i=2}^{d} i\left ( 2x_{i}^2-x_{i-1} \right )^2

    The function is usually evaluated on the hypercube x_{i} \in [-10,10], for all i=1,...,d.

    The global minimum is at x_{i} = 2^{-\frac{2^{i}-2}{2^{i}}}, for i = 1,...,d.

    Args:
        x: NumPy array of shape (N,d), where N is the number of records and d is the number of factors.

    Returns:
        np.array/float: NumPy array of shape (N,) where for each record the sphere function was calculated or float if N=1.
    """
    if isinstance(x, list) or isinstance(x, tuple):
        x = np.array(x)
    assert isinstance(x, np.ndarray), "list like input with at least 2 values expected"

    if len(x.shape) > 1:
        assert x.shape[1]>1, "Two inputs per element expected"
        n = x.shape[0]
        d = x.shape[1]
        sum_terms = np.zeros(n)
        for j in range(n):
            for i in range(1, d):
                sum_terms[j] += (i+1)*(2*x[j, i]**2-x[j, i-1])**2
        return (x[:, 0]-1)**2 + sum_terms
    else:
        assert len(x)>=2, "Two inputs per element expected"
        d = x.shape[0]
        sum_term = 0
        for i in range(1, d):
            sum_term += (i+1)*(2*x[i]**2-x[i-1])**2
        return (x[0]-1)**2 + sum_term
    
def rosenbrock(x):
    """Rosenbrock function from https://www.sfu.ca/~ssurjano/rosen.html
    
    The Rosenbrock function is unimodal, and the global minimum lies in a narrow, parabolic valley.
    The function has d>=2 dimensions and is defined as:

    .. math:: \sum_{i=1}^{d-1}\left [ 100\left ( x_{i+1}-x_{i}^2 \right )^2+\left ( x_{i}-1 \right )^2 \right ]

    The function is usually evaluated on the hypercube x_{i} \in [-5, 10], for all i=1,...,d,
    although it may be restricted to the hypercube x_{i} \in [-2.048, 2.048], for all i=1,...,d.

    The global minimum is at x*=(1,...,1).

    Args:
        x: NumPy array of shape (N,d), where N is the number of records and d is the number of factors.

    Returns:
        np.array/float: NumPy array of shape (N,) where for each record the sphere function was calculated or float if N=1.
    """
    if isinstance(x, list) or isinstance(x, tuple):
        x = np.array(x)
    assert isinstance(x, np.ndarray), "list like input with at least 2 values expected"
    
    if len(x.shape) > 1:
        assert x.shape[1]>1, "At least two inputs per element expected"
        n = x.shape[0]
        d = x.shape[1]
        result = np.zeros(n)
        for j in range(n):
            for i in range(d-1):
                result[j] += 100*((x[j,i+1]-x[j,i]**2)**2+(x[j,i]-1)**2)
        return result
    else:
        assert len(x)>=2, "At least two inputs per element expected"
        d = x.shape[0]
        result = 0
        for i in range(d-1):
            result += 100*((x[i+1]-x[i]**2)**2+(x[i]-1)**2)
        return result