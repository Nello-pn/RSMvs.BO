import numpy as np
from numbers import Number

def styblinski_tang(x):
    """Styblinski-Tang function from https://www.sfu.ca/~ssurjano/stybtang.html
    
    The Styblinski-Tang function is continuous, not convex, defined on d-dimensional space, and multimodal.
    The function is defined as:

    ..math:: \frac{1}{2} \sum_{i=1}^{d} \left ( x_{i}^4-16x_{i}^2+5x_{i} \right )

    The function can be defined on any input domain but is usually evaluated on x_{i} \in [-5, 5] for all i=1,...,d.
    
    The global minimum is at x*=(-2.903534,...,-2.903534)

    Args:
        x: NumPy array of shape (N,d), where N is the number of records and d is the number of factors.

    Returns:
        np.array/float: NumPy array of shape (N,) where for each record the sphere function was calculated or float if N=1.
    """
    if isinstance(x, list) or isinstance(x, tuple):
        x = np.array(x)
    elif isinstance(x, Number):
        print(type(x))
        return 1/2*(x**4-16*x**2+5*x)
    
    if len(x.shape) > 1:
        return 1/2 * np.sum(x**4-16*x**2+5*x, axis=1)
    else:
        return 1/2 * np.sum(x**4-16*x**2+5*x)
    
def powell(x):
    """Powell function from https://www.sfu.ca/~ssurjano/powell.html
    
    Powell function. This implementation allows inputs in dimensions 4, 8, 12,...
    The function is defined as:
    
    .. math:: \sum_{i=1}^{d/4} \left [ \left ( x_{4i-3}+10x_{4i-2} \right )^2+5\left ( x_[4i-1]-x_{4i} \right )^2+\left ( x_{4i-2}-2x_{4i-1} \right )^4+10\left ( x_{4i-3}-x_{4i} \right )^4 \right ]
    
    The function is usually evaluated on the hypercube x_i \in [-4, 5], for all i = 1, …, d. 

    The global miminum is at x*=(0,..,0)

    Args:
        x: NumPy array of shape (N,d), where N is the number of records and d is the number of factors.

    Returns:
        np.array/float: NumPy array of shape (N,) where for each record the sphere function was calculated or float if N=1.
    """
    if isinstance(x, list) or isinstance(x, tuple):
        x = np.array(x)
    assert isinstance(x, np.ndarray), "list like input with at least 4 values expected"
    
    if len(x.shape) > 1:
        assert x.shape[1]>3, "Four inputs per element expected"
        n = x.shape[0]
        d = x.shape[1]/4
        result = np.zeros(n)
        for j in range(n):
            i = 1
            while i <= d:
                k = 4*i-1
                result[j] += ((x[j,k-3]+10*x[j,k-2])**2+5*(x[j,k-1]-x[j,k])**2+(x[j,k-2]-2*x[j,k-1])**4+10*(x[j,k-3]-x[j,k])**4)
                i += 1
        return result
    else:
        assert len(x)>=4, "Four inputs per element expected"
        d = x.shape[0]/4
        result = 0
        i = 1
        while i <= d:
            k = 4*i-1
            result += ((x[k-3]+10*x[k-2])**2+5*(x[k-1]-x[k])**2+(x[k-2]-2*x[k-1])**4+10*(x[k-3]-x[k])**4)
            i += 1
        return result
