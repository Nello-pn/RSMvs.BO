import numpy as np
from numbers import Number

def sphere(x):
    """Sphere function from https://www.sfu.ca/~ssurjano/spheref.html
    
    The Sphere function has d (number of dimensions) local minima except for the global one. It is continuous, convex and unimodal. The function is defined as:
    
    .. math:: \sum_{i=1}^{d} x_{i}^{2}

    The function is usually evaluated on the hypercube x_{i} \in [-5.12, 5.12] for all i=1,...,d

    The global minimum is at x*=(0,...0)

    Args:
        x: NumPy array of shape (N,d), where N is the number of records and d is the number of factors.

    Returns:
        np.array/float: NumPy array of shape (N,) where for each record the sphere function was calculated or float if N=1.
    """
    if isinstance(x, list) or isinstance(x, tuple):
        x = np.array(x)
    elif isinstance(x, Number):
        print(type(x))
        return x**2
    
    if len(x.shape) > 1:
        return np.sum(x**2, axis=1)
    else:
        return np.sum(x**2)


def trid(x):
    """Trid function from https://www.sfu.ca/~ssurjano/trid.html
    
    The Trid function has no local minimum except the global one. It has d dimensions, with d>=2.
    The function is defined as:

    .. math:: \sum_{i=1}^{d}\left ( x_{i}-1 \right )^2-\sum_{i=2}^{d} x_{i}x_{i-1}

    The function is usually evaluated on the hypercube x_{i} \in [-d^2, d^2]

    The global minimum is at x_{i} = i(d+1-i) for all i=1,2,...,d

    Args:
        x: NumPy array of shape (N,d), where N is the number of records and d is the number of factors.

    Returns:
        np.array/float: NumPy array of shape (N,) where for each record the sphere function was calculated or float if N=1.
    """
    if isinstance(x, list) or isinstance(x, tuple):
        x = np.array(x)
    assert isinstance(x, np.ndarray), "list or array like input with at least 2 values expected"



    if len(x.shape) > 1:
        assert x.shape[1]>1, "Two inputs per element expected"
        n = x.shape[0]      #number of elements
        dim = x.shape[1]    #input dimensions of elements
        second_sums = np.zeros(n)             #array for storing the second sums of each element
        for j in range(n):                      #iterate through elements, to find out their second sums
            for i in range(1, dim):             #iterate through inputs
                second_sums[j] += x[j, i]*x[j, i-1]
        return np.sum((x-1)**2, axis=1)-second_sums
    else:
        assert len(x)>=2, "Two inputs per element expected"
        second_sum=0
        for i in range(1, len(x)):              #iterate through objects of x starting from 2nd element
            second_sum += x[i]*x[i-1]           #multiply each element with its predecessor
        return np.sum((x-1)**2)-second_sum