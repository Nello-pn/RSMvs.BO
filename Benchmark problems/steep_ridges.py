import numpy as np
from numbers import Number

def michalewicz (x, m = 10):
    """Michalewicz  function from https://www.sfu.ca/~ssurjano/michal.html
    
    The Michalewicz function has d! (d=number of dimensions) local minima and is multimodal.
    The parameter m defines the steepness of the valleys and ridges; a larger m leads to a more difficult search.
    The recommended value for m is 10. The function is defined as follows:

    .. math:: -\sum_{i=1}^{d} \sin \left ( x_{i} \right ) \sin^{2m}\left ( \frac{ix_{i}^2}{\pi} \right )

    The function is usually evaluated on the hypercube x_{i} \in [0,π], for all i=1,...,d.

    Args:
        x: NumPy array of shape (N,d), where N is the number of records and d is the number of factors.
        m: integer/float parameter in the function. Recommended m=10

    Returns:
        np.array/float: NumPy array of shape (N,) where for each record the sphere function was calculated or float if N=1.
    """
    if isinstance(x, list) or isinstance(x, tuple):
        x = np.array(x)
    elif isinstance(x, Number):
        print(type(x))
        return -1 * (np.sin(x)*np.sin((x**2)/np.pi)**(2*m))
    
    if len(x.shape) > 1:
        n = x.shape[0]
        d = x.shape[1]
        sum_terms = np.zeros(n)
        for j in range(n):
            for i in range(d):
                sum_terms[j] += np.sin(x[j, i])*np.sin(((i+1)*x[j, i]**2)/np.pi)**(2*m)
        return -1 * sum_terms
    else:
        d= x.shape[0]
        sum_term = 0
        for i in range(d):
            sum_term += np.sin(x[i])*np.sin(((i+1)*x[i]**2)/np.pi)**(2*m)
        return -1 * sum_term
    
def easom(x):
    """Easom function from https://www.sfu.ca/~ssurjano/easom.html
    
    The Easom function is 2-dimensional and has several local minima. It is unimodal, and the global minimum has a
    small area relative to the search space. The function is defined as:

    .. math:: -\cos\left ( x_1 \right )\cos\left ( x_2 \right )\exp\left ( -\left ( x_1-\pi \right )^2-\left ( x_2-\pi \right )^2 \right )

    The function is usually evaluated on the square x_{i} \in [-100,100], for all i=1,2.

    The global minimum is at x*=(π,π)

    Args:
        x: NumPy array of shape (N,d), where N is the number of records and d is the number of factors.

    Returns:
        np.array/float: NumPy array of shape (N,) where for each record the sphere function was calculated or float if N=1.
    """
    if isinstance(x, list) or isinstance(x, tuple):
        x = np.array(x)
    else:
        assert isinstance(x, np.ndarray), "list, tuple, or array like input expected"
    
    if len(x.shape) > 1:
        assert x.shape[1] == 2, "2 inputs per element expected (2-dimensional), got {}".format(x.shape[1])
        n = x.shape[0]
        results = np.zeros(n)
        for j in range(n):
            results[j] = -(np.cos(x[j,0])*np.cos(x[j,1]))*np.exp(-(x[j,0]-np.pi)**2-(x[j,1]-np.pi)**2)
        return results
    else:
        assert x.shape[0] == 2, "2 inputs per element expected (2-dimensional), got {}".format(x.shape[0])
        return -(np.cos(x[0])*np.cos(x[1]))*np.exp(-(x[0]-np.pi)**2-(x[1]-np.pi)**2)