import numpy as np
from numbers import Number

def ackley(x, a = 20, b = 0.2, c = 2*np.pi):
    """Ackley function from https://www.sfu.ca/~ssurjano/ackley.html
    
    The Ackley function is widely used for testing optimization algorithms. In its two-dimensional form
    it is characterized by a nearly flat outer region, and a large hole at the centre.
    The function poses a risk for optimization algorithms, particularly hillclimbing algorithms, 
    to be trapped in one of its many local minima. The function is defined as:

    .. math:: -a \exp\left ( -b\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_{i}^2} \right)-\exp\left ( \frac{1}{d}\sum_{i=1}^{d} \cos\left ( cx_{i} \right ) \right )+a+\exp\left ( 1 \right )

    Recommended variable values are: a = 20, b = 0.2 and c = 2π. 

    The function is usually evaluated on the hypercube x_i \in [-32.768, 32.768], for all i=1,...,d

    The global minimum is at x*=(0,...,0)

    Args:
        x: NumPy array of shape (N,d), where N is the number of records and d is the number of factors.
        a: integer/float parameter in the function. Recommended a=20
        b: integer/float parameter in the function. Recommended b=0.2
        c: integer/float parameter in the function. Recommended c=2pi (use numpy.pi)

    Returns:
        np.array/float: NumPy array of shape (N,) where for each record the sphere function was calculated or float if N=1.
    """
    assert isinstance(a, int) or isinstance(a, float), "int or float like inputs expected for paramters a, b, and c"
    assert isinstance(b, int) or isinstance(b, float), "int or float like inputs expected for paramters a, b, and c"
    assert isinstance(c, int) or isinstance(b, float), "int or float like inputs expected for paramters a, b, and c"
    
    if isinstance(x, list) or isinstance(x, tuple):
        x = np.array(x)
    elif isinstance(x, Number):
        print(type(x))
        return -a * np.exp(-b * np.sqrt((x**2))) - np.exp(np.cos(c*x)) + a + np.e
    
    if len(x.shape) > 1:
        d = x.shape[1]
        return -a * np.exp(-b * np.sqrt(1/d * np.sum(x**2, axis=1))) - np.exp(1/d*np.sum(np.cos(c*x), axis=1)) + a + np.e
        
    else:
        d = x.shape[0]
        return -a * np.exp(-b * np.sqrt(1/d * np.sum(x**2))) - np.exp(1/d*np.sum(np.cos(c*x))) + a + np.e
        
    
def griewank(x):
    """Griewank function from https://www.sfu.ca/~ssurjano/griewank.html
    
    The Griewank function has many widespread local minima, which are regularly distributed.
    In 2D, and when zoomed out, the function plot reminds of a bowl shaped sphere function, with its surface
    consisting of many local minima.

    .. math:: \sum_{i=1}^{d} \frac{x_{i}^2}{4000}-\prod_{i=1}^{d} \cos\left ( \frac{x_{i}}{\sqrt{i}} \right )+1

    The function is usually evaluated on the hypercube x_i \in [-600, 600], for all i = 1,..., d. 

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
        return (x**2)/4000 - np.cos(x) + 1
    
    if len(x.shape) > 1:
        n = x.shape[0]
        d = x.shape[1]
        sum_term = np.sum(x**2, axis=1)/4000
        product_terms = np.zeros(n)
        for j in range(n):
            product_terms[j] = 1
            for i in range(d):
                product_terms[j] *= np.cos(x[j,i]/np.sqrt(i+1))
        result = sum_term - product_terms + 1
        return result
    else:
        d = x.shape[0]
        sum_term = np.sum(x**2)/4000
        product_term = 1
        for i in range(d):
            product_term *= np.cos(x[i]/np.sqrt(i+1))
        result = sum_term - product_term + 1
        return result