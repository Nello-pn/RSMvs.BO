import numpy as np
from sklearn.preprocessing import MinMaxScaler
from optimization_problems import bowl_shaped, many_local_minima, other, plate_shaped, steep_ridges, valley_shaped


def evaluate_function(function: str, x, a = 20, b1 = 0.2, c = 2*np.pi, b2 = [8,18,44,114], m = 10):
    """This function evaluates a desired objective function at location(s) x.

    Args:
        function: The objective function to be evaluated. Has to be one of the following:
            'sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'powell', 'zakharov', 'power_sum', 'easom',
            'michalewicz', 'dixon_price', 'rosenbrock'.
        x: The location(s) (x-values) at which the objective function should be evaluated.
        a, b1, c: Parameters for the ackley function. For more details see optimization_problems.many_local_minima.ackley()
        b2: Parameter for the power_sum function. For more details see optimization_problems.plate_shaped.power_sum()
        m: Parameters for the michalewicz function. For more details see optimization_problems.steep_ridges.michalewicz()

    Returns: Objective function value y at location(s) x.
    
    """
    
    assert function in ['sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'powell', 'zakharov',
                        'power_sum', 'easom', 'michalewicz', 'dixon_price', 'rosenbrock']
    if function == 'sphere':
        y = bowl_shaped.sphere(x)
    elif function == 'trid':
        y = bowl_shaped.trid(x)
    elif function == 'ackley':
        y = many_local_minima.ackley(x, a, b1, c)
    elif function == 'griewank':
        y = many_local_minima.griewank(x)
    elif function == 'styblinski_tang':
        y = other.styblinski_tang(x)
    elif function == 'powell':
        y = other.powell(x)
    elif function == 'zakharov':
        y = plate_shaped.zakharov(x)
    elif function == 'power_sum':
        y = plate_shaped.power_sum(x, b2)
    elif function == 'easom':
        y = steep_ridges.easom(x)
    elif function == 'michalewicz':
        y = steep_ridges.michalewicz(x, m)
    elif function == 'dixon_price':
        y = valley_shaped.dixon_price(x)
    elif function == 'rosenbrock':
        y = valley_shaped.rosenbrock(x)
    return y

def rsm_observe(exp_design: np.ndarray, center: np.ndarray, scaler: MinMaxScaler, function: str):
    X = exp_design+center
    if scaler != None:
        Y = evaluate_function(function, scaler.inverse_transform(X))
    else:
        Y = evaluate_function(function, X)
    return X, Y

def true_optimum(function: str, dim: int):
    assert function in ['sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'powell', 'zakharov',
                        'power_sum', 'easom', 'michalewicz', 'dixon_price', 'rosenbrock']
    if function == 'sphere':
        x = np.zeros(dim)
        y = 0
        return x, y
    elif function == 'trid':
        x = np.empty(dim)
        for i in range(dim):
            x[i] = (i+1)*(dim+1-(i+1))
        y = -dim*(dim+4)*(dim-1)/6
        return x, y
    elif function == 'ackley':
        x = np.zeros(dim)
        y = 0
        return x, y
    elif function == 'griewank':
        x = np.zeros(dim)
        y = 0
        return x, y
    elif function == 'styblinski_tang':
        x = np.empty(dim)
        x.fill(-2.903534)
        y = -39.16599*dim
        return x, y
    elif function == 'powell':
        x = np.zeros(dim)
        y = 0
        return x, y
    elif function == 'zakharov':
        x = np.zeros(dim)
        y = 0
        return x, y
    elif function == 'power_sum':
        x = np.zeros(dim)
        y = 0
        return x, y
    elif function == 'easom':
        x = np.empty(dim)
        x.fill(np.pi)
        y = -1
        return x, y
    elif function == 'michalewicz':
        if dim == 2:
            x = np.array([2.2, 1.57])
            y = -1.8013
            return x, y
        elif dim == 5:
            x = None
            return x, -4.687658
        elif dim == 10:
            x = None
            return x, -9.66015
    elif function == 'dixon_price':
        x = np.empty(dim)
        for i in range(dim):
            x[i] = 2**(-(2**(i+1)-2)/2**(i+1))
        y = 0
        return x, y
    elif function == 'rosenbrock':
        x = np.empty(dim)
        x.fill(1)
        y = 0
        return x, y