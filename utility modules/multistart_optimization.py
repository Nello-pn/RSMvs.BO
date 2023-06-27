import numpy as np
from scipy.optimize import minimize

# Multistart minimization
def multistart_minimize(model, dim, bounds, n_restarts):
    def optimization_function(x, model):
        x = np.atleast_2d(x)
        return model.predict(x)[0]

    x_inits = np.random.rand(n_restarts, dim)
    x_values = []
    y_values = []

    for x_init in x_inits:
        res = minimize(optimization_function, x_init, bounds = bounds, args=(model))
        x_values.append(res.x)
        y_values.append(res.fun)
    return x_values[np.argmin(np.array(y_values))]