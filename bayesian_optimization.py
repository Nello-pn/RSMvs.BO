import numpy as np
import pandas as pd
import logging
import time
import signal
from emukit.core.initial_designs import RandomDesign
from GPy.models import GPRegression
from GPy.models.gp_regression import kern
from emukit.model_wrappers import GPyModelWrapper
from utility_modules.acquisition_function import acquisition_func
from emukit.core.optimization import GradientAcquisitionOptimizer
from evaluate_function import evaluate_function, true_optimum
from utility_modules.parameter_space import param_space
from utility_modules.multistart_optimization import multistart_minimize


def handler(signum, frame):
    logging.error("Timer ran out")
    raise Exception("Timer ran out")

def bayes_opt_loop(function: str, 
                   dim: int,
                   matern: bool=True,
                   acquisition: str = 'ei',
                   num_rand_points: int = 5,
                   # batch_size: int = 1,   # not implemented
                   use_scaler: bool = False,
                   max_iterations: int = 30,
                   a = 20, b1 = 0.2, c = 2*np.pi, b2 = [8,18,44,114], m = 10):
    """This function runs a bayesian optimzation loop and directly outputs the final result.As a surrogate model,
    a Gaussian Process with a RBF kernel is used, unless matern=True, which triggers a Matern32 kernel to be used.

    Args:
        function: The objective function that is desred to be optimized. Has to be one of the following:
            'sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'powell', 'zakharov', 'power_sum', 'easom',
            'michalewicz', 'dixon_price', 'rosenbrock'.
        dim: The number of dimensions of the function. This has limited options for some functions:
            easom: dim = 2
            trid, dixon_price, rosenbrock: d >= 2
            powell : dim a multiple of 4
        acquisition: The acquisition function desired to be used. Options: 'ei', 'mves', 'nlcb'.
            Default: 'ei' -> Expected improvement.
        batch_size: How many points to evaluate in one iteration of the optimzation loop. 
        use_scaler: Boolean expression, if the parameter space should be scaled to (0, 1).
        max_iterations: a number of iterations to run.
        a, b1, c: Parameters for the ackley function. For more details see optimization_problems.many_local_minima.ackley()
        b2: Parameter for the power_sum function. For more details see optimization_problems.plate_shaped.power_sum()
        m: Parameters for the michalewicz function. For more details see optimization_problems.steep_ridges.michalewicz()

    Returns: 
        model_x_min:
            The location at which the Gaussian Process model has its minimum
        model_y_min:
            The value of the Gaussian Process minimum
        observed_x_min:
            The location of the smallest objective function value observed during the process
        observed_y_min:
            The smallest objective function value observed during the process
        evaluations:
            The number of times that the objective function was observed/evaluated

    """

    # store true optimum
    x_true, y_true = true_optimum(function, dim)

    # specify column names for final df 
    columns = ['iteration', 'type', 'x', 'y', 'x_opt', 'y_opt', 'model_opt_x', 'x_distance', 'y_deviation']
    result_df = pd.DataFrame(columns=columns)

    # track function evaluations
    evaluations = 0

    # scale the space
    if use_scaler:
        space, scaler = param_space(function, dim, use_scaler)
    else:
        space = param_space(function, dim, use_scaler)

    # sample random data
    design = RandomDesign(space) # Collect random points
    X = design.get_samples(num_rand_points)
    if use_scaler:
            X = scaler.inverse_transform(X)
    Y = evaluate_function(function, X, a, b1, c, b2, m)             #EVALUATION HERE
    evaluations += num_rand_points

    # append to dataframe
    # handle exception if optimum x is not known (michalewicz function dim = 5, 10)
    x_distance = np.empty(num_rand_points)
    for i in range(num_rand_points):
        try: x_distance[i] = np.linalg.norm(X[i]-x_true)
        except: x_distance[i] = None
    start_df = pd.concat([pd.DataFrame([[i+1, 'start', X[i], Y[i], x_true, y_true, None, x_distance[i], Y[i]-y_true]], columns=columns) for i in range(num_rand_points)], ignore_index=True)
    result_df = pd.concat([result_df, start_df], ignore_index=True)

    # build surrogate model
    Y = np.expand_dims(Y, 1)
    if use_scaler:
            X = scaler.transform(X)
    if matern:
        kernel = kern.Matern32(X.shape[1])
        model_gpy = GPRegression(X,Y, kernel=kernel) # Train and wrap the model in Emukit
    else:
        model_gpy = GPRegression(X,Y)
    model = GPyModelWrapper(model_gpy)
    model.model.optimize_restarts(10, robust=True, verbose=False)
    logging.info('Model initialized and optimized.')

    # activate chosen acquistion function
    acquisition = acquisition_func(model, acquisition, space)
    optimizer = GradientAcquisitionOptimizer(space)
    logging.info('Acquisition function initialized.')

    for i in range(max_iterations):
        logging.info('GPyModelWrapper hyperparameters optimized.')
        #update acquisition function
        try:
            acquisition.update_parameters()
            logging.info('Acquisition function updated.')
            type = 'iteration'
            acq_fail = False
        except:
            type = 'iteration_random'
            acq_fail = True
            logging.exception('Updating acquisition function failed on %sth iteration, sampling random point instead', i+1)
        
        if acq_fail:
            x_new = design.get_samples(1)
        else:
            # optimize acuisition function
            x_new, _ = optimizer.optimize(acquisition)
            logging.info('Acquisition successfully optimized, next point for evaluation found.')
        # reverse scaling for function evaluation
        if use_scaler:
            x_new = scaler.inverse_transform(x_new)
        # evaluate new point on the chosen function
        y_new = evaluate_function(function, x_new, a, b1, c, b2, m)     #EVALUATION HERE   
        evaluations += 1       
        # apply scaling again for use in model
        if use_scaler:
            x_new = scaler.transform(x_new)

        # append observation to dataframe
        # handle exception if optimum x is not known (michalewicz function dim = 5, 10)
        try: x_distance = np.linalg.norm(x_new-x_true)
        except: x_distance = None
        model_x_min = multistart_minimize(model, dim, space.get_bounds(), 15)
        model_x_min = np.atleast_2d(model_x_min)
        if use_scaler:
            model_x_min = scaler.inverse_transform(model_x_min)
        new_row = pd.DataFrame([[i+num_rand_points+1, type, x_new[0], y_new, x_true, y_true, model_x_min[0], x_distance, y_new-y_true]], columns=columns)
        result_df = pd.concat([result_df, new_row], ignore_index=True)

        # append new observations to exisitng ones
        X = np.append(model.X, x_new, axis=0)
        Y = np.append(model.Y, np.expand_dims(y_new, 1), axis=0)

        # update model
        model.set_data(X, Y)
        
        signal.signal(signal.SIGALRM, handler)
        signal.alarm(10)
        # try:
        #     logging.info('GPRegression model optimization trying with parallel restarts')
        #     model.model.optimize_restarts(5, parallel = True, verbose=False)
        #     logging.info('GPRegression model optimized')
        # except:
        try:
            signal.alarm(10)
            # logging.warning('GPregression model optimization with parallel restarts failed, trying robust')
            logging.info('Trying robust GPRegression model optimization')
            model.model.optimize_restarts(5, parallel = False, verbose = False, robust=True)
            logging.info('GPRegression model optimized')
        except:
            logging.warning('GPRegression model optimization failed')
        signal.alarm(0)       

    
    # Minimze the model for final result
    model_x_min = multistart_minimize(model, dim, space.get_bounds(), 15)
    model_x_min = np.atleast_2d(model_x_min)
    if use_scaler:
       model_x_min = scaler.inverse_transform(model_x_min)
    model_y_min = evaluate_function(function, model_x_min)
    logging.info('Final result obtained')
    evaluations += 1

    # append final result to result_df
    try: x_distance = np.linalg.norm(model_x_min-x_true)
    except: x_distance = None
    new_row = pd.DataFrame([[max_iterations+num_rand_points+1, 'final_model', model_x_min[0], model_y_min, x_true, y_true, model_x_min[0], x_distance, model_y_min-y_true]], columns=columns)
    result_df = pd.concat([result_df, new_row], ignore_index=True)
    result_df['duplicate'] = result_df.duplicated(subset=['x_distance'])

    return result_df, evaluations