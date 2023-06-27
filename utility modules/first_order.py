import numpy as np
import pandas as pd
import pyDOE2 as doe
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from evaluate_function import *


def first_order_model(function, dim, factor_frac, center, scaler: MinMaxScaler=None):
    """ This method fits a linear regression model of a given function around the point 'center'.
    It uses a 2^k factorial design, where k is the number of factors/dimensions.
    The linear regression model is fitted to minimize the residual sum of squares (least squares method).
    
    Args:
        function: The objective function: Has to be one of the following:
            'sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'powell', 'zakharov', 'power_sum', 'easom',
            'michalewicz', 'dixon_price', 'rosenbrock'.
        dim: The number of dimensions of the function. This has limited options for some functions:
            easom: dim = 2
            trid, dixon_price, rosenbrock: d >= 2
            powell: dim a multiple of 4
        factor_frac:
            The size of the +/- 1 factors (as fraction of the space)
        center:
            The starting point. This is the center from the factorial design, for which allthe factors would have value 0.
        
        

    """
    # first-order (2^k factorial) design
    first_ord_design = doe.ff2n(dim)*factor_frac

    # make observations
    X, Y = rsm_observe(first_ord_design, center, scaler, function)


    # fit linear regression model
    lr = LinearRegression()
    lr.fit(X, Y)
    return lr, X, Y

def steepest_descent(function, lr: LinearRegression, center, use_scaler: bool, scaler: MinMaxScaler, step_frac, evaluations:int):
    """This function uses steepest descent to improve the response of a given function, starting from a given point (center).

    Args:
        function: The objective function: Has to be one of the following:
            'sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'powell', 'zakharov', 'power_sum', 'easom',
            'michalewicz', 'dixon_price', 'rosenbrock'.
        lr: the 1st-oder Linear Regression model that was fitted at the center point
        center:
            The starting point. This is the center from the factorial design, for which allthe factors would have value 0.
        use_scaler:
            A boolean expression denoting if a MinMaxScaler has been used to scale the space.
        scaler: 
            The appropriate MinMaxScaler that was used to scale the pace
        factor_frac:
            The size of the +/- 1 factors (as fraction of the space)
        step_frac:
            The step size used when following path of steepest descent (as fraction of the space)

    Returns:
        np.NdArray: 
            - The final point, at which the lowest response along the path of steepest descent was observed.
            - The value observed at the final point.
    """

    # store true optimum
    x_true, y_true = true_optimum(function, center.shape[1])

    # specify column names for final df 
    columns = ['evaluation', 'type', 'x', 'y', 'x_opt', 'y_opt', 'x_distance', 'y_deviation']
    result_df = pd.DataFrame(columns=columns)

    
    # Improve by steepest descent
    # get coefficients
    coefficients = lr.coef_
    all_zeros = True
    for i in range(coefficients.size):
        if coefficients[i] != 0:
            all_zeros = False
            break
    if all_zeros:
        message = 'No slope detected. Steepest descent cannot be applied.'
        new_row = pd.DataFrame([[evaluations, message]], columns=['evaluation', 'type'])
        result_df = pd.concat([result_df, new_row], ignore_index=True)
        return center, result_df, evaluations

    # calculate ratios for steps (when x1 increases by 1, how far do the other variables increase/decrease)
    ratios = np.abs(coefficients[1:]/coefficients[0])*np.sign(coefficients[1:])
    ratios = np.insert(ratios, 0, 1*np.sign(coefficients[0]))
    # for minimization, all ratios have to be reversed in their sign
    ratios = -ratios

    # get current function value
    if use_scaler:
        center = scaler.inverse_transform(center)
    current_best = evaluate_function(function, center)
    # track evaluation
    evaluations += 1
    # handle exception if optimum x is not known (michalewicz function dim = 5, 10)
    try: x_distance = np.linalg.norm(center-x_true)
    except: x_distance = None
    new_row = pd.DataFrame([[evaluations, 'descent_start', center[0], float(current_best), x_true, y_true, x_distance, float(current_best-y_true)]], columns=columns)
    result_df = pd.concat([result_df, new_row], ignore_index=True)
    if use_scaler:
        center = scaler.transform(center)
    # follow path until no more improvement
    iterations = 0
    condition = True
    result = center
    while condition and iterations<(1/step_frac):  
        # evaluate the function, store in current_y
        new_center = result + ratios*step_frac
        temp_x = new_center
        if use_scaler:
            new_center = scaler.inverse_transform(new_center)
            temp_x = new_center
        current_y = evaluate_function(function, new_center)
        iterations += 1
        if use_scaler:
            new_center = scaler.transform(new_center)
        # handle exception if optimum x is not known (michalewicz function dim = 5, 10)
        try: x_distance = np.linalg.norm(temp_x-x_true)
        except: x_distance = None
        if current_y <= current_best:    # if function value improves, update variables
            current_best = current_y
            result=new_center
            new_row = pd.DataFrame([[evaluations+iterations, 'descent_step', temp_x[0], float(current_y), x_true, y_true, x_distance, float(current_y-y_true)]], columns=columns)
        else:
            new_row = pd.DataFrame([[evaluations+iterations, 'descent_termination', temp_x[0], float(current_y), x_true, y_true, x_distance, float(current_y-y_true)]], columns=columns)
            condition = False
        result_df = pd.concat([result_df, new_row], ignore_index=True)
    evaluations += iterations
    return result, result_df, evaluations

# curvature test function, not used in final method
def curvature_test(function,
                   dim,
                   center,
                   factor_frac,
                   use_scaler: bool,
                   scaler: MinMaxScaler,
                   threshold = 0.1):
    # 2^k factorial design
    first_ord_design = doe.ff2n(dim)*factor_frac
    # make observations
    X, Y = rsm_observe(first_ord_design, center, scaler, function)
    if use_scaler:
        center_y = evaluate_function(function, scaler.inverse_transform(center))
    else:
        center_y = evaluate_function(function, center)
    # compare factorial average with center to quantify curvature effect
    error = np.round(np.average(Y)-center_y, 5)
    if np.abs(error) > threshold: 
        print("Error of", error[0], "observed. Model is not a good fit. Switch to second order model.")
        return True, error
    else:
        return False, error