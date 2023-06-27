import numpy as np
import pyDOE2 as doe
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from utility_modules.parameter_space import param_space
from evaluate_function import evaluate_function, rsm_observe
from utility_modules.first_order import *
from utility_modules.multistart_optimization import multistart_minimize

# here comes the final rsm function
def rsm_opt(function: str, 
            dim: int,
            factor_frac: float,    # good values heavily depend on the objective function!
            step_frac: float,
            use_scaler: bool = True,
            design: str = 'ccd',
            a = 20, b1 = 0.2, c = 2*np.pi, b2 = [8,18,44,114], m = 10):
    """
    
    Args:
        function: The objective function that is desred to be optimized. Has to be one of the following:
            'sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'powell', 'zakharov', 'power_sum', 'easom',
            'michalewicz', 'dixon_price', 'rosenbrock'.
        dim: The number of dimensions of the function. This has limited options for some functions:
            easom: dim = 2
            trid, dixon_price, rosenbrock: d >= 2
            powell : dim a multiple of 4
            power_sum: has parameter b2 whose default is in dim=4.
                If another dimension is wished, specify this parameter accordingly.
        factor_frac: The size of the +/- 1 factors (as fraction of the space)
        step_frac: The step size used when following path of steepest descent (as fraction of the space)
        design: The experimental design that should be used forfitting the 2nd-oder design.
            Allowed values: 'ccd' for central composite design (default), 'bbd' for Box-Behnken design.
        use_scaler: Boolean expression, if the parameter space should be scaled to (0, 1).
        a, b1, c: Parameters for the ackley function. For more details see optimization_problems.many_local_minima.ackley()
        b2: Parameter for the power_sum function. For more details see optimization_problems.plate_shaped.power_sum()
        m: Parameters for the michalewicz function. For more details see optimization_problems.steep_ridges.michalewicz()


    Returns:

    """


    assert design in ['ccd', 'bbd'], "'design' can only be 'ccd' or 'bbd'"

    # store true optimum
    x_true, y_true = true_optimum(function, dim)

    # specify column names for final df
    columns = ['evaluation', 'type', 'x', 'y', 'x_opt', 'y_opt', 'x_distance', 'y_deviation']
    result_df = pd.DataFrame(columns=columns)

    # track evaluation count
    evaluations = 0
    # parameter space
    if use_scaler:
        space, scaler = param_space(function, dim, use_scaler)
    else:
        space = param_space(function, dim, use_scaler)
        scaler = None
        data_range = space.get_bounds()[0][1]-space.get_bounds()[0][0]
        step_frac = data_range*step_frac
        factor_frac = data_range*factor_frac
    
    # center point
    center = space.sample_uniform(1)

    # first order loop
    # steepest descent, 2 times
    for j in range(2):
        # first order design
        lr, X, Y = first_order_model(function, dim, factor_frac, center, scaler)
        evaluations += 2**dim
        # append observations to result_df
        if scaler != None:
            X_temp = scaler.inverse_transform(X)   
        else: X_temp = X
        ## handle exception if optimum x is not known (michalewicz function dim = 5, 10)
        x_distance = np.empty(X_temp.shape[0])
        for i in range(X_temp.shape[0]):
            try: x_distance[i] = np.linalg.norm(X_temp[i]-x_true)
            except: x_distance[i] = None
        if j == 0:
            temp_df = pd.concat([pd.DataFrame([[i+1, '1st_ord_design', X_temp[i], Y[i], x_true, y_true, x_distance[i], Y[i]-y_true]], columns=columns) for i in range(X_temp.shape[0])], ignore_index=True)
        else: temp_df = pd.concat([pd.DataFrame([[i+1+result_df.iloc[-1, 0], '1st_ord_design', X_temp[i], Y[i], x_true, y_true, x_distance[i], Y[i]-y_true]], columns=columns) for i in range(X_temp.shape[0])], ignore_index=True)
        result_df = pd.concat([result_df, temp_df], ignore_index=True)
        # steepest descent
        if j == 1:                  # half the step size in the second run
            step_frac = step_frac/2
        center, descent_df, descent_iterations = steepest_descent(function, lr, center, use_scaler, scaler, step_frac, evaluations)
        evaluations = descent_iterations
        if descent_df['type'][0] in ['No slope detected. Steepest descent cannot be applied.']:
            center = space.sample_uniform(1)    # new random center point, if descent was not possible
        result_df = pd.concat([result_df, descent_df])

    # second order model
    # create design
    # there is no variability in the functions, so we only need 1 center point
    if design == "ccd":
        second_ord_design = doe.ccdesign(dim, center = (0,1), alpha='rotatable')  # TODO face parameters
    elif design == "bbd":
        second_ord_design = doe.bbdesign(dim, 1)   # number of variables (dim) at least 3
    second_ord_design = second_ord_design*factor_frac

    # observations
    X, Y = rsm_observe(second_ord_design, center, scaler, function)
    if design in ['ccd']:
        evaluations += 2**dim+2*dim    # center was already observed in descent
    elif design in ['bbd']:
        evaluations += second_ord_design.shape[0]-1     # center was already observed in descent
    # Append observations to result_df
    if scaler != None:
        X_temp = scaler.inverse_transform(X)
    else: X_temp = X
    # handle exception if optimum x is not known (michalewicz function dim = 5, 10)
    x_distance = np.empty(X_temp.shape[0])
    for i in range(X_temp.shape[0]):
        try: x_distance[i] = np.linalg.norm(X_temp[i]-x_true)
        except: x_distance[i] = None
    temp_df = pd.concat([pd.DataFrame([[i+1+result_df.iloc[-1, 0], '2nd_ord_design', X_temp[i], Y[i], x_true, y_true, x_distance[i], Y[i]-y_true]], columns=columns) for i in range(X_temp.shape[0])], ignore_index=True)
    result_df = pd.concat([result_df, temp_df], ignore_index=True)
    # result_df = result_df.drop_duplicates(subset=['x'])

    # pipeline model (with polynomial features, linear regression)
    poly_model = Pipeline([('poly', PolynomialFeatures(degree=2)),
                           ('lr', LinearRegression())])
    poly_model = poly_model.fit(X, Y)

    # Minimzethe model for final result
    model_x_min = multistart_minimize(poly_model, dim, space.get_bounds(), 15)
    model_x_min = np.atleast_2d(model_x_min)
    if use_scaler:
       model_x_min = scaler.inverse_transform(model_x_min)
    model_y_min = evaluate_function(function, model_x_min)

    # append final result to result_df
    # handle exception if optimum x is not known (michalewicz function dim = 5, 10)
    try: x_distance = np.linalg.norm(model_x_min-x_true)
    except: x_distance = None
    new_row = pd.DataFrame([[1+result_df.iloc[-1, 0], 'final_model', model_x_min[0], model_y_min, x_true, y_true, x_distance, model_y_min-y_true]], columns=columns)
    result_df = pd.concat([result_df, new_row], ignore_index=True)
    result_df['duplicate'] = result_df.duplicated(subset=['x_distance'])    # wanted to include y,but it doesn't work

    return result_df, evaluations