import numpy as np
import pandas as pd
import csv
from rsm_optimize import rsm_opt

# random seed
np.random.seed(100)

# How many test runs?
runs = 100     

# main parameters
dimensions = [2, 4, 5, 7, 10]

# rsm parameters
designs = ['ccd', 'bbd']
factor_fractions = [0.01, 0.02, 0.03, 0.05]
step_fractions = [0.01, 0.02, 0.03, 0.05]

# testing loop.
for dim in dimensions:
    # depending on the problem complexity (number of dimensions) the number of iterations for BO are altered
    # Some functions only work with specific dimensions
    # Michalewicz works is defined on every dimension, but real optimum is only known for dim = 2, 5, or 10
    if dim == 2:
        functions = ['sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'zakharov', 'easom',
                     'michalewicz', 'dixon_price', 'rosenbrock']   
        designs = ['ccd']   # bbd requires dim >= 3
    elif dim == 4:
        functions = ['sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'powell', 'zakharov', 'power_sum',
                     'dixon_price', 'rosenbrock']
        designs = ['ccd', 'bbd']
    elif dim == 5:
        functions = ['sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'zakharov',
                     'michalewicz', 'dixon_price', 'rosenbrock']
    elif dim == 7:
        functions = ['sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'zakharov',
                     'dixon_price', 'rosenbrock']
    elif dim == 10:
        functions = ['sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'zakharov',
                     'michalewicz', 'dixon_price', 'rosenbrock']
    for function in functions:
        for design in designs:
            for factor_frac in factor_fractions:
                for step_frac in step_fractions:
                    # indicate parameters in title
                    title = 'rsm_dim'+str(dim)+'_'+function+'_'+design+'_fac'+str(factor_frac)+'_step'+str(step_frac)
                    with open('results/rsm/'+title+'.csv', 'w') as file:    
                        writer = csv.writer(file)
                        # write frst line with column names
                        writer.writerow(['run', 'observation', 'type', 'x', 'y', 'x_opt', 'y_opt', 'x_distance', 'y_deviation', 'duplicate'])
                    for i in range(runs):
                        # execute rsm with the parameters and write new line in the file:
                        try:
                            df, _ = rsm_opt(function, dim, factor_frac, step_frac)
                            df.insert(0, 'run', i+1)
                            df.to_csv('results/rsm/'+title+'.csv', header = False, index = False, na_rep='Unknown', mode='a')
                        except:
                            df = pd.DataFrame(['Exception Occured'])
                            df.insert(0, 'run', i+1)
                            df.to_csv('results/rsm/'+title+'.csv', header = False, index = False, na_rep='Unknown', mode='a')