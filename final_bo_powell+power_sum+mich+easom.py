import numpy as np
import pandas as pd
import logging
import csv
from bayesian_optimization import bayes_opt_loop

# random seed
np.random.seed(100)

# How many test runs?
runs = 100

# main parameters
dimensions = [2, 4]    

# bo parameters
use_matern = True  # Tests are only made with the more common Matern32 kernel
acquisitions = ['ei', 'nlcb']
number_rand_starting_points = [2, 5, 10]

logging.basicConfig(filename="bo_logs/powell_power-sum_michalewicz.log", format='%(asctime)s: %(levelname)s:%(message)s', level=logging.DEBUG)

# testing loop
for dim in dimensions:
    # depending on the problem complexity (number of dimensions) the number of iterations for BO are altered
    # Some functions only work with specific dimensions
    # Michalewicz works is defined on every dimension, but real optimum is only known for dim = 2, 5, or 10
    if dim == 2:
        functions = ['michalewicz', 'easom']
        bo_iterations = [15, 30]
    elif dim == 4:
        functions = ['powell', 'power_sum']
        bo_iterations = [35, 55]
    for function in functions:
        for acquisition in acquisitions:
            for num_rand_points in number_rand_starting_points:
                for max_iterations in bo_iterations:
                    # indicate parameters in title
                    title = 'bo_dim'+str(dim)+'_'+function+'_matern32_'+acquisition+'_'+str(num_rand_points)+'randpoints_'+str(max_iterations)+'iterations'
                    with open('results/bo/'+title+'.csv', 'w') as file:    
                        writer = csv.writer(file)
                        # write frst line with column names
                        writer.writerow(['run', 'observation', 'type', 'x', 'y', 'x_opt', 'y_opt', 'model_opt_x', 'x_distance', 'y_deviation', 'duplicate'])
                    logging.info('Configuration dim%s, acquisition %s, with %s random starting points, and %s iterations started', str(dim), acquisition, str(num_rand_points), str(max_iterations))
                    for i in range(runs):
                        # execute rsm with the parameters and write new line in the file:
                        try:
                            df, _ = bayes_opt_loop(function, dim, True, acquisition, num_rand_points, False, max_iterations)
                            df.insert(0, 'run', i+1)
                            df.to_csv('results/bo/'+title+'.csv', header = False, index = False, na_rep='Unknown', mode='a')
                        except Exception as e:
                            df = pd.DataFrame([['Exception Occured', e]])
                            df.insert(0, 'run', i+1)
                            df.to_csv('results/bo/'+title+'.csv', header = False, index = False, na_rep='Unknown', mode='a')
                            logging.exception('run %s failed due to exception', str(i))
                        logging.info('run %s complete', str(i))
                    logging.info('100 runs for configuration dim%s, acquisition %s, with %s random starting points, and %s iterations complete', str(dim), acquisition, str(num_rand_points), str(max_iterations))