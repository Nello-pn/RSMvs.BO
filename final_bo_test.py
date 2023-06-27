#### This script was not used for final testing. 
#### It was divided into the seperate functions, because testing with BO took very long. 

import numpy as np
import pandas as pd
import csv
from bayesian_optimization import bayes_opt_loop

# random seed
np.random.seed(100)

# How many test runs?
runs = 100   

# main parameters
dimensions = [2, 4, 5, 7, 10]

# bo parameters
use_matern = True  # Tests are only made with the more common Matern32 kernel
acquisitions = ['ei', 'mves', 'nlcb']
number_rand_starting_points = [2, 5, 10]

# testing loop.
for dim in dimensions:
    # depending on the problem complexity (number of dimensions) the number of iterations for BO are altered
    # Some functions only work with specific dimensions
    # Michalewicz works is defined on every dimension, but real optimum is only known for dim = 2, 5, or 10
    if dim == 2:
        functions = ['sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'zakharov', 'easom',
                     'michalewicz', 'dixon_price', 'rosenbrock']
        bo_iterations = [15, 30]
        designs = ['ccd']   # bbd requires dim >= 3
    elif dim == 4:
        functions = ['sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'powell', 'zakharov', 'power_sum',
                     'dixon_price', 'rosenbrock']
        bo_iterations = [35, 55]
        designs = ['ccd', 'bbd']
    elif dim == 5:
        functions = ['sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'zakharov',
                     'michalewicz', 'dixon_price', 'rosenbrock']
        bo_iterations= [60, 90]
    elif dim == 7:
        functions = ['sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'zakharov',
                     'dixon_price', 'rosenbrock']
        bo_iterations = [80, 100]
    elif dim == 10:
        functions = ['sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'zakharov',
                     'michalewicz', 'dixon_price', 'rosenbrock']
        bo_iterations = [100, 125]
    for function in functions:
        for acquisition in acquisitions:
            for num_rand_points in number_rand_starting_points:
                for max_iterations in bo_iterations:
                    # indicate parameters in title
                    title = 'bo_dim'+str(dim)+'_'+function+'_matern32_'+acquisition+'_'+str(num_rand_points)+'randpoints_'+str(max_iterations)+'iterations'
                    with open('results/bo/'+title+'.csv', 'w') as file:    
                        writer = csv.writer(file)
                        # write frst line with column names
                        writer.writerow(['run', 'observation', 'type', 'x', 'y', 'x_opt', 'y_opt', 'x_distance', 'y_deviation', 'duplicate'])
                    for i in range(runs):
                        # execute rsm with the parameters and write new line in the file:
                        try:
                            df, _ = bayes_opt_loop(function, dim, True, acquisition, num_rand_points, False, max_iterations)
                            df.insert(0, 'run', i+1)
                            df.to_csv('results/bo/'+title+'.csv', header = False, index = False, na_rep='Unknown', mode='a')
                        except:
                            df = pd.DataFrame(['Exception Occured'])
                            df.insert(0, 'run', i+1)
                            df.to_csv('results/bo/'+title+'.csv', header = False, index = False, na_rep='Unknown', mode='a')


# Fragen:
# 1. Sind die Parameter und deren Optionen so sinnvoll? -> Frage 4
# 2. Soll ich das csv module zum schreiben der csv files benutzen (https://www.programiz.com/python-programming/csv) oder ist es besser mit pandas?
# 3. Wie oft soll ich jede parametrisierung durchführen (runs=?)? 100? 1000? 10000?
# 4. Dadurch, dass ich bei BO mehr Parameter habe, würden dort auch viel mehr Parameter-Kombinationen zustande kommen, und somit hätte ich deutlich mehr Daten für BO.
#       Soll ich das umgehen? Ich könnte beispielsweise nur Matern32 nutzen und die max_iterations auf 5 optionen umstellen.
#       Dann wären es immernoch mehr aufgrund der 3 acq. functions, aber immerhin näher an rsm dran.
# 5. Sollte ich das wahre Optimum bzw. die Abweichungen auch schon für jeden Eintrag erfassen?