# This script can be used to create convergence plots for comparing different parametrizations of BO and RSM

import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skopt.plots import plot_convergence



def get_bo_filenames(function, dim, acquisition = '*', random_points = '*', iterations = '*'):
    assert acquisition in ['ei', 'mves', 'nlcb', '*'], 'acquisition must be one of the following: ei, mves, nlcb'
    assert random_points in [2, 5, 10, '*'], "random_points must be one of the following: 2, 5, 10" 
    assert iterations in [15, 30, 35, 55, 60, 90, 80, 100, 125, '*'], "random_points must be one of the following: 2, 5, 10" 
    path = 'results/bo/bo_dim'+str(dim)+'_'+function+'_matern32_'+acquisition+'_'+str(random_points)+'randpoints_'+str(iterations)+'iterations.csv'
    print('All files with path {} are returned'.format(path))
    res = glob.glob(path)
    return res

def get_rsm_filenames(function, dim, design = '*', factor_size = '*', step_size = '*'):
    if dim == 2: design ='ccd'
    assert design in ['*', 'ccd', 'bbd'], 'design must be one of the following: ccd, bbd'
    assert factor_size and step_size in ['*', 0.01, 0.02, 0.03, 0.05], "factor_size and step_size must be one of the following: 0.01, 0.02, 0.03, 0.05" 
    path = 'results/rsm/rsm_dim'+str(dim)+'_'+function+'_'+design+'_fac'+str(factor_size)+'_step'+str(step_size)+'.csv'
    print('All files with path {} are returned'.format(path))
    res = glob.glob(path)
    return res

def files_to_df(files, method):
    
    dfs = []
    if method in ['bo']:
        for i in range(len(files)):
            dfs.append(pd.read_csv(files[i], na_values={'model_opt_x':'Unknown'}, converters={'x': lambda x: np.fromstring(x[1:-1], dtype=float, sep=' '),
                                                                                          'x_opt': lambda x: np.fromstring(x[1:-1], dtype=float, sep=' ')}))
            # add column to enable differentiating between files
            dfs[i].insert(0, 'file_nr', i+1)
    elif method in ['rsm']:
        for i in range(len(files)):
            dfs.append(pd.read_csv(files[i], converters={'x': lambda x: np.fromstring(x[1:-1], dtype=float, sep=' '),
                                                     'x_opt': lambda x: np.fromstring(x[1:-1], dtype=float, sep=' ')}))
            # add column to enable differentiating between files
            dfs[i].insert(0, 'file_nr', i+1)

    # concatenate to one big df
    big_frame = pd.concat(dfs, ignore_index=True)
    
    if method in ['bo']:
        # correctly format model_opt_x column as dtype np.ndarray
        big_frame['model_opt_x'] = big_frame['model_opt_x'].apply(lambda x: x if type(x) == float else np.fromstring(x[1:-1], dtype=float, sep=' '))
        # add column with euclidean distance of the model optimum from true optimum
        big_frame.loc[:, 'model_opt_x_dist'] = big_frame.loc[:, ['x_opt', 'model_opt_x']].apply(lambda x: np.linalg.norm(x.model_opt_x-x.x_opt), axis=1)

    # correctly format y and y_deviation cols
    big_frame['y'] = big_frame['y'].str.replace('[', '', regex=False).str.replace(']', '', regex=False).astype('float64')
    big_frame['y_deviation'] = big_frame['y_deviation'].str.replace('[', '', regex=False).str.replace(']', '', regex=False).astype('float64')
    
    del dfs
    return big_frame

def get_dataframe(method, function, dim, acquisition = '*', random_points = '*', iterations = '*', design = '*', factor_size = '*', step_size = '*', exp_count = False):
    if method in ['bo']:
        files = get_bo_filenames(function, dim, acquisition, random_points, iterations)
    elif method in ['rsm']:
        files = get_rsm_filenames(function, dim, design, factor_size, step_size)
    
    res = files_to_df(files, method)

    if method in ['rsm'] and exp_count == True:
        exp = 0
        for i in range(res.shape[0]):
            if res.loc[i, 'duplicate'] == False:
                exp +=1
            res.loc[i, 'exp_nr'] = exp
            if res.loc[i, 'type'] in ['final_model']:
                exp = 0

    return res

def plot_convergenceGraph(method, df:pd.DataFrame, title, fmt:str = '-'):
    'plots the convergence graph for a df of one csv file containing 100 runs'

    convergence_dfs = []

    if method == 'rsm':
        max = int(df['exp_nr'].max())
        convergence_dfs.append(pd.concat([pd.Series(np.arange(max+1)), pd.Series(np.zeros([max+1]))], axis=1))

    for i in range(df.loc[:, 'run'].max()):
        # store one df per run in convergence_dfs
        if method == 'bo':
            convergence_dfs.append(df.loc[df['run']==i+1, ['observation', 'model_opt_x_dist']])
        elif method == 'rsm':
            convergence_dfs.append(df.loc[df['run']==i+1, ['exp_nr', 'x_distance']])
    for i in range(len(convergence_dfs)):
        convergence_dfs[i] = convergence_dfs[i].set_axis(['x_iters', 'func_vals'], axis=1)
        convergence_dfs[i] = convergence_dfs[i].fillna(method='backfill')
    plot_convergence(convergence_dfs)
    plt.title(title)
    plt.grid(True, linestyle='-', which ='major', color='lightgrey', alpha=1)
    plt.grid(True, linestyle='-', which ='minor', color='lightgrey', alpha=0.5)
    plt.xlabel('number of function evaluations n')
    plt.ylabel('Min |x_opt - x| after n evaluations')



method = 'rsm'

functions = ['sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'zakharov', 'dixon_price', 'rosenbrock', 'michalewicz', 'easom', 'powell', 'power_sum']
dims = [2, 4, 5, 7, 10]

acquisitions = ['ei', 'nlcb']
start_points = [2, 5, 10]
iterations = [30, 55, 90, 100, 125]

design = 'ccd'
factors = [0.01, 0.02, 0.03, 0.05]
steps = [0.01, 0.02, 0.03, 0.05]

for function in functions:
    if function in ['easom', 'michalewicz']:
        dims = [2]
    elif function in ['powell', 'power_sum']:
        dims = [4]
    elif design == 'bbd' and method =='rsm': dims = [4, 5, 7, 10]
    else: dims = [2, 4, 5, 7, 10]
    for dim in dims:  
        if method =='bo':
            fig, axs = plt.subplots(3, 2, sharey='row')
            if dim == 2:
                iterations = 30
            elif dim == 4:
                iterations = 55
            elif dim == 5:
                iterations = 90
            elif dim == 7:
                iterations = 100
            elif dim == 10:
                iterations = 125
        else: fig, axs = plt.subplots(4, 4, sharey='row')
        fig.set_size_inches(15, 15)
        max = 0
        if method == 'bo': 
            max = iterations+11
            outer = len(acquisitions)
            inner = len(start_points)
        else:
            outer = len(steps)
            inner = len(factors)
        for i in range(outer):      # for acquisitions
            for j in range(inner):  # for start point number
                plt.sca(axs[j, i])
                if method == 'rsm':
                    title = 'factor: '+str(factors[j])+', step size: '+str(steps[i])
                else: title = 'Acq. function: '+acquisitions[i]+', '+str(start_points[j])+' random start points'
                try:
                    if method == 'bo':
                        df = get_dataframe(method, function, dim, acquisitions[i], start_points[j], iterations)
                    else: df = get_dataframe(method, function, dim, design=design, factor_size= factors[j], step_size= steps[i], exp_count=True)
                    plot_convergenceGraph(method, df, title=title, fmt='-b')
                except:
                    print('file does not exist')
                    continue
                if method == 'rsm':
                    if df['exp_nr'].max() > max:
                       max = df['exp_nr'].max()
        for ax in axs.flat:
            plt.sca(ax)
            plt.xticks(np.arange(0, max+max%7, np.ceil(max/7), dtype=int))
        fig.suptitle(str(dim)+'-D '+function, fontsize=24)
        fig.tight_layout()
        if method == 'bo':
            fig.savefig('Plots/optimal_parameters/'+method+'/'+function+'/dim'+str(dim))
        else:
            fig.savefig('Plots/optimal_parameters/'+method+'/'+design+'/'+function+'/dim'+str(dim))

