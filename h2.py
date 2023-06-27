import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def get_bo_filenames(function, dim, acquisition = '*', random_points = '*', iterations = '*'):
    assert acquisition in ['ei', 'mves', 'nlcb', '*'], 'acquisition must be one of the following: ei, mves, nlcb'
    assert random_points in [2, 5, 10, '*'], "random_points must be one of the following: 2, 5, 10" 
    assert iterations in [15, 30, 35, 55, 60, 90, 80, 100, 125, '*'], "random_points must be one of the folalling: 2, 5, 10" 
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

def get_params(function, dim):
    if function == 'sphere':
        acq = 'nlcb'            # Überprüfen für dim 10 !!!
        starts = 10
        if dim == 2:    
            factor = 0.03
            step = 0.05
        if dim == 4:
            factor = 0.01
            step = 0.02
        if dim == 5:
            factor = 0.02
            step = 0.02
            starts = 5
        if dim == 7:
            factor = 0.05
            step = 0.02
            starts = 2
        if dim ==10:
            factor = 0.05
            step = 0.01
            # acq = ''
    if function == 'ackley':
        acq = 'nlcb'
        starts = 2
        if dim == 2:    
            factor = 0.03
            step = 0.05
        if dim == 4:
            factor = 0.03
            step = 0.05
        if dim == 5:
            factor = 0.03
            step = 0.05
            starts = 5
        if dim == 7:
            factor = 0.03
            step = 0.05
            acq = 'ei'
        if dim ==10:
            factor = 0.03
            step = 0.05
            starts = 5
    if function == 'dixon_price':
        acq = 'nlcb'
        starts = 10
        if dim == 2:    
            factor = 0.01
            step = 0.01
            starts = 2
        if dim == 4:
            factor = 0.05
            step = 0.01
            acq = 'ei'
            starts = 5
        if dim == 5:
            factor = 0.05
            step = 0.01
            starts = 5
        if dim == 7:
            factor = 0.05
            step = 0.01
        if dim ==10:
            factor = 0.05
            step = 0.01
    if function == 'griewank':
        acq = 'ei'
        starts = 5
        if dim == 2:    
            factor = 0.02
            step = 0.05
            starts = 2
        if dim == 4:
            factor = 0.01
            step = 0.03
            starts = 10
        if dim == 5:
            factor = 0.05
            step = 0.05
        if dim == 7:
            factor = 0.03
            step = 0.02
        if dim ==10:
            factor = 0.03
            step = 0.02 
    if function == 'rosenbrock':
        acq = 'ei'
        starts = 2
        if dim == 2:    
            factor = 0.05
            step = 0.03
            acq = 'nlcb'
        if dim == 4:
            factor = 0.03
            step = 0.01
        if dim == 5:
            factor = 0.05
            step = 0.01
            starts = 5
        if dim == 7:
            factor = 0.05
            step = 0.01
            starts = 5
        if dim ==10:
            factor = 0.05
            step = 0.01
            starts = 10
            acq = 'nlcb'
    if function == 'styblinski_tang':
        acq = 'ei'          # Überprüfen für dim 10 !!!
        starts = 10           # Überprüfen für dim 10 !!!
        if dim == 2:    
            factor = 0.05
            step = 0.05
            starts = 5
        if dim == 4:
            factor = 0.05
            step = 0.03
        if dim == 5:
            factor = 0.05
            step = 0.03
        if dim == 7:
            factor = 0.05
            step = 0.01
            starts = 5
        if dim ==10:
            factor = 0.05
            step = 0.01
    if function == 'trid':
        acq = 'nlcb'            # Überprüfen für dim 7 und 10!!!
        starts = 10               # Überprüfen für dim 7 und 10!!!
        if dim == 2:    
            factor = 0.01
            step = 0.05
        if dim == 4:
            factor = 0.05
            step = 0.05
        if dim == 5:
            factor = 0.03
            step = 0.02
        if dim == 7:
            factor = 0.05
            step = 0.01
            acq = 'ei'
        if dim ==10:
            factor = 0.05
            step = 0.01
    if function == 'zakharov':
        acq = 'nlcb'
        starts = 2
        if dim == 2:    
            factor = 0.01
            step = 0.03
            acq = 'ei'
        if dim == 4:
            factor = 0.01
            step = 0.01
        if dim == 5:
            factor = 0.05
            step = 0.02
            starts = 5
        if dim == 7:
            factor = 0.05
            step = 0.03
        if dim ==10:
            factor = 0.05
            step = 0.02
            acq = 'ei'
    if function == 'michalewicz':
        acq = 'ei'
        starts = 10
        if dim == 2:  
            factor = 0.05
            step = 0.03
    if function == 'easom':
        acq = 'nlcb'
        starts = 2
        if dim == 2:    
            factor = 0.05
            step = 0.05
    if function == 'powell':
        acq = 'ei'
        starts = 2
        if dim == 4:    
            factor = 0.02
            step = 0.05
    if function == 'power_sum':
        acq = 'nlcb'
        starts = 5
        if dim == 4:    
            factor = 0.01
            step = 0.03

    return acq, starts, factor, step


# Both parameter
functions = ['sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'zakharov', 'dixon_price', 'rosenbrock', 'michalewicz', 'powell', 'power_sum']  # easom error
dims = [2, 4, 5, 7, 10]

for function in functions:
    if function in ['easom', 'michalewicz']:
        dims = [2]
    elif function in ['powell', 'power_sum']:
        dims = [4]
    elif function in ['sphere', 'styblinski_tang']:
        dims = [2, 4, 5, 7]                              
    else: dims = [2, 4, 5, 7, 10]
    for dim in dims:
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
        acq, starts, factor, step = get_params(function, dim)

        # BO data
        bo_df = get_dataframe('bo', function, dim, acq, starts, iterations)        

        bo_covergence = []
        for i in range(bo_df.loc[:, 'run'].max()):
                # store one df per run in convergence_dfs
                bo_covergence.append(bo_df.loc[bo_df['run']==i+1, ['observation', 'model_opt_x_dist']])
                bo_covergence[i].set_axis(['x_iters', 'func_vals'], axis=1)
        for i in range(len(bo_covergence)):
            bo_covergence[i] = bo_covergence[i].set_axis(['x_iters', 'func_vals'], axis=1)
            bo_covergence[i] = bo_covergence[i].fillna(method='backfill')

        # RSM data
        rsm_df = get_dataframe('rsm', function, dim, design='ccd', factor_size= factor, step_size= step, exp_count=True)
        rsm_df = rsm_df.drop(rsm_df[rsm_df.duplicate == True].index)    # drop experiments that are duplicate (used in multiple experimental designs)

        rsm_convergence = []
        max = int(rsm_df['exp_nr'].max())
        rsm_convergence.append(pd.concat([pd.Series(np.arange(max+1)), pd.Series(np.zeros([max+1]))], axis=1))

        for i in range(rsm_df.loc[:, 'run'].max()):
            # store one df per run in convergence_dfs
            rsm_convergence.append(rsm_df.loc[rsm_df['run']==i+1, ['exp_nr', 'x_distance']])
            rsm_convergence[i].set_axis(['x_iters', 'func_vals'], axis=1)
        for i in range(len(rsm_convergence)):
            rsm_convergence[i] = rsm_convergence[i].set_axis(['x_iters', 'func_vals'], axis=1)

        plt.yscale('log')

        # Plot mean convergence traces
        convergences = [bo_covergence, rsm_convergence]
        for i in range(len(convergences)):
            n_calls = len(convergences[i][0].x_iters)
            iterations = range(1, n_calls + 1)
            mins = [[np.min(r.func_vals[:i]) for i in iterations]
                    for r in convergences[i]]
            if i == 0:
                plt.plot(iterations, np.mean(mins, axis=0), c='green',
                        marker=".", markersize=12, lw=2, label='BO')
            if i == 1:
                plt.plot(iterations, np.mean(mins, axis=0), c='blue',
                        marker=".", markersize=12, lw=2, label='RSM')
        
        # customize figure
        plt.legend(loc="best")
        plt.xlabel('number of function evaluations n')
        plt.ylabel('Min |x_opt - x| after n evaluations')
        plt.title(str(dim)+'-D '+function+', Convergence BO vs. RSM', fontsize=16)

        # save figure
        plt.tight_layout()
        plt.savefig('Plots/convergences/'+function+'/dim'+str(dim))
        plt.close()
