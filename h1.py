import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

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
        acq = 'nlcb'            # Überprüfen für dim 7 und 10 !!!
        if dim == 2:    
            factor = 0.03
            step = 0.05
        if dim == 4:
            factor = 0.01
            step = 0.02
        if dim == 5:
            factor = 0.02
            step = 0.02
        if dim == 7:
            factor = 0.05
            step = 0.02
        if dim ==10:
            factor = 0.05
            step = 0.01
            # acq = ''
    if function == 'ackley':
        acq = 'nlcb'
        if dim == 2:    
            factor = 0.03
            step = 0.05
        if dim == 4:
            factor = 0.03
            step = 0.05
        if dim == 5:
            factor = 0.03
            step = 0.05
        if dim == 7:
            factor = 0.03
            step = 0.05
            acq = 'ei'
        if dim ==10:
            factor = 0.03
            step = 0.05
    if function == 'dixon_price':
        acq = 'nlcb'
        if dim == 2:    
            factor = 0.01
            step = 0.01
        if dim == 4:
            factor = 0.05
            step = 0.01
            acq = 'ei'
        if dim == 5:
            factor = 0.05
            step = 0.01
        if dim == 7:
            factor = 0.05
            step = 0.01
        if dim ==10:
            factor = 0.05
            step = 0.01
    if function == 'griewank':
        acq = 'ei'
        if dim == 2:    
            factor = 0.02
            step = 0.05
        if dim == 4:
            factor = 0.01
            step = 0.03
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
        if dim == 7:
            factor = 0.05
            step = 0.01
        if dim ==10:
            factor = 0.05
            step = 0.01
            acq = 'nlcb'
    if function == 'styblinski_tang':
        acq = 'ei'          # Überprüfen für dim 10 !!!
        if dim == 2:    
            factor = 0.05
            step = 0.05
        if dim == 4:
            factor = 0.05
            step = 0.03
        if dim == 5:
            factor = 0.05
            step = 0.03
        if dim == 7:
            factor = 0.05
            step = 0.01
        if dim ==10:
            factor = 0.05
            step = 0.01
    if function == 'trid':
        acq = 'nlcb'            # Überprüfen für dim 7 und 10!!!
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
        if dim == 7:
            factor = 0.05
            step = 0.03
        if dim ==10:
            factor = 0.05
            step = 0.02
            acq = 'ei'
    if function == 'michalewicz':
        acq = 'ei'
        if dim == 2:  
            factor = 0.05
            step = 0.03
    if function == 'easom':
        acq = 'nlcb'
        if dim == 2:    
            factor = 0.05
            step = 0.05
    if function == 'powell':
        acq = 'ei'
        if dim == 4:    
            factor = 0.02
            step = 0.05
    if function == 'power_sum':
        acq = 'nlcb'
        if dim == 4:    
            factor = 0.01
            step = 0.03
    return acq, factor, step

# BO parameter
start_points = '*'

# RSM parameter
design = '*'

# Both parameter
functions = ['sphere', 'trid', 'ackley', 'griewank', 'styblinski_tang', 'zakharov', 'dixon_price', 'rosenbrock', 'michalewicz', 'powell', 'power_sum']      # easom throws error
dims = [2, 4, 5, 7, 10]

for function in functions:
    if function in ['easom', 'michalewicz']:
        dims = [2]
    elif function in ['powell', 'power_sum']:
        dims = [4]
    elif function in ['styblinski_tang', 'sphere']:
        dims = [2, 4, 5, 7]
    else: dims = [2, 4, 5, 7, 10]
    for dim in dims:  
        acq, factor, step = get_params(function, dim)

        # BO data
        bo_df = get_dataframe('bo', function, dim, acq, start_points)
        bo_df = bo_df.loc[bo_df['type'] == 'final_model'].reset_index()
        bo_all = bo_df.loc[:, 'x_distance'].reset_index(drop=True)

        # RSM data
        rsm_ccd_df = get_dataframe('rsm', function, dim, design='ccd', factor_size=factor, step_size=step, exp_count=True)
        rsm_bbd_df = get_dataframe('rsm', function, dim, design='bbd', factor_size=factor, step_size=step, exp_count=True)
        rsm_all_df = pd.concat([rsm_ccd_df, rsm_bbd_df], axis = 0).reset_index(drop=True)
        rsm_all_df = rsm_all_df.loc[rsm_all_df['type'] == 'final_model'].reset_index()
        rsm_all = rsm_all_df.loc[:, 'x_distance'].reset_index(drop=True)

        # Merge data
        compare_df = pd.concat([bo_all, rsm_all], axis=1, ignore_index=True)
        compare_df=compare_df.set_axis(['BO', 'RSM'], axis=1)

        # Plot
        fig, ax1 = plt.subplots(figsize=(7, 5))

        # boxplot
        data = [compare_df['BO'], compare_df['RSM'].dropna()]
        bp = ax1.boxplot(data, showfliers=False)

        # horizontal grid lines
        ax1.yaxis.grid(True, linestyle='-', which ='major', color='lightgrey', alpha=0.8)
        ax1.yaxis.grid(True, linestyle='-', which ='minor', color='lightgrey', alpha=0.2)

        # label x-axis
        labels =['BO', 'RSM']
        ax1.set_xticklabels(labels)

        # Include t-stat and p-value in text box
        df_norm = compare_df.applymap(np.log)
        t, p= ttest_ind(a = df_norm['RSM'], b=  df_norm['BO'], equal_var=False, nan_policy ='omit', alternative='greater')  # H0: RSM has smaller mean
        t = np.round(t, 3)
        p = np.round(p, 3)
        s = 't-statistic: {}\np-value: {}'.format(t, p)
        # deteremine y-position of text box
        min_whisker = min([bp['whiskers'][0].get_ydata()[1], bp['whiskers'][2].get_ydata()[1]])
        y_pos = min_whisker
        plt.text(x=1.25, y=y_pos, s=s, bbox={'facecolor': 'lightgreen', 'pad': 10, 'alpha': 0.5})

        # customize figure
        plt.title(str(dim)+'-D '+function+': BO vs. RSM', fontsize=16)
        plt.xlabel('Method')
        plt.ylabel('|x_opt - x| of final result')
        plt.yscale('log')
        # save figure
        plt.savefig('Plots/final_results_box/'+function+'/dim'+str(dim))
        plt.close()
