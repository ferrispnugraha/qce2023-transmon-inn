import csv
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

def csv_init(filename, header_list):
    file = open(filename, 'w', newline='')  
    writer = csv.writer(file)
    writer.writerow(header_list)
    file.close()

def csv_append(filename, row_list):
    file = open(filename, 'a', newline='')
    writer = csv.writer(file)
    writer.writerow(row_list)
    file.close()

def prepare_row(header_list, float_list):
    row_list = []
    for i in range(len(header_list)):
        row_list.append(float_list[i])
    return row_list

def row_count(filename):
    # exclude header
    df = pd.read_csv(filename)
    return len(df.index)

def read_row(filename, row_index):
    # row_index = 0 is first data (exclude header)
    df = pd.read_csv(filename)
    return df.iloc[row_index].tolist()

def print_distribution(filename, to_plot=False):
    df = pd.read_csv(filename)
    print(df.describe())

    if to_plot:
        # pairplot
        sns.pairplot(df, diag_kind='kde')
        plt.show()

    return df

def log_reg(filename, input_header, output_header):
    df = pd.read_csv(filename)
    x = df[input_header].values.reshape(-1, 1)
    y = df[output_header].values.reshape(-1, 1)
    log_x = np.log(np.abs(x))
    log_y = np.log(np.abs(y))
    regr = LinearRegression().fit(log_x, log_y)
    y_pred = regr.predict(log_x)
    print('log |' + input_header + '| = ' + str(regr.coef_) + ' * log |' + output_header + '| + ' + str(regr.intercept_))
    print('r^2 = ' + str(r2_score(log_y, y_pred)))

def data_split(filename, ratio, seed):
    df = pd.read_csv(filename)
    train = df.sample(frac=ratio, random_state=seed)
    test = df.drop(train.index)
    return train, test