import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
import matplotlib as mpl
import math

def generate_mGPP(input_file, output_file):
    array = np.load(input_file)
    pai = math.pi
    PSIImax = 0.78
    kDF = float(15)
    P_K_eq = (PSIImax * (1 + kDF)) / (1 - PSIImax)
    aqL = 0.77
    bqL = 0.00058
    CO2 = float(280)
    CO2_compensation = float(50)
    CO2_eq = (CO2 - CO2_compensation) / (4 * CO2 + 8 * CO2_compensation)
    mGPP_array = np.empty((array.shape[0]))
    for i in range(array.shape[0]):
        SIF = float(array[i, 4])
        fesc = float(array[i, 5])
        PAR = float(array[i, 6]) #par单位转换
        qL = aqL * math.exp(-bqL * PAR * 4.56)
        mGPP = CO2_eq * P_K_eq * qL * (SIF / fesc)
        mGPP_array[i] = mGPP / 0.963  #GPP单位转换
    GPP_mGPP_array = np.column_stack((array, mGPP_array))
    print(array.shape)
    print(GPP_mGPP_array.shape)
    np.save(output_file, GPP_mGPP_array)

#机理GPP和真实GPP的二维图
def draw_scatter(year, month):
    mGPP_file = f'../np/HB_W/mGPP_HB_W/mGPP_HB_W_{year}.M0{month}.npy'
    GPP_file = f'../np/HB_W/GPP_HB_W/GPP_HB_W_{year}.M0{month}.npy'
    mGPP_array = np.load(mGPP_file).flatten()
    GPP_array = np.load(GPP_file).flatten()
    total_list = []

    for i in range(mGPP_array.shape[0]):
        if mGPP_array[i] > 0 and GPP_array[i] > 0 :
            total_list.append((mGPP_array[i], GPP_array[i]))
    total_array = np.array(total_list)
    x = total_array[:,0] #predict
    y = total_array[:,1]
    r2 = round(r2_score(y, x), 2)
    print(r2)
    rmse_value = round(np.sqrt(mean_squared_error(y, x)), 2)
    print(rmse_value)
    range_actual = np.max(y) - np.min(y)
    nrmse = round((rmse_value / range_actual), 2)
    print(nrmse)

    fig, ax = plt.subplots(figsize=(7, 6))
    mpl.rcParams['font.size'] = 16  #设置全局字体大小

    plt.scatter(x, y, label='Data Points')
    plt.plot([-2, 52], [-2, 52], color='r', linestyle='--', label='45 Degree Line')
    plt.title(f'2015.0{month} GPP Scatter Plot', fontsize=21)
    plt.xlabel('Predict GPP', fontsize=21)
    plt.ylabel('RS GPP', fontsize=21)
    plt.grid(True)
    #plt.text(20, 60, 'This is a string above the scatter plot', fontsize=12, color='red', ha='center')
    #plt.figtext(0.5, 1, 'This text is placed below the scatter plot', ha='center', va='top')
    plt.show()
    fig.savefig(f'../figure/mGPP{year}0{month}.png')

#机理GPP和真实GPP的二维图
def draw_scatter_by_month(month, year):
    file_name = f'../dataset/CHN_SW_CLEARED_DATA/GPP_NIRv_2007_2015_{month}.npy'
    np_array = np.load(file_name)
    mask = np_array[:, -5] == year
    year_month_array = np_array[mask]
    x = year_month_array[:,-1] #机理GPP
    y = year_month_array[:,-2] #通量站GPP
    r2 = round(r2_score(y, x), 2)
    print(r2)
    rmse_value = round(np.sqrt(mean_squared_error(y, x)), 2)
    print(rmse_value)
    range_actual = np.max(y) - np.min(y)
    nrmse = round((rmse_value / range_actual), 2)
    print(nrmse)

    fig, ax = plt.subplots(figsize=(7, 6))
    mpl.rcParams['font.size'] = 16  #设置全局字体大小

    plt.scatter(x, y, label='Data Points')
    plt.plot([-2, 52], [-2, 52], color='r', linestyle='--', label='45 Degree Line')
    plt.title(f'Month:{month} GPP Scatter Plot', fontsize=21)
    plt.xlabel('Predict GPP', fontsize=21)
    plt.ylabel('RS GPP', fontsize=21)
    plt.grid(True)
    #plt.text(20, 60, 'This is a string above the scatter plot', fontsize=12, color='red', ha='center')
    #plt.figtext(0.5, 1, 'This text is placed below the scatter plot', ha='center', va='top')
    plt.show()

def generate_month_mGPP(month_begin, month_end):
    for month in range(month_begin, month_end+1):
        generate_mGPP(f'../dataset/CHN_SW_CLEARED_DATA/GPP_NIRv_2007_2015_{month}.npy',f'../dataset/CHN_SW_GPP_mGPP/GPP_NIRv_2007_2015_{month}.npy')

#draw_scatter(2014, 5)
#generate_month_mGPP(4, 7)
draw_scatter_by_month(7, 2014)