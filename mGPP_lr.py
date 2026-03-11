import numpy as np
from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LassoLars
import shap
import matplotlib.pyplot as plt
import pandas as pd

#np数组的结构
#EVI 0， LST, 1, NDVI 2, NIRv 3, precip 4, SM 5, SIF 6, GPP 7, mGPP 8, fesc 9, year 10, month 11, x 12, y 13
#EVI 0， LST, 1, NDVI 2, NIRv 3, precip 4, SM 5, SIF 6, GPP -7, mGPP -6, fesc -5, year -4, month -3, x -2, y -1

#机理模型结合线性规划算法
def lr(train_path, test_path):
    train_array = np.load(train_path)
    train_mGPP = train_array[:, 8]
    train_LST = train_array[:, 1]
    train_precip = train_array[:, 4]
    train_SM = train_array[:, 5]
    train_SIF = train_array[:, 6]
    train_NIRv = train_array[:, 3]
    train_mech_para = train_mGPP / train_SIF
    X_train = np.column_stack((train_mGPP, train_SIF * train_LST, train_SIF * train_precip, train_SIF * train_SM, train_SIF * train_NIRv, train_SIF * train_SIF, train_SIF))
    #X_train = train_mGPP.reshape(-1, 1)
    y_train = train_array[:, 7]

    test_array = np.load(test_path)
    test_mGPP = test_array[:, 8]
    test_LST = test_array[:, 1]
    test_precip = test_array[:, 4]
    test_SM = test_array[:, 5]
    test_SIF = test_array[:, 6]
    test_NIRv = test_array[:, 3]
    test_mech_para = test_mGPP / test_SIF
    X_test = np.column_stack((test_mGPP, test_SIF * test_LST, test_SIF * test_precip, test_SIF * test_SM, test_SIF * test_NIRv, test_SIF * test_SIF, test_SIF))
    #X_test = test_mGPP.reshape(-1, 1)
    y_test = test_array[:, 7]

    # 创建二次多项式特征
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 训练线性回归模型
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 在测试集上进行预测
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    #print('r平方：', r2)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    #print('rmse:', rmse)
    nrmse = rmse / np.std(y_test)
    #print('nrmse:', nrmse)


    # 初始化SHAP解释器
    # 用训练集子集做背景数据（加速计算）
    background_data = shap.kmeans(X_train, 20)  # 50个聚类中心，平衡速度和精度
    explainer = shap.KernelExplainer(model.predict, background_data)

    # 计算测试集的SHAP值
    # 若测试集样本多，可先取子集：shap_values = explainer.shap_values(X_test[:100], nsamples=100)
    shap_values = explainer.shap_values(X_test, nsamples=100)

    #定义模型输入特征的名称
    model_feature_names = [
        'mGPP',
        'SIF*LST',
        'SIF*Precip',
        'SIF*SM',
        'SIF*NIRv',
        'SIF²',
        'SIF'
    ]

    shap_df = pd.DataFrame(shap_values, columns=model_feature_names)

    raw_feature_shap = {}
    raw_feature_shap['LST'] = shap_df['SIF*LST'].abs().mean()
    raw_feature_shap['Precip'] = shap_df['SIF*Precip'].abs().mean()
    raw_feature_shap['SM'] = shap_df['SIF*SM'].abs().mean()
    raw_feature_shap['NIRv'] = shap_df['SIF*NIRv'].abs().mean()
    raw_feature_shap['SIF'] = shap_df['SIF²'].abs().mean()


    # 转换为DataFrame便于绘图
    raw_shap_df = pd.DataFrame({
        'Feature': list(raw_feature_shap.keys()),
        'SHAP_Importance': list(raw_feature_shap.values())
    }).sort_values('SHAP_Importance', ascending=False)

    colors = ['#8E9AAF', '#A2B1CB', '#B8C5E6', '#C9D3F0', '#D4DCF5']
    #colors = ['#0072B2', '#009E73', '#D55E00', '#CC79A7', '#56B4E9']

    # 设置全局字体为罗马字体，并统一调整字体大小
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['mathtext.fontset'] = 'stix'  # 数学字体也设置为Times风格
    plt.rcParams['axes.labelsize'] = 18  # 坐标轴标签大小
    plt.rcParams['xtick.labelsize'] = 15  # x轴刻度数字大小
    plt.rcParams['ytick.labelsize'] = 15  # y轴刻度数字大小

    # 绘制原始特征的SHAP贡献度柱状图
    plt.figure(figsize=(10, 6))
    plt.bar(
        raw_shap_df['Feature'],
        raw_shap_df['SHAP_Importance'],
        color=colors[:len(raw_shap_df)],
        width=0.6,  # 柱子宽度（0-1）
        edgecolor='white',  # 柱子边框（增加立体感）
        linewidth=1.5
    )
    plt.xlabel('Raw Features')
    plt.ylabel('Average SHAP Importance')
    #plt.title('SHAP Contribution of Raw Features')
    plt.tight_layout()
    plt.savefig("shap_raw_features_bar.png", dpi=300)
    plt.show()

    return np.array([r2, rmse, nrmse])

# #机理模型结合线性规划算法
# def lr_lasso(train_path, test_path):
#     train_array = np.load(train_path)
#     train_mGPP = train_array[:, 8]
#     train_LST = train_array[:, 1]
#     train_precip = train_array[:, 4]
#     train_SM = train_array[:, 5]
#     train_SIF = train_array[:, 6]
#     train_NIRv = train_array[:, 3]
#     train_mech_para = train_mGPP / train_SIF
#     X_train = np.column_stack((train_mGPP, train_SIF * train_LST, train_SIF * train_precip, train_SIF * train_SM, train_SIF * train_NIRv, train_SIF * train_SIF, train_SIF))
#     #X_train = train_mGPP.reshape(-1, 1)
#     y_train = train_array[:, 7]
#
#     test_array = np.load(test_path)
#     test_mGPP = test_array[:, 8]
#     test_LST = test_array[:, 1]
#     test_precip = test_array[:, 4]
#     test_SM = test_array[:, 5]
#     test_SIF = test_array[:, 6]
#     test_NIRv = test_array[:, 3]
#     test_mech_para = test_mGPP / test_SIF
#     X_test = np.column_stack((test_mGPP, test_SIF * test_LST, test_SIF * test_precip, test_SIF * test_SM, test_SIF * test_NIRv, test_SIF * test_SIF, test_SIF))
#     #X_test = test_mGPP.reshape(-1, 1)
#     y_test = test_array[:, 7]
#
#     # 创建二次多项式特征
#     scaler = StandardScaler()
#     X_train = scaler.fit_transform(X_train)
#     X_test = scaler.fit_transform(X_test)
#
#     # 定义Lasso模型和参数网格
#     param_grid = {
#         'alpha': [0.001, 0.01, 0.1, 1, 10, 100],  # 正则化强度 [0.001, 0.01, 0.1, 1, 10, 100]
#         #'fit_intercept': [True, False],  # 是否拟合截距
#         'max_iter': [1000, 5000, 10000],  # 最大迭代次数
#         'tol': [1e-4, 1e-3, 1e-2],  # 优化容忍度
#         #'selection': ['cyclic', 'random']  # 权重更新方式
#     }
#
#     # 创建Lasso回归模型
#     lasso = Lasso(random_state=42)
#
#     # 使用GridSearchCV进行参数调优
#     grid_search = GridSearchCV(
#         estimator=lasso,
#         param_grid=param_grid,
#         scoring='r2',
#         cv=5,  # 5折交叉验证
#         n_jobs=-1,  # 使用所有CPU核心
#     )
#
#     #print('start searching......')
#     # 执行参数搜索
#     grid_search.fit(X_train, y_train)
#
#     # 输出最佳参数和最佳模型性能
#     print("最佳参数:", grid_search.best_params_)
#     #print("最佳交叉验证MSE:", -grid_search.best_score_)
#
#     # 使用最佳模型进行预测
#     best_lasso = grid_search.best_estimator_
#
#     # 在测试集上进行预测
#     y_pred = best_lasso.predict(X_test)
#
#     r2 = r2_score(y_test, y_pred)
#     #print('r平方：', r2)
#     rmse = np.sqrt(mean_squared_error(y_test, y_pred))
#     #print('rmse:', rmse)
#     nrmse = rmse / np.std(y_test)
#     #print('nrmse:', nrmse)
#
#     return np.array([r2, rmse, nrmse])
#
# def lr_elastic(train_path, test_path):
#     train_array = np.load(train_path)
#     train_mGPP = train_array[:, 8]
#     train_LST = train_array[:, 1]
#     train_precip = train_array[:, 4]
#     train_SM = train_array[:, 5]
#     train_SIF = train_array[:, 6]
#     train_NIRv = train_array[:, 3]
#     train_mech_para = train_mGPP / train_SIF
#     X_train = np.column_stack((train_mGPP, train_SIF * train_LST, train_SIF * train_precip, train_SIF * train_SM, train_SIF * train_NIRv, train_SIF * train_SIF, train_SIF))
#     #X_train = train_mGPP.reshape(-1, 1)
#     y_train = train_array[:, 7]
#
#     test_array = np.load(test_path)
#     test_mGPP = test_array[:, 8]
#     test_LST = test_array[:, 1]
#     test_precip = test_array[:, 4]
#     test_SM = test_array[:, 5]
#     test_SIF = test_array[:, 6]
#     test_NIRv = test_array[:, 3]
#     test_mech_para = test_mGPP / test_SIF
#     X_test = np.column_stack((test_mGPP, test_SIF * test_LST, test_SIF * test_precip, test_SIF * test_SM, test_SIF * test_NIRv, test_SIF * test_SIF, test_SIF))
#     #X_test = test_mGPP.reshape(-1, 1)
#     y_test = test_array[:, 7]
#
#     # 创建二次多项式特征
#     scaler = StandardScaler()
#     X_train = scaler.fit_transform(X_train)
#     X_test = scaler.fit_transform(X_test)
#
#     # 定义Lasso模型和参数网格
#     param_grid = {
#         'alpha': [0.0001, 0.001, 0.01, 0.1, 1, 10, 100],  # 正则化强度
#         'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1],  # L1比例(1表示Lasso, 0表示Ridge)
#         'max_iter': [5000, 10000],
#         'selection': ['cyclic', 'random']
#     }
#
#     # 使用GridSearchCV进行参数调优
#     grid_search = GridSearchCV(
#         estimator=ElasticNet(random_state=42),
#         param_grid=param_grid,
#         scoring='r2',
#         cv=5,  # 5折交叉验证
#         n_jobs=-1,  # 使用所有CPU核心
#     )
#
#     #print('start searching......')
#     # 执行参数搜索
#     grid_search.fit(X_train, y_train)
#
#     # 输出最佳参数和最佳模型性能
#     #print("最佳参数:", grid_search.best_params_)
#     #print("最佳交叉验证MSE:", -grid_search.best_score_)
#
#     # 使用最佳模型进行预测
#     best_model = grid_search.best_estimator_
#
#     # 在测试集上进行预测
#     y_pred = best_model.predict(X_test)
#
#     r2 = r2_score(y_test, y_pred)
#     #print('r平方：', r2)
#     rmse = np.sqrt(mean_squared_error(y_test, y_pred))
#     #print('rmse:', rmse)
#     nrmse = rmse / np.std(y_test)
#     #print('nrmse:', nrmse)
#
#     return np.array([r2, rmse, nrmse])
#
# #机理模型结合线性规划算法
# def lr_ridge(train_path, test_path):
#     train_array = np.load(train_path)
#     train_mGPP = train_array[:, 8]
#     train_LST = train_array[:, 1]
#     train_precip = train_array[:, 4]
#     train_SM = train_array[:, 5]
#     train_SIF = train_array[:, 6]
#     train_NIRv = train_array[:, 3]
#     train_mech_para = train_mGPP / train_SIF
#     X_train = np.column_stack((train_mGPP, train_SIF * train_LST, train_SIF * train_precip, train_SIF * train_SM, train_SIF * train_NIRv, train_SIF * train_SIF, train_SIF))
#     #X_train = train_mGPP.reshape(-1, 1)
#     y_train = train_array[:, 7]
#
#     test_array = np.load(test_path)
#     test_mGPP = test_array[:, 8]
#     test_LST = test_array[:, 1]
#     test_precip = test_array[:, 4]
#     test_SM = test_array[:, 5]
#     test_SIF = test_array[:, 6]
#     test_NIRv = test_array[:, 3]
#     test_mech_para = test_mGPP / test_SIF
#     X_test = np.column_stack((test_mGPP, test_SIF * test_LST, test_SIF * test_precip, test_SIF * test_SM, test_SIF * test_NIRv, test_SIF * test_SIF, test_SIF))
#     #X_test = test_mGPP.reshape(-1, 1)
#     y_test = test_array[:, 7]
#
#     # 创建二次多项式特征
#     scaler = StandardScaler()
#     X_train = scaler.fit_transform(X_train)
#     X_test = scaler.fit_transform(X_test)
#
#     # 定义Ridge模型和参数网格
#     param_grid = {
#         'alpha': [0.001, 0.01, 0.1, 1, 10, 100],  # 正则化强度
#         'solver': ['auto', 'svd', 'cholesky', 'lsqr', 'sparse_cg', 'sag', 'saga'],  # 求解器
#         'max_iter': [1000, 5000, 10000]  # 最大迭代次数
#     }
#
#     # 创建Ridge回归模型
#     ridge = Ridge(random_state=42)
#
#     # 使用GridSearchCV进行参数调优
#     grid_search = GridSearchCV(
#         estimator=ridge,
#         param_grid=param_grid,
#         cv=5,  # 5折交叉验证
#         n_jobs=-1,  # 使用所有CPU核心
#     )
#
#     # print('start searching......')
#     # 执行参数搜索
#     grid_search.fit(X_train, y_train)
#
#     # 输出最佳参数和最佳模型性能
#     # print("最佳参数:", grid_search.best_params_)
#     # print("最佳交叉验证MSE:", -grid_search.best_score_)
#
#     # 使用最佳模型进行预测
#     best_ridge = grid_search.best_estimator_
#
#     # 在测试集上进行预测
#     y_pred = best_ridge.predict(X_test)
#
#     r2 = r2_score(y_test, y_pred)
#     #print('r平方：', r2)
#     rmse = np.sqrt(mean_squared_error(y_test, y_pred))
#     #print('rmse:', rmse)
#     nrmse = rmse / np.std(y_test)
#     #print('nrmse:', nrmse)
#
#     return np.array([r2, rmse, nrmse])
#
# #机理模型结合线性规划算法,用于生成空间图，只用于2015年
# def lr_space_figure(train_path, test_path, year, month):
#     train_array = np.load(train_path)
#     train_mGPP = train_array[:, 8]
#     train_LST = train_array[:, 1]
#     train_precip = train_array[:, 4]
#     train_SM = train_array[:, 5]
#     train_SIF = train_array[:, 6]
#     train_NIRv = train_array[:, 3]
#     train_mech_para = train_mGPP / train_SIF
#     X_train = np.column_stack((train_mGPP, train_SIF * train_LST, train_SIF * train_precip, train_SIF * train_SM, train_SIF * train_NIRv, train_SIF * train_SIF, train_SIF))
#     #X_train = train_mGPP.reshape(-1, 1)
#     y_train = train_array[:, 7]
#
#     test_array = np.load(test_path)
#     test_mGPP = test_array[:, 8]
#     test_LST = test_array[:, 1]
#     test_precip = test_array[:, 4]
#     test_SM = test_array[:, 5]
#     test_SIF = test_array[:, 6]
#     test_NIRv = test_array[:, 3]
#     test_mech_para = test_mGPP / test_SIF
#     X_test = np.column_stack((test_mGPP, test_SIF * test_LST, test_SIF * test_precip, test_SIF * test_SM, test_SIF * test_NIRv, test_SIF * test_SIF, test_SIF))
#     #X_test = test_mGPP.reshape(-1, 1)
#     y_test = test_array[:, 7]
#
#     # 创建二次多项式特征
#     scaler = StandardScaler()
#     X_train = scaler.fit_transform(X_train)
#     X_test = scaler.fit_transform(X_test)
#
#     # 训练线性回归模型
#     model = LinearRegression()
#     model.fit(X_train, y_train)
#
#     # 在测试集上进行预测
#     y_pred = model.predict(X_test)
#     # 输出模型的系数（与多项式特征相对应）
#     x = train_array[:, -2]
#     y = train_array[:, -1]
#     draw_space_figure(y_pred, x, y, year, month)
#
#     r2 = r2_score(y_test, y_pred)
#     #print('r平方：', r2)
#     rmse = np.sqrt(mean_squared_error(y_test, y_pred))
#     #print('rmse:', rmse)
#     nrmse = rmse / np.std(y_test)
#     #print('nrmse:', nrmse)
#
#     return np.array([r2, rmse, nrmse])

#生成预测GPP的空间图np数组
def draw_space_figure(y_pred, x_array, y_array, year, month):
    output_array = np.full((181, 221), np.nan)
    for index in range(len(y_pred)):
        x = int(x_array[index])
        y = int(y_array[index])
        pred_GPP = y_pred[index]
        output_array[x][y] = pred_GPP
    np.save(f'../figure/space_figure_{year}_{month}', output_array)

def crossvalidation():
    for month in range(2, 7):
        result_np = np.empty((0, 3))
        for year in range(2007, 2015):
            #print(month, year)
            if year == 2008 and month == 2:
                print('empty month, exist')
            else:
                #print(month, year)
                train_path = f'../train_test_data/train_{year}_{month}.npy'
                test_path = f'../train_test_data/test_{year}_{month}.npy'
                np_array = lr(train_path, test_path)
                #np_array = lr_lasso(train_path, test_path)
                #np_array = lr_elastic(train_path, test_path)
                #np_array = lr_ridge(train_path, test_path)
                #np_array = lr_fesc(train_path, test_path)
                #np_array = lr_fesc_lasso(train_path, test_path)
                #print(month, year, np_array[0], np_array[1])
                result_np = np.vstack((result_np, np_array))
        column_means = np.mean(result_np, axis=0)
        print(f'{column_means[0]:.3f}', f'{column_means[1]:.3f}')

def lr_2015():
    for month in range(5, 6):
        train_path = f'../2015_data/train_2015_{month}.npy'
        test_path = f'../2015_data/test_2015_{month}.npy'
        np_array = lr(train_path, test_path)
        #np_array = lr_lasso(train_path, test_path)
        #np_array = lr_ridge(train_path, test_path)
        #np_array = lr_space_figure(train_path, test_path, month)
        #np_array = lr_fesc(train_path, test_path)
        print(f'month: {month}', np_array)

def lr_each_year(year_begin, year_end, month_begin, month_end):
    for year in range(year_begin, year_end+1):
        for month in range(month_begin, month_end+1):
            print(year, month)
            train_path = f'../train_test_data/train_{year}_{month}.npy'
            test_path = f'../train_test_data/train_{year}_{month}.npy'
            np_array = lr_space_figure(train_path, test_path, year, month)

#lr('../train_test_data/train_2009_2.npy', '../train_test_data/test_2009_2.npy')
#crossvalidation()

lr_2015()
#lr_each_year(2007, 2010, 3, 5)

if __name__ == "__main__":
    crossvalidation()