import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns

def plot_boxplot(data, biens, title):
    for b in biens:
        plt.figure(figsize=(8,5))
        sns.boxplot(x=data[b])
        plt.title(f'{title} - {b}')
        plt.show()
#Bài 1
def bai_1():
    df_1 = pd.read_csv("C:\\FPT Polytechnic\\Tiền xử lý dữ liệu\\Labs\\Lab2\\ITA105_Lab_2_Housing.csv")
    print('Kích thước của Housing:', df_1.shape)
    print('Các cột trong Housing:', df_1.columns)
    print(df_1.info())
    print(df_1.describe())
    #Boxplot cho các biến
    biens = ['gia', 'dien_tich', 'so_phong'] 

    plot_boxplot(df_1, biens, 'Boxplot ban đầu')
    #Scatter plot
    plt.figure(figsize=(8,6)) 
    sns.scatterplot(x='dien_tich', y='gia', data=df_1) 
    plt.title('Scatterplot: Diện tích vs Giá') 
    plt.xlabel('Diện tích (m²)') 
    plt.ylabel('Giá nhà') 
    plt.show()
    #Tính ngoại lệ bằng IQR
    for b in biens:
        Q1 = df_1[b].quantile(0.25)
        Q3 = df_1[b].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = df_1[(df_1[b] < lower_bound) | (df_1[b] > upper_bound)]
        print(f'Theo công thức IQR, biến {b} có {len(outliers)} ngoại lệ')
    #Tính ngoại lệ bằng Z-score
    for b in biens:
        z_scores = np.abs(stats.zscore(df_1[b]))
        outliers = df_1[z_scores > 3]
        print(f'Theo công thức Z-score, biến {b} có {len(outliers)} ngoại lệ')
    #Xử lý ngoại lệ bằng cách giữ nguyên
    df_keep = df_1.copy()
    print("Giữ nguyên dữ liệu:", df_keep.shape)
    #Xử lý ngoại lệ bằng cách loại bỏ với IQR
    df_remove_iqr = df_1.copy()
    for b in biens:
        Q1 = df_remove_iqr[b].quantile(0.25)
        Q3 = df_remove_iqr[b].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df_remove_iqr = df_remove_iqr[
            (df_remove_iqr[b] >= lower) &
            (df_remove_iqr[b] <= upper)
        ]
    print("Sau khi loại bỏ (IQR):", df_remove_iqr.shape)
    #Xử lý ngoại lệ bằng cách loại bỏ với Z-score
    df_remove_z = df_1.copy()
    for b in biens:
        z = np.abs(stats.zscore(df_remove_z[b]))
        df_remove_z = df_remove_z[z <= 3]
    print("Sau khi loại bỏ (Z-score):", df_remove_z.shape)
    #Boxplot cho từng cách loại bỏ
    plot_boxplot(df_keep, biens, 'Giữ nguyên')
    plot_boxplot(df_remove_iqr, biens, 'Loại bỏ ngoại lệ (IQR)')
    plot_boxplot(df_remove_z, biens, 'Loại bỏ ngoại lệ (Z-score)')

#Bài 2
def bai_2():
    df_2 = pd.read_csv("C:\\FPT Polytechnic\\Tiền xử lý dữ liệu\\Labs\\Lab2\\ITA105_Lab_2_Iot.csv")
    # Chuyển timestamp sang datetime
    df_2['timestamp'] = pd.to_datetime(df_2['timestamp'])
    # Set index
    df_2 = df_2.set_index('timestamp')
    print(df_2.shape)
    print("Missing values:\n", df_2.isnull().sum())
    plt.figure(figsize=(12,6))

    for sensor in df_2['sensor_id'].unique():
        data_sensor = df_2[df_2['sensor_id'] == sensor]
        plt.plot(data_sensor.index, data_sensor['temperature'], label=f'Sensor {sensor}')

    plt.legend()
    plt.title("Temperature theo thời gian")
    plt.xlabel("Time")
    plt.ylabel("Temperature")
    plt.show()

    outliers_rolling = pd.Series(False, index=df_2.index)

    for sensor in df_2['sensor_id'].unique():
        data = df_2[df_2['sensor_id'] == sensor]
        rolling_mean = data['temperature'].rolling(window=10).mean()
        rolling_std = data['temperature'].rolling(window=10).std()
        upper = rolling_mean + 3 * rolling_std
        lower = rolling_mean - 3 * rolling_std
        mask = (data['temperature'] > upper) | (data['temperature'] < lower)
        outliers_rolling.loc[data.index] = mask
    print("Outlier Rolling:", outliers_rolling.sum())

    outliers_z = pd.Series(False, index=df_2.index)
    for sensor in df_2['sensor_id'].unique():
        data = df_2[df_2['sensor_id'] == sensor]
        z = np.abs(stats.zscore(data[['temperature','pressure','humidity']]))
        mask = (z > 3).any(axis=1)
        mask = pd.Series(mask, index=data.index)
        outliers_z.loc[data.index] = mask
    print("Outlier Z-score:", outliers_z.sum())

    plt.figure(figsize=(10,6))
    sns.boxplot(data=df_2[['temperature','pressure','humidity']])
    plt.title("Boxplot các biến")
    plt.show()

    # temp vs pressure
    plt.figure(figsize=(8,6))
    sns.scatterplot(
        x=df_2['temperature'],
        y=df_2['pressure'],
        hue=outliers_z,
        palette={True:'red', False:'blue'}
    )
    plt.title("Temperature vs Pressure")
    plt.show()

    # pressure vs humidity
    plt.figure(figsize=(8,6))
    sns.scatterplot(
        x=df_2['pressure'],
        y=df_2['humidity'],
        hue=outliers_z,
        palette={True:'red', False:'blue'}
    )
    plt.title("Pressure vs Humidity")
    plt.show()

    # IQR
    Q1 = df_2[['temperature','pressure','humidity']].quantile(0.25)
    Q3 = df_2[['temperature','pressure','humidity']].quantile(0.75)
    IQR = Q3 - Q1
    outliers_iqr = ((df_2[['temperature','pressure','humidity']] < (Q1 - 1.5*IQR)) |
                    (df_2[['temperature','pressure','humidity']] > (Q3 + 1.5*IQR)))
    print("Outlier IQR:", outliers_iqr.any(axis=1).sum())
    print("Outlier Rolling:", outliers_rolling.sum())
    print("Outlier Z-score:", outliers_z.sum())
    
    df_interp = df_2.copy()
    # đảm bảo cột là numeric
    cols = ['temperature','pressure','humidity']
    df_interp[cols] = df_interp[cols].apply(pd.to_numeric, errors='coerce')
    # thay outlier thành NaN
    df_interp.loc[outliers_z, cols] = np.nan
    # interpolate theo thời gian
    df_interp[cols] = df_interp[cols].interpolate(method='time')
    print(df_interp.isnull().sum())
    plt.figure(figsize=(12,6))
    for sensor in df_interp['sensor_id'].unique():
        data = df_interp[df_interp['sensor_id'] == sensor]
        plt.plot(data.index, data['temperature'], label=f'Sensor {sensor}')
    plt.legend()
    plt.title("Temperature sau xử lý")
    plt.show()

#Bài 3
def bai_3():
    df_3 = pd.read_csv("C:\\FPT Polytechnic\\Tiền xử lý dữ liệu\\Labs\\Lab2\\ITA105_Lab_2_Ecommerce.csv")
    print(df_3.columns)
    print(df_3.info())
    print(df_3.describe())
    biens = ['price', 'quantity', 'rating']
    plot_boxplot(df_3, biens, 'Boxplot ban đầu')
    #Tính ngoại lệ bằng IQR
    for b in biens:
        Q1 = df_3[b].quantile(0.25)
        Q3 = df_3[b].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = df_3[(df_3[b] < lower_bound) | (df_3[b] > upper_bound)]
        print(f'Theo công thức IQR, biến {b} có {len(outliers)} ngoại lệ sau:')
        print(outliers)
    #Tính ngoại lệ bằng Z-score
    for b in biens:
        z_scores = np.abs(stats.zscore(df_3[b]))
        outliers_z = df_3[z_scores > 3]
        print(f'Theo công thức Z-score, biến {b} có {len(outliers_z)} ngoại lệ sau:')
        print(outliers_z)
    plt.figure(figsize=(8,6)) 
    sns.scatterplot(x='price', y='quantity', data=df_3) 
    plt.title('Scatterplot: Price vs Quantity') 
    plt.xlabel('Price') 
    plt.ylabel('Quantity') 
    plt.show()
    #Xử lý ngoại lệ bằng clipping với IQR
    df_clip_iqr = df_3.copy()
    for b in biens:
        Q1 = df_clip_iqr[b].quantile(0.25)
        Q3 = df_clip_iqr[b].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df_clip_iqr[b] = df_clip_iqr[b].clip(lower, upper)
    print("Sau khi clipping (IQR):", df_clip_iqr.shape)
    plot_boxplot(df_clip_iqr, biens, 'Clipping (IQR)')
    plt.figure(figsize=(8,6)) 
    sns.scatterplot(x='price', y='quantity', data=df_clip_iqr) 
    plt.title('Scatterplot: Price vs Quantity') 
    plt.xlabel('Price') 
    plt.ylabel('Quantity') 
    plt.show()

#Bài 4
def bai_4():
    df_1 = pd.read_csv("C:\\FPT Polytechnic\\Tiền xử lý dữ liệu\\Labs\\Lab2\\ITA105_Lab_2_Housing.csv")
    df_2 = pd.read_csv("C:\\FPT Polytechnic\\Tiền xử lý dữ liệu\\Labs\\Lab2\\ITA105_Lab_2_Iot.csv")
    df_3 = pd.read_csv("C:\\FPT Polytechnic\\Tiền xử lý dữ liệu\\Labs\\Lab2\\ITA105_Lab_2_Ecommerce.csv")
    housing_vars = df_1[['dien_tich','gia']]
    z_housing = np.abs((housing_vars - housing_vars.mean()) / housing_vars.std())
    housing_outliers = (z_housing > 3).any(axis=1)
    print("Housing - Số outlier multivariate:", housing_outliers.sum())
    plt.figure(figsize=(8,6))
    plt.scatter(df_1['dien_tich'], df_1['gia'], alpha=0.5)
    plt.scatter(df_1.loc[housing_outliers,'dien_tich'],
                df_1.loc[housing_outliers,'gia'],
                color='red')
    plt.xlabel("Diện tích")
    plt.ylabel("Giá")
    plt.title("Housing Multivariate Outlier")
    plt.show()

    iot_vars = df_2[['temperature','pressure']]
    z_iot = np.abs((iot_vars - iot_vars.mean()) / iot_vars.std())
    iot_outliers = (z_iot > 3).any(axis=1)
    print("IoT - Số outlier multivariate:", iot_outliers.sum())
    plt.figure(figsize=(8,6))
    plt.scatter(df_2['temperature'], df_2['pressure'], alpha=0.5)
    plt.scatter(df_2.loc[iot_outliers,'temperature'],
                df_2.loc[iot_outliers,'pressure'],
                color='red')
    plt.xlabel("Temperature")
    plt.ylabel("Pressure")
    plt.title("IoT Multivariate Outlier")
    plt.show()

    ecom_vars = df_3[['price','quantity','rating']]
    z_ecom = np.abs((ecom_vars - ecom_vars.mean()) / ecom_vars.std())
    ecom_outliers = (z_ecom > 3).any(axis=1)
    print("E-commerce - Số outlier multivariate:", ecom_outliers.sum())
    sns.pairplot(df_3[['price','quantity','rating']])
    plt.show()

    z_gia = np.abs((df_1['gia'] - df_1['gia'].mean()) / df_1['gia'].std())
    uni_outliers = z_gia > 3
    print("Univariate outliers:", uni_outliers.sum())
    print("Multivariate outliers:", housing_outliers.sum())
    # Univariate:
    # Phát hiện điểm bất thường riêng lẻ theo từng biến.
    # Có thể bỏ sót điểm có quan hệ bất thường giữa các biến.
    # Multivariate: Phát hiện điểm có mối quan hệ bất thường giữa nhiều biến.



