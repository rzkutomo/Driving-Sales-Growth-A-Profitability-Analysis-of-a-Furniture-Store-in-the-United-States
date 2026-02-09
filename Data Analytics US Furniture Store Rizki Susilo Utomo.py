# %% [markdown]
## Business Context

#### Perusahaan Toko Furniture ingin memahami faktor-faktor yang memengaruhi Sales dan Profit agar dapat meningkatkan pendapatan dan menjaga margin. Beberapa hal yang menjadi fokus adalah:

##### 1. Quantity-> Apakah jumlah produk yang terjual secara langsung memengaruhi total Sales?
##### 2. Discount-> Apakah pemberian diskon berdampak negatif terhadap Profit, terutama di kategori dengan margin tipis?
##### 3. Sub-Category-> Apakah ada perbedaan performa Sales antar Sub-Category produk?

## Problem Statement:
##### Perusahaan mengalami fluktuasi Sales dan Profit di beberapa kategori.

## Beberapa pertanyaan bisnis yang ingin dijawab:

##### 1. Apakah menaikkan Quantity penjualan akan meningkatkan Sales secara signifikan?
##### 2. Apakah diskon yang diberikan terlalu besar sehingga menurunkan Profit?
##### 3. Apakah rata-rata Sales berbeda antar Sub-Category, sehingga strategi pemasaran perlu disesuaikan per kategori?

#### Tujuan Project:
##### 1. Mengevaluasi hubungan antara Quantity, Discount, dan Sub-Category dengan Sales dan Profit menggunakan regresi linear.
##### 2. Memberikan insight untuk pricing strategy, promosi, dan pengelolaan produk berdasarkan hasil analisis.






# %%
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import ticker

df = pd.read_csv(r"C:\Users\ASUS\Data Set\Furniture sales GOOD\Super_Store_data.csv", 
                 encoding="latin1")  # bisa ganti 'cp1252' kalau latin1 error
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', '{:.2f}'.format)
df



# %%
df.head()



# %%
df.tail()
dfc=df.copy()
print(dfc.columns)



# %% [markdown]
## Data Formating And Preparation
info_dfc = pd.DataFrame({
    "Column": dfc.columns,
    "Data Type": dfc.dtypes,
    "Total Rows": len(dfc),
    "Missing": dfc.isnull().sum(),
    "% Missing": (dfc.isnull().sum()/len(dfc)*100).round(2),
    "Unique Values": [dfc[col].nunique() for col in dfc.columns],
    "Unique Sample": [list(dfc[col].unique()[:5]) for col in dfc.columns]
    })
info_dfc



# %%[markdown]
### Cleaning the Data

# %%
dfc.dtypes



# %%
dfc.isna().sum()    



# %%
dfc.duplicated().sum()



# %%[markdown]
##### drop the Row ID because is an useless

##### drop the country column becaue has an one value

##### drop the Category column because has an one value

##### drop the Order ID column becaude useless in analysis


# %%
# Formatting Postal Code column 
dfc['Postal Code'] = dfc['Postal Code'].astype(str)
dfc['Row ID'] = dfc['Row ID'].astype(str)
dfc.dtypes



# %%
#Formating date columns
dfc['Order Date'] = pd.to_datetime(dfc['Order Date'])
dfc['Ship Date'] = pd.to_datetime(dfc['Ship Date'])



# %%
dfc.drop(columns=['Row ID', 'Product ID', 'Country', 'Category', 'Ship Date', 'Postal Code'], inplace=True)
dfc

# %%
##dfc.drop(columns=['Country', 'Category','Order ID'], inplace=True)
##dfc

# %%
# convert again to date format(nake sure already datetime format)
df['Order Date'] = pd.to_datetime(df['Order Date'], errors='coerce', infer_datetime_format=True)
df['Ship Date'] = pd.to_datetime(df['Ship Date'], errors='coerce', infer_datetime_format=True)



# %%
dfc.dtypes


# %%
dfc['Profit Ratio'] = np.where(
    dfc['Sales'] != 0,
    dfc['Profit'] / dfc['Sales'],
    0
)


# %%
dfc['Order Year'] = dfc['Order Date'].dt.year




# %%
dfc['Order Month'] = dfc['Order Date'].dt.month



# %%
##dfc['Shipping Duration'] = (
    ##dfc['Ship Date'] - dfc['Order Date']
##).dt.days




# %%
dfc = dfc.sort_values('Order Date')
dfc.head()

# %%
dfc.dtypes


# %% [markdown]
## Data Formating And Preparation
info_dfc = pd.DataFrame({
    "Column": dfc.columns,
    "Data Type": dfc.dtypes,
    "Total Rows": len(dfc),
    "Missing": dfc.isnull().sum(),
    "% Missing": (dfc.isnull().sum()/len(dfc)*100).round(2),
    "Unique Values": [dfc[col].nunique() for col in dfc.columns],
    "Unique Sample": [list(dfc[col].unique()[:5]) for col in dfc.columns]
    })
info_dfc

# %%
new_file = 'Furniture_Store_Cleaned_Data(Latest).CSV'
dfc.to_csv(rf"C:\Users\ASUS\Data Set\Furniture sales GOOD\Cleaned Data\{new_file}",index=False)
print(f"file is saved as : {new_file}")



# %%
dfc = dfc.sort_values('Order Date')
dfc.head()

# %%
#dfc.drop(columns=['Country'], inplace=True)
#dfc

# %%
dfcc=dfc.copy()
print(dfc.columns)


# %%
# time series subset
ts_subset = ["Order Date", "Ship Mode", "Segment", "Sub-Category", 
             "Sales", "Quantity", "Discount", "Profit"]
Tdf = dfcc[ts_subset]
print(dfcc.columns)





# %% [markdown]
## Exploratory Data Analysis and Visualisation



# %%
import pandas as pd
from scipy import stats
import numpy as np

# 1. Pilih kolom numerik
num_cols = dfc.select_dtypes(include=['int64', 'float64']).columns

# 2. Descriptive statistics
desc_stats = dfc[num_cols].describe().transpose()

# 3. Normality test (Shapiro–Wilk)
results = []
for col in num_cols:
    stat, p = stats.shapiro(dfc[col])
    results.append([col, stat, p, p > 0.05])

normal_df = pd.DataFrame(
    results,
    columns=['column', 'shapiro_stat', 'p_value', 'normal?']
).set_index('column')

# 4. Outlier detection (IQR method)
outlier_results = []
total_rows = len(dfc)  # total baris dataset
for col in num_cols:
    Q1 = dfc[col].quantile(0.25)
    Q3 = dfc[col].quantile(0.75)
    IQR = Q3 - Q1
    outlier_condition = (dfc[col] < Q1 - 1.5*IQR) | (dfc[col] > Q3 + 1.5*IQR)
    outlier_count = outlier_condition.sum()
    outlier_pct = (outlier_count / total_rows) * 100  # persentase
    outlier_results.append([col, outlier_count, outlier_pct, outlier_count > 0])  # pindah outlier? ke terakhir

outlier_df = pd.DataFrame(
    outlier_results,
    columns=['column', 'outlier count', 'outlier %', 'outlier?']  # urutan kolom
).set_index('column')

# 5. Merge descriptive stats + normality + outlier info
final_df = desc_stats.merge(normal_df, left_index=True, right_index=True)\
                     .merge(outlier_df, left_index=True, right_index=True)

final_df



# %%
dfc.dtypes



# %%
#segmentation
plt.figure(figsize=(14,8))
sns.barplot(x='Segment', y='Sales', data=dfc, palette = 'mako')
plt.title('Sales by segment')
plt.show()



# %%
# Aggregate sales data by product
top_products = dfc.groupby('Product Name')['Sales'].sum().reset_index()

# Sort products by total sales in descending order
top_products = top_products.sort_values(by='Sales', ascending=False)

# Display top 10 products
top_10_products = top_products.head(10)
print("Top 10 Selling Products:")
print(top_10_products)




# %%
# 1. Countplot of Ship Mode
plt.figure(figsize=(8, 6))
sns.countplot(x='Ship Mode', data=dfc, palette = 'crest')
plt.title('Count Orders by Ship Mode')
plt.show()



# %%
plt.Figure
sns.barplot(x='Sales', y='Product Name', data=top_10_products, palette='crest')
plt.xlabel('Total Sales')
plt.ylabel('Product Name')
plt.title('Top 10 Selling Products ')
plt.show()




# %%
#Aggregate sales data by region
region_sales = dfc.groupby('Region')['Sales'].sum().reset_index()

#Plot region-wise sales
plt.figure(figsize=(10, 6))
sns.barplot(x='Region', y='Sales', data=region_sales,palette='crest')
plt.xlabel('Region')
plt.ylabel('Total Sales')
plt.title('Total Sales by Region')
plt.show()


# %%
dfc['City'].value_counts()



# %%
#agregate sales data by city
city_sales = dfc.groupby('State')['Sales'].sum().reset_index()

#sort cities by total sales in descending order
city_sales = city_sales.sort_values(by='Sales', ascending=False)    

#select top N cities
top_n = 10
top_cities = city_sales.head(top_n)

#plot Total Sales by Region
plt.figure(figsize=(12, 8))
sns.barplot(x='Sales', y='State', data=top_cities, palette='crest')   
plt.xlabel('Total Sales')
plt.ylabel('State')
plt.title(f'Top {top_n} States by Total Sales')
plt.show()



# %%
import pandas as pd
import matplotlib.pyplot as plt

# Hitung total profit per customer
customer_profit = dfc.groupby('Customer Name')['Sales'].sum().sort_values(ascending=False)

# Pilih top N pelanggan, misal top 20
top_customers = customer_profit.head(10)

# Plot bar chart
plt.figure(figsize=(12,6))
top_customers.plot(kind='bar', color='teal')
plt.ylabel('Total Sales')
plt.title('Top 10 Customers by Total Sales')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()




# %%
#agregate sales data by sub-category
sub_category_sales = dfc.groupby('Sub-Category')['Sales'].sum().reset_index()

#sort sub-categories by total sales in descending order
sub_category_sales = sub_category_sales.sort_values(by='Sales', ascending=False)    

#Plot Total Sales by Sub-Category
plt.figure(figsize=(12, 8))
sns.barplot(x='Sales', y='Sub-Category', data=sub_category_sales, palette='crest')   
plt.xlabel('Total Sales')
plt.ylabel('Sub-Category')
plt.title('Total Sales by Sub-Category')
plt.show()



# %%
#agegregate profit data by sub-category
sub_category_profit = dfc.groupby('Sub-Category')['Profit'].sum().reset_index()
#sort sub-categories by total profit in descending order
sub_category_profit = sub_category_profit.sort_values(by='Profit', ascending=False) 
#Plot Total Profit by Sub-Category
plt.figure(figsize=(12, 8))
sns.barplot(x='Profit', y='Sub-Category', data=sub_category_profit, palette='crest')
plt.xlabel('Total Profit')
plt.ylabel('Sub-Category')
plt.title('Total Profit by Sub-Category')
plt.show()



# %%
#agregate discount data by sub-category
sub_category_discount = dfc.groupby('Sub-Category')['Discount'].mean().reset_index()
#sort sub-categories by average discount in descending order
sub_category_discount = sub_category_discount.sort_values(by='Discount', ascending=False)
#Plot Average Discount by Sub-Category
plt.figure(figsize=(12, 8))
sns.barplot(x='Discount', y='Sub-Category', data=sub_category_discount, palette='crest')
plt.xlabel('Average Discount')
plt.ylabel('Sub-Category')
plt.title('Average Discount by Sub-Category')
plt.show()




# %%
print(dfc.columns.tolist())



# %%
import matplotlib.pyplot as plt
import seaborn as sns

categories = ["Ship Mode", "Segment", "Sub-Category","Region"]

plt.figure(figsize=(10, 8))  # sedikit lebih besar supaya label nggak numpuk

for idx, col in enumerate(categories, 1):
    plt.subplot(2, 2, idx)
    sns.countplot(x=col, data=dfc, palette='crest')
    
    plt.title(f'Countplot of {col}', fontsize=10)
    plt.xticks(rotation=45, ha='right')  # putar label supaya muat
    plt.ylabel('Count')  # beri label y-axis

plt.tight_layout()
plt.show()



# %%
dfc["Ship Mode"].value_counts()


# %%
dfc["Segment"].value_counts()



# %%
dfc["Sub-Category"].value_counts()



# %%
print(dfc.columns)



# %%
#distribution Histogram
num_cols = ['Sales', 'Quantity', 'Discount', 'Profit']  # ganti sesuai kolom di Tdf

fig, axes = plt.subplots(2, 2, figsize=(12,8))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    sns.histplot(dfc[col], bins=15, kde=True, ax=axes[i])
   

plt.tight_layout()
plt.show()


# %%
# %%
#Boxplot
money_cols = ['Sales', 'Quantity', 'Discount', 'Profit']

for col in money_cols:
    plt.figure(figsize = (15, 1))
    sns.boxplot(dfc[col], orient = "h")
    plt.title(col.title())
    plt.show()



# %% [markdown]
### Outlier Missing in %
# Ambil outlier % dari final_df
outlier_info = final_df[['outlier %']].copy()

# Filter kolom yang outlier % > 0
outlier_info = outlier_info[outlier_info['outlier %'] > 0] \
                               .sort_values(by='outlier %', ascending=False)

# Buat barplot horizontal
barplot = sns.barplot(
    data=outlier_info,
    x='outlier %',
    y=outlier_info.index,
    palette='Reds_r'
)

# Tambahkan annotation di batang
for i, val in enumerate(outlier_info['outlier %']):
    barplot.annotate(
        text=f'{val:.2f} %',
        xy=(val, i),           # posisi: di ujung batang
        xytext=(5, 0),         # geser dikit ke kanan
        textcoords='offset points',
        ha='left',
        va='center'
    )

# Styling
sns.despine()
barplot.spines['left'].set_color('#CCCCCC')
barplot.spines['bottom'].set_color('#CCCCCC')

barplot.xaxis.set_major_formatter(
    ticker.FuncFormatter(lambda x, y: f'{x:.2f}')
)

plt.xlabel('Total Missing in %')
plt.ylabel('Columns')
plt.title('Total Outlier Value', size=12, color='dimgrey')

plt.show()



# %%
# 2. Fill Outliers columns with median
dfc['Quantity'] = dfc['Quantity'].fillna(dfc['Quantity'].median())



# %%[markdown]
### Correlation




# %%
sns.pairplot(Tdf, hue = "Segment", diag_kind = "kde")


# %%
sns.pairplot(Tdf, hue = "Sub-Category", diag_kind = "kde")



# %%
corr = dfc.corr(numeric_only=True)
sns.set_style("whitegrid")
plt.figure(figsize=(12, 8))
sns.heatmap(corr, annot=True, cmap='magma', fmt='.2f', linewidths=0.5)
plt.title('Correlation Matrix')
plt.show()


# %%
corr_table = df.select_dtypes(include=['int64', 'float64'])

    
sns.set_style("whitegrid")
sales_corr_matrix = pd.DataFrame(corr_table.corr().T["Sales"].sort_values(ascending = False))
sns.heatmap(sales_corr_matrix, cmap = "magma", annot = True)
plt.title("Heatmap of Correlation between\neach variable and \"Sales\"", pad = 10.0);
plt.yticks(rotation=0)
plt.show()



# %% [markdown]
## One-Way ANOVA (Analysis of Variance)
def eta_squared(x, y):
    groups = [y[x == val] for val in np.unique(x)]
    f_val, p_val = stats.f_oneway(*groups)
    ss_between = sum([len(g) * (g.mean() - y.mean()) ** 2 for g in groups])
    ss_total = sum((y - y.mean()) ** 2)
    return ss_between / ss_total

categorical_cols = dfc.select_dtypes(include=['object', 'category']).columns
numeric_cols = dfc.select_dtypes(include='number').columns

rows = []
for cat in categorical_cols:
    for num in numeric_cols:
        try:
            eta = eta_squared(dfc[cat], dfc[num])
        except:
            eta = np.nan

        rows.append({
            'Categorical': cat,
            'Numeric': num,
            'EtaSquared': eta
        })

heatmap_df = pd.DataFrame(rows)
pivot = heatmap_df.pivot(index='Categorical', columns='Numeric', values='EtaSquared')

plt.figure(figsize=(14, 10))
sns.heatmap(pivot, annot=True, cmap='magma', fmt='.2f')
plt.title("Categorical vs Numeric (Eta Squared)")
plt.show()



# %%
sns.set_style("whitegrid")
sns.lmplot(
    data=dfc,
    x="Quantity",
    y="Sales",
    hue="Sub-Category",
    palette="tab10",
    height=6,
    aspect=1.3
)

# %%
sns.set_style("whitegrid")
plt.figure(figsize=(8, 5))
sns.boxplot(
    data=dfc,
    x="Segment",
    y="Sales",
    palette="mako",      # warna aesthetic
    width=0.6,              # lebih clean
    linewidth=0.5,          # border lebih halus
    boxprops={'alpha':0.8}  # sedikit transparan (lux look)
)
sns.despine()               # hilangkan border kiri/atas (lebih profesional)
plt.title("Sales Distribution by Segment", fontsize=14, weight='bold')
plt.xlabel("")
plt.ylabel("Sales")
plt.tight_layout()
plt.show()


# %%
sns.set_style("whitegrid")
sns.lmplot(
    data=dfc,
    x="Profit",
    y="Sales",
    hue="Discount",
    palette="magma",
    height=6,
    aspect=1.3
)


# %%
sns.lmplot(
    data=dfc,
    x="Quantity",
    y="Sales",
    height=6,
    aspect=1.3
)



# %%
sns.lmplot(
    data=dfc,
    x="Discount",
    y="Profit",
    height=6,
    aspect=1.3
)




# %%
from scipy.stats import pearsonr

corr, p_value = pearsonr(dfc['Quantity'], dfc['Sales'])
print(f"Correlation: {corr:.2f}, p-value: {p_value:.4f}")



# %% 
import pandas as pd
from itertools import combinations
from scipy.stats import pearsonr

# pilih hanya numeric columns
numeric_cols = dfc.select_dtypes(include='number').columns

rows = []

# loop semua kombinasi kolom numeric 2-2
for col1, col2 in combinations(numeric_cols, 2):
    corr, p_value = pearsonr(dfc[col1], dfc[col2])
    rows.append({
        'Variable 1': col1,
        'Variable 2': col2,
        'Pearson r': corr,
        'p-value': p_value
    })

# jadi DataFrame
corr_df = pd.DataFrame(rows)
corr_df



# %% [markdown]
### Interpretation
###### Quantity ↔ Sales: r = 0.44, p < 0.001 → ada hubungan positif moderate; Quantity lebih tinggi cenderung menaikkan Sales.


###### Sales ↔ Profit: r = 0.17, p < 0.001 → hubungan positif lemah; Sales sedikit terkait dengan Profit.

###### Quantity ↔ Profit: r = 0.06, p < 0.001 → hubungan sangat lemah; efek Quantity ke Profit kecil.

###### Discount ↔ Profit: r = -0.48, p < 0.001 → hubungan negatif moderate; diskon lebih tinggi cenderung menurunkan Profit.

###### Discount ↔ Profit: r = -0.89, p < 0.001 → hubungan negatif sangat kuat; diskon lebih tinggi cenderung menurunkan Profit.


# %%
import pandas as pd
from scipy import stats
import numpy as np

# Fungsi Eta Squared
def eta_squared(x, y):
    groups = [y[x == val] for val in np.unique(x)]
    ss_between = sum([len(g)*(g.mean() - y.mean())**2 for g in groups])
    ss_total = sum((y - y.mean())**2)
    return ss_between / ss_total

# Pilih kolom yang ingin diuji
categorical_cols = ['Sub-Category', 'State', 'Customer Name']  # contoh kolom categorical yang relevan
numeric_cols = ['Sales', 'Profit', 'Discount']   # contoh numeric

rows = []

for cat in categorical_cols:
    for num in numeric_cols:
        groups = [dfc[dfc[cat] == val][num] for val in dfc[cat].unique()]
        try:
            f_val, p_val = stats.f_oneway(*groups)
            eta2 = eta_squared(dfc[cat], dfc[num])
        except:
            p_val = np.nan
            eta2 = np.nan
        
        rows.append({
            'Categorical': cat,
            'Numeric': num,
            'ANOVA p-value': p_val,
            'Eta Squared': eta2
        })

anova_df = pd.DataFrame(rows)
anova_df



# %% [markdown]
##### Sub-Category → Sales: Eta² = 0.22, p < 0.001 signifikan dan pengaruh kuat.

##### State → Discount: Eta² = 0.65, p < 0.001 signifikan dan pengaruh sangat kuat.

##### Customer Name → Sales: Eta² = 0.36, p < 0.05 signifikan dan pengaruh besar.

##### Customer Name → Profit: Eta² = 0.42, p < 0.001 signifikan dan pengaruh besar.

##### Customer Name → Discount: Eta² = 0.39, p < 0.001 signifikan dan pengaruh besar.   



# %% [markdown]
## Hipotesis untuk Regression
### Numerik

#### Quantity → Sales

##### H1: Quantity berpengaruh positif terhadap Sales

##### H2: Discount berpengaruh negatif terhadap Profit

### Categorical

#### Sub-Category → Sales

##### H3: Rata-rata Sales berbeda antar Sub-Category

# Catatan: Sub-Category nanti di-one-hot encode sebelum dimasukkan ke model Multiple Linear Regression.




# %%
# Pastikan dataset asli sudah dimuat
# df = pd.read_csv("dataset_kamu.csv")

# Hanya pilih kolom yang relevan
df_model = df[['Sales', 'Quantity', 'Sub-Category']]

# One-hot encode Sub-Category
df_model = pd.get_dummies(df_model, columns=['Sub-Category'], drop_first=True)




# %%
# Ubah semua bool ke int
# Pilih variabel yang relevan saja
X = df_model[['Quantity', 'Sub-Category_Chairs', 'Sub-Category_Furnishings', 'Sub-Category_Tables']]
Y = df_model['Sales']

# Convert dummy bool ke int
X[['Sub-Category_Chairs', 'Sub-Category_Furnishings', 'Sub-Category_Tables']] = X[['Sub-Category_Chairs', 'Sub-Category_Furnishings', 'Sub-Category_Tables']].astype(int)





# %%
print(X.dtypes)



# %%
print(X.dtypes)
print(Y.dtypes)



# %%
import statsmodels.api as sm

# Pastikan semua numerik
X = X.astype(float)  
Y = Y.astype(float)

# Add intercept
X = sm.add_constant(X)

# Fit model
model = sm.OLS(Y, X).fit()
print(model.summary())




# %%
import matplotlib.pyplot as plt

# Ambil koefisien dan confidence interval
coef = model.params
conf = model.conf_int()
conf.columns = ['CI_lower', 'CI_upper']

# Buat dataframe untuk plotting
plot_df = coef.to_frame(name='coef').join(conf)
plot_df = plot_df.drop('const')  # drop intercept biar lebih rapi

# Plot
plt.figure(figsize=(8,5))
plt.errorbar(
    x=plot_df.index,
    y=plot_df['coef'],
    yerr=[plot_df['coef'] - plot_df['CI_lower'], plot_df['CI_upper'] - plot_df['coef']],
    fmt='o', capsize=5
)
plt.axhline(0, color='grey', linestyle='--')
plt.title('Regression Coefficients with 95% CI')
plt.ylabel('Coefficient')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# %%[markdown ]
### Overall model fit

#### R-squared = 0.397 → sekitar 39,7% variasi Sales dijelaskan oleh predictor (Quantity, Sub-Category_*).

#### Artinya model menangkap sebagian besar tren tapi masih ada ~60% variasi yang tidak dijelaskan (faktor lain).

#### Adj. R-squared = 0.396 → hampir sama, menyesuaikan jumlah predictor.

#### F-statistic = 348.8, Prob (F-statistic) ≈ 0 → model secara keseluruhan signifikan.



# %% [markdown]
### Interpretation of Regression Results
##### H1: Quantity memengaruhi Sales secara positif dan signifikan (p=0.000).

##### H2a: Sub-Category Chairs memengaruhi Sales secara positif tetapi tidak signifikan (p=0.366).

##### H2b: Sub-Category Furnishings memengaruhi Sales secara negatif dan signifikan (p=0.000).

##### H2c: Sub-Category Tables memengaruhi Sales secara positif dan signifikan (p=0.000).



# %%[markdown]
##### Quantity: Coef = 95.08, p-value = 0.000 :
##### Setiap tambahan unit Quantity meningkatkan Sales sekitar 95 unit → pastikan stok cukup untuk memenuhi permintaan.

##### Sub-Category Furnishings: Coef = -400.05, p-value = 0.000:
##### Produk Furnishings cenderung memiliki Sales lebih rendah dibanding kategori lain → evaluasi strategi promosi atau positioning.

##### Sub-Category Tables: Coef = 137.02, p-value = 0.000:
##### Produk Tables menunjukkan Sales tinggi → bisa fokus pada strategi penjualan / promosi produk ini.

##### Sub-Category Chairs: Coef = 27.38, p-value = 0.366:
##### Category hairs tidak memberikan pengaruh jelas → mungkin perlu review data atau strategi pemasaran.

##### R-squared = 0.397:
##### Model menjelaskan sekitar 40% variasi Sales → masih ada faktor lain yang mempengaruhi, perlu eksplorasi lebih lanjut.




# %%
import pandas as pd
import statsmodels.api as sm

# Misal dataframe kamu bernama df
df_model = df[['Discount', 'Profit']].copy()

# Pastikan numeric
df_model['Discount'] = pd.to_numeric(df_model['Discount'], errors='coerce')
df_model['Profit'] = pd.to_numeric(df_model['Profit'], errors='coerce')

# Drop missing values
df_model = df_model.dropna()

# Independent & dependent
X = df_model[['Discount']]
Y = df_model['Profit']

# Tambahkan intercept
X = sm.add_constant(X)

# Fit model OLS
model_simple = sm.OLS(Y, X).fit()

# Tampilkan summary
print(model_simple.summary())


# %% [markdown]
## Interpretation of Regression Results Visualization H
##### Discount: Coef = -362.00, p-value = 0.000:
###### Diskon berpengaruh signifikan terhadap profit: lebih tinggi diskon → lebih rendah profit.
###### Efeknya cukup besar (koef -362), tapi model hanya menjelaskan 23% variasi profit → banyak faktor lain yang juga memengaruhi profit (misal cost, kategori produk, penjualan, dsb).
###### Residual tidak normal → jika ingin prediksi lebih akurat atau inferensi statistik lebih valid, bisa pertimbangkan transformasi data atau model robust regression.

# %% [markdown]   
### Time Series Analysis

# %%
print(Tdf.columns.tolist())

 # %%



# %% Time Series Subset
Tdf['Order Date'] = pd.to_datetime(Tdf['Order Date'], errors='coerce')
Tdf = Tdf.set_index('Order Date', drop=False)
Tdf = Tdf.sort_index()

# %%
print(Tdf.columns.tolist())


# %%
## Trend Analysis: Yearly Sales
yearly_sales = dfc.groupby('Order Year')['Sales'].sum()

plt.figure(figsize=(10, 5))
yearly_sales.plot(marker='o')
plt.xticks(yearly_sales.index)
plt.ylim(bottom=0)   # ⬅️ ini kuncinya
plt.xlabel('Year')
plt.ylabel('Total Sales')
plt.title('Yearly Sales Trend (2014–2017)')
plt.show()


# %%
yearly_dfc = yearly_sales.reset_index()
yearly_dfc.columns = ['Year', 'Total_Sales']

yearly_dfc['YoY_Growth_%'] = (
    yearly_dfc['Total_Sales']
    .pct_change() * 100
)

yearly_dfc['YoY_Growth_%'] = yearly_dfc['YoY_Growth_%'].round(2)

yearly_dfc


# %%
avg_sales = dfc['Sales'].mean()

dfc_high_sales = dfc[dfc['Sales'] > avg_sales]

state_sales_high = (
    dfc_high_sales
    .groupby('State')['Sales']
    .sum()
    .reset_index()
    .sort_values('Sales', ascending=False)
)

state_sales_high['sales_pct'] = (
    state_sales_high['Sales'] /
    state_sales_high['Sales'].sum() * 100
)

state_sales_high['cum_sales_pct'] = state_sales_high['sales_pct'].cumsum()

## Pareto
pareto_sales_states = state_sales_high[
    state_sales_high['cum_sales_pct'] <= 70
]

print(pareto_sales_states[['State', 'Sales', 'sales_pct', 'cum_sales_pct']])


#%%
## Chart
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))
plt.barh(
    pareto_sales_states['State'],
    pareto_sales_states['Sales']
)
plt.gca().invert_yaxis()
plt.xlabel('Total Sales (Transactions > Average)')
plt.ylabel('State')
plt.title('Pareto Sales by State (High-Value Transactions Only)')
plt.show()


# %%
## Structural Growth
top_sales_states = pareto_sales_states['State'].tolist()
dfc_trend_sales = dfc[dfc['State'].isin(top_sales_states)]

yearly_sales_qty = (
    dfc_trend_sales
    .groupby('Order Year')
    .agg(
        total_sales=('Sales', 'sum'),
        avg_quantity=('Quantity', 'mean')
    )
    .reset_index()
)

# rapihin year
yearly_sales_qty['Order Year'] = yearly_sales_qty['Order Year'].astype(int)

## chart
import matplotlib.pyplot as plt

fig, ax1 = plt.subplots(figsize=(12, 6))

# Line 1: Total Sales
ax1.plot(
    yearly_sales_qty['Order Year'],
    yearly_sales_qty['total_sales'],
    marker='o',
    label='Total Sales'
)
ax1.set_xlabel('Year')
ax1.set_ylabel('Total Sales')

# Line 2: Avg Quantity (secondary axis)
ax2 = ax1.twinx()
ax2.plot(
    yearly_sales_qty['Order Year'],
    yearly_sales_qty['avg_quantity'],
    marker='s',
    linestyle='--',
    label='Average Quantity per Order'
)
ax2.set_ylabel('Average Quantity')

# X ticks bulat
plt.xticks(yearly_sales_qty['Order Year'])

# Title
plt.title('Sales and Quantity Trend Over Time (Top Sales States)')

# Legend gabungan
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

plt.show()
print(yearly_sales_qty)

# %%
## Quantity Range
top_sales_states = pareto_sales_states['State'].tolist()
dfc_q = dfc[dfc['State'].isin(top_sales_states)].copy()

dfc_q['high_sales_flag'] = (dfc_q['Sales'] > avg_sales).astype(int)

dfc_q['qty_bucket'] = pd.cut(
    dfc_q['Quantity'],
    bins=[0, 1, 3, 5, 10, dfc_q['Quantity'].max()],
    labels=['1', '2–3', '4–5', '6–10', '>10']
)

qty_effectiveness = (
    dfc_q
    .groupby('qty_bucket', observed=True)
    .agg(
        total_orders=('Sales', 'count'),
        high_sales_orders=('high_sales_flag', 'sum')
    )
    .reset_index()
)

qty_effectiveness['high_sales_pct'] = (
    qty_effectiveness['high_sales_orders'] /
    qty_effectiveness['total_orders'] * 100
).round(1)

print(qty_effectiveness)

# %%
## Chart Quantity Range
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))
plt.bar(
    qty_effectiveness['qty_bucket'],
    qty_effectiveness['high_sales_pct']
)

plt.axhline(
    qty_effectiveness['high_sales_pct'].mean(),
    linestyle='--',
    label='Average'
)

plt.xlabel('Quantity per Order')
plt.ylabel('% Orders with Sales > Average')
plt.title('Minimum Quantity Threshold for High Sales')
plt.legend()
plt.show()

##“Order dengan quantity minimal X unit secara konsisten menghasilkan sales di atas rata-rata, sehingga quantity ini dapat dijadikan batas minimum yang efektif untuk mendorong pertumbuhan sales.”

# %%
global_avg_sales = dfc['Sales'].mean()

avg_sales_by_qty = (
    dfc_q
    .groupby('qty_bucket', observed=True)
    .agg(avg_sales=('Sales','mean'))
    .reset_index()
)

plt.figure(figsize=(8,5))

# Bar: average sales per order by quantity bucket
plt.bar(
    avg_sales_by_qty['qty_bucket'],
    avg_sales_by_qty['avg_sales']
)

# Line: global average sales (putus-putus)
plt.axhline(
    y=global_avg_sales,
    linestyle='--',
    linewidth=2,
    label='Global Average Sales per Order'
)

plt.xlabel('Quantity per Order')
plt.ylabel('Average Sales per Order')
plt.title('Average Sales by Quantity Bucket vs Global Average')
plt.legend()
plt.show()


# %%
## Profit Ratio by Quantity Bucket
profit_by_qty = (
    dfc_q
    .groupby('qty_bucket', observed=True)
    .agg(avg_profit_ratio=('Profit Ratio','mean'))
    .reset_index()
)

plt.figure(figsize=(8,5))
plt.bar(profit_by_qty['qty_bucket'],
        profit_by_qty['avg_profit_ratio'])

plt.axhline(0)
plt.xlabel('Quantity per Order')
plt.ylabel('Average Profit Ratio')
plt.title('Profit Guardrail by Quantity Bucket')
plt.show()
print(profit_by_qty)
## 4–5 adalah “zona berbahaya”: quantity sudah naik, diskon paling sering dipakai, margin jatuh.
## 6–10 adalah zona sehat: sales tinggi dan profit positif.

# %%
## Orders ≥ MOQ)
dfc_moq = dfc_q[dfc_q['Quantity'] >= 6]

plt.figure(figsize=(8,5))
plt.scatter(dfc_moq['Discount'],
            dfc_moq['Profit Ratio'],
            alpha=0.4)

plt.axhline(0)
plt.xlabel('Discount')
plt.ylabel('Profit Ratio')
plt.title('Discount vs Profit Ratio (Orders= 6 ≥ MOQ)')

import matplotlib.ticker as mtick
ax = plt.gca()
ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))

plt.show()
print(dfc_moq)
## 20% itu batas kebijakan, bukan jaminan tiap transaksi untung.

## Di ≤20%, profit masih campur (ada plus–minus).

## Di atas 30%, profit hampir selalu minus → itu yang dihindari.



















# %% [Markdown]
## Profit Centric
yearly_profit = dfc.groupby('Order Year')['Profit'].sum()

plt.figure(figsize=(10, 5))
yearly_profit.plot(marker='o')
plt.xticks(yearly_profit.index)
plt.ylim(bottom=0)   
plt.xlabel('Year')
plt.ylabel('Total Profit')
plt.title('Yearly Profit Trend (2014–2017)')
plt.show()


# %%
# 1️⃣ Ambil transaksi yang profitnya minus
loss_dfc = dfc[dfc['Profit'] < 0]

state_loss = (
    loss_dfc
    .groupby('State', as_index=False)
    .agg(total_loss=('Profit', 'sum'))
)

total_loss = state_loss['total_loss'].sum()

state_loss['loss_pct'] = (
    state_loss['total_loss'] / total_loss * 100
)

state_loss = state_loss.sort_values(
    'loss_pct', ascending=False
).reset_index(drop=True)
print(state_loss)


# %% Pareto 70% of Loss by State
state_loss['cum_loss_pct'] = state_loss['loss_pct'].cumsum()
print(state_loss)

# %%
pareto_70 = state_loss[state_loss['cum_loss_pct'] <= 70]
print(pareto_70)



# %% [markdown]
## Pareto Profit Ratio
pareto_loss_states = [
    'Texas',
    'Illinois',
    'Pennsylvania',
    'New York',
    'Ohio',
    'North Carolina'
]

dfc_pareto = dfc[dfc['State'].isin(pareto_loss_states)]


state_profit_ratio = (
    dfc_pareto
    .groupby('State')['Profit Ratio']
    .mean()
    .reset_index()
    .sort_values('Profit Ratio', ascending=False)
)

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.barh(
    state_profit_ratio['State'],
    state_profit_ratio['Profit Ratio']
)

plt.axvline(0)  # reference line profit / loss
plt.xlabel('Profit Ratio')
plt.ylabel('State')
plt.title('Profit Ratio of Top 70% Loss-Contributing States')

plt.show()
print(state_profit_ratio)


# %%
## Trend Profit Ratio
yearly_trend = (
    dfc_pareto
    .groupby(['Order Year', 'State'])['Profit Ratio']
    .mean()
    .reset_index()
)

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))

for state in pareto_loss_states:
    state_data = yearly_trend[yearly_trend['State'] == state]
    plt.plot(
        state_data['Order Year'],
        state_data['Profit Ratio'],
        marker='o',
        label=state
    )

plt.axhline(0)  # garis profit / loss
plt.xlabel('Year')
plt.xticks(yearly_sales.index)
plt.ylabel('Average Profit Ratio')
plt.title('Profitability Trend Over Time (Top Loss States)')
plt.legend()
plt.show()
print(yearly_trend)


# %%
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.scatter(
    dfc_pareto['Discount'],
    dfc_pareto['Profit Ratio'],
    alpha=0.4
)

plt.axhline(0)  # batas profit / loss
plt.xlabel('Discount')
plt.ylabel('Profit Ratio')
plt.title('Discount vs Profit Ratio (Top Loss States)')
plt.show()


# %%
dfc_pareto['discount_bin'] = pd.cut(
    dfc_pareto['Discount'],
    bins=[0, 0.1, 0.2, 0.3, 0.4, 1],
    labels=['0–10%', '10–20%', '20–30%', '30–40%', '>40%']
)

discount_bin_summary = (
    dfc_pareto
    .groupby('discount_bin')['Profit Ratio']
    .mean()
    .reset_index()
)

## Bar chart
plt.figure(figsize=(10, 5))
plt.bar(
    discount_bin_summary['discount_bin'],
    discount_bin_summary['Profit Ratio']
)

plt.axhline(0)
plt.xlabel('Discount Range')
plt.ylabel('Average Profit Ratio')
plt.title('Profit Ratio by Discount Range (Top Loss States)')
plt.show()


# %%
## Category Mix under High Discount
high_discount_dfc = dfc_pareto[dfc_pareto['Discount'] > 0.2]

category_profit = (
    high_discount_dfc
    .groupby('Sub-Category')['Profit Ratio']
    .mean()
    .reset_index()
    .sort_values('Profit Ratio')
)

plt.figure(figsize=(8, 5))
plt.barh(
    category_profit['Sub-Category'],
    category_profit['Profit Ratio']
)

plt.axvline(0)
plt.xlabel('Profit Ratio')
plt.title('Profit Ratio by Sub-Category (High Discount 20% above)')
plt.show()
print(category_profit)


# %%
## Threshold Analysis
threshold_table = (
    dfc_pareto
    .groupby('discount_bin', observed=True)['Profit Ratio']
    .mean()
    .reset_index()
)


## Threshold Bar
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))
plt.bar(
    threshold_table['discount_bin'],
    threshold_table['Profit Ratio']
)

plt.axhline(0)
plt.xlabel('Discount Range')
plt.ylabel('Average Profit Ratio')
plt.title('Profit Ratio by Discount Range (Top Loss States)')
plt.show()
print(threshold_table)

# %%[markdown]

### MAX DISCOUNT = 20%

### Diskon ≤20% → masih bisa ditoleransi

### Diskon >20% → secara konsisten merusak margin

### Aturan operasional:

### Hard cap diskon 20% untuk semua state bermasalah

### Diskon >20%:

### utuh approval khusus

### atau hanya untuk clearance terbatas

### Fokus growth lewat:

### volume

### product mix

### bukan diskon agresif






# %%
yearly_profit = yearly_profit.reset_index()
yearly_profit.columns = ['Year', 'Total_Profit']

yearly_profit['YoY_Growth_%'] = (
    yearly_profit['Total_Profit']
    .pct_change() * 100
)

yearly_profit['YoY_Growth_%'] = yearly_profit['YoY_Growth_%'].round(2)
yearly_profit

# %%
#sales trend over time
Tdf.set_index('Order Date', inplace=True)
monthly_sales = Tdf['Sales'].resample('M').sum()
plt.figure(figsize=(14, 6))
monthly_sales.plot()
plt.xlabel('Month')
plt.ylabel('Total Sales')
plt.title('Monthly Sales Trend Over Time')
plt.show()



# %%
monthly_sales = Tdf['Profit'].resample('M').sum()
plt.figure(figsize=(14, 6))
monthly_sales.plot()
plt.xlabel('Month')
plt.ylabel('Total Profit')
plt.title('Monthly Profit Trend Over Time')
plt.show()




# %%
monthly_sales = Tdf['Discount'].resample('M').sum()
plt.figure(figsize=(14, 6))
monthly_sales.plot()
plt.xlabel('Month')
plt.ylabel('Total Discount')
plt.title('Monthly Discount Trend Over Time')
plt.show()


# %%
monthly_sales = Tdf['Quantity'].resample('M').sum()
plt.figure(figsize=(14, 6))
monthly_sales.plot()
plt.xlabel('Month')
plt.ylabel('Total Quantity')
plt.title('Monthly Quantity Trend Over Time')
plt.show()



# %%[markdown]
### Moving Average Visualization
# %%[markdown]
## Moving Average Trend
fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(15, 5))

cols = ["Sales", "Quantity", "Discount", "Profit"]

for idx, ax in enumerate(axes.flatten()):
    col = cols[idx]
    
    # 1) RESAMPLE AGREGATION bulanan biar gak rapet kayak cacing
    monthly = Tdf[col].resample('M').sum()
    
    # 2) MOVING AVERAGE Smooth pake moving average 12 bulan (tren tahunan)
    trend = monthly.rolling(12).mean()
    
    ax.plot(trend, linewidth=2)

    ax.set_title(col.title())
    ax.xaxis.set_ticks_position("none")
    ax.yaxis.set_ticks_position("none")

plt.tight_layout()



# %%
import matplotlib.pyplot as plt

fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(15, 6))

cols = ["Sales", "Quantity", "Discount", "Profit"]

for idx, ax in enumerate(axes.flatten()):
    col = cols[idx]
    
    # 1) RESAMPLE: agregasi bulanan
    monthly = Tdf[col].resample('M').sum()
    
    # 2) MOVING AVERAGES
    ma3 = monthly.rolling(3).mean()     # Trend kuartalan
    ma12 = monthly.rolling(12).mean()   # Trend tahunan
    
    # 3) Plot tren smoothing
    ax.plot(ma3, linewidth=1.8, label='MA 3 Bulan')
    ax.plot(ma12, linewidth=2.2, label='MA 12 Bulan')
    
    ax.set_title(col.title())
    ax.xaxis.set_ticks_position("none")
    ax.yaxis.set_ticks_position("none")
    ax.legend()

plt.tight_layout()
plt.show()


# %%[markdown]
### Interpretation Moving Average
#### 1. Sales Trend

##### MA 12 bulan menunjukkan tren jangka panjang yang stabil dengan pola naik–turun musiman.

##### Ada periode penurunan bertahap, lalu rebound di periode tertentu — mengindikasikan pola peningkatan di bulan-bulan tertentu.

##### MA 3 bulan lebih fluktuatif, menandakan terdapat short-term volatility seperti promo musiman atau aktivitas penjualan episodik.

##### Interpretasi bisnis:
##### Ada seasonality yang jelas. Perlu identifikasi bulan-bulan peak untuk strategi stok & promo.

#### 2. Quantity Trend

##### Polanya mirip dengan Sales (konsisten), berarti jumlah barang yang terjual mengikuti tren pendapatan.

##### MA12 relatif stabil → permintaan jangka panjang tidak terlalu berubah drastis.

##### MA3 memperlihatkan osilasi tajam → indikasi promo, event bulanan, atau diskon.
##### Interpretasi bisnis:
##### Quantity adalah driver utama Sales (dan memang terbukti di regression).

#### 3. Discount Trend

##### Tren cenderung stabil atau sedikit meningkat tergantung dataset-nya.

##### Jika MA12 naik pelan → berarti promosi makin sering dipakai tahun ke tahun.

##### Tapi Discount tidak selalu mendorong Sales—terutama bila tidak tersasar dengan tepat.
##### Interpretasi bisnis:
##### Diskon tidak menunjukkan pola musiman yang kuat → lebih strategi ad-hoc.

#### 4. Profit Trend

##### Profit sering lebih noisy, jadi smoothing MA12 sangat membantu.

##### Biasanya:

##### Jika profit flatten atau cenderung menurun → potensi margin compression (biaya naik / diskon terlalu besar).
##### Jika profit bergerak berlawanan dengan discount → indikasi pricing issue.

##### Interpretasi bisnis:
##### Profit tidak mengikuti Sales sepenuhnya → ada masalah margin di kategori tertentu (misal Furnishings dari regression).


# %% [markdown]
### Seasonal Decomposition
def simple_seasonal_decompose(series, period):
    """
    Decompose a time series into trend, seasonal, and residual components.
    
    series: pd.Series dengan datetime index
    period: int, jumlah data untuk 1 siklus musiman (misal 12 untuk monthly)
    """
    # Trend = moving average
    trend = series.rolling(window=period, center=True, min_periods=1).mean()
    
    # Seasonal = rata-rata per periode dikurangi trend
    seasonal = series - trend
    seasonal = seasonal.groupby(seasonal.index.month if series.index.freq in ['M','MS'] else seasonal.index.dayofyear).transform('mean')
    
    # Residual
    residual = series - trend - seasonal
    
    # Return sebagai DataFrame
    return pd.DataFrame({
        'original': series,
        'trend': trend,
        'seasonal': seasonal,
        'residual': residual
    })



# %%
from statsmodels.tsa.seasonal import seasonal_decompose
import matplotlib.pyplot as plt
# Decompose
decomp = seasonal_decompose(Tdf['Sales'], model='additive', period=12)




# %%%
weekly_sales = Tdf['Sales'].resample('W').sum()

# Seasonal decomposition
decomp = seasonal_decompose(weekly_sales, model='additive', period=12)  # 12 minggu sebagai contoh period
plt.rcParams.update({'figure.figsize': (12,8)})
decomp.plot()
plt.show()



# %%
# Aggregate sales per week (total)
weekly_sales = Tdf['Profit'].resample('W').sum()

# Seasonal decomposition
decomp = seasonal_decompose(weekly_sales, model='additive', period=12)  # 12 minggu sebagai contoh period
plt.rcParams.update({'figure.figsize': (12,8)})
decomp.plot()
plt.show()



# %%
weekly_sales = Tdf['Discount'].resample('W').sum()

# Seasonal decomposition
decomp = seasonal_decompose(weekly_sales, model='additive', period=12)  # 12 minggu sebagai contoh period
plt.rcParams.update({'figure.figsize': (12,8)})
decomp.plot()
plt.show()



# %%
weekly_sales = Tdf['Quantity'].resample('W').sum()

# Seasonal decomposition
decomp = seasonal_decompose(weekly_sales, model='additive', period=12)  # 12 minggu sebagai contoh period
plt.rcParams.update({'figure.figsize': (12,8)})
decomp.plot()
plt.show()



# %%
# misal tdf adalah subset dari df
print(dfc.index[:5])      # kalau pakai index
  # kalau pakai kolom


# %%
print(dfc['Order Date'].dtype)

# %%
dfc.dtypes


# %%
earliest = df['Order Date'].min()
latest = df['Order Date'].max()

print("Tanggal paling awal:", earliest.date())
print("Tanggal paling akhir:", latest.date())



# %%
print(df.index.dtype) 


# %%
print(df['Order Date'].dtype)

# %% [markdown]
## Rekomendasi Bisnis

#### Optimalkan Quantity dan Sales: gunakan strategi promo yang menargetkan bulan-bulan high demand.

#### Kontrol diskon: terlalu tinggi menurunkan profit, perlu strategi targeted.

#### Fokus kategori: evaluasi Furnishings untuk meningkatkan Sales & Profit.

#### Segmentasi pelanggan: prioritaskan pelanggan yang memberi kontribusi besar terhadap Profit.

#### Regional pricing: sesuaikan strategi promo dengan kebiasaan tiap state.

#### Monitor margin: jangan hanya fokus pada Sales, tapi perhatikan Profit, terutama jika diskon agresif.



# %%[agregate]
qty_sales = (
    dfc.groupby('Quantity')
      .agg(
          avg_sales=('Sales', 'mean'),
          total_sales=('Sales', 'sum'),
          row_count=('Quantity', 'count')
      )
      .reset_index()
      .sort_values('Quantity')
)


# %%
qty_sales = qty_sales[qty_sales['row_count'] >= 50]

# %%
qty_sales['avg_sales_diff'] = qty_sales['avg_sales'].diff()


# %%
stable_qty = (
    qty_sales[qty_sales['avg_sales'] >= qty_sales['avg_sales'].median()]
    .iloc[0]['Quantity']
)

print("Minimum stable quantity sold:", stable_qty)



# %%
stable_rows = qty_sales[
    qty_sales['avg_sales'] >= qty_sales['avg_sales'].median()
]

stable_rows.head(10)


# %%
qty_sales[
    qty_sales['Quantity'] <= 4
][['Quantity', 'avg_sales', 'row_count']]

# %%
dfc.head()










# %% [markdown]
## Sub Category Performance Over Time
subcategory_perf = (
    dfc
    .groupby('Sub-Category')
    .apply(lambda x: np.average(x['Profit Ratio'], weights=x['Sales']))
    .reset_index(name='profit_ratio')
)

subcategory_perf = subcategory_perf.sort_values(
    by='profit_ratio',
    ascending=False
)

plt.figure(figsize=(12,7))
sns.barplot(
    data=subcategory_perf,
    x='profit_ratio',
    y='Sub-Category',
    color='#4C72B0'
)

plt.axvline(0, linestyle='--', color='black')
plt.xlabel('Profit Ratio (Sales-Weighted)')
plt.ylabel('Sub-Category')
plt.title('Best Performing Sub-Categories by Profit Ratio')
plt.show()
print(subcategory_perf)



# %%
import pandas as pd
import matplotlib.pyplot as plt

agg = (
    df
    .groupby(['State', 'Sub-Category'], as_index=False)
    .agg(
        total_sales=('Sales', 'sum'),
        total_profit=('Profit', 'sum')
    )
)

agg['profit_ratio'] = agg['total_profit'] / agg['total_sales']


# %%
import matplotlib.pyplot as plt

# filter Texas (SEMUA sub-category)
texas_dfc = (
    agg
    .query("State == 'Texas'")
    .assign(profit_ratio=lambda x: x['total_profit'] / x['total_sales'])
    .sort_values("profit_ratio")   # kiri = rugi, kanan = untung
)

plt.figure(figsize=(8, 5))
plt.barh(
    texas_dfc['Sub-Category'],
    texas_dfc['profit_ratio']
)

plt.axvline(0)  # break-even line
plt.xlabel('Profit Ratio')
plt.ylabel('Sub-Category')
plt.title('Texas — Profit Ratio by Sub-Category')

plt.tight_layout()
plt.show()

texas_table = (
    texas_dfc[
        ['Sub-Category', 'total_sales', 'total_profit', 'profit_ratio']
    ]
    .rename(columns={
        'total_sales': 'Total Sales',
        'total_profit': 'Total Profit',
        'profit_ratio': 'Profit Ratio'
    })
    .reset_index(drop=True)
)

texas_table


# %%
# 
import matplotlib.pyplot as plt

# filter Texas (SEMUA sub-category)
Illinois_dfc = (
    agg
    .query("State == 'Illinois'")
    .assign(profit_ratio=lambda x: x['total_profit'] / x['total_sales'])
    .sort_values("profit_ratio")   # kiri = rugi, kanan = untung
)

plt.figure(figsize=(8, 5))
plt.barh(
    Illinois_dfc['Sub-Category'],
    Illinois_dfc['profit_ratio']
)

plt.axvline(0)  # break-even line
plt.xlabel('Profit Ratio')
plt.ylabel('Sub-Category')
plt.title('Illinois — Profit Ratio by Sub-Category')

plt.tight_layout()
plt.show()

Illinois_table = (
    Illinois_dfc[
        ['Sub-Category', 'total_sales', 'total_profit', 'profit_ratio']
    ]
    .rename(columns={
        'total_sales': 'Total Sales',
        'total_profit': 'Total Profit',
        'profit_ratio': 'Profit Ratio'
    })
    .reset_index(drop=True)
)

Illinois_table


# %%
import matplotlib.pyplot as plt

# filter Texas (SEMUA sub-category)
Pennsylvania_dfc = (
    agg
    .query("State == 'Pennsylvania'")
    .assign(profit_ratio=lambda x: x['total_profit'] / x['total_sales'])
    .sort_values("profit_ratio")   # kiri = rugi, kanan = untung
)

plt.figure(figsize=(8, 5))
plt.barh(
    Pennsylvania_dfc['Sub-Category'],
    Pennsylvania_dfc['profit_ratio']
)

plt.axvline(0)  # break-even line
plt.xlabel('Profit Ratio')
plt.ylabel('Sub-Category')
plt.title('Pennsylvania — Profit Ratio by Sub-Category')

plt.tight_layout()
plt.show()

Pennsylvania_table = (
    Pennsylvania_dfc[
        ['Sub-Category', 'total_sales', 'total_profit', 'profit_ratio']
    ]
    .rename(columns={
        'total_sales': 'Total Sales',
        'total_profit': 'Total Profit',
        'profit_ratio': 'Profit Ratio'
    })
    .reset_index(drop=True)
)

Pennsylvania_table


# %%
import matplotlib.pyplot as plt

# filter New York (SEMUA sub-category)
NewYork_dfc = (
    agg
    .query("State == 'New York'")
    .assign(profit_ratio=lambda x: x['total_profit'] / x['total_sales'])
    .sort_values("profit_ratio")   # kiri = rugi, kanan = untung
)

plt.figure(figsize=(8, 5))
plt.barh(
    NewYork_dfc['Sub-Category'],
    NewYork_dfc['profit_ratio']
)

plt.axvline(0)  # break-even line
plt.xlabel('Profit Ratio')
plt.ylabel('Sub-Category')
plt.title('New York — Profit Ratio by Sub-Category')

plt.tight_layout()
plt.show()

NewYork_table = (
    NewYork_dfc[
        ['Sub-Category', 'total_sales', 'total_profit', 'profit_ratio']
    ]
    .rename(columns={
        'total_sales': 'Total Sales',
        'total_profit': 'Total Profit',
        'profit_ratio': 'Profit Ratio'
    })
    .reset_index(drop=True)
)

NewYork_table


# %%
import matplotlib.pyplot as plt

# filter Ohio (SEMUA sub-category)
Ohio_dfc = (
    agg
    .query("State == 'Ohio'")
    .assign(profit_ratio=lambda x: x['total_profit'] / x['total_sales'])
    .sort_values("profit_ratio")   # kiri = rugi, kanan = untung
)

plt.figure(figsize=(8, 5))
plt.barh(
    Ohio_dfc['Sub-Category'],
    Ohio_dfc['profit_ratio']
)

plt.axvline(0)  # break-even line
plt.xlabel('Profit Ratio')
plt.ylabel('Sub-Category')
plt.title('Ohio — Profit Ratio by Sub-Category')

plt.tight_layout()
plt.show()

Ohio_table = (
    Ohio_dfc[
        ['Sub-Category', 'total_sales', 'total_profit', 'profit_ratio']
    ]
    .rename(columns={
        'total_sales': 'Total Sales',
        'total_profit': 'Total Profit',
        'profit_ratio': 'Profit Ratio'
    })
    .reset_index(drop=True)
)

Ohio_table


# %%
import matplotlib.pyplot as plt

# filter Texas (SEMUA sub-category)
NorthCarolina_dfc = (
    agg
    .query("State == 'North Carolina'")
    .assign(profit_ratio=lambda x: x['total_profit'] / x['total_sales'])
    .sort_values("profit_ratio")   # kiri = rugi, kanan = untung
)

plt.figure(figsize=(8, 5))
plt.barh(
    NorthCarolina_dfc['Sub-Category'],
    NorthCarolina_dfc['profit_ratio']
)

plt.axvline(0)  # break-even line
plt.xlabel('Profit Ratio')
plt.ylabel('Sub-Category')
plt.title('North Carolina — Profit Ratio by Sub-Category')

plt.tight_layout()
plt.show()

NorthCarolina_table = (
    NorthCarolina_dfc[
        ['Sub-Category', 'total_sales', 'total_profit', 'profit_ratio']
    ]
    .rename(columns={
        'total_sales': 'Total Sales',
        'total_profit': 'Total Profit',
        'profit_ratio': 'Profit Ratio'
    })
    .reset_index(drop=True)
)

NorthCarolina_table





































