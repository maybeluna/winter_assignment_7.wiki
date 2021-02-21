# 실전 EDA 2 (feat. 아보카도)

## 1. 라이브러리 준비 및 파일 불러오기

```python
### 라이브러리 준비
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
%matplotlib inline

### 한글 표기
plt.rc('font', family='Malgun Gothic')
plt.rcParams['font.size'] = 20

### 파일 불러오기
avo_df = pd.read_csv("./../Avocado_prices/Avocado.csv", encoding = 'cp949')
```

## 2. 분석 목적과 변수 확인

[**아보카도 가격**](https://www.kaggle.com/neuromusic/avocado-prices)에 관한 데이터  

### 분석 목적
아보카도 가격은 교통, 기후, 소비 등 여러가지 요인 중 어떠한 것에 영향을 가장 많이 받을까..?

### 변수 확인
각 칼럼에 관한 정보  
- `Date` - The date of the observation
- `AveragePrice` - the average price of a single avocado
- `type` - conventional or organic
- `year` - the year
- `Region` - the city or region of the observation
- `Total Volume` - Total number of avocados sold
- `4046` - Total number of avocados with PLU 4046 sold (Small Hass)
- `4225` - Total number of avocados with PLU 4225 sold (Large Hass)
- `4770` - Total number of avocados with PLU 4770 sold (Extra Large Hass)

```python
### 데이터 확인
avo_df.head(5)
avo_df.tail(5)

### 칼럼 별 데이터 타입 확인
avo_df.dtypes
```

## 3. 전체적으로 데이터 확인

```python
### 숫자형 데이터 요약
avo_df.describe()
```

- 아보카도 가격의 평균은 **1.41**
- 아보카도 가격의 표준편차는 **0.40**
- 아보카도 가격의 최소값은 **0.44
- 아보카도 가격의 최대값은 **3.25**
  
*아보카도의 가격 칼럼의 경우 편차가 나는 것으로 보아 아보카도는 확실히 가격 차이가 있는 과일임을 알 수 있끼 때문에 의미 있는 자료라고 생각한다.*

```python
### 상관계수
avo_df.corr()
```

*의미있는 상관관계를 가진 것은 딱히 보이지 않는다.*

```python
### 결측치 확인
avo_df.isnull().sum()
```
*결측치는 없다*

##  4. 데이터 개별속성 관찰 및 속성 간 관계 발견

### region

```python
### 지역 종류
avo_df['region'].value_counts()

# 지역에 따른 아보카도 가격
avo_df[['AveragePrice', 'region']].groupby(['region']).mean()
avo_df[['AveragePrice', 'region']].groupby(['region']).max()
avo_rg = avo_df[['AveragePrice', 'region']].groupby(['region']).max()
avo_rg['AveragePrice'] > 3
avo_rg['AveragePrice'] < 2
```

아보카도 평균가격이 제일 높은 도시는 **SanFrancisco, LasVegas, MiamiFtLauderdale, Tampa**  
아보카도 평균가격이 제일 낮은 도시는 **SouthCentral, DallasFtWorth, GreatLakes, Houston, NorthernNewEngland, Pittsburgh**

*미국 물가가 비싼 3대 도시 중 샌프란시스코가 포함되지만 똑같이 물가가 높은 뉴욕시와 보스턴의 경우 아보카도 가격이 높지 않다. 따라서 물가에 따라 아보카도 가격이 크게 나뉘는 것은 아니다. 또한 특정 지역에따라 가격이 나뉘지 않았다. 더불어 멕시코산 아보카도를 많이 수입하지만 멕시코 국경과의 거리와 상관없이 가격 평균이 달랐다.* 

### type

```python
### 키우는 방식에 따른 아보카도 가격
avo_df[['AveragePrice', 'type']].groupby(['type']).mean()
sns.barplot(x = 'AveragePrice', y = 'type', data = avo_df)
plt.show()
```
*확실히 유기농 아보카도가 일반 아보카도보다 비싸다*

```python
### 지역에 따른 아보카도 재배 방식
is_san = avo_df['region'] == 'SanFrancisco'
is_org = avo_df['type'] == 'organic'
san_org = avo_df[is_san & is_org]
san_org.count()

is_san = avo_df['region'] == 'SanFrancisco'
is_con = avo_df['type'] == 'conventional'
san_con = avo_df[is_san & is_con]
san_con.count()
```

*정확한 비율로 딱 나뉜 것으로 보아 유기농과 전통적 농사의 비율이 다른 것은 아니다*

**😥 문제점**  
- 아보카도 가격과 지역만으로는 연관된 데이터를 찾는 것은 힘들기 때문에 추가적인 미국 도시 데이터가 필요해 구하려고 했으나 도시별로 나타나는 자료가 결국 찾지못해서 미완성인 분석이 되버렸다.
- 범주형 데이터끼리 어떻게 그래프로 표현해야하는지 의문이 든다.
- 너무 많은 양의 데이터의 경우 보기 쉽게 만드는 것이 어렵다

**🤔 7주차 되돌아보기**
> 생각보다 원하는 자료가 안나올 때 스트레스가 어마했다.. 다시 한번 통계청 분들에게 감사하다.
나의 실력을 늘리는 방법을 아는데 안하는 내가 조금 한심했던 한 주였던 것 같다. 개강이라는 정신없는 상황 속에서 나를 놓아버리지 않고 굳건히 해야겠다는 결심을 다시했다. 앞으로 매일 최소 한 시간은 투자해야지..