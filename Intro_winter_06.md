# 실전 EDA를 해보자!

## 0. 라이브러리 준비

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

%matplotlib inline

# 한글 그래프 표기를 위한 작업
plt.rc('font', family='Malgun Gothic')
plt.rcParams['font.size'] = 23

ta_df = pd.read_csv("./../Traffic_accident_for_the_abused_driver_20191231/traffic_accident.csv", encoding = 'cp949')
```

## 1. 분석의 목적과 변수 확인

내가 가져온 데이터는 **2019년까지 도로교통공단 가해운전자 법규위반별 주야별 교통사고 통계** 
- 가해운전자 법규위반별(과속, 신호위반, 중앙선침범 등), 주야별 교통사고 통계
* 주간 : 06~18시 / 야간 : 18시 ~ 06시
- 경찰에서 조사, 처리한 교통사고에 대한 통계 정보로 인적 피해가 있는 사고만 집계 됨
- 교통사고분석시스템(http://taas.koroad.or.kr)의 데이터를 바탕으로 함

따라서 분석목적은..?

법규위반 종류 중 어떠한 사례가 교통사고 발생이 가장 클까?

```python
# 데이터 확인
ta_df

# 칼럼 별 데이터 확인
ta_df.dtypes
```

## 2. 데이터 전체적으로 살펴보기

```python
# 숫자형 데이터 전체적으로 살펴보기
ta_df.describe()
```

- 여기서는 가해자 법규 위반으로 묶여져 있어서 의미있는 수치를 찾기 힘들 듯 하다.
- 다만 평균의 경우 2019년 평균으로 눈여겨 볼 만 하다.

```python
# 상관계수 살펴보기
ta_df.corr()
```

- 전반적으로 사고가 많을 수록 사망자와 중상자 수가 많을 수 밖에 없어 높은 상관관계를 보이고 있다.

```python
# 결측치 확인
ta_df.isnull().sum()
```

- 위 데이터만 확인해봐도 결측치가 없었지만..? 한번 써보고 싶었다.

##  3. 데이터 개별속성 관찰 및 속성 간 관계 발견해보기

### 가해자법규위반

```python
# 가해자법규위반 종류
ta_df['가해자법규위반']

# 가해자법규위반 종류에 따른 사고 건수 확인
ta_df[['가해자법규위반', '사고건수']].groupby(['가해자법규위반']).sum()
```

위 데이터상 **안전운전 의무 불이행** > **신호위반** > **안전거리 미확보** 순으로 사고 건수가 많다.  
  
**안전운전의무**  
모든 차의 운전자는 차의 조향장와 제동장치, 그 밖에 장치를 조작해야 하고, 도로의 교통상황과  차의 구조 및 성능에 따라 다른 사람에게 위험과 장해를 주는 속도나 방법으로 운전하여서 아니한다.  
- 운전 중 휴대전화 사용
- 운전 중 DMB 시청
- 안전띠 미착용
- 방향지시등 신호 불이행

```python
# 가해자법규위반, 사고건수 Barplot으로 그려보기
plt.subplots(figsize=(15, 5))
sns.barplot(x = '가해자법규위반', y = '사고건수', data= ta_df)
plt.show()

# 주야를 매개변수로 넣어보기
sns.catplot(x = '가해자법규위반', y = '사고건수', col = '주야', kind='bar', data= ta_df)
plt.show()
```

- 전반적으로 밤의 경우 사고건수가 적은 편
- 과속은 밤에 더 증가
- 신호위반의 경우 다른 종류에 비해 줄어드는 변화의 폭이 크게 없음

📌 왜 크기 변동이 이렇게 이상하게 되었을까?   
=> 예상으로는 col 때문인 것 같다.

```python
# 가해자법규위반 종류에 따른 사망자수 확인
ta_df[['가해자법규위반', '사망자수']].groupby(['가해자법규위반']).sum()
```

위 데이터상 **안전운전 의무 불이행** > **신호위반** > **중앙선 침범** 순으로 사망자수가 많다. 

```python
# 가해자법규위반, 사망자수 Barplot으로 그려보기
plt.subplots(figsize=(15, 5))
dead = sns.barplot(x = '가해자법규위반', y = '사망자수', data= ta_df)
plt.show()

# 주야를 매개변수로 넣어보기
sns.catplot(x = '가해자법규위반', y = '사망자수', col = '주야', kind='bar', data= ta_df)
plt.show()
```

- 사망자 수의 경우 사건사고에 비해 눈에 띄게 줄어들지 않았다.
- 과속, 안전운전 의무 불이행을 제외하고 대부분 감소세를 보인다.
- 안전운전 의무 불이행의 경우 거의 낮과 비슷한 수로, 사건사고와 가장 차이나는 양상을 보인다.

```python
# 전반적인 비교

plt.subplots(figsize=(15, 5))
sns.barplot(x='가해자법규위반', y='사고건수', hue='주야', data=ta_df)
plt.title('가해자 법규 위반 종류 별 사고건 수', fontsize=20)

plt.subplots(figsize=(15, 5))
sns.barplot(x='가해자법규위반', y='사망자수', hue='주야', data=ta_df)
plt.title('가해자 법규 위반 종류 별 사망자 수', fontsize=20)

plt.subplots(figsize=(15, 5))
sns.barplot(x='가해자법규위반', y='중상자수', hue='주야', data=ta_df)
plt.title('가해자 법규 위반 종류 별 중상자 수', fontsize=20)

plt.subplots(figsize=(15, 5))
sns.barplot(x='가해자법규위반', y='경상자수', hue='주야', data=ta_df)
plt.title('가해자 법규 위반 종류 별 경상자 수', fontsize=20)

plt.show()
```

😁 좀 더 비교하기 편한 툴을 찾았다
- 과속을 제외하고 중상자와 경상자의 경우 사고건수와 차이가 크지 않다.

```python
# 사고건수 대비 사망자 수 비율
ta_df['death_rate'] = ta_df['사망자수']/ta_df['사고건수']
ta_df

plt.subplots(figsize=(15, 5))
sns.barplot(x='가해자법규위반', y='death_rate', data=ta_df)
plt.title('가해자 법규 위반 종류 별 사고건수 대비 사망자 수 비율', fontsize=20)

plt.show()
```

- 실제 위에서 보았던 것처럼 과속의 경우 가장 사고건수 대비 사망자 비율이 높다.

```python
# 매개변수로 주야를 넣어보기
plt.subplots(figsize=(15, 5))
sns.barplot(x='가해자법규위반', y='death_rate',hue = '주야', data=ta_df)
plt.title('가해자 법규 위반 종류 별 사고건수 대비 사망자 수 비율', fontsize=20)
plt.show()
```

- 과속의 경우 밤에 사망자 비율이 급격히 증가한다.
- 안전운전 의무 불이행, 보행자 보호의무 위반 역시 사망자 비율이 증가한다.  
=> **감시하는 👀**이 없고 **도로 상에 🚗**가 없기 때문에 생긴 문제인가..?

```python
# 사고건수 대비 중상자, 경상자 수 비율
ta_df['sw_rate'] = ta_df['중상자수']/ta_df['사고건수']
ta_df['mw_rate'] = ta_df['경상자수']/ta_df['사고건수']
ta_df

plt.subplots(figsize=(15, 5))
sns.barplot(x='가해자법규위반', y='sw_rate', data=ta_df)
plt.title('가해자 법규 위반 종류 별 사고건수 대비 중상자 수 비율', fontsize=20)
plt.ylabel("중상자 비율")

plt.subplots(figsize=(15, 5))
sns.barplot(x='가해자법규위반', y='mw_rate', data=ta_df)
plt.title('가해자 법규 위반 종류 별 사고건수 대비 경상자 수 비율', fontsize=20)
plt.ylabel("경상자 비율")

plt.show()
```

- 중상자는 **과속**, **보행자 보호의무 위반**의 경우 상대적으로 많이 생긴다.
- 경상자는 **안전거리 미확보**, **안전운전 의무 불이행**의 경우 상대적으로 많이 생긴다.

```python
plt.subplots(figsize=(15, 5))
sns.barplot(x='가해자법규위반', y='sw_rate',hue = '주야', data=ta_df)
plt.title('가해자 법규 위반 종류 별 사고건수 대비 중상자 수 비율', fontsize=20)
plt.ylabel("중상자 비율")

plt.subplots(figsize=(15, 5))
sns.barplot(x='가해자법규위반', y='mw_rate',hue = '주야', data=ta_df)
plt.title('가해자 법규 위반 종류 별 사고건수 대비 경상자 수 비율', fontsize=20)
plt.ylabel("경상자 비율")

plt.show()
```python

- 주야를 매개변수를 넣었을 경우 사망자 비율에 비하여 눈에 띄는 차이는 보이지 않는다

### 주야

```python
# 주야에 따른 사고 건수 확인
ta_df[['주야', '사고건수']].groupby(['주야']).sum()

# 주야 Barplot으로 그려보기
sns.barplot(x = '주야', y = '사고건수', data= ta_df)
plt.show()
```
- 가해자법규위반에서 보았듯이 활동하는 차량이 많은 낮에 훨씬 많은 사고가 일어남을 알 수 있다.

### 사고건수

```python
# 사고건수 합계
ta_df['사고건수']
ta_df['사고건수'].sum()
```python

### 사망자수

```python
# 사망자수 합계
ta_df['사망자수']
ta_df['사망자수'].sum()
```

### 중상자수, 경상자수

```python
# 중상자, 경상자수 합계
ta_df[['중상자수', '경상자수']]
ta_df[['중상자수', '경상자수']].sum()
```

### 부상신고자수

```python
# 주야 별로 부상신고자수 차이
ta_df[['주야', '부상신고자수']].groupby(['주야']).sum()

# 주야 별 부상신고자수 barplot 그려보기
sns.barplot(x = '주야', y = '부상신고자수', data= ta_df)
plt.show()

# 가해자법규위반 종류 별로 부상신고자수 차이
ta_df[['가해자법규위반', '부상신고자수']].groupby(['가해자법규위반']).sum()

# 가해자법규위반 종류 별 부상신고자수 barplot 그려보기
sns.barplot(x = '가해자법규위반', y = '부상신고자수', data= ta_df)
plt.show()
```

- 단순히 안전운전 의무 불이행 사고건수가 많아서 이러한 결과가 나왔는 지 알 수 없다.

```python
# 사고건수 대비 부상신고자수 비율
ta_df['rp_rate'] = ta_df['부상신고자수']/ta_df['사고건수']
ta_df

# 가해자법규위반 종류 대비 부상신고자수 비율 barplot 그려보기
sns.barplot(x = '가해자법규위반', y = 'rp_rate', data= ta_df)
plt.show()
```

- 대부분 비율이 10% 아래로 사건건수에 비해 신고 비율이 낮은 편이다.
- 의외로 보행자 보호의무 위반의 경우 사고건수에 비해 신고자수 비율이 매우 낮다
- 안전거리 미확보의 경우 가해자법규위반 종류 중에서 상당히 신고자수 비율이 높다.

```python
# 가해자법규위반 종류 별 부상신고자수 barplot 그려보기 (주야 매개변수)
sns.barplot(x = '가해자법규위반', y = '부상신고자수',hue = '주야', data= ta_df)
plt.show()
```

- 전반적으로 밤의 경우 신고자 수가 낮아진다.

```python
# 가해자법규위반 종류 대비 부상신고자수 비율 barplot 그려보기 (주야 매개변수)
sns.barplot(x = '가해자법규위반', y = 'rp_rate',hue = '주야', data= ta_df)
plt.show()
```

- 비율로 보니 과속을 제외하고 차이가 나지 않는다..?  
=> 단순히 밤의 운전자 수가 줄어들어서 생긴 문제일까?

**intro_6주차 느낀점**

> 다양한 시각으로 비교를 해보았습니다. 제 생각은 이러한 모양으로 만들고 싶은데 아직 라이브러리를 다루는데 익숙하지 않아서 그런지 쓰는 것만 쓰는 경향이 있습니다. 다양하게 사용해보고 비교해보아야겠다는 생각이 들었습니다. 또한 의미있는 관계가 나올 때마다 너무 흥미로웠습니다. 그리고 데이터를 통해 상식 외의 결과도 나와서 데이터 분석은 이러한 것에 의미가 있구나 어렴풋이 깨닫게 되었습니다. 처음에는 약간 지루했지만 하다보니 너무 재미있었습니다!! :) 더 큰 데이터로 한번 더 도전해볼 거라는 결심이 섰습니다.


**정리**
- 안전의무 불이행 같은 것은 자주 발생하지만 비율로 따지면 사망자 수가 낮은편이다.
- 과속의 경우 발생 건수는 낮은 편이지만 사망자 수 비율이 많다.
- 밤의 경우 운전 양이 줄어 전반적으로 사고건수, 사망자 수가 줄어들지만 과속의 경우 오히려 많아져 사고건수 및 사망자 수가 증가한다.

따라서 밤에 과속이 증가하는 문제를 해결하기 위해 감시자 즉 과속 단속이 필요해보인다.

**문제점**
- 그래프의 크기 자체를 조절하는 법이 어렵고 보기 좋게 만드는 방법이 아직 미숙하다.
- 단순 수가 아닌 상대적인 비교를 하고싶다.
- 변수 별로 어떤 그래프를 써야할 지 아직 감이 잡히지 않는다. -> 이건 공부햐아할 듯...!

**해결방법**
- 좀 더 많은 내용을 담고 싶어서 plot 종류를 cat -> bar로 교체
- 비율을 통해 절대적인 수가 아닌 상대적으로 알 수 있도록 나타냈다
- 