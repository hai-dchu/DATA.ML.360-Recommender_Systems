# Instruction on how to install and run the notebook
create a new envrionment and install required packages:
```
conda env create -f environment.yml
```

# DATA.ML.360 Recommender Systems
Author: Hai Chu  
Student number: 152194657

# Import required libraries


```python
%pip install pandas numpy --quiet
```

    Note: you may need to restart the kernel to use updated packages.
    


```python
import pandas as pd
import numpy as np
links_name = './ml-latest-small/links.csv'
movies_name = './ml-latest-small/movies.csv'
ratings_name = './ml-latest-small/ratings.csv'

links = pd.read_csv(links_name)
movies = pd.read_csv(movies_name)
ratings = pd.read_csv(ratings_name)
```

# Part 1

## a\) Download the MovieLens 100k rating dataset & display the first few rows


```python
links.head(5)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>movieId</th>
      <th>imdbId</th>
      <th>tmdbId</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>114709</td>
      <td>862.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>113497</td>
      <td>8844.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>113228</td>
      <td>15602.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>114885</td>
      <td>31357.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>113041</td>
      <td>11862.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
movies.head(5)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>movieId</th>
      <th>title</th>
      <th>genres</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>Toy Story (1995)</td>
      <td>Adventure|Animation|Children|Comedy|Fantasy</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>Jumanji (1995)</td>
      <td>Adventure|Children|Fantasy</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>Grumpier Old Men (1995)</td>
      <td>Comedy|Romance</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>Waiting to Exhale (1995)</td>
      <td>Comedy|Drama|Romance</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>Father of the Bride Part II (1995)</td>
      <td>Comedy</td>
    </tr>
  </tbody>
</table>
</div>




```python
ratings = ratings.drop(['timestamp'], axis=1)
ratings.head(5)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>userId</th>
      <th>movieId</th>
      <th>rating</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>1</td>
      <td>4.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>3</td>
      <td>4.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1</td>
      <td>6</td>
      <td>4.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>1</td>
      <td>47</td>
      <td>5.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>1</td>
      <td>50</td>
      <td>5.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
print(f'Total number of ratings: {ratings["rating"].count()}')
```

    Total number of ratings: 100836
    

## b) User-based collaborative filtering approach, using Pearson correlation function

Pearson correlation function:  
$\begin{align}
sim(a,b) = \frac{\sum_{p\in P}(r_{a,p}-\bar{r_a})(r_{b,p}-\bar{r_b})}{\sqrt{\sum_{p\in P}(r_{a,p}-\bar{r_a})^2}\sqrt{\sum_{p\in P}(r_{b,p}-\bar{r_b})^2}}
\end{align}$
with
- $a$, $b$: users
- $r_{a,p}$: rating of user $a$ for item $p$
- $r_{b,p}$: rating of user $b$ for item $p$
- P: set of items rated by both $a$ and $b$
- $\bar{r_a}$, $\bar{r_b}$: the mean of the ratings of user $a$ and $b$


```python
def pearson_sim(user1, user2):
    if user1 == user2:
        return 1
    user1_rating = ratings[ratings['userId'] == user1]
    user2_rating = ratings[ratings['userId'] == user2]
    user1_mean = np.mean(user1_rating['rating'])
    user2_mean = np.mean(user2_rating['rating'])
    join_rating = user1_rating.merge(user2_rating, how='inner', on='movieId')
    if len(join_rating) == 0:
        return 0
    a = np.sum((join_rating['rating_x'] - user1_mean) * (join_rating['rating_y'] - user2_mean))
    b = np.linalg.norm(join_rating['rating_x'] - user1_mean) * np.linalg.norm(join_rating['rating_y'] - user2_mean)
    if b == 0: b = 1
    return a / b

pearson_sim(1, 3)
```




    np.float64(0.011225168459991653)



## c) Prediction function presented in class for predicting movies scores 

The prediction function presented in the lecture:  
$\begin{align}
pred(a,p) = \bar{r_a} + \frac{\sum_{b\in N} sim(a,b)*(r_{b,p}-\bar{r_b})}{\sum_{b\in N} sim(a,b)}
\end{align}$
with:
- $a$, $b$: users
- $r_{b,p}$: rating of user $b$ for item $p$
- $N$: set of users which rate item $p$
- $\bar{r_a}$, $\bar{r_b}$: the mean of the ratings of user $a$ and $b$


```python
def predict_user_rating(user, item, sim='pearson'):
    if not ratings.query(f"userId == {user} and movieId == {item}")['rating'].empty:
        return ratings.query(f"userId == {user} and movieId == {item}")['rating'].squeeze()
    user_rating = ratings[ratings['userId'] == user]
    user_mean = np.mean(user_rating['rating'])
    users = ratings[ratings['movieId'] == item]
    a = 0
    b = 0
    if sim == 'pearson':
        sim = pearson_sim
    elif sim == 'cosine':
        sim = cosine_sim
    if len(users) == 0:
        return user_mean
    for i in range(len(users)):
        u = users.iloc[i]
        u_mean = np.mean(ratings[ratings['userId'] == u['userId']]['rating'])
        a += sim(user, u['userId']) * (u['rating'] - u_mean)
        b += sim(user, u['userId'])
    if b == 0: b = user_mean
    return user_mean + (a / b)

print(f'user = 1, movie = 1: {ratings.query("userId == 1 and movieId == 1")["rating"].squeeze()}')
print(predict_user_rating(1, 7820, 'pearson'))
```

    user = 1, movie = 1: 4.0
    73.76696876551169
    

## d) Design a new similarity function

Cosine similarity calculates the cosine of the angle between the two users' join rating (the rating of the movies that are rated by both users). The value of cosine are ranged from -1 to 1, with -1 being the most different users, and 1 means the two users are identical.

Cosine similarity function:  
$\begin{align}
sim(a, b) = \frac{\sum_{p\in P}r_{a, p}\cdot r_{b,p}}{\sqrt{\sum_{p\in P}r_{a,p}^2}\cdot \sqrt{\sum_{p\in P}r_{a,p}^2}}
\end{align}$
with:
- $a$, $b$: users
- $r_{a,p}$: rating of user $a$ for item $p$
- P: set of items rated by both $a$ and $b$


```python
def cosine_sim(user1, user2):
    if user1 == user2:
        return 1
    user1_rating = ratings[ratings['userId'] == user1]
    user2_rating = ratings[ratings['userId'] == user2]
    join_rating = user1_rating.merge(user2_rating, how='inner', on='movieId')
    if len(join_rating) == 0:
        return 0
    a = np.sum(join_rating['rating_x'] * join_rating['rating_y'])
    b = np.linalg.norm(join_rating['rating_x']) * np.linalg.norm(join_rating['rating_y'])
    if b == 0: b = 1
    return a / b

cosine_sim(1, 3)
```




    np.float64(0.7919033104178548)




```python
print(f'pearson similarity: {predict_user_rating(1, 5)}')
print(f'cosine similarity: {predict_user_rating(1, 5, cosine_sim)}')
```

    pearson similarity: 20.619772093428068
    cosine similarity: 3.841127888740955
    

## e) Produce group recommendation based on the user-based collaborative filtering approach

In the lecture, the group recommendation is calculated as below:
1. Average aggregation:  
For each item available, the score of an item for a group $g$ is:  
$\begin{align}
r^*(g,i) = \frac{1}{n}\sum_{u\in G} r^*(u,i)
\end{align}$
With $r^*(u,i)$ being the rating of user $u$ for item $i$ if that rating is available else the predicted rating of user $u$ for item $i$
2. Least misery aggregation:  
For each item available, the score of an item for a group $g$ is:  
$\begin{align}
r^*(g,i) = MIN_{u\in G} (r^*(u,i))
\end{align}$
With $r^*(u,i)$ being the rating of user $u$ for item $i$ if that rating is available else the predicted rating of user $u$ for item $i$

## helper function to fill the missing ratings


```python
def make_user_movie_rating(group, datafile):
    current_ratings = ratings.copy()
    for u in group:
        for m in current_ratings.index:
            mask = (current_ratings['userId'] == u) & (current_ratings['movieId'] == m)
            if not mask.any():
                pred = predict_user_rating(u,m)
                while type(pred) != np.float64:
                    pred = predict_user_rating(u,m)
                current_ratings.loc[len(current_ratings)] = [u, m, pred]
    current_ratings = current_ratings \
        .pivot(columns='userId', index='movieId', values='rating') \
        .loc[:, group]

    current_ratings.to_csv(datafile)
    return current_ratings
```


```python
def get_movie_name(movie_ids):
    return movies.query(f'movieId in {movie_ids}')
```


```python
def predict_group(group, agg='average', datafile='predict_ratings.csv', k=100):
    try:
        current_ratings = pd.read_csv(datafile)
    except FileNotFoundError:
        current_ratings = make_user_movie_rating(group, datafile)

    for u in group:
        if u not in current_ratings.index:
            current_ratings = make_user_movie_rating(group, datafile)
            break
        
    # Average method
    if agg == 'average':
        print(agg)
        # return current_ratings
        res = current_ratings.mean(axis=1)
        res = res.sort_values(ascending=False)
        return res[:k]
    # Least misery method
    elif agg == 'least_misery':
        print(agg)
        res = current_ratings.min(axis=1)
        res = res.sort_values(ascending=False)
        return res[:k]

group = [1, 2, 3] #, 4, 5, 6, 7, 8, 9, 10]
a = predict_group(group, agg='least_misery')
get_movie_name(a.index.to_list())
```

    least_misery
    




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>movieId</th>
      <th>title</th>
      <th>genres</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>68</th>
      <td>76</td>
      <td>Screamers (1995)</td>
      <td>Action|Sci-Fi|Thriller</td>
    </tr>
    <tr>
      <th>158</th>
      <td>187</td>
      <td>Party Girl (1995)</td>
      <td>Comedy</td>
    </tr>
    <tr>
      <th>324</th>
      <td>366</td>
      <td>Wes Craven's New Nightmare (Nightmare on Elm S...</td>
      <td>Drama|Horror|Mystery|Thriller</td>
    </tr>
    <tr>
      <th>799</th>
      <td>1046</td>
      <td>Beautiful Thing (1996)</td>
      <td>Drama|Romance</td>
    </tr>
    <tr>
      <th>801</th>
      <td>1049</td>
      <td>Ghost and the Darkness, The (1996)</td>
      <td>Action|Adventure</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>8994</th>
      <td>139642</td>
      <td>Southpaw (2015)</td>
      <td>Action|Drama</td>
    </tr>
    <tr>
      <th>9099</th>
      <td>143969</td>
      <td>Er ist wieder da (2015)</td>
      <td>Comedy</td>
    </tr>
    <tr>
      <th>9166</th>
      <td>148671</td>
      <td>Saw (2003)</td>
      <td>Crime|Horror</td>
    </tr>
    <tr>
      <th>9463</th>
      <td>168252</td>
      <td>Logan (2017)</td>
      <td>Action|Sci-Fi</td>
    </tr>
    <tr>
      <th>9710</th>
      <td>187595</td>
      <td>Solo: A Star Wars Story (2018)</td>
      <td>Action|Adventure|Children|Sci-Fi</td>
    </tr>
  </tbody>
</table>
<p>100 rows × 3 columns</p>
</div>




```python
movies.query(f'movieId in {a.index.to_list()}')
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>movieId</th>
      <th>title</th>
      <th>genres</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>68</th>
      <td>76</td>
      <td>Screamers (1995)</td>
      <td>Action|Sci-Fi|Thriller</td>
    </tr>
    <tr>
      <th>158</th>
      <td>187</td>
      <td>Party Girl (1995)</td>
      <td>Comedy</td>
    </tr>
    <tr>
      <th>324</th>
      <td>366</td>
      <td>Wes Craven's New Nightmare (Nightmare on Elm S...</td>
      <td>Drama|Horror|Mystery|Thriller</td>
    </tr>
    <tr>
      <th>799</th>
      <td>1046</td>
      <td>Beautiful Thing (1996)</td>
      <td>Drama|Romance</td>
    </tr>
    <tr>
      <th>801</th>
      <td>1049</td>
      <td>Ghost and the Darkness, The (1996)</td>
      <td>Action|Adventure</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>8994</th>
      <td>139642</td>
      <td>Southpaw (2015)</td>
      <td>Action|Drama</td>
    </tr>
    <tr>
      <th>9099</th>
      <td>143969</td>
      <td>Er ist wieder da (2015)</td>
      <td>Comedy</td>
    </tr>
    <tr>
      <th>9166</th>
      <td>148671</td>
      <td>Saw (2003)</td>
      <td>Crime|Horror</td>
    </tr>
    <tr>
      <th>9463</th>
      <td>168252</td>
      <td>Logan (2017)</td>
      <td>Action|Sci-Fi</td>
    </tr>
    <tr>
      <th>9710</th>
      <td>187595</td>
      <td>Solo: A Star Wars Story (2018)</td>
      <td>Action|Adventure|Children|Sci-Fi</td>
    </tr>
  </tbody>
</table>
<p>100 rows × 3 columns</p>
</div>



## f) Define a way to count disagreements between the users in a group
The proposed method is 
1. Calculate the rating (sastifaction) of each user for each movies suggested by average method and least misery method.  
2. For each movie, the min sastifaction score is subtracted from the max sastifaction score to get the disagreement score between the group for that movie. 
3. The average of these disagreement score forms the overall disagreement score for each method.
4. Return the suggestion by the method with the smallest disagreement score.

Disagreement score  
$\begin{align}
d(p) = (MAX_{u\in G}r^*_{u,p} - MIN_{u\in G}r^*_{u,p}) \forall p \in P
\end{align}$
with:
- $u$: user
- $G$: set of users in the group
- $r_{u,p}$: rating of user $a$ for item $p$
- $P$: set of all items

Overall disagreement score  
$\begin{align}
d_{G,P} = AVE(d(p))\forall p \in P
\end{align}$
with:
- $G$: set of users in the group
- $P$: set of items recommended by each method of aggregation: average and least misery  

The function returns the result from the method with a smaller overall disagreement score (less conflict between users in the group). The method ensures that the result causes the least disagreement among users of the same group.


```python
def cal_group_rec_with_disagreement(group, datafile='predict_ratings.csv', k=100, sim='pearson'):

    try:
        current_ratings = pd.read_csv(datafile)
    except FileNotFoundError:
        current_ratings = make_user_movie_rating(group, datafile)

    for u in group:
        if u not in current_ratings.index:
            current_ratings = make_user_movie_rating(group, datafile)
            break    

    # if agg == 'average':
    #     print(agg)
    res_ave = current_ratings.mean(axis=1)
    res_ave = res_ave.sort_values(ascending=False)
    ave = res_ave[:k]
    # elif agg == 'least_misery':
    #     print(agg)
    res_lm = current_ratings.min(axis=1)
    res_lm = res_lm.sort_values(ascending=False)
    lm = res_lm[:k]
    sas_ave = np.zeros((len(group), k))
    sas_lm = np.zeros((len(group), k))
    for i, user in enumerate(group):
        for j, m in enumerate(ave.keys()):
            pred = predict_user_rating(user, m)
            if (type(pred) != np.float64): 
                pred = predict_user_rating(user, m, sim)
            sas_ave[i,j] = pred
        for m in lm.keys():
            pred = predict_user_rating(user, m)
            if (type(pred) != np.float64): 
                pred = predict_user_rating(user, m, sim)
            sas_lm[i,j] = pred
    # sas_ave = np.sum(sas_ave) / len(sas_ave)
    # sas_lm = np.sum(sas_lm) / len(sas_lm)
    dissas_ave = np.average(np.max(sas_ave, axis=1) - np.min(sas_ave, axis=1))
    dissas_lm = np.average(np.max(sas_lm, axis=1) - np.min(sas_lm, axis=1))
    return ave if dissas_ave < dissas_lm else lm
    
group = [1, 2, 3]
a = cal_group_rec_with_disagreement(group, sim='cosine')
get_movie_name(a.index.tolist())
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>movieId</th>
      <th>title</th>
      <th>genres</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>68</th>
      <td>76</td>
      <td>Screamers (1995)</td>
      <td>Action|Sci-Fi|Thriller</td>
    </tr>
    <tr>
      <th>158</th>
      <td>187</td>
      <td>Party Girl (1995)</td>
      <td>Comedy</td>
    </tr>
    <tr>
      <th>324</th>
      <td>366</td>
      <td>Wes Craven's New Nightmare (Nightmare on Elm S...</td>
      <td>Drama|Horror|Mystery|Thriller</td>
    </tr>
    <tr>
      <th>799</th>
      <td>1046</td>
      <td>Beautiful Thing (1996)</td>
      <td>Drama|Romance</td>
    </tr>
    <tr>
      <th>801</th>
      <td>1049</td>
      <td>Ghost and the Darkness, The (1996)</td>
      <td>Action|Adventure</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>8994</th>
      <td>139642</td>
      <td>Southpaw (2015)</td>
      <td>Action|Drama</td>
    </tr>
    <tr>
      <th>9099</th>
      <td>143969</td>
      <td>Er ist wieder da (2015)</td>
      <td>Comedy</td>
    </tr>
    <tr>
      <th>9166</th>
      <td>148671</td>
      <td>Saw (2003)</td>
      <td>Crime|Horror</td>
    </tr>
    <tr>
      <th>9463</th>
      <td>168252</td>
      <td>Logan (2017)</td>
      <td>Action|Sci-Fi</td>
    </tr>
    <tr>
      <th>9710</th>
      <td>187595</td>
      <td>Solo: A Star Wars Story (2018)</td>
      <td>Action|Adventure|Children|Sci-Fi</td>
    </tr>
  </tbody>
</table>
<p>100 rows × 3 columns</p>
</div>


