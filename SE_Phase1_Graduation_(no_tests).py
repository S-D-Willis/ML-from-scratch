#!/usr/bin/env python
# coding: utf-8

# To graduate from the classical machine learning ciriculum and move on to the new stuff, I need to implement, from scratch:
# - Decision tree ✅
# - Random Forest ✅
# - Logistic (multinomial) ✅
# - K-nearest neighbors ✅
# - K-means (with initialization beyond random, like ++) ✅

# Feels most natural to start with logistic regression

# # Logistic Regression

# In[32]:


import numpy as np

def logistic(X: np.ndarray, y: np.ndarray, clip_eps=0.0001, 
             tol=1e-8, intercept = True, verbose=False, iters=100,
             learning_rate=0.1):
    if intercept:
        feats = np.c_[X, np.ones(X.shape[0])]
    else:
        feats = X
    params = np.zeros(feats.shape[1])
    
    def sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def loss(feats, y, params):
        yp = np.clip(sigmoid(feats@params), clip_eps, 1-clip_eps)
        return -np.sum(y * np.log(yp) + (1-y) * np.log(1-yp))/feats.shape[0]
    
    def grad_descent(feats, y, params, learning_rate):
        yp = np.clip(sigmoid(feats@params), clip_eps, 1-clip_eps)
        return params - learning_rate * (feats.T @ (yp - y)) / feats.shape[0]
    
    iterations = 0
    old_loss = np.inf
    while iterations < iters:
        old_params, params = params, grad_descent(feats, y, params, learning_rate)
        l = loss(feats, y, params)
        if np.abs(old_loss - l) < tol:
            break
        old_loss = l
        iterations+=1
        if verbose:
            print(l)
    return params


# # Softmax Regression

# In[33]:


def multi_logistic(X: np.ndarray, y: np.ndarray, clip_eps = 1e-12,
            tol=1e-8, intercept=True, verbose=False, max_iters=100, 
                  learning_rate=0.1):
    if intercept:
        feats = np.c_[X, np.ones(X.shape[0])]
    else:
        feats=X
        
    classes, y_idx = np.unique(y, return_inverse=True)
    n, p, K = (*feats.shape, len(classes))
    Y = np.zeros((n,K), dtype=float)
    Y[np.arange(n), y_idx] = 1.0
    
    weights = np.zeros((feats.shape[1], K))

    def softmax(Z):
        Z = Z -np.max(Z, axis=1, keepdims=True)
        expd = np.exp(Z)
        return expd / np.sum(expd, axis=1, keepdims=True)
    
    iters=0
    old_loss=float("inf")
    
    while (iters < max_iters):
        
        scores = feats @ weights
        P = softmax(scores)
        P_safe = np.clip(P, clip_eps, 1-clip_eps)
        loss = -np.mean(np.sum(Y*np.log(P_safe), axis=1))
        grad = feats.T @ (P - Y) / n 
        weights -= learning_rate * grad
    
        if np.abs(old_loss - loss) < tol:
            break
            
        old_loss=loss
        iters+=1
        
        
    #now i have the params and every thing 
    # what do i want to return?
    predictions = classes[np.argmax(softmax(feats @ weights), axis=1)]
    
    return weights, classes, predictions


# # KNN
# ### this only took me 90 minutes!

# In[5]:


import numpy as np
import heapq
from collections import Counter
def knn(X, y, k, xo, method="c"):
    
    distances = np.sum((X - xo) ** 2, axis=1)  
    d_with_indices = [(-d,i) for d,i in zip(distances,range(len(distances)))]

    def ksmallest(arr,k):
        heap = arr[:k]
        heapq.heapify(heap)
        
        for x in arr[k:]:
            if x > heap[0]:
                heapq.heapreplace(heap,x)
        return heap
                        
    ans = ksmallest(d_with_indices, k)
    vals = [y[v] for _,v in ans]
    
    if method == "c":
        return Counter(vals).most_common(1)[0][0]
    else:
        return np.mean(vals)


# # K-means ++

# In[ ]:


## this shit happens in two steps, the ++ part, and the clustering algo
## want smart initialization
## this happens by choosing at random (unformly )
import random
import numpy as np
def kmeansplusplus(X,k):
    n, p = X.shape
    used_indices = [None]*k
    used_indices[0] = random.randint(0, n-1)
    used= set()
    used.add(used_indices[0])
    
    #######first_point = X[used_indices[0]] ## step 1
    
    ## now we want to compute the min distance between each non-centroid and centroid
    ##iteration = 1  ### SUS
    def plusplusinit():
        for centroid in range(1,k):

            distribution_score=[0]*n

            for index in range(n):
                if index in used:
                    continue

                min_dist = float('inf')
                for idx in used:
                    ##want to compute the distance between X[index] and X[idx]:
                    d = np.sum((X[index]-X[idx])**2)
                    if d < min_dist:
                        min_dist = d

                ## so now for index we have found the min dist
                ## we need to create the pull from D[x]^2 probability distribution
                distribution_score[index]=min_dist

            normalization=np.cumsum(distribution_score)
            total = normalization[-1]
            if total == 0:
                raise ValueError("All remaining points identical to existing centroids")
            rand=random.uniform(0, total)
            l,r=0,n-1
            while l<r:
                mid=(l+r)//2
                if rand>normalization[mid]:
                    l=mid+1
                else:
                    r=mid

            used_indices[centroid] = l
            used.add(l)

        return X[used_indices]

#### INITIALIZATION IS DONE; NOW TIME FOR LLOYD'S ALGO
    
    # i guess instead technically what we want is to assign each observation to a cluster 
    # (which i could do in the init)
    # then for each cluster I would compute the centroid (which may no longer be an actual point in the data)
    # then loop 1) centroid computation and 2) assigning to nearest centroid
    
    # so then, for every point i need to find the distance from each centroid and take the min?
    new_centroids = plusplusinit() # this is nxk matrix of positions
    centroids = np.zeros((k,p), dtype=float)
    distances = np.empty((n,k), dtype=float)
    
    
    tol=1e-5
    max_iter=1000
    iteration=0
    while np.linalg.norm(new_centroids - centroids, axis=1).max()>tol and iteration<max_iter:

        centroids = new_centroids.copy()
        for j,c in enumerate(centroids):
            distances[:,j] = np.sum((X-c)**2, axis=1)
        closest_centroids=distances.argmin(axis=1)
        clusters = [[] for _ in range(k)]

        for idx, slot in enumerate(closest_centroids):
            clusters[slot].append(idx)

        for loc, group in enumerate(clusters):
            if len(group)==0:
                #raise ValueError("Got an empty cluster, yikes!")
                # replacing with furthest point reseed
                new_centroids[loc] = X[np.argmax(distances.min(axis=1))]
            new_centroids[loc] = X[group].mean(axis=0)
        iteration+=1
            
    
    centroids = new_centroids
    for j,c in enumerate(centroids):
        distances[:,j] = np.sum((X-c)**2, axis=1)
    closest_centroids=distances.argmin(axis=1)
    clusters = [[] for _ in range(k)]

    for idx, slot in enumerate(closest_centroids):
        clusters[slot].append(idx)
                
    return clusters


# # Decision Tree

# In[17]:


import numpy as np
from collections import Counter

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        
    def is_leaf(self):
        return self.value is not None

class DecisionTree:
    def __init__(self, max_depth=10, min_samples_split=2, n_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.root = None
        
    def fit(self, X, y):
        self.n_features = self.n_features or X.shape[1]
        self.root = self._grow_tree(X, y, depth=0)
        
    def predict(self, X):
        return np.array([self._traverse(x, self.root) for x in X])
    
    def _traverse(self, x, node):
        if node.is_leaf():
            return node.value
        
        if x[node.feature] <= node.threshold:
            return self._traverse(x, node.left)
        return self._traverse(x, node.right)
    
    def _gini(self, y):
        counts = np.bincount(y)
        probs = counts/len(y)
        return 1-np.sum(probs**2)
    
    # this is parent gini minus weighted average of gini of children
    def _information_gain(self, y, X_column, threshold):
        # parent gini
        parent_gini = self._gini(y)
        
        # a split, and we calculate the weights
        left_mask = X_column <= threshold
        n_left = left_mask.sum()
        n_right = (~left_mask).sum()
        
        if n_left == 0 or n_right == 0:
            return 0
        
        n = len(y)
        
        # children gini
        gini_left = self._gini(y[left_mask])
        gini_right = self._gini(y[~left_mask])
        #use weights and all ginis to calculate information gain
        child_gini = (n_left / n)*gini_left + (n_right / n) * gini_right
        return parent_gini - child_gini
        
    # brute force, can be optimized
    def _best_split(self, X, y):
        best_gain = 0
        best_feat, best_thresh = None, None
        
        feat_idxs = np.random.choice(X.shape[1], self.n_features, replace=False)
        
        for feat_idx in feat_idxs:
            for thresh in np.unique(X[:, feat_idx]):
                gain = self._information_gain(y, X[:, feat_idx], thresh)
                if gain > best_gain:
                    best_gain, best_feat, best_thresh = gain, feat_idx, thresh
                    
        return best_feat, best_thresh
    
    def _most_common_label(self, y):
        return Counter(y).most_common(1)[0][0]
    
    def _grow_tree(self, X, y, depth):
        n = X.shape[0]
    
        num_classes = len(np.unique(y))
        
        if (depth >= self.max_depth
           or num_classes == 1
           or n < self.min_samples_split):
            return Node(value=self._most_common_label(y))
        
        best_feat, best_thresh = self._best_split(X,y)
        if best_feat is None:
            return Node(value=self._most_common_label(y))
        
        left_mask = X[:, best_feat] <= best_thresh
        left_child = self._grow_tree(X[left_mask], y[left_mask], depth+1)
        right_child = self._grow_tree(X[~left_mask], y[~left_mask], depth+1)
        
        return Node(feature=best_feat, threshold=best_thresh, left=left_child, right=right_child)    


# # Random Forest

# In[18]:


class RandomForest:
    def __init__(self, n_trees, max_depth=10, min_samples_split=2, n_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.trees = []
        
    def fit(self, X, y):
        self.trees = []
        n_samples, n_feats = X.shape
        
        self.n_features = self.n_features or int(np.sqrt(n_feats))
        
        for _ in range(self.n_trees):
            tree = DecisionTree(
            max_depth = self.max_depth,
            min_samples_split = self.min_samples_split,
            n_features = self.n_features)
            
            idxs = np.random.choice(n_samples, n_samples, replace=True)
            X_bootstrap, y_bootstrap = X[idxs], y[idxs]

            tree.fit(X_bootstrap, y_bootstrap)
            self.trees.append(tree)
    
    def predict(self, X):
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        
        final_preds = [None]*X.shape[0]
        for sample_idx in range(X.shape[0]):
            votes = tree_preds[:, sample_idx]
            
            majority = Counter(votes).most_common(1)[0][0]
            final_preds[sample_idx] = majority
            
        return np.array(final_preds)

