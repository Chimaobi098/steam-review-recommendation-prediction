"""Text feature representations and interpolated Wang & Manning NB-SVM."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.svm import LinearSVC
from .data import tokenize

def vectorizer(ngram=(1,1), tfidf=False):
    common=dict(tokenizer=tokenize,token_pattern=None,lowercase=False,ngram_range=ngram,
                min_df=2,max_features=50000,dtype=np.float64)
    if tfidf:
        return TfidfVectorizer(**common,sublinear_tf=True,norm='l2')
    return CountVectorizer(**common,binary=True)

class NBSVM(ClassifierMixin, BaseEstimator):
    """Eq. 2 log ratios, binary inputs, squared-hinge SVM, Eq. 4 interpolation.

    Input must be binary presence vectors. The intercept is retained, not mixed
    with an NB class prior; Eq. 4 interpolates feature weights only.
    """
    def __init__(self, alpha=1.0, C=1.0, beta=0.25, seed=2026):
        self.alpha=alpha; self.C=C; self.beta=beta; self.seed=seed

    def fit(self, X, y):
        self.classes_=np.array([0,1])
        p=self.alpha+np.asarray(X[y==1].sum(axis=0)).ravel()
        q=self.alpha+np.asarray(X[y==0].sum(axis=0)).ravel()
        self.r_=np.log(p/p.sum())-np.log(q/q.sum())
        weighted=X.multiply(self.r_).tocsr()
        self.svm_=LinearSVC(C=self.C,penalty='l2',loss='squared_hinge',
                          dual=False,fit_intercept=True,intercept_scaling=1,
                          tol=1e-4,max_iter=10000,random_state=self.seed).fit(weighted,y)
        w=self.svm_.coef_.ravel()
        self.interpolated_=(1-self.beta)*np.mean(np.abs(w))+self.beta*w
        self.coef_=(self.interpolated_*self.r_).reshape(1,-1)
        self.intercept_=self.svm_.intercept_.copy()
        return self

    def decision_function(self,X):
        return np.asarray(X @ self.coef_.ravel()).ravel()+self.intercept_[0]

    def predict(self,X):
        return (self.decision_function(X)>0).astype(int)
