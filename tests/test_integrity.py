"""Focused checks of the benchmark math and leakage-sensitive transformations."""
import unittest
import numpy as np
from scipy.sparse import csr_matrix
from steam_nlp.models import NBSVM,vectorizer
from steam_nlp.data import normalize,tokenize

class Integrity(unittest.TestCase):
    def test_negation_and_no_validation_vocabulary(self):
        v=vectorizer((1,2))
        v.fit([normalize("I don't like it, not good!")]*2)
        self.assertIn("don't",v.vocabulary_)
        self.assertIn('not good',v.vocabulary_)
        before=dict(v.vocabulary_)
        v.transform(['validationonlyword'])
        self.assertEqual(before,v.vocabulary_)
        self.assertNotIn('validationonlyword',v.vocabulary_)

    def test_paper_ratio_and_interpolation(self):
        X=csr_matrix([[1.,0.,1.],[1.,0.,0.],[0.,1.,1.],[0.,1.,0.]])
        y=np.array([1,1,0,0]); m=NBSVM().fit(X,y)
        np.testing.assert_allclose(m.r_,[np.log(3),-np.log(3),0],atol=1e-12)
        w=m.svm_.coef_.ravel()
        expected=np.asarray(X.multiply(m.r_) @ (0.75*np.mean(np.abs(w))+0.25*w)).ravel()+m.svm_.intercept_[0]
        np.testing.assert_allclose(m.decision_function(X),expected)
        r=m.r_.copy(); m.predict(csr_matrix([[0.,0.,1.]]))
        np.testing.assert_array_equal(r,m.r_)

    def test_equivalent_duplicate_keys(self):
        self.assertEqual(tokenize(normalize('NOT good!!')),tokenize(normalize('not good.')))

if __name__=='__main__':unittest.main()
