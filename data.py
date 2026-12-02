"""Synthetic training data for the CampusConnect placement predictor (a toy only)."""
import numpy as np
FEATURES = ['cgpa', 'internships', 'projects', 'coding_score']
def make_data(n, seed=0, drift=False):
    rng = np.random.default_rng(seed)
    if not drift:
        cgpa=rng.normal(7.5,1.0,n); internships=rng.poisson(1.0,n); projects=rng.poisson(3.0,n); coding=rng.normal(55,15,n)
    else:
        cgpa=rng.normal(6.4,1.0,n); internships=rng.poisson(0.3,n); projects=rng.poisson(3.0,n); coding=rng.normal(82,8,n)
    cgpa=np.round(np.clip(cgpa,4,10),2); internships=np.clip(internships,0,5); projects=np.clip(projects,0,12); coding=np.round(np.clip(coding,0,100),1)
    X=np.column_stack([cgpa,internships,projects,coding])
    score=(0.6*(cgpa-7.0)+0.3*internships+0.05*projects+0.02*(coding-55)+2.5*((coding>55)&(projects>=3))+2.0*((internships>=1)&(cgpa>7.2))-2.5*(cgpa<6.2)-2.2)
    p=1/(1+np.exp(-score)); y=(rng.random(n)<p).astype(int)
    return X,y
