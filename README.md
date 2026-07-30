## Introduction
Matrix factorization (MF) is a powerful tool widely used for feature extraction. However, most existing sparse MF methods promote sparsity independently of cluster assignment structure. To overcome this drawback, we propose a novel graph-regularized cardinality-constrained orthogonal semi-nonnegative matrix factorization (GCOSNMF) method. GCOSNMF imposes an $\ell_0$-norm constraint on the basis matrix and exact orthogonality on the sample representation, thereby incorporating cluster assignment structure into sparse feature extraction. Furthermore, we propose a Proximal Alternating Hard-Thresholding and Retraction (PAHTR) algorithm to directly solve the original GCOSNMF.

This package contains code for the GCOSNMF problem in the paper[<sup>1</sup>](#refer-id).

## Matlab code
A toy example explains how to use this function. For "GCOSNMF", run the function '[main_Run_me.m](GCOSNMF/main_Run_me.m)'.


## Data
This code has built-in the FashionMNIST and OrganSMNIST datasets mentioned in our paper[<sup>1</sup>](#refer-id), and the rest of the data can be downloaded from the mentioned public website.



## Reference
<div id="refer-id"></div>
[1] Graph-Regularized Cardinality-Constrained Orthogonal Semi-NMF for Clustering via Hard Thresholding and Retraction
