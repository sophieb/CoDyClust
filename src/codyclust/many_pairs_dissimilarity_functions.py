# Functions to obtain the dissimilarity between many pairs of units represented in X and optionally Y

import numpy as np
from sklearn.metrics.pairwise import cosine_distances

#################################################################


def get_pairwise_dissimilarities(X, Y=None, dissimilarity_measure="cosine"):
    """
    Function to compute pairwise dissimilarities between many units whose representations are given in a
    sparse or dense matrix with one row per unit.
    If Y=None, dissimilarities for every pair of units within X are computed, otherwise dissimilarities for every pairs
    formed of one unit from X and the other unit from Y are computed (dissimilarities between X and Y).

    :param X: matrix (sparse or dense) of unit representations with one row per unit
              (dimension: n_units_X, n_features); for the text feature, this is a Document-Term matrix.
    :type X: csr_matrix or ndarray
    :param Y: matrix (sparse or dense, optional) of unit representations with one row per unit
              (dimension: n_units_Y, n_features); for the text feature, this is a Document-Term matrix.
    :type Y: None or csr_matrix or ndarray
    :param dissimilarity_measure: name given to the dissimilarity measure to compute ("cosine" by default)
    :type dissimilarity_measure: str
    
    :return: matrix of pairwise dissimilarities between unit representations
             (dimension n_units_X, n_units_X if Y=None, otherwise n_units_X, n_units_Y)
             (float values between 0 and 1 inclusively)
    :rtype: ndarray
    """
    if dissimilarity_measure == "jaccard":
        return get_jaccard_distances_from_btf(X=X, Y=Y)
    else:
        return get_cosine_dissimilarities(X=X, Y=Y)


def get_cosine_dissimilarities(X, Y=None):
    """
    Function to compute pairwise cosine dissimilarities between many units whose representations are given in a
    sparse or dense matrix with one row per unit. Cosine dissimilarity is defined as 1.0 minus the cosine similarity.
    If Y=None, dissimilarities for every pair of units within X are computed, otherwise dissimilarities for every pairs
    formed of one unit from X and the other unit from Y are computed (dissimilarities between X and Y).

    :param X: matrix (sparse or dense) of unit representations with one row per unit
              (dimension: n_units_X, n_features); for the text feature, this is a Document-Term matrix.
    :type X: csr_matrix or ndarray
    :param Y: matrix (sparse or dense, optional) of unit representations with one row per unit
              (dimension: n_units_Y, n_features); for the text feature, this is a Document-Term matrix.
    :type Y: None or csr_matrix or ndarray
    
    :return: matrix of pairwise cosine dissimilarities between unit representations
             (dimension n_units_X, n_units_X if Y=None, otherwise n_units_X, n_units_Y)
             (float values between 0 and 1 inclusively)
    :rtype: ndarray
    """
    return cosine_distances(X=X, Y=Y)
    # cannot return output in vector-form:
    # https://stackoverflow.com/questions/38333332/how-to-get-the-condensed-form-of-pairwise-distances-directly


def get_jaccard_distances_from_btf(X, Y=None):
    """
    Function to compute pairwise jaccard distances between many units whose representations are given in a
    sparse or dense matrix of binary term frequency (0-1) with one row per unit
    If Y=None, distances for every pair of units within X are computed, otherwise distances for every pairs
    formed of one unit from X and the other unit from Y are computed (distances between X and Y).

    :param X: matrix (sparse or dense) of unit binary term frequency (0-1) representation with one row per unit
              (dimension: n_units_X, n_features); for the text feature, this is a Document-Term matrix.
    :type X: csr_matrix or ndarray
    :param Y: matrix (sparse or dense, optional) of unit binary term frequency (0-1) representation with one row per
              unit (dimension: n_units_Y, n_features); for the text feature, this is a Document-Term matrix.
    :type Y: None or csr_matrix or ndarray

    :return: matrix of pairwise jaccard distance between unit representations
             (dimension n_units_X, n_units_X if Y=None, otherwise n_units_X, n_units_Y)
             (float values between 0 and 1 inclusively)
    :rtype: ndarray
    """

    # Inspired by https://stackoverflow.com/questions/32805916/compute-jaccard-distances-on-sparse-matrix

    # Pairwise numbers of terms in common
    len_intersect = get_intersection_sizes(X=X, Y=Y)
    # Numbers of terms per unit
    if Y is None:
        len_units_X = len_units_Y = len_intersect.diagonal()
    else:
        X = X.astype(bool).astype(int)
        len_units_X = np.asarray(X.sum(axis=1)).reshape(X.shape[0])
        Y = Y.astype(bool).astype(int)
        len_units_Y = np.asarray(Y.sum(axis=1)).reshape(Y.shape[0])
    # Pairwise numbers of terms in unions
    len_unions = len_units_X[:, None] + len_units_Y - len_intersect
    # Similarities
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = len_intersect / len_unions
    sim[np.logical_not(np.isfinite(sim))] = 0

    return 1.0 - sim


#################################################################


# Similarity measure instead of dissimilarity measure:

def get_intersection_sizes(X, Y=None):
    """
    Function to compute pairwise similarities between many units whose representations are given in a
    sparse or dense matrix of values with one row per unit,
    this similarity is defined as the number of non-null values in common (or the size of the intersection).
    If Y=None, similarities for every pair of units within X are computed, otherwise similarities for every pairs
    formed of one unit from X and the other unit from Y are computed (similarities between X and Y).

    :param X: matrix (sparse or dense) of unit representations with one row per unit
              (dimension: n_units_X, n_features); for the text feature, this is a Document-Term matrix.
    :type X: csr_matrix or ndarray
    :param Y: matrix (sparse or dense) of unit representations with one row per unit (optional)
              (dimension: n_units_Y, n_features); for the text feature, this is a Document-Term matrix.
    :type Y: None or csr_matrix or ndarray

    :return: matrix of pairwise intersection sizes between unit representations
             (dimension n_units_X, n_units_X if Y=None, otherwise n_units_X, n_units_Y)
             (output of the same type as input)
    :rtype: csr_matrix or ndarray
    """
    # To make sure X and Y contain indicators for the presence of a feature (0 if absent, 1 if present)
    X = X.astype(bool).astype(int)
    Y = X if Y is None else Y.astype(bool).astype(int)

    return X.dot(Y.T)
    # If input is in ndarray or dense matrix format, the following is faster.
    #   linear_kernel(X=X, Y=Y)
    # But in this code, we always input a sparse csr_matrix to the function
