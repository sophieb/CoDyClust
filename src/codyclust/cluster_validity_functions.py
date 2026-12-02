# Functions to compute internal cluster validity indexes

import numpy as np
from sklearn.metrics import silhouette_score
from collections import OrderedDict

import single_unit_representation_functions as rf
import many_pairs_dissimilarity_functions as df
from utils import Utils


#################################################################


def get_cluster_validity_indexes(active_stream, exclude_constrained, representation_name, dissimilarity_measure, indexes,
                                 auto_tuning_node_id=None, inactive_stream=None):
    """
    Function to compute internal cluster validity indexes (CVIs) for a partition

    :param active_stream: active clusters data
    :type active_stream: dict[str, dict]
    :param exclude_constrained: if True the CVIs are computed completely ignoring the constrained groups (therefore ignoring
                            clusters containing only constrained groups), otherwise every group is considered in the
                            computation (no matter if it was constrained or not).
    :type exclude_constrained: bool
    :param representation_name: name given to the representation to use
    :type representation_name: str
    :param dissimilarity_measure: name given to the dissimilarity measure to use ("cosine" by default)
    :type dissimilarity_measure: str
    :param indexes: name of indexes to compute, accepted names are "silhouette", "simplified_silhouette",
                    "generalized_calinski-harabasz", "modified_davies-bouldin" and "generalized_dunn"
    :type indexes: str or list[str]
    :param auto_tuning_node_id: identification of the node in the grid search for automatic hyperparameters tuning,
                                fields "clusters" and "relations" for those nodes are used in the computations.
                                None (default) if main fields "clusters" and "relations" should be used.
    :type auto_tuning_node_id: str or None
    :param inactive_stream: inactive clusters data. None (default) if inactive clusters should not be taken into account
    :type inactive_stream: dict[str, dict] or None

    :return: cluster validity indexes (CVIs)
    :rtype: list[float]
    """
    is_indexes_list = isinstance(indexes, list)
    if not is_indexes_list:
        indexes = [indexes]
    
    # Building dictionaries for groups and clusters, and ndarray for relations, used in cvi computation
    groups = active_stream["groups"].copy()
    stream_info = active_stream["streamInfo"].copy()
    if auto_tuning_node_id is None:
        clusters = active_stream["clusters"].copy()
        relations = active_stream["relations"].copy()
    else:
        clusters = active_stream["autoTuningClusterings"][auto_tuning_node_id]["clusters"].copy()
        relations = active_stream["autoTuningClusterings"][auto_tuning_node_id]["relations"].copy()
    if inactive_stream is not None:
        groups.update(inactive_stream["archivedGroups"])
        clusters.update(inactive_stream["archivedClusters"])
        relations = np.vstack((relations, inactive_stream["archivedRelations"]))
        stream_info["postCount"] += inactive_stream["inactiveStreamInfo"]["postCountInactive"]
        for term in inactive_stream["inactiveStreamInfo"]["textDFInactive"].keys():
            if term not in stream_info["textTermIndexes"]:
                stream_info["textTermIndexes"][term] = len(stream_info["textTermIndexes"])
        for field_name in ["textTFInitiating", "textTFConstrained", "textDF"]:
            for term, count in inactive_stream["inactiveStreamInfo"][field_name + "Inactive"].items():
                stream_info[field_name][term] = stream_info[field_name].get(term, 0) + count
    
    # Identifying ids and labels for groups used in cvi computation
    group_ids = []
    labels_xi = []
    cluster_indexes = OrderedDict()
    for i in range(relations.shape[0]):
        group_id = relations[i, 0]
        if not (exclude_constrained and not groups[group_id]["isInitiating"]):
            group_ids.append(group_id)
            cluster_id = relations[i, 2]
            cluster_index = cluster_indexes.setdefault(cluster_id, len(cluster_indexes))
            labels_xi.append(cluster_index)
    
    # Obtaining representations for groups in group_ids
    # (matrix with one row per group, respecting the order in group_ids, and one column per representation dimension
    #  row = vector representation for a group in the space of terms encountered in stream)
    index_vs_value_all_groups = []  # dict of (column_index: non_zero_value) pairs per group
    for group_id in group_ids:
        representation = rf.get_representation(
            ids_groups_in_unit=[group_id],
            groups=groups,
            dict_with_already_computed_stats=None,
            stream_info=stream_info,
            representation_name=representation_name,
            constrained_groups_weight=1
        )
        index_vs_value_this_group = {}
        for term, freq in representation.items():
            index_vs_value_this_group[stream_info["textTermIndexes"][term]] = freq
        index_vs_value_all_groups.append(index_vs_value_this_group)
    # Sparse matrix creation
    group_representations = Utils.build_csr_matrix(
        index_vs_value_all_groups,
        shape=(len(group_ids), len(stream_info["textTermIndexes"]))
    )
    
    # Obtaining representations for clusters in cluster_indexes, if required for the requested indexes
    if any(i in indexes for i in ["simplified_silhouette", "generalized_calinski-harabasz",
                                  "modified_davies-bouldin", "generalized_dunn"]):
        # (matrix with one row per cluster, respecting the order in cluster_indexes, and one column per representation
        #  dimension, row = vector representation for a cluster (centroid) in the space of terms encountered in stream)
        index_vs_value_all_clusters = []  # dict of (column_index: non_zero_value) pairs per cluster
        for cluster_id in cluster_indexes.keys():
            representation = rf.get_representation(
                ids_groups_in_unit=[],  # simplified computation here because if exclude_constrained, clusters containing
                groups={},  # only constrained groups are discarded, and tf are taken from dict_with_already_computed_stats
                dict_with_already_computed_stats=clusters[cluster_id],
                stream_info=stream_info,
                representation_name=representation_name,
                constrained_groups_weight=0 if exclude_constrained else 1
            )
            index_vs_value_this_cluster = {}
            for term, freq in representation.items():
                index_vs_value_this_cluster[stream_info["textTermIndexes"][term]] = freq
            index_vs_value_all_clusters.append(index_vs_value_this_cluster)
        # Sparse matrix creation
        cluster_representations = Utils.build_csr_matrix(
            index_vs_value_all_clusters,
            shape=(len(cluster_indexes), len(stream_info["textTermIndexes"]))
        )
    else:
        cluster_representations = None
    
    # Obtaining representations for global stream, if required for the requested indexes
    if "generalized_calinski-harabasz" in indexes:
        representation = rf.get_representation(
            ids_groups_in_unit=[],  # simplified computation here because if exclude_constrained, clusters containing
            groups={},  # only constrained groups are discarded, and tf are taken from dict_with_already_computed_stats
            dict_with_already_computed_stats=stream_info,
            stream_info=stream_info,
            representation_name=representation_name,
            constrained_groups_weight=0 if exclude_constrained else 1
        )
        stream_representation = np.empty(shape=(1, len(stream_info["textTermIndexes"])))
        for term, freq in representation.items():
            stream_representation[0, stream_info["textTermIndexes"][term]] = freq
    else:
        stream_representation = None
    
    # Obtaining dissimilarities between groups (n x n matrix), if required for the requested indexes
    if "silhouette" in indexes:
        dissim_xi_xj = df.get_pairwise_dissimilarities(
            X=group_representations,
            dissimilarity_measure=dissimilarity_measure
        )
    else:
        dissim_xi_xj = None
    
    # Obtaining dissimilarities between groups and clusters (n x k matrix), if required for the requested indexes
    if any(i in indexes for i in ["simplified_silhouette", "generalized_calinski-harabasz",
                                  "modified_davies-bouldin", "generalized_dunn"]):
        dissim_xi_cl = df.get_pairwise_dissimilarities(
            X=group_representations,
            Y=cluster_representations,
            dissimilarity_measure=dissimilarity_measure
        )
    else:
        dissim_xi_cl = None
    
    # Obtaining dissimilarities between groups and the cluster they belong to (length n vector),
    # if required for the requested indexes
    if any(i in indexes for i in ["generalized_calinski-harabasz", "modified_davies-bouldin", "generalized_dunn"]):
        dissim_xi_ci = np.empty(shape=dissim_xi_cl.shape[0])
        for i in range(dissim_xi_cl.shape[0]):
            dissim_xi_ci[i] = dissim_xi_cl[i, labels_xi[i]]
    else:
        dissim_xi_ci = None
    
    # Obtaining dissimilarities between clusters (k x k matrix), if required for the requested indexes
    if any(i in indexes for i in ["modified_davies-bouldin", "generalized_dunn"]):
        dissim_cl_cm = df.get_pairwise_dissimilarities(
            X=cluster_representations,
            dissimilarity_measure=dissimilarity_measure
        )
    else:
        dissim_cl_cm = None
    
    # Obtaining dissimilarities between the clusters and the global stream (length k vector),
    # if required for the requested indexes
    if "generalized_calinski-harabasz" in indexes:
        dissim_cl_s = df.get_pairwise_dissimilarities(
            X=cluster_representations,
            Y=stream_representation,
            dissimilarity_measure=dissimilarity_measure,
        )
    else:
        dissim_cl_s = None
    
    # Computing cvis
    cvis = []
    for index in indexes:
        if index == "silhouette":
            cvi = get_silhouette(dissim_xi_xj, labels_xi)
        elif index == "simplified_silhouette":
            cvi = get_simplified_silhouette(dissim_xi_cl, labels_xi)
        elif index == "generalized_calinski-harabasz":
            cvi = get_generalized_calinski_harabasz(dissim_xi_ci, dissim_cl_s, labels_xi)
        elif index == "modified_davies-bouldin":
            cvi = get_modified_davies_bouldin(dissim_xi_ci, dissim_cl_cm, labels_xi)
        elif index == "generalized_dunn":
            cvi = get_generalized_dunn(dissim_xi_ci, dissim_cl_cm, labels_xi)
        else:
            cvi = None
        cvis.append(cvi)
    
    return cvis if is_indexes_list else cvis[0]


def get_silhouette(dissim_xi_xj, labels_xi):
    """
    Function to compute the silhouette index for a partition (to maximize).
    The formula is the following:
      a(xi) = sum_{xj in ci, j!=i} d(xi, xj) / (n(ci) - 1)
      # mean dissimilarity between a primary unit xi and another unit xj in the same cluster ci
      b(xi) = min_{l=1,...K; cl!=ci} sum_{xj in cl} d(xi, xj) / n(cl)
      # smallest mean dissimilarity between xi and a unit in another cluster, of which xi is not a member
      s(xi) = (b(xi) - a(xi))/max(a(xi), b(xi))
      S = sum_{i=1,...,N} s(xi) / N
    Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis.
      Journal of Computational and Applied Mathematics, 20(C), 53–65.

    :param dissim_xi_xj: matrix of dissimilarities between primary units (rows).
    :type dissim_xi_xj: 2D ndarray[float]
    :param labels_xi: vector of cluster labels per primary unit, respecting units order in dissim_xi_xi; cluster labels
                      must be integers between 0 and k-1 inclusively (k = total number of clusters in the partition).
    :type labels_xi: 1D ndarray[int] or list[int]

    :return: silhouette index (between -1 and 1)
    :rtype: float
    """
    if max(labels_xi) == 0:  # only one cluster
        return None
    else:
        return silhouette_score(X=dissim_xi_xj, labels=labels_xi, metric="precomputed")


def get_simplified_silhouette(dissim_xi_cl, labels_xi):
    """
    Function to compute the simplified silhouette index for a partition (to maximize).
    The formula is the following:
      a(xi) = d(xi, ci)  # dissimilarity between a primary unit xi and the cluster it belongs to
      b(xi) = min_{l=1,...K; cl!=ci} d(xi, cl)  # smallest dissimilarity between xi and a cluster it doest not belong to
      s(xi) = (b(xi) - a(xi))/max(a(xi), b(xi))
      S = sum_{i=1,...,N} s(xi) / N
    Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis.
      Journal of Computational and Applied Mathematics, 20(C), 53–65.
    Vendramin, L., Campello, R. J. G. B., & Hruschka, E. R. (2010). Relative Clustering Validity Criteria:
      A Comparative Overview. Statistical Analysis and Data Mining, 3(4).

    :param dissim_xi_cl: matrix of dissimilarities between primary units (rows) and clusters (columns).
    :type dissim_xi_cl: 2D ndarray[float]
    :param labels_xi: vector of cluster labels per primary unit, respecting units order in dissim_xi_cl; cluster labels
                      must be integers between 0 and k-1 inclusively (k = total number of clusters in the partition);
                      a cluster's label must correspond to its position in dissim_xi_cl (column index).
    :type labels_xi: 1D ndarray[int] or list[int]

    :return: simplified silhouette index (between -1 and 1)
    :rtype: float
    """
    k = np.max(labels_xi) + 1  # number of clusters
    if k == 1:
        return None
    else:
        n = len(labels_xi)  # number of primary units
        a_xi = np.empty(shape=n)
        b_xi = np.empty(shape=n)
        for i in range(n):
            a_xi[i] = dissim_xi_cl[i, labels_xi[i]]
            b_xi[i] = dissim_xi_cl[i, np.delete(range(k), labels_xi[i])].min()
        # Inspired from sklearn.metrics.silhouette_samples source code:
        with np.errstate(divide="ignore", invalid="ignore"):
            s_xi = (b_xi - a_xi)/np.maximum(a_xi, b_xi)
        # nan values are for clusters of size 1, and should be 0
        return np.nan_to_num(s_xi).mean()


def get_generalized_calinski_harabasz(dissim_xi_ci, dissim_cl_s, labels_xi):
    """
    Function to compute the generalized Calinski-Harabasz index for a partition (to maximize).
    The formula is the following:
      SSW = sum_{i=1,...,N} d^2(xi, ci)
      SSB = sum_{l=1,...,K} n(cl) * d^2(cl, s)
      CH = (SSB/(K - 1))/(SSW/(N - K))
    Calinski T., & Harabasz J. (1974). A dendrite method for cluster analysis. Communications in Statistics, 3(1), 1–27.
    Liu, Y., Li, Z., Hui, X., Gao, X., & Wu, J. (2010). Understanding and enhancement of internal clustering
      validation measures. In International Conference on Data Mining Understanding.

    :param dissim_xi_ci: vector of dissimilarities between primary units and the cluster they belong to.
    :type dissim_xi_ci: 1D ndarray[float]
    :param dissim_cl_s: vector of dissimilarities between clusters and a global data set centroid.
    :type dissim_cl_s: 1D ndarray[float]
    :param labels_xi: vector of cluster labels per primary unit, respecting units order in dissim_xi_ci; cluster labels
                      must be integers between 0 and k-1 inclusively (k = total number of clusters in the partition);
                      a cluster's label must correspond to its position in (index) dissim_cl_s.
    :type labels_xi: 1D ndarray[int] or list[int]

    :return: generalized Calinski-Harabasz index (>= 0)
    :rtype: float
    """
    k = np.max(labels_xi) + 1  # number of clusters
    if k == 1:
        return None
    else:
        labels_xi = np.asarray(labels_xi)  # to ensure that element wise logical operation works on labels_xi
        n = labels_xi.size  # number of primary units
        n_cl = np.empty(shape=k)
        for l in range(k):
            n_cl[l] = (labels_xi == l).sum()
        ssw = np.power(dissim_xi_ci, 2).sum()
        ssb = (n_cl * np.power(dissim_cl_s, 2)).sum()
        # Inspired from sklearn.metrics.calinski_harabasz_score source code:
        return 1. if ssw == 0. else (ssb/(k - 1))/(ssw/(n - k))


def get_modified_davies_bouldin(dissim_xi_ci, dissim_cl_cm, labels_xi):
    """
    Function to compute the modified Davies-Bouldin index for a partition (to minimize).
    The formula is the following:
      s(cl) = sum_{xi in cl} d(xi, cl) / n(cl)
      comp(cl) = max_{m=1,...,K; m!=l} s(cl) + s(cm)
      sep(c1) = min_{m=1,...,K; m!=l} d(cl, cm)
      mDB = sum_{l=1,...,K} comp(cl) / sep(cl)
    Davies, D.L., & Bouldin, D.W. (1979). A cluster separation measure. IEEE Transactions on Pattern Analysis and
      Machine Intelligence (PAMI), 1(2), 224–227.
    Kim, M., & Ramakrishna, R. S. (2005). New indices for cluster validity assessment. Pattern Recognition Letters,
      26(15), 2353–2363.

    :param dissim_xi_ci: vector of dissimilarities between primary units and the cluster they belong to.
    :type dissim_xi_ci: 1D ndarray[float]
    :param dissim_cl_cm: vector of dissimilarities between clusters.
    :type dissim_cl_cm: 2D ndarray[float]
    :param labels_xi: vector of cluster labels per primary unit, respecting units order in dissim_xi_ci; cluster labels
                      must be integers between 0 and k-1 inclusively (k = total number of clusters in the partition);
                      a cluster's label must correspond to its position in dissim_cl_cm (row and column indexes).
    :type labels_xi: 1D ndarray[int] or list[int]

    :return: modified Davies-Bouldin index (>= 0)
    :rtype: float
    """
    k = np.max(labels_xi) + 1  # number of clusters
    if k == 1:
        return None
    else:
        labels_xi = np.asarray(labels_xi)  # to ensure that element wise logical operation works on labels_xi
        s_cl = np.empty(shape=k)
        n_cl = np.empty(shape=k)
        for l in range(k):
            s_cl[l] = dissim_xi_ci[labels_xi == l].sum()
            n_cl[l] = (labels_xi == l).sum()
        s_cl /= n_cl
        #################################
        # # original Davies-Bouldin index
        # d_cl_cm_diag1 = dissim_cl_cm
        # # Inspired from sklearn.metrics.davies_bouldin_score source code:
        # d_cl_cm_diag1[d_cl_cm_diag1 == 0] = np.inf   # for divisions by 0 value dissim_cl_cm to return 0
        # r_cl_cm = (s_cl + s_cl[:, None])/d_cl_cm_diag1
        # d_cl = r_cl_cm.max(axis=1)
        # return d_cl.mean()
        #################################
        # modified Davies-Bouldin index
        comp_cl = np.empty(shape=k)
        sep_cl = np.empty(shape=k)
        for l in range(k):
            comp_cl[l] = (s_cl[l] + np.delete(s_cl, l, 0)).max()
            # noinspection PyArgumentList
            sep_cl[l] = np.delete(dissim_cl_cm[l, :], l, 0).min()
        sep_cl[np.isclose(sep_cl, 0)] = np.inf  # so divisions by 0 value sep_cl return 0
        return (comp_cl/sep_cl).mean()


def get_generalized_dunn(dissim_xi_ci, dissim_cl_cm, labels_xi):
    """
    Function to compute the generalized Dunn index for a partition (gD43) (to maximize).
    The formula is the following:
      delta(cl) = 2 * sum_{xi in cl} d(xi, cl) / n(cl)
      D = (min_{l,m=1,...,K; m!=l} d(cl, cm)) / (max_{l=1,...,K} delta(cl))
    Dunn, J.C. (1973). A fuzzy relative of the ISODATA process and its use in detecting compact well-separated clusters.
      Journal of Cybernetics, 3, 32–57.
    Bezdek, J. C., & Pal, N. R. (1998). Some new indexes of cluster validity. IEEE Transactions on Systems, Man, and
      Cybernetics, Part B: Cybernetics, 28(3), 301–315.
    Arbelaitz, O., Gurrutxaga, I., Muguerza, J., Pérez, J. M., & Perona, I. (2013). An extensive comparative study of
      cluster validity indices. Pattern Recognition, 46(1), 243–256.

    :param dissim_xi_ci: vector of dissimilarities between primary units and the cluster they belong to.
    :type dissim_xi_ci: 1D ndarray[float]
    :param dissim_cl_cm: vector of dissimilarities between clusters.
    :type dissim_cl_cm: 2D ndarray[float]
    :param labels_xi: vector of cluster labels per primary unit, respecting units order in dissim_xi_ci; cluster labels
                      must be integers between 0 and k-1 inclusively (k = total number of clusters in the partition);
                      a cluster's label must correspond to its position in dissim_cl_cm (row and column indexes).
    :type labels_xi: 1D ndarray[int] or list[int]

    :return: generalized Dunn index gD43 (>= 0)
    :rtype: float
    """
    k = np.max(labels_xi) + 1  # number of clusters
    if k == 1:
        return None
    else:
        labels_xi = np.asarray(labels_xi)  # to ensure that element wise logical operation works on labels_xi
        delta_cl = np.empty(shape=k)
        n_cl = np.empty(shape=k)
        for l in range(k):
            delta_cl[l] = dissim_xi_ci[labels_xi == l].sum()
            n_cl[l] = (labels_xi == l).sum()
        delta_cl *= 2/n_cl
        # noinspection PyArgumentList
        return 1. if delta_cl.max() == 0. else dissim_cl_cm[np.tril_indices(k, -1)].min() / delta_cl.max()
