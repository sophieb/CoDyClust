# Functions called to evaluate dissimilarity (sometimes even distance) and similarity measures

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

from utils import Utils
import single_unit_representation_functions as rf
import many_pairs_dissimilarity_functions as df

#################################################################


# Functions called by apply_constraints_to_new_groups for step 2

def get_related_posts_match_matrix(active_stream, unit_ids):
    """
    Function to get a match matrix between every starting units according to the related post constraint.
    To compute the match (False-True similarity) matrix for this constraint, we first have to obtain a representation
    in the space of post ids for each starting unit. From the unit-post representation matrix (saved in sparse matrix
    format), we obtain the match between two units by computing the dot product between their rows.

    :param active_stream: active clusters data
    :type active_stream: dict
    :param unit_ids: starting unit ids
    :type unit_ids: list[str]

    :return: ndarray of match indicators between units (False-True similarity matrix),
             respecting units order in unit_ids
    :rtype: ndarray[bool]
    """
    # To build a matrix with one row per unit (respecting order in unit_ids), one column per numerical post id ->
    # row = vector representation for a unit in the space of post ids
    index_vs_value_all_units = []  # dict of (column_index: non_zero_value) pairs per unit
    # Loop on units (=> on rows)
    for unit_id in unit_ids:
        index_vs_value_this_unit = {}
        if unit_id[:7] == "bundle|":
            # if the unit is a bundle
            related_post_ids_for_group = list(active_stream["bundles"][unit_id]["relatedPostFreqInBundle"].keys())
        else:
            # if the unit is a new group
            related_post_ids_for_group = active_stream["groups"][unit_id]["relatedPostIds"]
        for post_id in related_post_ids_for_group:
            # One True value is added to current row
            index_vs_value_this_unit[active_stream["streamInfo"]["relatedPostIndexes"][post_id]] = True
        # Row is added to matrix
        index_vs_value_all_units.append(index_vs_value_this_unit)
    # Matrix creation in sparse format (csr_matrix[bool])
    related_post_representations = Utils.build_csr_matrix(index_vs_value_all_units)
    # Match matrix creation
    common_related_posts_counts = df.get_intersection_sizes(related_post_representations)
    # Returning result after converting to bool data type
    return common_related_posts_counts.astype(bool)


def get_informal_reposts_match_matrix(active_stream, unit_ids, processing_info):
    """
    Function to get a match matrix between every starting units according to the informal repost constraint.
    To compute the match (False-True similarity) matrix for this constraint, we have to perform all group-group
    comparisons between units.

    Finding an informal repost match between two old groups not in the same bundle has a very low probability of
    happening. If two old groups are not in the same bundle, it is because they were not detected as informal repost
    when they were processed for the first time. The only way they could be detected as informal repost later on is if
    their "textSubstrings" field changes. This can happen if the text of the original post was not available at the
    time of the first processing, but became available later on. However, such a case is not very common. The long
    computational time needed to recompute the informal repost match indicators between every pair of two old groups
    is not worth it.

    :param active_stream: active clusters data
    :type active_stream: dict
    :param unit_ids: starting unit ids (all bundles for sure)
    :type unit_ids: list[str]
    :param processing_info: information about processing done during previous step
    :type processing_info: dict

    :return: ndarray of match indicators between units (False-True similarity matrix),
             respecting units order in unit_ids
    :rtype: ndarray[bool]
    """
    # ****************************************************************************************************************
    # Function to identify the groups in the units we have to iter over
    #                  new          modified                         unmodified
    #        new    all vs all    all vs all                          all vs all
    #   modified    all vs all    all vs all, except both old    modified vs all
    # unmodified    all vs all    all vs modified                X (not computed)
    def get_groups_to_iter_over(index1, index2):
        if unit_status[index1] == "modified" and unit_status[index2] == "unmodified":
            iter_group_ids = processing_info["modifiedBundles"][unit_ids[index1]].get("newGroupIdsInBundle", [])
        else:
            iter_group_ids = active_stream["bundles"][unit_ids[index1]]["groupIdsInBundle"]
        return iter_group_ids
    # ****************************************************************************************************************
    n = len(unit_ids)
    matches = np.full(shape=[n, n], fill_value=False)
    np.fill_diagonal(matches, True)  # True values in diagonal because a unit always matches with itself
    # loop on units to determine their status
    unit_status = []
    for unit_id in unit_ids:
        if unit_id in processing_info["newBundles"].keys():
            unit_status.append("new")
        elif unit_id in processing_info["modifiedBundles"].keys():
            unit_status.append("modified")
        else:
            unit_status.append("unmodified")
    # double loop on i < j (all pairs of units, here bundles)
    for i in range(n - 1):
        for j in range(i + 1, n):
            # to speed up processing time, the match indicator is not computed for pairs of two unmodified old bundles
            if not (unit_status[i] == "unmodified" and unit_status[j] == "unmodified"):
                # to identify the groups in the units we have to iter over
                iter_group_ids_i = get_groups_to_iter_over(index1=i, index2=j)
                iter_group_ids_j = get_groups_to_iter_over(index1=j, index2=i)
                # double loop on selected pairs of groups between units
                for group_i in iter_group_ids_i:
                    for group_j in iter_group_ids_j:
                        # no indicator to compute if match already True
                        # or if both units are modified bundles and both groups are old
                        if not matches[i, j] and (unit_status[i] != "modified" or unit_status[j] != "modified" or
                                                  group_i in processing_info["newGroupIds"] or
                                                  group_j in processing_info["newGroupIds"]):
                            # match_indicator = get_informal_reposts_indicator_for_one_pair(
                            #     text_substrings_group1=active_stream["groups"][group_i]["textSubstrings"],
                            #     text_substrings_group2=active_stream["groups"][group_j]["textSubstrings"]
                            # )
                            len_substrings_to_compare_group1 = 0
                            len_substrings_to_compare_group2 = 0
                            match_count = 0
                            for text1 in active_stream["groups"][group_i]["textSubstrings"]:
                                if len(text1) > 0:
                                    len_substrings_to_compare_group1 += 1
                                    len_substrings_to_compare_group2 = 0
                                    for text2 in active_stream["groups"][group_j]["textSubstrings"]:
                                        if len(text2) > 0:
                                            len_substrings_to_compare_group2 += 1
                                            # truncation to the length of the shortest substring, but if the longest
                                            # substring contains more than twice the number of characters in the
                                            # shortest substring, then no comparison is performed
                                            if len(text1) <= len(text2):
                                                short_text = text1  # shortest text (text1 if equal lengths)
                                                long_text = text2
                                            else:
                                                short_text = text2  # longest text (text2 if equal lengths)
                                                long_text = text1
                                            if len(long_text) <= 2 * len(short_text):
                                                # text_right_truncated = long_text[:len(short_text)]
                                                # text_left_truncated = long_text[-len(short_text):]
                                                # if short_text == text_right_truncated or
                                                #     short_text == text_left_truncated:
                                                if short_text in long_text:
                                                    match_count += 1
                            # rule on number of substring matches to have a group match
                            if len_substrings_to_compare_group1 == len_substrings_to_compare_group2:
                                min_match_count = len_substrings_to_compare_group1
                            elif len_substrings_to_compare_group1 > len_substrings_to_compare_group2:
                                min_match_count = min(
                                    len_substrings_to_compare_group1,
                                    len(active_stream["groups"][group_j]["textSubstrings"])
                                )
                            else:
                                min_match_count = min(
                                    len_substrings_to_compare_group2,
                                    len(active_stream["groups"][group_i]["textSubstrings"])
                                )
                            # to ensure that the minimum number of matches required is at least 1
                            min_match_count = max(min_match_count, 1)
                            # match = True if the minimum number of matches required is encountered, False otherwise
                            if match_count >= min_match_count:
                                matches[i, j] = matches[j, i] = True
    return matches


#################################################################

# Function called in both steps 2 and 3

def identify_units_to_merge_from_match_matrix(unit_ids, match_matrix):
    """
    Function to identify units to merge (combine) from match indicators for pairs

    :param unit_ids: unit ids
    :type unit_ids: list
    :param match_matrix: sparse matrix of match indicators between considered units, respecting unit order in unit_ids
    :type match_matrix: csr_matrix[bool]

    :return: list whose elements are other lists, containing unit ids.
             Units in the same sub-list will be put in the same bundle.
    :rtype: list[list[str]]
    """
    # Source of inspiration for using graph theory:
    # https://stackoverflow.com/questions/4842613/merge-lists-that-share-common-elements
    # match_matrix = adjacency matrix
    # list_of_constraints = connected components
    new_bundle_labels = connected_components(match_matrix, return_labels=True)[1]
    list_of_constraints = [[] for _ in range(max(new_bundle_labels) + 1)]
    for i in range(len(unit_ids)):
        list_of_constraints[new_bundle_labels[i]].append(unit_ids[i])
    return list_of_constraints


#################################################################

# Functions called by perform_clustering for step 3

def get_unit_representations(unit_ids, active_stream, representation_name, constrained_groups_weight,
                             auto_tuning_node_id=None):
    """
    Function to get a representation for every clustering starting units

    Updates clusters and returns something

    :param unit_ids: starting unit ids (single id = list of group ids constrained to be together or cluster id)
    :type unit_ids: list
    :param active_stream: active clusters data
    :type active_stream: dict
    :param representation_name: name given to the representation to compute
    :type representation_name: str
    :param constrained_groups_weight: weight for groups of replies, quote posts or posts referring to another post
                                      (e.g. 1 = same impact than any other group, 0 = not taken into account).
    :type constrained_groups_weight: float

    :return: sparse matrix with one row per unit, one column per representation space dimension
             -> row = vector representation for a unit
             for the text feature, columns of this matrix are associated to terms in the corpus so far
    :rtype: csr_matrix
    :param auto_tuning_node_id: identification of the node in the grid search for automatic hyperparameters tuning,
                                field "clusters" for those nodes are used in the computations.
                                None (default) if main field "clusters" should be used.
    :type auto_tuning_node_id: str or None
    """
    if auto_tuning_node_id is None:
        active_clusters = active_stream["clusters"]
    else:
        active_clusters = active_stream["autoTuningClusterings"][auto_tuning_node_id]["clusters"]
    # To build a matrix with one row per unit (respecting order in unit_ids), one column per representation dimension
    # row = vector representation for a unit in the space of terms encountered in active posts
    index_vs_value_all_units = []   # dict of (column_index: non_zero_value) pairs per unit
    # Loop on units
    for unit_id in unit_ids:
        if unit_id[:7] == "bundle|":
            # the unit is a new bundle
            ids_groups_in_unit = active_stream["bundles"][unit_id]["groupIdsInBundle"]
            dict_with_already_computed_stats = None
        else:
            # the unit is an active cluster
            ids_groups_in_unit = []
            for bundle_id in active_clusters[unit_id]["bundleIdsInCluster"]:
                ids_groups_in_unit.extend(active_stream["bundles"][bundle_id]["groupIdsInBundle"])
            dict_with_already_computed_stats = active_clusters[unit_id]
        # Getting the representation
        representation = rf.get_representation(
            ids_groups_in_unit=ids_groups_in_unit,
            groups=active_stream["groups"],
            dict_with_already_computed_stats=dict_with_already_computed_stats,
            stream_info=active_stream["streamInfo"],
            representation_name=representation_name,
            constrained_groups_weight=constrained_groups_weight
        )
        index_vs_value_this_unit = {}
        for term in representation.keys():
            index_vs_value_this_unit[active_stream["streamInfo"]["textTermIndexes"][term]] = representation[term]
        index_vs_value_all_units.append(index_vs_value_this_unit)
    # Sparse matrix creation
    return Utils.build_csr_matrix(index_vs_value_all_units)


def get_dissimilarities_between_units(representations, dissimilarity_measure, is_dissimilarity_adjusted):
    """
    Function to compute a dissimilarity matrix between units based on their representation

    :param representations: unit representations, as output by function get_unit_representations
    :type representations: csr_matrix
    :param dissimilarity_measure: name given to the dissimilarity measure to compute
    :type dissimilarity_measure: str
    :param is_dissimilarity_adjusted: True if the dissimilarity should be adjusted, False otherwise.
        The adjustment is relevant only for cosine dissimilarity. It forces a dissimilarity value of 1 for a pair of
        units with only one element in common. Therefore, a unique common element is not enough to be considered alike.
        There is however an exception to this adjustment. The dissimilarity for a pair of units both having only one
        element is not adjusted.
    :type is_dissimilarity_adjusted: bool

    :return: matrix of dissimilarities between units, respecting unit order in unit_ids
    # :return: condensed vector (same order that 1D array returned by scipy.spatial.distance.squareform)
    #          of dissimilarities between units, respecting unit order in unit_ids
    :rtype: ndarray
    """
    
    dissimilarities = df.get_pairwise_dissimilarities(X=representations, dissimilarity_measure=dissimilarity_measure)

    # 2018-11-06: not done anymore because dbscan wants a dissimilarity matrix
    # >>> dissim_vector = squareform(dissimilarities, force="tovector", checks=False)
    # In this instruction, we use check=False because there is a tiny imprecision in dissimilarities calculation
    # with sklearn.metrics.pairwise.pairwise_distances.
    # The returned array might not be exactly symmetric :
    #     http://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.euclidean_distances.html
    #     However, this is not the most precise way of doing this computation, and the distance matrix returned by this
    #     function may not be exactly symmetric as required by, e.g., scipy.spatial.distance functions.
    # Another workaround would have been to round the values in the returned array.
    # I tried it but rejected that solution because of the subjectivity in the choice of the number of decimals
    # in the rounding. For the first 20 chunks of AirlinesEndOfAugust2017fromCrowdStack.json, the largest number
    # of decimals that could be used to solve the problem was 10. With a value of 11, it stopped with an error at chunk
    # 14. With a value of 12 or higher, il stopped with an error at the first chunk. With a value of 10, it could
    # stop with an error for chunks not in the first 20. The solution with check=False is safer because it will
    # always work.

    if is_dissimilarity_adjusted and dissimilarity_measure == "cosine":

        # Computing a symmetric matrix with the numbers of terms present in both units of each pair
        terms_indicator = representations.astype(bool).astype(int)  # n_units x n_terms sparse 0-1 matrix
        # astype called here even if also called in get_intersection_sizes because
        # I also need terms_indicator to create is_unit_singleton
        len_intersect = df.get_intersection_sizes(terms_indicator)  # n_units x n_units sparse int matrix
        # n_units x n_units sparse matrix: pairwise numbers of terms in common

        # Computing a symmetric matrix containing the value True for pairs of units both represented by only one
        # element (singleton), False otherwise
        is_unit_singleton = csr_matrix(terms_indicator.sum(axis=1) == 1)  # n_units x 1 sparse bool matrix
        are_both_units_singletons = df.get_intersection_sizes(is_unit_singleton)  # n_units x n_units sparse 0-1 matrix

        # Adjusted dissimilarity : value of 1 if only one term in common and units are not both singletons
        # (Works only with dissimilarities having 1 as maximum value)
        len_intersect_singleton_pairs_modified = len_intersect.todense()                 # required side effect:
        len_intersect_singleton_pairs_modified[are_both_units_singletons.nonzero()] = 0  # 1 in diagonal become 0
        dissimilarities[len_intersect_singleton_pairs_modified == 1] = 1
        # To avoid dense len_intersect_singleton_pairs_modified matrix (uses less memory, but longer to run)
        # len_intersect_singleton_pairs_modified = len_intersect.tolil()                      # required side effect:
        # len_intersect_singleton_pairs_modified[are_both_units_singletons.astype(bool)] = 0  # 1 in diagonal become 0
        # dissimilarities[(len_intersect_singleton_pairs_modified == 1).nonzero()] = 1
        
        # Former code:
        # terms_indicator = representations.astype(bool).astype(int)
        # len_intersect = df.get_intersection_sizes(terms_indicator)
        # len_intersect_matrix = len_intersect.todense()
        # is_unit_singleton = terms_indicator.sum(axis=1) == 1
        # are_both_units_singletons = df.get_intersection_sizes(is_unit_singleton)
        # dissimilarities[np.logical_and(len_intersect_matrix == 1, np.logical_not(are_both_units_singletons))] = 1
        
        # Equivalent results are obtained with:
        # dissimilarities[(len_intersect == 1).minimum(np.logical_not(are_both_units_singletons))] = 1
        # or
        # dissimilarities[(((len_intersect == 1).astype(int) +
        #                   csr_matrix(np.logical_not(are_both_units_singletons), dtype=int)) == 2).nonzero()] = 1
        
    return dissimilarities
