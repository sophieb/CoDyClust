# Functions to obtain a representation for a single unit

import numpy as np


def get_representation(ids_groups_in_unit, groups, dict_with_already_computed_stats,
                       stream_info, representation_name, constrained_groups_weight):
    """
    Function to get the requested representation of the text feature value for a single unit

    :param ids_groups_in_unit: list containing the ids of the groups in the unit
    :type ids_groups_in_unit: list[str]
    :param groups: dictionary containing the groups in the unit, so ids in ids_groups_in_unit
                                     are among keys in groups
    :type groups: dict[str, dict]
    :param dict_with_already_computed_stats: dictionary containing already computed aggregated stats for the unit,
                                             None if the unit is an expanded group (not a cluster)
    :type dict_with_already_computed_stats: dict[str, dict] or None
    :param stream_info: global stream information
    :type stream_info: dict[str, dict or int or ndarray or list]
    :param representation_name: name given to the representation to compute
    :type representation_name: str
    :param constrained_groups_weight: weight for groups of replies, quote posts or posts referring to another
                                  post (e.g. 1 = same impact than any other group, 0 = not taken into account).
    :type constrained_groups_weight: float

    :return: dict with key = text term, value = weight of the term in the unit
    :rtype: dict[str, float]
    """
    # Constrained groups weight adjustment for the case of a unit containing only constrained groups
    #   Counting the number of constrained groups in the unit
    constrained_group_count = 0
    for group_id in ids_groups_in_unit:
        if not groups[group_id]["isInitiating"]:
            constrained_group_count += 1
    #   If every group in the unit is constrained, a constrained groups weight of 1 will be used to make sure that the unit
    #   as a non-empty representation.
    adjusted_constrained_groups_weight = 1 if constrained_group_count == len(ids_groups_in_unit) else constrained_groups_weight

    # getting the representation
    if representation_name == "btf":
        return get_btf_representation(
            ids_groups_in_unit, groups, dict_with_already_computed_stats, adjusted_constrained_groups_weight
        )
    else:  # any representation_name other than "btf" results in tfidf representation for now
        return get_tfidf_representation(
            ids_groups_in_unit, groups, dict_with_already_computed_stats, stream_info, adjusted_constrained_groups_weight
        )


def get_tfidf_representation(ids_groups_in_unit, groups, dict_with_already_computed_stats, stream_info,
                             constrained_groups_weight):
    """
    Function to get the tfidf representation of the text feature value for a single unit

    :param ids_groups_in_unit: list containing the ids of the groups in the unit
    :type ids_groups_in_unit: list[str]
    :param groups: dictionary containing the groups in the unit, so ids in ids_groups_in_unit
                                           are among keys in groups
    :type groups: dict[str, dict]
    :param dict_with_already_computed_stats: dictionary containing already computed aggregated stats for the unit,
                                       None if the unit is an expanded group (not a cluster)
    :type dict_with_already_computed_stats: dict[str, dict] or None
    :param stream_info: global stream information
    :type stream_info: dict
    :param constrained_groups_weight: weight for groups of replies, quote posts or posts referring to another
                                  post (e.g. 1 = same impact than any other group, 0 = not taken into account).
    :type constrained_groups_weight: float

    :return: dict with key = text term, value = tf-idf weight of the term in the unit
    :rtype: dict[str, float]
    """
    # Absolute or raw frequency of terms in clusters
    if dict_with_already_computed_stats is None:
        rtf = {}
        for group_id in ids_groups_in_unit:
            group = groups[group_id]
            group_weight = 1 if group["isInitiating"] else constrained_groups_weight
            # nothing to do if group_weight == 0
            if group_weight > 0:
                for term, frequency in group["termFreqInText"].items():
                    rtf[term] = rtf.get(term, 0) + frequency * group["postCountInGroup"] * group_weight
    else:
        suffix = "InCluster" if "clusterId" in dict_with_already_computed_stats else ""
        rtf = dict_with_already_computed_stats["textTFInitiating" + suffix].copy()
        if constrained_groups_weight > 0:
            for term, count in dict_with_already_computed_stats["textTFConstrained" + suffix].items():
                rtf[term] = rtf.get(term, 0) + count * constrained_groups_weight
    # tf-idf weight computation
    # tf = term number of occurrences in the unit (rtf) normalized by the sum of all rtf in the unit
    # idf = inverse document frequency log(number of posts in corpus / number of posts in corpus containing term)
    tfidf = {}
    sum_rtf = sum(rtf.values())
    if sum_rtf > 0:
        tf = {k: float(v) / float(sum_rtf) for (k, v) in rtf.items()}
        for term in tf.keys():
            tfidf[term] = tf[term]*np.log(stream_info["postCount"] / stream_info["textDF"][term])
    # returns {} only if every group has an empty "termFreqInText" field
    return tfidf


def get_btf_representation(ids_groups_in_unit, groups, dict_with_already_computed_stats,
                           constrained_groups_weight):
    """
    Function to get the binary term frequency (btf) representation of the text feature value for a single unit:
    0 means that the term is not present in the unit, 1 means that the term appears at least one time in the unit

    :param ids_groups_in_unit: list containing the ids of the groups in the unit
    :type ids_groups_in_unit: list[str]
    :param groups: dictionary containing the groups in the unit, so ids in ids_groups_in_unit
                                           are among keys in groups
    :type groups: dict[str, dict]
    :param dict_with_already_computed_stats: dictionary containing already computed aggregated stats for the unit,
                                       None if the unit is an expanded group (not a cluster)
    :type dict_with_already_computed_stats: dict[str, dict] or None
    :param constrained_groups_weight: weight for groups of replies, quote posts or posts referring to another
                                  post (e.g. 1 = same impact than any other group, 0 = not taken into account).
    :type constrained_groups_weight: float

    :return: dict with key = text term, value = btf weight of the term in the unit
    :rtype: dict[str, int]
    """
    # binary term frequencies
    btf = {}
    if dict_with_already_computed_stats is None:
        for group_id in ids_groups_in_unit:
            group = groups[group_id]
            group_weight = 1 if group["isInitiating"] else constrained_groups_weight
            if group_weight > 0:  # any non-negative group_weight has the same impact
                for term in group["termFreqInText"].keys():
                    btf[term] = 1
    else:
        suffix = "InCluster" if "clusterId" in dict_with_already_computed_stats else ""
        for term in dict_with_already_computed_stats["textTFInitiating" + suffix].keys():
            btf[term] = 1
        if constrained_groups_weight > 0:
            for term in dict_with_already_computed_stats["textTFConstrained" + suffix].keys():
                btf[term] = 1
    # returns {} only if every group has an empty "termFreqInText" field
    return btf
