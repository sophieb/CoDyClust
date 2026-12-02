# Functions for data structure initialization

import numpy as np


def initialize_active_stream(algo_config):
    """
    Function to initialize active_stream, a dict containing active clusters data and information
    
    :param algo_config: description of the clustering algorithm configuration
    :type algo_config: dict
    
    :return: active_stream dictionary
    :rtype: dict
    """
    active_stream = {
        "groups": {},
        "bundles": {},
        "clusters": {},
        "relations": np.empty(shape=(0, 3), dtype=str),  # columns: 0 = groupId, 1 = bundleId, 2 = clusterId
        "streamInfo": {
            "normalizedDateTimeLastSegment": -1,
            "dateTimeLastSegment": "",
            "postCount": 0,
            "relatedPostIndexes": {},
            "relatedPostFreq": {},
            "textTermIndexes": {},
            "textTFInitiating": {},
            "textTFConstrained": {},
            "textDF": {},  # for each unique term: number of posts in the corpus containing it
            "algorithmConfiguration": algo_config,
        }
    }
    if algo_config is not None and algo_config["methodHyperparamTuning"]["autoTuning"] is not None:
        active_stream["autoTuningClusterings"] = {}
        active_stream["streamInfo"]["autoTuningOptimResults"] = {
            "aggRatioPerNode": {},
            "cviPerNode": {},
            "selectedNodeIds": []
        }
    return active_stream


def initialize_inactive_stream():
    """
    Function to initialize inactive_stream, a dict containing inactive clusters data and information

    :return: inactive_stream dictionary
    :rtype: dict
    """
    inactive_stream = {
        "archivedGroups": {},
        "archivedBundles": {},
        "archivedClusters": {},
        "archivedRelations": np.empty(shape=(0, 3), dtype=str),  # columns: 0 = groupId, 1 = bundleId, 2 = clusterId
        "inactiveStreamInfo": {
            "postCountInactive": 0,
            "textTFInitiatingInactive": {},
            "textTFConstrainedInactive": {},
            "textDFInactive": {},
        }
    }
    return inactive_stream


def initialize_hyperparam_grid_nodes(hyperparam_values_in_grid):
    """
    Function to initialize an expanded grid of hyperparameters values, containing every combination of hyperparameter
    values listed in hyperparam_values_in_grid

    :param hyperparam_values_in_grid: dict of (key:value) pairs with key = name of the hyperparameter and
                                      value = a list of values to consider in the grid for that hyperparameter
    :type hyperparam_values_in_grid: dict[str, list]

    :return: dict with one (key, value) pair per grid node, with key = node id, value = dict with one (key, value) pair
             per hyperparameter, with key = hyperparameter name, value = hyperparameter value (a single value)
    :rtype: dict[str, dict]
    """
    
    # Defining the grid of hyperparameter value combinations to loop over in ndarray format
    # (2D array with one row per grid node, one column per hyperparameters, containing value indexes (so integers))
    hyperparam_names = []
    grid_table = np.empty(shape=(0, 0), dtype=int)
    for name in hyperparam_values_in_grid.keys():
        hyperparam_names.append(name)
        if not isinstance(hyperparam_values_in_grid[name], list):
            hyperparam_values_in_grid[name] = [hyperparam_values_in_grid[name]]
        value_count = len(hyperparam_values_in_grid[name])
        if len(hyperparam_names) == 1:
            grid_table = np.arange(value_count).reshape((value_count, 1))
        else:
            lg = grid_table
            nlg = lg.shape[0]
            for index in range(value_count):
                block = np.hstack((lg, np.repeat(index, nlg).reshape((nlg, 1))))
                grid_table = block if grid_table.shape[1] == lg.shape[1] else np.vstack((grid_table, block))
    # Defining the grid of hyperparameter value combinations to loop over into the format of a dict with one
    # (key, value) pair per grid node, with key = node id, value = dict with one (key, value) pair per hyperparameter,
    # with key = hyperparameter name, value = hyperparameter value (a single value)
    hyperparam_grid_nodes = {}
    for i in range(grid_table.shape[0]):
        node_id = str()
        node_values = {}
        for j in range(grid_table.shape[1]):
            name = hyperparam_names[j]
            node_values[name] = hyperparam_values_in_grid[name][grid_table[i, j]]
            if len(node_id) > 0:
                node_id += "-"
            node_id += name + "_" + str(node_values[name])
        hyperparam_grid_nodes[node_id] = node_values
    
    return hyperparam_grid_nodes


def initialize_processing_info():
    """
    Function to initialize field "processingInfo" in current_segment, a dict containing information processing performed

    :return: processingInfo dictionary
    :rtype: dict
    """
    processing_info = {
        "modifiedGroups": {},  # will contain one dict per group with fields:
        #   "newPostIds",
        #   "wasInitiatingStatusModified",
        # plus, if applicable, fields:
        #   "addedRelatedPostIds",
        #   "removedRelatedPostIds",
        #   "addedTermFreqInText",
        #   "removedTermFreqInText"
        "newGroupIds": [],
        "modifiedBundles": {},  # will contain one dict per bundle with fields:
        #   "mergedBundleIds",
        #   "newGroupIdsInBundle"
        "newBundles": {},  # will contain one list per bundle with group ids
    }
    return processing_info


def initialize_auto_tuning_results_single_node(hyperparam_values):
    """
    Function to initialize a dictionary to hold auto-tuning results for a single node of the hyperparameter grid

    :param hyperparam_values: hyperparameter values for the node
    :type hyperparam_values: dict[str, int or float]

    :return: auto-tuning results dictionary for a single node of the hyperparameter grid
    :rtype: dict
    """
    auto_tuning_results_single_node = {
        "hyperparamValues": hyperparam_values,
        "clusters": {},
        "relations": np.empty(shape=(0, 3), dtype=str)
    }
    return auto_tuning_results_single_node


def initialize_segment_inactive_clusters():
    """
    Function to initialize segment_inactive_clusters, a dict containing information about inactive clusters to be
    archived at the end of the current segment processing

    :return: segment_inactive_clusters dictionary
    :rtype: dict
    """
    segment_inactive_clusters = {
        "removedGroups": {},
        "removedBundles": {},
        "removedClusters": {},
        "removedRelations": np.empty(shape=(0, 3), dtype=str),  # columns: 0 = groupId, 1 = bundleId, 2 = clusterId
    }
    return segment_inactive_clusters


def initialize_group(group_id):
    """
    Function to initialize a single group
    
    :param group_id: group id
    :type group_id: str
    
    :return: group dictionary
    :rtype: dict
    """
    group = {
        "groupId": group_id,
        "postCountInGroup": 0,
        # fields with a unique value for the whole group
        "isOriginalInGroup": bool(),
        "text": str(),
        "isTextFromOriginal": bool(),
        "textSubstrings": [],
        "termFreqInText": {},
        "language": "",
        "hashtags": [],
        "mentionedAuthors": [],
        "expandedUrls": [],
        "inReplyToStatusId": str(),
        "quotedStatusId": str(),
        "referredPostIds": [],
        "relatedPostIds": [],
        "isInitiating": bool(),
        # fields with a distinct value per post
        "postSpecifics": {},  # will contain one dict per post with fields:
        #   "postId",
        #   "normalizedDateTime",
        #   "postCoordinates",
        #   "authorId"
        #   "authorName"
        #   "authorLocation"
    }
    return group


def initialize_bundle(group_ids, segment_normalized_date_time):
    """
    Function to initialize a single bundle

    :param group_ids: ids of the first groups to join the bundle
    :type group_ids: list
    :param segment_normalized_date_time: normalized date time of the most recent post in the current segment
    :type segment_normalized_date_time: int

    :return: bundle dictionary
    :rtype: dict
    """
    bundle = {
        "bundleId": "bundle|" + str(segment_normalized_date_time) + "|" + min(group_ids).split("|")[2],
        # Post numerical id are time ordered.
        # https://stackoverflow.com/questions/31539243/are-twitters-id-time-ordered
        # https://developer.twitter.com/en/docs/basics/twitter-ids
        # A group id starts with the numerical id of the original post (so the oldest post).
        # Therefore, min(group_ids) is the id of the oldest group.
        # Only the numerical part of the group id is kept. The part after _, i.e. the stream's name, is dropped.
        # The segment_normalized_date_time part is added because we want to make sure that each bundle id stays unique
        # throughout time. Because of the time forgetting mechanism (inactivity detection and archiving), it is possible
        # for a group to reappear and to be considered new when it was already present in one or more of the inactive
        # bundles. "|" are used as separator, as in post ids in character format.
        "groupCountInBundle": 0,
        "groupIdsInBundle": [],
        "relatedPostFreqInBundle": {},
        "clusteringJustification": {},
    }
    return bundle


def initialize_dissimilarity_info(dissimilarity_id):
    """
    Function to initialize detailed information related to the requested dissimilarity_id

    :param dissimilarity_id: identification of the dissimilarity measure to use (accepted values are
                             "cosine_tfidf", "adjusted_cosine_tfidf" and "jaccard_btf")
    :type dissimilarity_id: str

    :return: dictionary with fields
             - "measure" : name of the dissimilarity measure ("cosine" or "jaccard")
             - "representation" : name of the data representation ("tfidf" for term frequency–inverse document
                                  frequency or "btf" of binary term frequency)
             - "isAdjusted" : True if the adjusted version of the dissimilarity measure is to be used, False otherwise
        (The adjustment is relevant only for cosine dissimilarity. It forces a dissimilarity value of 1 for a pair of
         units with only one element in common. Therefore, a unique common element is not enough to be considered alike.
         There is however an exception to this adjustment. The dissimilarity for a pair of units both having only one
         element is not adjusted.)
    :rtype: dict
    """
    dissimilarity_info = {}
    if dissimilarity_id == "cosine_tfidf":
        dissimilarity_info["measure"] = "cosine"
        dissimilarity_info["representation"] = "tfidf"
        dissimilarity_info["isAdjusted"] = False
    elif dissimilarity_id == "adjusted_cosine_tfidf":
        dissimilarity_info["measure"] = "cosine"
        dissimilarity_info["representation"] = "tfidf"
        dissimilarity_info["isAdjusted"] = True
    elif dissimilarity_id == "jaccard_btf":
        dissimilarity_info["measure"] = "jaccard"
        dissimilarity_info["representation"] = "btf"
        dissimilarity_info["isAdjusted"] = False
    else:
        dissimilarity_info["measure"] = None
        dissimilarity_info["representation"] = None
        dissimilarity_info["isAdjusted"] = None
    return dissimilarity_info


def initialize_cluster(bundle_ids, segment_normalized_date_time):
    """
    Function to initialize a single cluster

    :param bundle_ids: ids of the first bundles to join the bundle
    :type bundle_ids: list
    :param segment_normalized_date_time: normalized date time of the most recent post in the current segment
    :type segment_normalized_date_time: int

    :return: cluster dictionary
    :rtype: dict
    """
    cluster = {
        "clusterId": "cluster|" + str(segment_normalized_date_time) + "|" + min(bundle_ids).split("|")[2],
        # From the bundle id, the numerical id of oldest group is kept.
        # Again, the segment_normalized_date_time part is added to insure id uniqueness throughout time.
        "postCountInCluster": 0,
        "groupCountInCluster": 0,
        "bundleCountInCluster": 0,
        "bundleIdsInCluster": [],
        "sortedNormalizedDateTimes": [],
        "textTFInitiatingInCluster": {},
        "textTFConstrainedInCluster": {},
        "textDFInCluster": {},
        "timeSinceLastArrival": -1,
        "timeInactivityThreshold": -1,  # to remove if I remove the function detect_and_remove_inactive_clusters
        "activityProbability": -1,
        "whenIntensityPeak": -1,
        "whenArchived": -1,
        "clusterHistory": {},
        "clusterHistorySummary": {}
    }
    return cluster


def initialize_stats_per_segment(stats_per_segment):
    """
    Function to initialize a dictionary for statistics per segment

    :param stats_per_segment: a dictionary with the following fields
        - "activeCounts": True to add counts in active stream to stats, False otherwise;
        - "inactiveCounts": True to add counts in inactive stream to stats, False otherwise;
        - "cvi": a list containing the names of the CVIs to compute, None if no CVI computation is desired.
    :type stats_per_segment: dict

    :return: dictionary for statistics per segment
    :rtype: dict
    """
    stats = {
        "segmentCount": [],
        "segmentTotalPostCount": [],
        "segmentTime": []
    }
    if stats_per_segment["activeCounts"]:
        stats.update({
            "activePostCount": [],
            "activeGroupCount": [],
            "activeBundleCount": [],
            "activeClusterCount": []
        })
    if stats_per_segment["inactiveCounts"]:
        stats.update({
            "inactivePostCount": [],
            "inactiveGroupCount": [],
            "inactiveBundleCount": [],
            "inactiveClusterCount": []
        })
    if stats_per_segment["cvi"] is not None:
        if not isinstance(stats_per_segment["cvi"], list):
            stats_per_segment["cvi"] = [stats_per_segment["cvi"]]
        for cvi_name in stats_per_segment["cvi"]:
            stats.update({
                cvi_name + "Value": [],
                cvi_name + "Time": []
            })
    return stats
