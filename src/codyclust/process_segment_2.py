# Function to run the complete clustering approach on a stream segment
# (revisited cluster archiving)

import logging

import clustering_approach_functions as cf
import initialization_functions as itf
from utils import Utils

logger = logging.getLogger()

#################################################################


def process_segment_2(current_segment, active_stream, inactive_stream_info,
                      detect_informal_reposts, constrained_groups_weight, dissimilarity_id,
                      clustering_method, hyperparam_grid_nodes, auto_tuning, archiving_settings, history):
    """
    Function to run the complete clustering approach on a segment of the stream of posts

    Updates clusters, returns data removed from active_stream for inactivity.

    :param current_segment:  dict with list of posts, formatted as a JSON file exported from CrowdStack, and
                             dict with processing information
    :type current_segment: dict
    :param active_stream: active clusters data
    :type active_stream: dict
    :param inactive_stream_info: information about inactive clusters
    :type inactive_stream_info: dict[str, int or dict]
    :param detect_informal_reposts: True if informal reposts detection has to be performed, False otherwise
    :type detect_informal_reposts: bool
    :param constrained_groups_weight: weight for groups of replies, quote posts or posts referring to another
                                  post (e.g. 1 = same impact than any other group, 0 = not taken into account).
    :type constrained_groups_weight: float
    :param dissimilarity_id: identification of the dissimilarity measure to use in the clustering, valid values are
                             "cosine_tfidf", "adjusted_cosine_tfidf" or "jaccard_btf"
    :type dissimilarity_id: str
    :param clustering_method: the clustering method to use, either 'single_linkage_HAC', 'WPGMA_linkage_HAC',
                              'complete_linkage_HAC' (HAC stands for Hierarchical Agglomerative Clustering) or 'DBSCAN'.
    :type clustering_method: str
    :param hyperparam_grid_nodes: dict with one (key, value) pair per grid node, with key = node id, value = dict with
        one (key, value) pair per hyperparameter, with key = hyperparameter name, value = hyperparameter value;
        the clustering method must be applied separately for every node of the grid.
        For HAC the only hyperparameter is:
        - "threshold": height for tree (dendrogram) cutting to form flat partition.
        For DBSCAN hyperparameters are:
        - "eps": the maximum dissimilarity between two samples for them to be considered as in the same neighborhood;
        - "min_samples": the number of samples in a neighborhood for a point to be considered a core point.
    :type hyperparam_grid_nodes: dict
    :param auto_tuning: True if automatic tuning of the clustering method's hyperparameters is being undertaken,
                        False otherwise
    :type auto_tuning: bool
    :param archiving_settings: dict containing the following archiving settings (arguments passed to remove_clusters):
        - "activeGroupCountThreshold": if the number of groups in the active stream is larger or equal to
                           activeGroupCountThreshold, provided that at least postCountThreshold posts have been
                           processed, then clusters are archived starting with the least active one, provided that
                           they were created at least hourThreshold or hourThresholdSingletons hours ago, until the
                           number of groups in the active stream is smaller than activeGroupCountThreshold.
        - "hourThreshold": a cluster containing at least 3 posts cannot be archived if its oldest post has been
                           published less than hourThreshold hours ago.
        - "hourThresholdSingletons": a cluster containing only 1 or 2 posts cannot be declared inactive if its
                           oldest post has been published less than hourThresholdSingletons hours ago.
        - "postCountThreshold: clusters cannot be declared inactive if less than postCountThreshold posts have
                                been processed in the stream.
        - arrivalModel: name of the model fitted to arrivals and used to estimate an indicator of activity level.
                        Accepted values are "none", "H_inter", "H" (the default), "PL", "PLEC" and "min_PL_PLEC",
                        described below:
                        - "none": no model is fitted to arrivals, the time elapsed since the last arrival is used
                           as an indicator of activity level (the lowest the time elapsed, the highest the activity
                           level),
                        - "H_inter": homogeneous Poisson process, with parameter estimated from interarrival times,
                        - "H": homogeneous Poisson process,
                        - "PL": non-homogeneous Poisson process with power law intensity function,
                        - "PLEC": non-homogeneous Poisson process with power law with exponential cutoff intensity
                                  function.
                        - "min_PL_PLEC": the indicator of activity level used is the minimum value between the
                                   indicators obtained with the PL and PLEC models
                        Can be a list of model names (among accepted ones), in which case min_arrival_count_for_model
                        must also be a list. Then, the model used varies according to the number of arrivals in the
                        cluster. For a cluster with a number of arrivals of at least min_arrival_count_for_model[i]
                        but less than min_arrival_count_for_model[i + 1], than model arrival_model[i] is used.
        - peakMethod: When peakMethod is "none" (the default), all arrivals are considered when fitting a model on
                      arrivals. Otherwise, only arrivals from the highest peak in the arrival intensity are
                      considered. The arrival intensity is estimated by Kernel intensity estimation using a method
                      selected via the peakMethod parameter, for which accepted values are "none", "adaptive" and
                      "SJ", described below:
                      - "none": no intensity estimation is conducted and all arrivals are considered for model fitting
                                (the peak in arrival intensity is considered to be at the cluster's temporal origin);
                      - "adaptive" : Silverman's adaptive kernel estimation;
                      - "SJ": kernel estimation with a fixed bandwidth selected with the Sheather & Jones method.
                      If arrival_model is a list, peakMethod can also be a list of the same length, indicating for
                      each model the peak location method to use.
        - minArrivalCountForModel minimum number of arrivals in a cluster (or cluster size) requested for the model
                        to be fitted (default value of 2). If arrival_model is a list, min_arrival_count_for_model
                        must be a list of the same length containing increasing integer values. Each value is the
                        lower bound of the left-closed interval on cluster size associated to the model in
                        arrival_model at the same position. The upper bound of the right-open interval on cluster size
                        for the model at position i in arrival_model is min_arrival_count_for_model[i + 1] (or
                        infinity if i + 1 == length(arrival_model))
        - "globalRankingMethod": method used to get a global ranking of clusters according to their activity level,
                      considering that the activity level might not be measured with the same variable for all
                      clusters. The indicator of activity level for singleton clusters is based on the time elapsed
                      since the last arrival, whereas it is presumably based on an activity probability for other
                      clusters (depending on arrival_model), whose definition might vary according to the number of
                      arrivals in the cluster (depending on min_arrival_count_for_model).
                      Accepted values are as follows:
                      - "percentile" (the default): percentile ranks obtained separately by class of clusters with
                      the same definition of activity level then combined (ranking in descending order if activity
                      level is measured with the time since last arrival and in ascending order if an activity
                      probability is used);
                      - "transformed_time": for clusters using the time since last arrival as activity level
                      indicator, a score ranging between 0 and 1 is obtained by taking the exponential of a linear
                      transformation of the negative time since last arrival (see the description of parameter
                      max_hour_no_proba for more information), then these scores are combined with the untransformed
                      activity probabilities for other clusters (which range between 0 and 1 regardless of the
                      probability definition);
                      - "minmax_normalize": indicators of activity level linearly scaled between 0 and 1 separately
                      by class of clusters with the same definition of activity level then combined (scaling is
                      performed so that the value 1 is always the highest activity level).
                      The global ranking is obtained by sorting in ascending order of the activity level indicator,
                      which is sure to be on a 0-1 scale whatever variable it was calculated from. If any, ties are
                      broken using the time since last arrival, then the lifetime, then the number of groups and
                      finally the number of instances (all sorted in descending order).
        - "maxHourNoProba": for the "transformed_time" global ranking method only, the values of the coefficients
                      of the linear transformation of the negative time since last arrival are chosen to ensure that
                      the clusters for which no activity probability was calculated are considered first for
                      archiving if their time since last arrival is larger than max_hour_no_proba.
    :type archiving_settings: dict
    :param history: indicator for adding clustering history to clusters
    :type history: bool

    :return: information about clusters declared inactive and removed from active_stream
    :rtype: dict[str, dict[str, int or str or dict]]
    """

    # date time at the beginning of this segment processing
    active_stream["streamInfo"]["normalizedDateTimeLastSegment"] = \
        max([x["normalizedDateTime"] for x in current_segment["posts"]])
    # could be replaced by this if working in realtime (needs import time statement)
    # active_stream["streamInfo"]["normalizedDateTimeLastSegment"] = int(time.time()*1000)
    active_stream["streamInfo"]["dateTimeLastSegment"] = Utils.convert_timestamp_to_date(
        active_stream["streamInfo"]["normalizedDateTimeLastSegment"]
    )

    # Phase A - Pre-clustering

    # Step 1: Updating groups
    # Posts in current_segment belonging to groups of reposts already clustered are added to those groups (except
    # for the first segment) and new groups are created for other posts in the segment
    logger.info("Step 1: Updating groups")
    cf.integrate_new_posts_to_groups(current_segment, active_stream)

    # Step 2: Updating bundles
    # Bundles formed by must-link constrains (related posts through replying, quoting or referring
    # and informal reposts) are updated with posts from current_segment
    logger.info("Step 2: Updating bundles")
    cf.apply_constraints_to_new_groups(
        active_stream, current_segment["processingInfo"], detect_informal_reposts, history
    )

    # Phase B - Clustering

    # Step 3: Updating clusters
    # Dissimilarity-based clustering starting with new bundles from current_segment and
    # active clusters (except for the first segment)
    logger.info("Step 3: Updating clusters")

    # Loop over every combination of hyperparameter values in the grid (just one node if no auto-tuning was requested)
    for node_id, hyperparam_values in hyperparam_grid_nodes.items():
        # Initializing the field for this node in active_stream["autoTuningClusterings"] if auto-tuning is performed
        # and if this is the first segment
        if auto_tuning and node_id not in active_stream["autoTuningClusterings"]:
            active_stream["autoTuningClusterings"][node_id] = \
                itf.initialize_auto_tuning_results_single_node(hyperparam_values)
        # Performing clustering
        logger.info("  Clustering method hyperparameter values: {}".format(node_id))
        cf.perform_clustering(
            active_stream=active_stream,
            processing_info=current_segment["processingInfo"],
            constrained_groups_weight=constrained_groups_weight,
            dissimilarity_id=dissimilarity_id,
            clustering_method=clustering_method,
            hyperparam_values=hyperparam_values,
            history=history,
            auto_tuning_node_id=node_id if auto_tuning else None
        )

    # Phase C - Post-Clustering

    if not auto_tuning:
        # Step 4: Controlling data volume
        # Removing clusters from active stream according to their activity level
        logger.info("Step 4: Controlling data volume")
        segment_inactive_clusters = cf.remove_clusters(
            active_stream=active_stream,
            inactive_stream_info=inactive_stream_info,
            active_group_count_threshold=archiving_settings["activeGroupCountThreshold"],
            hour_threshold=archiving_settings["hourThreshold"],
            hour_threshold_singletons=archiving_settings["hourThresholdSingletons"],
            post_count_threshold=archiving_settings["postCountThreshold"],
            arrival_model = archiving_settings["arrivalModel"],
            peak_method = archiving_settings["peakMethod"],
            min_arrival_count_for_model = archiving_settings["minArrivalCountForModel"],
            global_ranking_method=archiving_settings["globalRankingMethod"],
            max_hour_no_proba=archiving_settings["maxHourNoProba"]
        )
    else:
        # TODO sort cluster["sortedNormalizedDateTimes"] since remove_clusters was not called
        segment_inactive_clusters = itf.initialize_segment_inactive_clusters()
    
    return segment_inactive_clusters
