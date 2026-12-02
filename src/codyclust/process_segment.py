# Function to run the complete clustering approach on a stream segment

import logging
# import time

import clustering_approach_functions as cf
import initialization_functions as itf
from utils import Utils

logger = logging.getLogger()

#################################################################


def process_segment(current_segment, active_stream, inactive_stream_info,
                    detect_informal_reposts, constrained_groups_weight, dissimilarity_id,
                    clustering_method, hyperparam_grid_nodes, auto_tuning, inactivity_thresholds, history):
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
    :param inactivity_thresholds: dict containing the following inactivity detection related thresholds:
        - "probabilityThreshold": a cluster is declared inactive when the estimated probability that a new post
            arrives, according to a homogeneous Poisson process fitted for that cluster, is lower than
            probabilityThreshold, provided that at least 6000 posts have been processed and that the stream has
            been monitored for at least hourThreshold hours (probabilityThreshold, which default value is 0.05,
            must be a float between 0 and 1, since it represents a probability)
        - "hourThreshold": a cluster cannot be declared inactive if its oldest post has been published less than
            hourThreshold hours ago.
        - "postCountThreshold": clusters cannot be declared inactive if less than post_count_threshold posts have
                                 been processed in the stream.
    :type inactivity_thresholds: dict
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
        # Step 4: Detecting inactivity
        # Detecting inactive clusters and removing them from active stream
        logger.info("Step 4: Detecting inactivity")
        segment_inactive_clusters = cf.detect_and_remove_inactive_clusters(
            active_stream=active_stream,
            inactive_stream_info=inactive_stream_info,
            probability_threshold=inactivity_thresholds["probabilityThreshold"],
            hour_threshold=inactivity_thresholds["hourThreshold"],
            post_count_threshold=inactivity_thresholds["postCountThreshold"]
        )
    else:
        # TODO sort cluster["sortedNormalizedDateTimes"] since detect_and_remove_inactive_clusters was not called
        segment_inactive_clusters = itf.initialize_segment_inactive_clusters()
    
    return segment_inactive_clusters
