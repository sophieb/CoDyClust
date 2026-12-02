# Function to run the complete clustering approach on a stream simulated with data read from a local json file

import logging
import numpy as np
import os
import shutil
import cProfile
import pstats
import io
import gc

from time import process_time

import process_segment as pss
import initialization_functions as itf
import select_hyperparameters as sh
import cluster_validity_functions as cvf
from utils import Utils

logger = logging.getLogger()


#################################################################


def process_stream_from_json(data_files, results_folder, algo_config,
                             read_mode="one_line_json", start_date=None, end_date=None,
                             max_segment_count=None, stats_per_segment=None, history=False, profiling=False,
                             allow_restart_from_dump=False):
    """
    Function to run the complete clustering approach on a stream simulated with data read from a single or many JSON
    files (real-time processing simulated)

    Writes results to files, returns stats per segment (potentially None).

    :param data_files:  list of file names containing the posts to process, in chronological order
    :type data_files: str or list[str]
    :param results_folder: path of the directory in which files with results are to be saved
    :type results_folder: str
    :param algo_config: segment-incremental clustering algorithm configuration, through the following features:
        - "sizeFirstSegment" (int): number of posts in the first segment processed;
        - "sizeOtherSegments" (int): number of posts in all following segments;
        - "detectInformalReposts" (bool): True if informal reposts detection is requested;
        - "dissimilarityId" (str): identification of the dissimilarity measure to use, valid values are
                                   "cosine_tfidf", "adjusted_cosine_tfidf" or "jaccard_btf";
        - "constrainedGroupsWeight" (float): weight for constrained groups (replies, quote posts or posts referring to
             another post) (1 = same impact than any other group, 0 = not taken into account);
        - "clusteringMethod" (str): the clustering method to use, either "single_linkage_HAC", "WPGMA_linkage_HAC",
            "complete_linkage_HAC" (HAC stands for Hierarchical Agglomerative Clustering) or "DBSCAN".;
        - "methodHyperparamTuning" (dict): instructions concerning the strategy adopted to tune hyperparameters of the
            selected clustering method. The dict contains two (key:value) pairs:
            - "hyperparamValuesInGrid": dict of (key:value) pairs with key = name of the hyperparameter
                (for HAC, the single parameter is named "threshold", for DBSCAN they are named "eps" and "min_samples")
                and value = either a single value to use for that hyperparameter or, if automatic tuning of the
                hyperparameters is requested, a list of values to consider in the search;
            - "autoTuning": None if no automatic tuning of the hyperparameters is requested,
                "silhouette_strategy" or "davies-bouldin_strategy" if a predefined auto tuning procedure is requested,
                otherwise a customized auto tuning procedure can be specified through a list with one element per
                optimization stage, each described by a dictionary with the following (key:value) pairs:
                - "nPosts": the optimization stage is performed, as soon as at least nPosts posts as been processed;
                - "minAggRatio": if present, passed to arg min_agg_ratio of select_hyperparameter (documented there);
                - "maxAggRatio": if present, passed to arg max_agg_ratio of select_hyperparameter (documented there);
                - "cviName": if present, passed to argument cvi_name of select_hyperparameter (documented there);
                - "selectionCutoff": if present, passed to arg selection_cutoff of select_hyperparameter (doc there);
                - "optimumType": if present, passed to arg optimum_type of select_hyperparameter (doc there);
                - "argOptimumMethod": if present, passed to arg arg_optimum_method of select_hyperparameter (doc there);
                - "holesAllowed": if present, passed to arg holes_allowed of select_hyperparameter (documented there).
        - "inactivityThresholds" (dict): inactivity detection related thresholds; dict with two (key:value) pairs:
            - "probabilityThreshold": a cluster is declared inactive when the estimated probability that a new post
                arrives, according to a homogeneous Poisson process fitted for that cluster, is lower than
                probabilityThreshold, provided that at least 6000 posts have been processed and that the stream has
                been monitored for at least hourThreshold hours (probabilityThreshold, which default value is 0.05,
                must be a float between 0 and 1, since it represents a probability);
            - "hourThreshold": a cluster cannot be declared inactive if its oldest post has been published less than
                hourThreshold hours ago;
            - "postCountThreshold": clusters cannot be declared inactive if less than post_count_threshold posts
                                     have been processed in the stream.
    :type algo_config: dict
    :param read_mode: name of the read mode, either "one_line_json" (default) if the data file to read is in one-line
                      JSON format or "multi_line_json" if it is in multi-line JSON format.
    :type read_mode: str
    :param start_date: starting date of the portion of the stream to process, format="%Y-%m-%dT%H:%M:%S";
                       if None, there is no lower bound constraint on the posts publication date.
    :type start_date: str or None
    :param end_date: ending date of the portion of the stream to process, format="%Y-%m-%dT%H:%M:%S"
                     if None, there is no upper bound constraint on the posts publication date.
    :type end_date: str or None
    :param max_segment_count: number of segments to process before ending stream processing, default is False,
                              meaning the the whole stream is processed.
    :type max_segment_count: int or None
    :param stats_per_segment: instructions concerning the stats to output per segment, default is not to compute stats;
                              if not None, must contain the following fields:
        - "freq": frequency at which stats are saved, in cumulative number of posts processed (starting at the end of
                  the automatic tuning of the hyperparameters if requested);
        - "activeCounts": True to add counts in active stream to stats, False otherwise;
        - "inactiveCounts": True to add counts in inactive stream to stats, False otherwise;
        - "cvi": a list containing the names of the CVIs to compute, None if no CVI computation is desired.
    :type stats_per_segment: dict or None
    :param history: indicator for adding clustering history to clusters, default is not to add it
    :type history: bool
    :param profiling: indicator for performing code profiling with cProfile, default is not to perform it
    :type profiling: bool
    :param allow_restart_from_dump: if True and results_folder contains a Dump folder, processing is restarted from
                                    last dumped processing results
    :type allow_restart_from_dump: bool
    """
    
    # Argument conversion if necessary
    if not isinstance(data_files, list):
        data_files = [data_files]

    # Initializations not depending on where in the stream the processing is started
    data_to_process = True
    keep_processing = True
    current_segment = {}
    if profiling:
        profiling_folder = results_folder + "Profiling" + "/"
        os.makedirs(profiling_folder, exist_ok=True)
    else:
        profiling_folder = None
    dump_freq = 20000
    dump_folder = results_folder + "Dump" + "/"
    if os.path.exists(dump_folder):
        restart = True if allow_restart_from_dump and len(os.listdir(dump_folder)) != 0 else False
    else:
        restart = False
        os.makedirs(dump_folder, exist_ok=True)

    # Initializations depending on restart
    if restart:
        data = Utils.read_one_line_json(dump_folder + "data.json")
        active_stream = Utils.read_one_line_json(dump_folder + "active_stream.json")
        active_stream["relations"] = np.array(active_stream["relations"])
        inactive_stream = Utils.read_one_line_json(dump_folder + "inactive_stream.json")
        if len(inactive_stream["archivedRelations"]) == 0:
            inactive_stream["archivedRelations"] = np.empty(shape=(0, 3), dtype=str)
        else:
            inactive_stream["archivedRelations"] = np.array(inactive_stream["archivedRelations"])
        segment_count = Utils.read_one_line_json(dump_folder + "segment_count.json")
        read_file_count = Utils.read_one_line_json(dump_folder + "read_file_count.json")
        hyperparam_grid_nodes = Utils.read_one_line_json(dump_folder + "hyperparam_grid_nodes.json")
        auto_tuning = Utils.read_one_line_json(dump_folder + "auto_tuning.json")
        optim_stage_count = Utils.read_one_line_json(dump_folder + "optim_stage_count.json")
        n_posts_stats = Utils.read_one_line_json(dump_folder + "n_posts_stats.json")
        stats = Utils.read_one_line_json(dump_folder + "stats.json")
        n_posts_dump = Utils.read_one_line_json(dump_folder + "n_posts_dump.json")
    else:
        data = []  # to contain the output obtained from reading a json data file
        active_stream = itf.initialize_active_stream(algo_config)
        inactive_stream = itf.initialize_inactive_stream()
        segment_count = 0
        read_file_count = 0
        hyperparam_grid_nodes = itf.initialize_hyperparam_grid_nodes(
            hyperparam_values_in_grid=algo_config["methodHyperparamTuning"]["hyperparamValuesInGrid"]
        )
        auto_tuning = False if algo_config["methodHyperparamTuning"]["autoTuning"] is None else True
        optim_stage_count = 0
        if stats_per_segment is not None:
            n_posts_stats = stats_per_segment["freq"]
            stats = itf.initialize_stats_per_segment(stats_per_segment)
        else:
            n_posts_stats = None
            stats = None
        n_posts_dump = dump_freq

    time_start = process_time() if stats_per_segment is not None else None

    # Loop on segments
    while keep_processing:
        
        segment_count += 1
        
        # Initialization (resetting processingInfo field deletes info from last segment)
        current_segment["processingInfo"] = itf.initialize_processing_info()
        
        # Segment slicing
        segment_size = algo_config["sizeFirstSegment"] if segment_count == 1 else algo_config["sizeOtherSegments"]
        segment_file_count = 0 if len(data) == 0 else 1
        current_segment["posts"] = data[:min(len(data), segment_size)]
        del data[:min(len(data), segment_size)]
        while len(current_segment["posts"]) < segment_size and read_file_count < len(data_files):
            # Reading posts data from file
            logger.info("Reading data files")
            if read_mode == "one_line_json":
                data.extend(Utils.read_one_line_json(data_files[read_file_count]))
            elif read_mode == "multi_line_json":
                data.extend(Utils.read_multi_line_json(data_files[read_file_count]))
            else:
                logger.error("UNEXPECTED read_mode {} TERMINATING".format(read_mode))
                logger.error(" expected values either: 'one_line_json' or 'multi_line_json'")
                exit(-1)
            read_file_count += 1
            segment_file_count += 1
            # Sorting data by normalizedDateTime
            data.sort(key=lambda post: post["normalizedDateTime"])
            logger.info("    first date time: {}".format(
                Utils.convert_timestamp_to_date(data[0]["normalizedDateTime"])
            ))
            logger.info("    last date time: {}".format(
                Utils.convert_timestamp_to_date(data[-1]["normalizedDateTime"])
            ))

            # Dropping post outside period [start_date, end_date], if requested
            if start_date is not None or end_date is not None:
                normalized_date_times = np.asarray([post["normalizedDateTime"] for post in data])
                if start_date is not None:
                    start_index = (normalized_date_times < Utils.convert_date_to_timestamp(start_date)).sum()
                    if start_index > 0:
                        del data[:start_index]
                if end_date is not None:
                    end_index = len(data) - (normalized_date_times > Utils.convert_date_to_timestamp(end_date)).sum()
                    if end_index < len(data):
                        del data[end_index:]
            # Adding posts in segment_of_posts
            len_current_segment_before = len(current_segment["posts"])
            current_segment["posts"].extend(data[:min(len(data), segment_size - len_current_segment_before)])
            del data[:min(len(data), segment_size - len_current_segment_before)]
        # Testing if end of stream reached
        if len(data) == 0 and read_file_count == len(data_files):
            data_to_process = False
        # Sorting data by normalizedDateTime if posts in current segment come from more than one file
        if segment_file_count > 1:
            current_segment["posts"].sort(key=lambda post: post["normalizedDateTime"])

        # Processing segment
        logger.info("Processing segment {}, containing {} posts".format(segment_count, len(current_segment["posts"])))
        logger.info("    first date time: {}".format(
            Utils.convert_timestamp_to_date(current_segment["posts"][0]["normalizedDateTime"])
        ))
        logger.info("    last date time: {}".format(
            Utils.convert_timestamp_to_date(current_segment["posts"][-1]["normalizedDateTime"])
        ))
        if profiling:
            pr = cProfile.Profile()
            pr.enable()
        else:
            pr = None
        segment_inactive_clusters = pss.process_segment(
            current_segment=current_segment,
            active_stream=active_stream,
            inactive_stream_info=inactive_stream["inactiveStreamInfo"],
            detect_informal_reposts=algo_config["detectInformalReposts"],
            constrained_groups_weight=algo_config["constrainedGroupsWeight"],
            dissimilarity_id=algo_config["dissimilarityId"],
            clustering_method=algo_config["clusteringMethod"],
            hyperparam_grid_nodes=hyperparam_grid_nodes,
            auto_tuning=auto_tuning,
            inactivity_thresholds=algo_config["inactivityThresholds"],
            history=history
        )
        if profiling:
            pr.disable()
            result = io.StringIO()
            pstats.Stats(pr, stream=result).strip_dirs().sort_stats("tottime").print_stats()
            result = result.getvalue()
            # Source: https://qxf2.com/blog/saving-cprofile-stats-to-a-csv-file/
            result = "ncalls" + result.split("ncalls")[-1]
            result = "\n".join([",".join(line.rstrip().split(None, 5)) for line in result.split("\n")])
            with open(profiling_folder + "ProfileSegment" + str(segment_count) + ".csv", "w+") as f:
                f.write(result)

        # Archiving inactive clusters
        if len(segment_inactive_clusters["removedClusters"]) > 0:
            inactive_stream["archivedGroups"].update(segment_inactive_clusters["removedGroups"])
            inactive_stream["archivedBundles"].update(segment_inactive_clusters["removedBundles"])
            inactive_stream["archivedClusters"].update(segment_inactive_clusters["removedClusters"])
            inactive_stream["archivedRelations"] = np.vstack((
                inactive_stream["archivedRelations"],
                segment_inactive_clusters["removedRelations"]
            ))

        # Adding descriptive counts to log
        logger.info("    number of posts in active clusters: {}".format(active_stream["streamInfo"]["postCount"]))
        logger.info("    number of groups in active clusters: {}".format(len(active_stream["groups"])))
        logger.info("    number of bundles in active clusters: {}".format(len(active_stream["bundles"])))

        # Automatic tuning of the clustering method hyperparameters
        if auto_tuning:
            if stats_per_segment is not None:
                n_posts_stats = active_stream["streamInfo"]["postCount"]
            logger.info("    number of nodes in hyperparam grid search: {}".format(len(hyperparam_grid_nodes)))
            if algo_config["methodHyperparamTuning"]["autoTuning"] == "silhouette_strategy":
                optim_stages = [
                    # {"nPosts": 5000, "minAggRatio": 0.05, "maxAggRatio": 0.5, "cviName": "silhouette",
                    {"nPosts": 5000, "minAggRatio": -0.025, "maxAggRatio": -0.1, "cviName": "silhouette",
                     "selectionCutoff": -1, "optimumType": "global_maximum", "argOptimumMethod": "last_segment",
                     "holesAllowed": False},
                    {"nPosts": 6000, "cviName": "silhouette", "selectionCutoff": 0},
                    {"nPosts": 7000, "cviName": "silhouette", "selectionCutoff": 0},
                    {"nPosts": 8000, "cviName": "silhouette", "selectionCutoff": 0},
                    {"nPosts": 9000, "cviName": "silhouette", "selectionCutoff": 0},
                    {"nPosts": 10000, "cviName": "silhouette", "selectionCutoff": 0},
                    {"nPosts": 11000, "cviName": "silhouette", "selectionCutoff": 0},
                    {"nPosts": 12000, "cviName": "silhouette", "selectionCutoff": 0},
                    {"nPosts": 13000, "cviName": "silhouette", "selectionCutoff": 0},
                    {"nPosts": 14000, "cviName": "silhouette", "selectionCutoff": 0},
                    {"nPosts": 15000, "cviName": "silhouette", "selectionCutoff": 1,
                     "optimumType": "concave_down_elbow", "argOptimumMethod": "median"},
                ]
                optim_stage = optim_stages[optim_stage_count if data_to_process else - 1]
            elif algo_config["methodHyperparamTuning"]["autoTuning"] == "davies-bouldin_strategy":
                optim_stages = [
                    # {"nPosts":  5000, "minAggRatio": 0.05, "cviName": "modified_davies-bouldin",
                    #  "selectionCutoff": 0.5, "optimumType": "global_minimum", "argOptimumMethod": "last_segment",
                    #  "holesAllowed": False},
                    {"nPosts": 5000, "minAggRatio": -0.025, "maxAggRatio": -0.1, "cviName": "modified_davies-bouldin",
                     "selectionCutoff": -1, "optimumType": "global_minimum", "argOptimumMethod": "last_segment",
                     "holesAllowed": False},
                    {"nPosts":  6000, "cviName": "modified_davies-bouldin", "selectionCutoff": 0},
                    {"nPosts":  7000, "cviName": "modified_davies-bouldin", "selectionCutoff": 0},
                    {"nPosts":  8000, "cviName": "modified_davies-bouldin", "selectionCutoff": 0},
                    {"nPosts":  9000, "cviName": "modified_davies-bouldin", "selectionCutoff": 0},
                    {"nPosts": 10000, "cviName": "modified_davies-bouldin", "selectionCutoff": 0},
                    {"nPosts": 11000, "cviName": "modified_davies-bouldin", "selectionCutoff": 0},
                    {"nPosts": 12000, "cviName": "modified_davies-bouldin", "selectionCutoff": 0},
                    {"nPosts": 13000, "cviName": "modified_davies-bouldin", "selectionCutoff": 0},
                    {"nPosts": 14000, "cviName": "modified_davies-bouldin", "selectionCutoff": 0},
                    {"nPosts": 15000, "cviName": "modified_davies-bouldin", "selectionCutoff": 1,
                     "optimumType": "local_minimum", "argOptimumMethod": "median_CI_bound"},
                    # "optimumType": "global_minimum", "argOptimumMethod": "median_CI_bound"},
                ]
                optim_stage = optim_stages[optim_stage_count if data_to_process else - 1]
            else:
                optim_stage = algo_config["methodHyperparamTuning"]["autoTuning"][optim_stage_count]
            if active_stream["streamInfo"]["postCount"] >= optim_stage["nPosts"] or not data_to_process:
                logger.info("Optimizing hyperparameters")
                selected_node_ids = sh.select_hyperparameters(
                    active_stream=active_stream,
                    hyperparam_grid_nodes=hyperparam_grid_nodes,
                    min_agg_ratio=optim_stage.get("minAggRatio", 0.0),
                    max_agg_ratio=optim_stage.get("maxAggRatio", 1.0),
                    cvi_name=optim_stage.get("cviName", "silhouette"),
                    selection_cutoff=optim_stage.get("selectionCutoff", 1) if data_to_process else 1,
                    optimum_type=optim_stage.get("optimumType", "concave_down_elbow"),
                    arg_optimum_method=optim_stage.get("argOptimumMethod", "median"),
                    holes_allowed=optim_stage.get("holesAllowed", False)
                )
                if len(selected_node_ids) == 1:
                    auto_tuning = False
                    # autoTuningResults moved to inactive_stream and written to disk
                    inactive_stream["autoTuningClusterings"] = active_stream.pop("autoTuningClusterings")
                    Utils.write_dict(
                        inactive_stream["autoTuningClusterings"],
                        results_folder + "AutoTuningClusterings.json"
                    )
                    del inactive_stream["autoTuningClusterings"]
                    gc.collect()
                else:
                    optim_stage_count += 1
                logger.info("    selected grid nodes: {}".format(selected_node_ids))

        total_post_count = \
            active_stream["streamInfo"]["postCount"] + \
            inactive_stream["inactiveStreamInfo"]["postCountInactive"]
        
        # Adding other descriptive counts to log
        if not auto_tuning:
            logger.info("    number of active clusters: {}".format(len(active_stream["clusters"])))
            logger.info("    number of inactive clusters: {}".format(len(inactive_stream["archivedClusters"])))
            logger.info("    number of posts in inactive clusters: {}".format(
                inactive_stream["inactiveStreamInfo"]["postCountInactive"]))

        # Keeping stats if requested
        if stats_per_segment is not None and not auto_tuning and \
                (total_post_count >= n_posts_stats or not data_to_process):
            time_stop = process_time()
            n_posts_stats += stats_per_segment["freq"]
            stats["segmentCount"].append(segment_count)
            stats["segmentTotalPostCount"].append(total_post_count)
            stats["segmentTime"].append(time_stop - time_start)
            if stats_per_segment["activeCounts"]:
                stats["activePostCount"].append(active_stream["streamInfo"]["postCount"])
                stats["activeGroupCount"].append(len(active_stream["groups"]))
                stats["activeBundleCount"].append(len(active_stream["bundles"]))
                stats["activeClusterCount"].append(len(active_stream["clusters"]))
            if stats_per_segment["inactiveCounts"]:
                stats["inactivePostCount"].append(inactive_stream["inactiveStreamInfo"]["postCountInactive"])
                stats["inactiveGroupCount"].append(len(inactive_stream["archivedGroups"]))
                stats["inactiveBundleCount"].append(len(inactive_stream["archivedBundles"]))
                stats["inactiveClusterCount"].append(len(inactive_stream["archivedClusters"]))
            if stats_per_segment["cvi"] is not None:
                for cvi_name in stats_per_segment["cvi"]:
                    time_start_cvi = process_time()
                    cvi_value = cvf.get_cluster_validity_indexes(
                        active_stream=active_stream,
                        exclude_constrained=True,
                        representation_name="tfidf",
                        dissimilarity_measure="cosine",
                        indexes=cvi_name,
                        auto_tuning_node_id=None,
                        inactive_stream=inactive_stream
                    )
                    time_stop_cvi = process_time()
                    stats[cvi_name + "Value"].append(cvi_value)
                    stats[cvi_name + "Time"].append(time_stop_cvi - time_start_cvi)
                    logger.info("    " + cvi_name + ": {}".format(cvi_value))
            time_start = process_time()
   
        # End of processing
        if not data_to_process or segment_count == max_segment_count:
            keep_processing = False
            logger.info("Writing cluster data")
            Utils.write_dict(current_segment["processingInfo"], results_folder + "LastSegmentProcessingInfo.json")
            Utils.write_dict(active_stream["groups"], results_folder + "Groups.json")
            Utils.write_dict(active_stream["bundles"], results_folder + "Bundles.json")
            Utils.write_dict(active_stream["clusters"], results_folder + "Clusters.json")
            Utils.write_dict(active_stream["relations"], results_folder + "Relations.json")
            Utils.write_dict(active_stream["streamInfo"], results_folder + "StreamInfo.json")
            Utils.write_dict(inactive_stream["archivedGroups"], results_folder + "ArchivedGroups.json")
            Utils.write_dict(inactive_stream["archivedBundles"], results_folder + "ArchivedBundles.json")
            Utils.write_dict(inactive_stream["archivedClusters"], results_folder + "ArchivedClusters.json")
            Utils.write_dict(inactive_stream["archivedRelations"], results_folder + "ArchivedRelations.json")
            Utils.write_dict(inactive_stream["inactiveStreamInfo"], results_folder + "InactiveStreamInfo.json")
            shutil.rmtree(dump_folder)
        else:
            # Dumping results periodically
            if total_post_count >= n_posts_dump or not data_to_process:
                n_posts_dump += dump_freq
                Utils.write_dict(data, dump_folder + "data.json")
                Utils.write_dict(active_stream, dump_folder + "active_stream.json")
                Utils.write_dict(inactive_stream, dump_folder + "inactive_stream.json")
                Utils.write_dict(segment_count, dump_folder + "segment_count.json")
                Utils.write_dict(read_file_count, dump_folder + "read_file_count.json")
                Utils.write_dict(hyperparam_grid_nodes, dump_folder + "hyperparam_grid_nodes.json")
                Utils.write_dict(auto_tuning, dump_folder + "auto_tuning.json")
                Utils.write_dict(optim_stage_count, dump_folder + "optim_stage_count.json")
                Utils.write_dict(n_posts_stats, dump_folder + "n_posts_stats.json")
                Utils.write_dict(stats, dump_folder + "stats.json")
                Utils.write_dict(n_posts_dump, dump_folder + "n_posts_dump.json")
                
    return stats
