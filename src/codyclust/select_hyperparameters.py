# Automatic tuning of the clustering method hyperparameters

import logging
import numpy as np

import cluster_validity_functions as cvf

logger = logging.getLogger()


# noinspection bad-argument-type
def select_hyperparameters(active_stream, hyperparam_grid_nodes, min_agg_ratio=0.0, max_agg_ratio=1.0,
                           cvi_name="silhouette", selection_cutoff=1, optimum_type="concave_down_elbow",
                           arg_optimum_method="median", holes_allowed=False):
    """
    Function to select the best performing node(s) of an expanded grid of hyperparameters values. For each node, a
    clustering validation index (CVI) is computed to measure its performance.

    Updates active_stream (cvi computed kept in steamInfo) and hyperparam_grid_nodes (non selected nodes removed),
    returns selected node id(s).

    :param active_stream: active clusters data
    :type active_stream: dict
    :param hyperparam_grid_nodes: dict with one (key, value) pair per grid node, with key = node id, value = dict with
            one (key, value) pair per hyperparameter, with key = hyperparameter name, value = hyperparameter value
        For HAC the only hyperparameter is:
        - "threshold": height for tree (dendrogram) cutting to form flat partition.
        For DBSCAN hyperparameters are:
        - "eps": the maximum dissimilarity between two samples for them to be considered as in the same neighborhood;
        - "min_samples": the number of samples in a neighborhood for a point to be considered a core point.
    :type hyperparam_grid_nodes: dict
    :param min_agg_ratio: if min_agg_ratio is given a value between 0 and 1 exclusively, nodes for which the clustering
            obtained has an aggregation ratio (cluster_count / group_count) lower than min_agg_ratio are discarded;
        if min_agg_ratio is given the value 0, no nodes are discarded based on their associated aggregation ratio;
        if min_agg_ratio is given a value between -1 and 0 exclusively, nodes for which the clustering obtained has an
            aggregation ratio lower than min(observed_agg_ratio) + abs(min_agg_ratio)*range(observed_agg_ratio) are
            discarded (observed_agg_ratio = aggregation ratio values observed for every grid nodes for HAC and for grid
            nodes per min_samples values for DBSCAN);
    :type min_agg_ratio: float
    :param max_agg_ratio: if max_agg_ratio is given a value between 0 and 1 exclusively, nodes for which the clustering
            obtained has an aggregation ratio (cluster_count / group_count) higher than max_agg_ratio are discarded;
        if min_agg_ratio is given the value 1, no nodes are discarded based on their associated aggregation ratio;
        if max_agg_ratio is given a value between -1 and 0 exclusively, nodes for which the clustering obtained has an
            aggregation ratio higher than max(observed_agg_ratio) - abs(min_agg_ratio)*range(observed_agg_ratio) are
            discarded (observed_agg_ratio = aggregation ratio values observed for every grid nodes for HAC and for grid
            nodes per min_samples values for DBSCAN);
    :type max_agg_ratio: float
    :param cvi_name: name of cluster validity index (CVI) to use to evaluate the performances of the combinations of
        hyperparameter values (nodes) in hyperparam_grid_nodes; accepted CVI are "silhouette" (default),
        "simplified_silhouette", "modified_davies-bouldin", "generalized_dunn" and "generalized_calinski-harabasz".
    :type cvi_name: str
    :param selection_cutoff: if selection_cutoff >= 1: number of nodes to select from hyperparam_grid_nodes;
        if selection_cutoff is between between 0 and 1 (exclusive): cvi quantile at which to cut
            (nodes associated to a cvi value better than cutoff are selected);
        if selection_cutoff equals 0 or the number of nodes in the hyperparameter grid: every nodes respecting
            min_agg_ratio are kept, but CVIs are still computed;
        if selection_cutoff is negative, nodes are selected according to min_agg_ratio and/or max_agg_ratio,
            for DBSCAN a single value is kept (the one with the optimal mean cvi).
    :type selection_cutoff: int or float
    :param optimum_type: type of optimum to search for, either
        - "concave_down_elbow": maximum curvature in the cvi curve restricted to the sections where it is concave
            downward (relevant for any accepted index except modified Davies-Bouldin);
        - "concave_up_elbow": maximum curvature in the cvi curve restricted to the sections where it is concave upward
            (relevant for the modified Davies-Bouldin index);
        - "local_maximum": highest local max of the cvi values (relevant for any accepted index except Davies-Bouldin);
        - "local_minimum": lowest local minimum of the cvi values (relevant for the modified Davies-Bouldin index).
        - "global_maximum": global maximum of the cvi values (relevant for any accepted index except Davies-Bouldin);
        - "global_minimum": global minimum of the cvi values (relevant for the modified Davies-Bouldin index).
    :type optimum_type: str
    :param arg_optimum_method: method used to determine the argument of the optimum in the selection procedure, either
        - "last_segment": optimization based only on the last CVIs computed per node (evaluating the clustering
            obtained after processing the last segment);
        - "median": optimization based on the median per node of all CVIs computed so far;
        - "median_CI_bound": optimization based on the bound of a confidence interval for the median per node,
            considering all CVIs computed so far; this bound is defined as the second lowest CVI for a maximization and
            the second highest CVI for a minimization (if, for example, 11 CVIs are computed, 9/11 = 82% of the CIV
            values are in the interval).
    :type arg_optimum_method: str
    :param holes_allowed: by default, if more than one grid nodes are selected, they must form a sequences without hole
            (every nodes in a certain interval are kept);
        if True, selected nodes are not constrained to be contiguous (does not apply if selection_cutoff == 1).
    :type holes_allowed: bool
 
    :return: selected node id(s)
    :rtype: list[str]
    """
    
    node_ids = np.asarray(list(hyperparam_grid_nodes.keys()))

    # Hyperparameter values associated to nodes
    discrete_param = np.empty(shape=len(node_ids), dtype=int)
    continuous_param = np.empty(shape=len(node_ids), dtype=float)
    for i in range(len(node_ids)):
        node_id = node_ids[i]
        if active_stream["streamInfo"]["algorithmConfiguration"]["clusteringMethod"] == "DBSCAN":
            discrete_param[i] = hyperparam_grid_nodes[node_id]["min_samples"]
            continuous_param[i] = hyperparam_grid_nodes[node_id]["eps"]
        else:
            discrete_param[i] = -1  # to indicate that there is no discrete parameter
            continuous_param[i] = hyperparam_grid_nodes[node_id]["threshold"]

    # Nodes discarded according to min_agg_ratio and max_agg_ratio criteria, if required
    if 0 < min_agg_ratio < 1 or 0 < max_agg_ratio < 1 or -1 < min_agg_ratio < 0 or -1 < max_agg_ratio < 0:
        # computing aggregation ratios
        ratios = np.empty(shape=len(node_ids), dtype=float)
        for i in range(len(node_ids)):
            node_id = node_ids[i]
            ratios[i] = len(active_stream["autoTuningClusterings"][node_id]["clusters"]) / \
                len(active_stream["groups"])
            if node_id not in active_stream["streamInfo"]["autoTuningOptimResults"]["aggRatioPerNode"]:
                active_stream["streamInfo"]["autoTuningOptimResults"]["aggRatioPerNode"][node_id] = {
                    "hyperparamValues": hyperparam_grid_nodes[node_id],
                    "postCount": [],
                    "aggRatioValue": []
                }
            active_stream["streamInfo"]["autoTuningOptimResults"]["aggRatioPerNode"][node_id]["postCount"].append(
                active_stream["streamInfo"]["postCount"]
            )
            active_stream["streamInfo"]["autoTuningOptimResults"]["aggRatioPerNode"][node_id]["aggRatioValue"].append(
                ratios[i]
            )
        # initializing reduced grid
        reduced_node_ids = np.empty(shape=0, dtype=str)
        reduced_discrete_param = np.empty(shape=0, dtype=int)
        reduced_continuous_param = np.empty(shape=0, dtype=float)
        # looping on discrete_param unique values
        for discrete_param_value in np.unique(discrete_param):
            # subsetting to nodes for the discrete_param_value processed
            is_in_subset = discrete_param == discrete_param_value
            ratios_subset = ratios[is_in_subset]
            # checking condition on min_agg_ratio
            if 0 < min_agg_ratio < 1:
                is_ratio_kept_min = ratios_subset >= min_agg_ratio
            elif -1 < min_agg_ratio < 0:
                is_ratio_kept_min = ratios_subset >= np.min(ratios_subset) + abs(min_agg_ratio) * np.ptp(ratios_subset)
            else:
                is_ratio_kept_min = np.repeat(True, len(ratios_subset))
            # checking condition on max_agg_ratio
            if 0 < max_agg_ratio < 1:
                is_ratio_kept_max = np.logical_and(
                    ratios_subset <= max_agg_ratio,
                    (ratios_subset[0] - ratios_subset) >= 0.01  # to discard nodes with almost constant ratios at the
                )                                               # beginning of the curve for a discrete_param_value
            elif -1 < max_agg_ratio < 0:
                is_ratio_kept_max = ratios_subset <= np.max(ratios_subset) - abs(max_agg_ratio) * np.ptp(ratios_subset)
            else:
                is_ratio_kept_max = np.repeat(True, len(ratios_subset))
            # combining conditions
            is_ratio_kept = np.logical_and(is_ratio_kept_min, is_ratio_kept_max)
            # identifying the lowest (index_inf_kept) and the highest (index_sup_kept) index kept
            index_inf_kept = np.cumsum(is_ratio_kept).nonzero()[0][0]
            index_sup_kept = len(is_ratio_kept) - 1 - np.cumsum(np.flip(is_ratio_kept)).nonzero()[0][0]
            # adjusting bounds if not enough nodes are kept
            min_kept_count = round(0.5*len(ratios_subset))
            kept_count = index_sup_kept - index_inf_kept + 1
            if kept_count < min_kept_count:
                missing_count = min_kept_count - kept_count
                if index_inf_kept >= missing_count:
                    index_inf_kept -= missing_count
                else:
                    missing_count -= index_inf_kept
                    index_inf_kept = 0
                    index_sup_kept += missing_count
            # applying adjustments, if any, to is_ratio_kept
            is_ratio_kept[index_inf_kept:(index_sup_kept + 1)] = True
            # reducing grid
            reduced_node_ids = np.append(reduced_node_ids, node_ids[is_in_subset][is_ratio_kept])
            reduced_discrete_param = np.append(reduced_discrete_param, discrete_param[is_in_subset][is_ratio_kept])
            reduced_continuous_param = np.append(reduced_continuous_param,
                                                 continuous_param[is_in_subset][is_ratio_kept])
        if (selection_cutoff == 0 or len(reduced_node_ids) == 0 or
                selection_cutoff >= 1 and np.sum(reduced_node_ids) < selection_cutoff):
            # warning if too many nodes are would be discarded
            logger.warning("INADEQUATE min_agg_ratio {} or max_agg_ratio {}".format(min_agg_ratio, max_agg_ratio))
            logger.warning(" not taken into account because too many nodes would be discarded")
        else:
            # replacing grid with reduced one
            node_ids = reduced_node_ids
            discrete_param = reduced_discrete_param
            continuous_param = reduced_continuous_param
    else:
        if min_agg_ratio != 0:
            logger.error("UNEXPECTED min_agg_ratio {} TERMINATING".format(min_agg_ratio))
            logger.error(" expected values is a float in [0, 1)")
            exit(-1)
        if max_agg_ratio != 1:
            logger.error("UNEXPECTED max_agg_ratio {} TERMINATING".format(max_agg_ratio))
            logger.error(" expected values is a float in (0, 1]")
            exit(-1)

    # Computing cvi_name for each node of the search grid
    cvi_results = np.empty(shape=len(node_ids), dtype=float)
    for i in range(len(node_ids)):
        node_id = node_ids[i]
        cvi_value = cvf.get_cluster_validity_indexes(
            active_stream=active_stream,
            exclude_constrained=True,
            representation_name="tfidf",
            dissimilarity_measure="cosine",
            indexes=cvi_name,
            auto_tuning_node_id=node_id
        )
        if node_id not in active_stream["streamInfo"]["autoTuningOptimResults"]["cviPerNode"]:
            active_stream["streamInfo"]["autoTuningOptimResults"]["cviPerNode"][node_id] = {
                "hyperparamValues": hyperparam_grid_nodes[node_id],
                "postCount": [],
                "cviValue": []
            }
        active_stream["streamInfo"]["autoTuningOptimResults"]["cviPerNode"][node_id]["postCount"].append(
            active_stream["streamInfo"]["postCount"]
        )
        active_stream["streamInfo"]["autoTuningOptimResults"]["cviPerNode"][node_id]["cviValue"].append(cvi_value)
        cvi_results[i] = cvi_value
    
    # Selection procedure: finding optimal hyperparameter values

    # Step 1: defining the variable to optimize
    # (minimization is turned into maximization)
    if selection_cutoff == 0 or selection_cutoff == len(hyperparam_grid_nodes):
        y_optim = None
    else:
        if arg_optimum_method == "last_segment":
            if optimum_type in ("concave_up_elbow", "global_minimum", "local_minimum"):
                y_optim = -cvi_results
            else:
                y_optim = cvi_results
        else:
            y_optim = np.empty(shape=len(node_ids), dtype=float)
            for i in range(len(node_ids)):
                cvi_values = np.asarray(
                    active_stream["streamInfo"]["autoTuningOptimResults"]["cviPerNode"][node_ids[i]]["cviValue"]
                )
                # To transform minimization into maximization
                if optimum_type in ("concave_up_elbow", "global_minimum", "local_minimum"):
                    cvi_values = -cvi_values
                if arg_optimum_method == "median":
                    y_optim[i] = np.median(cvi_values)  # median cvi value per node
                elif arg_optimum_method == "median_CI_bound":
                    y_optim[i] = np.sort(cvi_values)[1]  # second smallest cvi value per node
                else:
                    logger.error("UNEXPECTED arg_optimum_method {} TERMINATING".format(arg_optimum_method))
                    logger.error(" expected values either: 'last_segment', 'median' or 'median_CI_bound'")
                    exit(-1)

    # Step 2 : determining the selection cutoff
    if selection_cutoff == 1:
        if optimum_type in ("global_maximum", "global_minimum"):
            cutoff = np.amax(y_optim)
        else:
            cutoff = None
    elif 1 < selection_cutoff < len(hyperparam_grid_nodes):
        # selection_cutoff > 1 => represent the number of nodes to keep
        cutoff = np.sort(y_optim)[-selection_cutoff]  # smaller cvi kept
        # In case of a tie for the selection_cutoff+th optimal cvi, we keep every hyperparameter combination leading
        # to that cvi cutoff value. Therefore, more than selection_cutoff nodes might be kept for next stage.
    elif 0 < selection_cutoff < 1:
        # selection_cutoff between 0 and 1 exclusively => cvi quantile at which to cut
        cutoff = np.quantile(y_optim, q=selection_cutoff)
    else:
        cutoff = None
        if not (selection_cutoff <= 0 or selection_cutoff == len(hyperparam_grid_nodes)):
            logger.error("UNEXPECTED selection_cutoff {} TERMINATING".format(selection_cutoff))
            logger.error(" expected values either: a float smaller than 1 or an int in [1, number of nodes in grid)")
            exit(-1)
    
    # Step 3 : performing the selection
    if cutoff is not None:
        meet_cutoff = y_optim >= cutoff
        if holes_allowed or selection_cutoff == 1:
            selected_node_ids = node_ids[meet_cutoff]
        else:
            selected_node_ids = np.empty(shape=0, dtype=str)
            # loop on discrete parameter (min_samples) values for DBSCAN;
            # for HAC, discrete_param contains only the value -1, so in that case the loop performs only one iteration
            # and discrete_param == discrete_param_value contains only the value True
            for discrete_param_value in np.unique(discrete_param):
                # subsetting concerned 1D arrays for values associated to the discrete_param_value processed
                meet_cutoff_subset = meet_cutoff[discrete_param == discrete_param_value]
                if np.any(meet_cutoff_subset):
                    node_ids_subset = node_ids[discrete_param == discrete_param_value]
                    continuous_param_subset = continuous_param[discrete_param == discrete_param_value]
                    # sorting concerned 1D arrays in ascending continuous_param order
                    order_continuous_param = np.argsort(continuous_param_subset)
                    node_ids_subset = node_ids_subset[order_continuous_param]
                    meet_cutoff_subset = meet_cutoff_subset[order_continuous_param]
                    continuous_param_subset = continuous_param_subset[order_continuous_param]
                    # identifying the lowest (binf) and the highest (bsup) value of continuous_param_subset kept
                    binf_kept = continuous_param_subset[np.cumsum(meet_cutoff_subset).nonzero()[0][0]]
                    bsup_kept = np.flip(continuous_param_subset)[np.cumsum(np.flip(meet_cutoff_subset)).nonzero()[0][0]]
                    # selecting nodes in subset with continuous_param value between binf_kept and bsup_kept inclusively
                    selected_node_ids_subset = node_ids_subset[
                        np.logical_and(continuous_param_subset >= binf_kept, continuous_param_subset <= bsup_kept)
                    ]
                    selected_node_ids = np.append(selected_node_ids, selected_node_ids_subset)
    else:
        if selection_cutoff < 0 and len(np.unique(discrete_param)) > 1:
            # DBSCAN case: one min_samples value to choose
            best_mean = None
            selected_min_samples = None
            for discrete_param_value in np.unique(discrete_param):
                mean_discrete_param_value = np.mean(y_optim[discrete_param == discrete_param_value])
                if best_mean is None or mean_discrete_param_value > best_mean:
                    best_mean = mean_discrete_param_value
                    selected_min_samples = discrete_param_value
            selected_node_ids = node_ids[discrete_param == selected_min_samples]
        elif (selection_cutoff == 1 and len(node_ids) > 3 and
              optimum_type in ("concave_up_elbow", "concave_down_elbow", "local_maximum", "local_minimum")):
            best_y = None
            selected_node_ids = None
            for discrete_param_value in np.unique(discrete_param):
                # subsetting concerned 1D arrays for values associated to the discrete_param_value processed
                node_ids_subset = node_ids[discrete_param == discrete_param_value]
                y = y_optim[discrete_param == discrete_param_value]
                x = continuous_param[discrete_param == discrete_param_value]
                window = 3
                # getting derivatives
                y_smooth = get_rolling_mean_smooth(y=y, window=window)
                y_deriv1 = get_derivative(y=y_smooth, x=x)
                y_deriv1_smooth = get_rolling_mean_smooth(y=y_deriv1, window=window)
                # identifying the best node according to the criteria to optimize
                if optimum_type in ("concave_up_elbow", "concave_down_elbow"):
                    y_deriv2 = get_derivative(y=y_deriv1_smooth, x=x)  # second order derivative
                    # indexes of three smallest second order derivatives
                    indexes_elbow = np.argsort(y_deriv2)[0:min(len(y_deriv2), 3)]
                    if np.all(y_deriv1_smooth[indexes_elbow] > 0):
                        # Rare special case with all elbows in increasing portion of curve.
                        # In that case, we want to select the hyperparameter value associated to the highest y.
                        indexes_selected = indexes_elbow[y_smooth[indexes_elbow] == np.amax(y_smooth[indexes_elbow])]
                    else:
                        # Otherwise the elbow associated to the lowest smoothed first order derivative is selected.
                        indexes_selected = indexes_elbow[
                            y_deriv1_smooth[indexes_elbow] == np.amin(y_deriv1_smooth[indexes_elbow])
                        ]
                else:
                    # finding local maximums (because even minimization is turned into maximization)
                    is_max = get_local_maximum_indicator(y_deriv1=y_deriv1_smooth)
                    indexes_max = np.arange(len(y))[is_max]
                    if len(indexes_max) == 0:
                        # if no local optimum is found, the procedure is reconducted without smoothing
                        y_raw_deriv1 = get_derivative(y=y, x=x)
                        is_max = get_local_maximum_indicator(y_deriv1=y_raw_deriv1)
                        indexes_max = np.arange(len(y))[is_max]
                        if len(indexes_max) >= 1:
                            # if more than one local optimum is found, the one with the largest raw y is selected
                            indexes_selected = indexes_max[y[indexes_max] == np.amax(y[indexes_max])]
                        else:
                            # if still no local optimum is found, the point with the largest smoothed y is selected
                            indexes_selected = np.arange(len(y))[y_smooth >= np.amax(y_smooth)]
                    elif len(indexes_max) == 1:
                        # if a single local optimum is found, there is nothing more to do
                        indexes_selected = indexes_max
                    else:
                        # if more than one local optimum is found, the one with the largest smoothed y is selected
                        indexes_selected = indexes_max[y_smooth[indexes_max] == np.amax(y_smooth[indexes_max])]
                # in case (very improbable) indexes_selected contains more than 1 value
                index_selected = indexes_selected[-1]
                if best_y is None or y_smooth[index_selected] > best_y:
                    best_y = y_smooth[index_selected]
                    selected_node_ids = np.array([node_ids_subset[index_selected]])
        else:
            selected_node_ids = node_ids
    
    # For the specific case of a single node selected (last auto-tuning stage)
    # noinspection bad-argument-type
    if selection_cutoff == 1 or len(selected_node_ids) == 1:
        # We have to make sure to select only one final combination, so if a tie in the lead occurs
        # when selection_cutoff == 1, a node is randomly selected among the selected ones.
        index_select = np.random.choice(len(selected_node_ids), 1).item()
        selected_node_ids = selected_node_ids[index_select]  # str, not list(str)
        # Clusters and relations for selected node moved to active_stream main fields
        active_stream["clusters"] = active_stream["autoTuningClusterings"][selected_node_ids]["clusters"]
        active_stream["relations"] = active_stream["autoTuningClusterings"][selected_node_ids]["relations"]
        # we want the returned selected_node_ids to be a list
        selected_node_ids = [selected_node_ids]
    else:
        selected_node_ids = selected_node_ids.tolist()
    
    # Trace of results saved in streamInfo
    active_stream["streamInfo"]["autoTuningOptimResults"]["selectedNodeIds"].append(selected_node_ids)
    # Removing non selected nodes from hyperparam_grid_nodes
    for node_id in list(hyperparam_grid_nodes.keys()):
        if node_id not in selected_node_ids:
            del hyperparam_grid_nodes[node_id]

    return selected_node_ids


def get_rolling_mean_smooth(y, window=3):
    """
    Function to get a smoothed version of a series of numbers, the smoothing technic employed is the rolling mean

    :param y: 1D numpy array with the series of numbers to smooth.
    :type y: ndarray[float]
    :param window: int in [1, 5], default 3, number of data points at each side of the estimation point to include in
        the window for the rolling mean (at borders, the window width is truncated on the side touching the border).
    :type window: int

    :return: 1D numpy array with the smoothed series (it has the same length as y)
    :rtype: ndarray[float]
    """
    y_smooth = np.empty(shape=len(y), dtype=float)
    for i in range(len(y)):
        y_smooth[i] = np.mean(y[max(0, i - window):min(len(y), i + window + 1)])
    return y_smooth


def get_derivative(y, x):
    """
    Function to get an estimate of the empirical first order derivative of a curve in 2D

    :param y: 1D numpy array with the y-coordinates of the points forming the curve to be derived (same length than x).
    :type y: ndarray[float]
    :param x: 1D numpy array with the x-coordinates of the points forming the curve to be derived (same length than y).
    :type x: ndarray[float]

    :return: 1D numpy array with the estimated first order derivative of the curve (same length than y and x)
    :rtype: ndarray[float]
    """
    y_deriv1 = np.empty(shape=len(y), dtype=float)
    for i in range(len(y)):
        y_deriv1[i] = (y[min(len(y) - 1, i + 1)] - y[max(0, i - 1)]) / (x[min(len(y) - 1, i + 1)] - x[max(0, i - 1)])
    return y_deriv1


def get_local_maximum_indicator(y_deriv1):
    """
    Function to get an indicator of local maximums from the first order derivative of a series of numbers. A local
    maximum is defined as a point where the sign of the first order derivative change from non-negative (0 or positive)
    to negative.

    :param y_deriv1: 1D numpy array with the first order derivative values.
    :type y_deriv1: ndarray[float]

    :return: 1D numpy array with True for point detected as local maximums, False for other points
    :rtype: ndarray[bool]
    """
    is_max = np.repeat(False, len(y_deriv1))
    for i in range(len(y_deriv1) - 1):
        if y_deriv1[i] >= 0:  # non-negative slope at the point of interest
            if y_deriv1[i + 1] < 0:  # but negative slope at the following point
                is_max[i] = True
    return is_max
