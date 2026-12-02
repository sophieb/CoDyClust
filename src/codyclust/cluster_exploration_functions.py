
import numpy as np

from collections import Counter
from utils import Utils


#################################################################


def get_sample_text(cluster):
    """
    Function to get sample text from a post for a cluster

    :param cluster: one cluster dictionary, with one (key, value) pair per feature:
                    key = feature name, value = feature values for the cluster
    :type cluster: dict

    :return: the sample text from a post for the cluster
    :rtype: str
    """

    # Identifying the biggest group in the cluster
    biggest_groups = []
    biggest_count = 0
    for group_id in cluster["groups"].keys():
        if cluster["groups"][group_id]["postCountInGroup"] > biggest_count:
            biggest_groups = [group_id]
            biggest_count = cluster["groups"][group_id]["postCountInGroup"]
        elif cluster["groups"][group_id]["postCountInGroup"] == biggest_count:
            biggest_groups.append(group_id)
    # If more than one group with the biggest count, identifying the oldest group among the biggest groups
    if len(biggest_groups) > 1:
        # Initialisation with the first group_id in biggest_groups
        chosen_group_id = biggest_groups[0]
        min_date_time = min(cluster["groups"][biggest_groups[0]]["normalizedDateTimes"].values())
        for group_id in biggest_groups[1:]:
            min_date_time_this_group = min(cluster["groups"][group_id]["normalizedDateTimes"].values())
            if min_date_time_this_group < min_date_time:
                # the sign < implies that in case of a ties for the oldest biggest group,
                # the first in the list biggest_groups is chosen
                chosen_group_id = group_id
                min_date_time = min_date_time_this_group

    else:
        chosen_group_id = biggest_groups[0]

    return cluster["groups"][chosen_group_id]["text"]


def get_fields_related_to_date_time(cluster):
    """
    Function to get fields related to date time

    :param cluster: one cluster dictionary, with one (key, value) pair per feature:
                    key = feature name, value = feature values for the cluster
    :type cluster: dict

    :return: dictionary with values of "startDateTime", "endDateTime" and "mostActiveDateTime"
             for the cluster
    :rtype: dict[str, str]
    """

    sorted_normalized_datetimes = cluster["sortedNormalizedDateTimes"]

    # most active date time in nice format
    hist = np.histogram(sorted_normalized_datetimes, bins=20)  # is 20 a good value?
    argmax_bin = np.argmax(hist[0])  # oldest bin in case of a tie, that's good
    # finding the oldest observed normalized_date_time in the bin
    oldest_in_argmax_bin = min([dt for dt in sorted_normalized_datetimes if dt >= hist[1][argmax_bin]])
    # no need of "and dt < hist[1][argmax_bin + 1]" because we take the minimum,
    # and we want to make sure the list is not empty
    most_active_date_time = oldest_in_argmax_bin

    # start and end date time
    start_date_time = sorted_normalized_datetimes[0]
    end_date_time = sorted_normalized_datetimes[-1]

    return {"startDateTime": start_date_time, "endDateTime": end_date_time, "mostActiveDateTime": most_active_date_time}


def get_authors(cluster):
    """
    Function to get field authorNames

    :param cluster: one cluster dictionary, with one (key, value) pair per feature:
                    key = feature name, value = feature values for the cluster
    :type cluster: dict

    :return: list of the names of all authors that contributed at least one post in the cluster,
             authors are described by a dictionary with fields "author" and "count"
    :rtype: list[dict]
    """
    authors = Utils.combine_dict_field_per_group_in_flatten_list(cluster, field_name="authorNames")

    return Utils.convert_counter_to_list_of_dict(counter=Counter(authors), field_name="author")


def get_simple_count_field(cluster, name_in_group, name_in_aggregated_field):
    """
    Function to aggregate a field with one value per group or a list of values per group

    :param cluster: one cluster dictionary, with one (key, value) pair per feature:
                    key = feature name, value = feature values for the cluster
    :type cluster: dict
    :param name_in_group: name of the field to aggregate in a group dictionary
    :type name_in_group: str
    :param name_in_aggregated_field: name to give to the field in aggregated data per cluster
    :type name_in_aggregated_field: str

    :return: list for all unique value in the field name_in_group encountered in the cluster,
             values are described by a dictionary with fields name_in_aggregated_field and "count"
    :rtype: list[dict]
    """
    list_per_post = []
    for group_in_cluster in cluster["groups"].values():
        values = group_in_cluster[name_in_group]
        if not isinstance(values, list):
            values = [values]
        list_per_post.extend(values * group_in_cluster["postCountInGroup"])

    return Utils.convert_counter_to_list_of_dict(counter=Counter(list_per_post), field_name=name_in_aggregated_field)


def get_languages(cluster):
    """
    Function to get field languages

    :param cluster: one cluster dictionary, with one (key, value) pair per feature:
                    key = feature name, value = feature values for the cluster
    :type cluster: dict

    :return: list of all languages encountered in the cluster,
             languages are described by a dictionary with fields "language" and "count"
    :rtype: list[dict]
    """
    return get_simple_count_field(cluster, name_in_group="language", name_in_aggregated_field="language")


def get_texts(cluster):
    """
    Function to get field texts

    :param cluster: one cluster dictionary, with one (key, value) pair per feature:
                    key = feature name, value = feature values for the cluster
    :type cluster: dict

    :return: list of texts from all groups in the cluster,
             texts are described by a dictionary with fields "text" and "count"
    :rtype: list[dict]
    """
    return get_simple_count_field(cluster, name_in_group="text", name_in_aggregated_field="text")


def get_hashtags(cluster):
    """
    Function to get field hashtags

    :param cluster: one cluster dictionary, with one (key, value) pair per feature:
                    key = feature name, value = feature values for the cluster
    :type cluster: dict

    :return: list of all hashtags encountered in the cluster's posts,
             hashtags are described by a dictionary with fields "hashtag" and "count"
    :rtype: list[dict]
    """
    return get_simple_count_field(cluster, name_in_group="hashtags", name_in_aggregated_field="hashtag")


def get_mentioned_authors(cluster):
    """
    Function to get field mentionedAuthors

    :param cluster: one cluster dictionary, with one (key, value) pair per feature:
                    key = feature name, value = feature values for the cluster
    :type cluster: dict

    :return: list of all authors mentioned in the cluster's posts,
             mentioned authors are described by a dictionary with fields "mentionedAuthor" and "count"
    :rtype: list[dict]

    """
    return get_simple_count_field(cluster, name_in_group="mentionedAuthors", name_in_aggregated_field="mentionedAuthor")


def get_urls(cluster):
    """
    Function to get field urls

    :param cluster: one cluster dictionary, with one (key, value) pair per feature:
                    key = feature name, value = feature values for the cluster
    :type cluster: dict

    :return: list of all urls included in the cluster's posts,
             urls are described by a dictionary with fields "url" and "count"
    :rtype: list[dict]
    """
    return get_simple_count_field(cluster, name_in_group="expandedUrls", name_in_aggregated_field="url")


def get_text_terms(cluster):
    """
    Function to get field textTerms

    :param cluster: one cluster dictionary, with one (key, value) pair per feature:
                    key = feature name, value = feature values for the cluster
    :type cluster: dict

    :return: unique terms encountered in the cluster's texts
    :rtype: list[str]
    """
    text_terms = []
    for term, frequency in cluster["textDFInCluster"].items():
        if frequency > 0:
            text_terms.append(term)

    return text_terms
