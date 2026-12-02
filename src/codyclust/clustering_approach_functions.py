# Functions to implement the clustering approach

import logging
import numpy as np
from collections import OrderedDict
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import squareform
from sklearn.cluster import DBSCAN
from scipy.stats import rankdata
from warnings import warn

from utils import Utils
import initialization_functions as itf
import text_preprocess_functions as tpf
import comparison_functions as cpf
import arrival_model_functions as amf

logger = logging.getLogger()

#################################################################


# Lower level functions needed by more than one upper level function
# (other lower level functions are defined inside upper level functions)

def add_new_terms_to_aggregated_dict(term_freq_in_text_dict, aggregated_dict, tf_field, df_field, post_count):
    for new_term, freq in term_freq_in_text_dict.items():
        if "textTermIndexes" in aggregated_dict and new_term not in aggregated_dict["textTermIndexes"]:
            aggregated_dict["textTermIndexes"][new_term] = len(aggregated_dict["textTermIndexes"])
        aggregated_dict[tf_field][new_term] = aggregated_dict[tf_field].get(new_term, 0) + freq * post_count
        aggregated_dict[df_field][new_term] = aggregated_dict[df_field].get(new_term, 0) + post_count


def update_aggregated_text_fields_for_modified_group(groups_dict, group_id, group_info, aggregated_dict, is_cluster):
    is_initiating = groups_dict[group_id]["isInitiating"]
    was_initiating = not is_initiating if group_info["wasInitiatingStatusModified"] else is_initiating
    current_tf_field = "textTFInitiating" if is_initiating else "textTFConstrained"
    previous_tf_field = "textTFInitiating" if was_initiating else "textTFConstrained"
    df_field = "textDF"
    if is_cluster:
        current_tf_field += "InCluster"
        previous_tf_field += "InCluster"
        df_field += "InCluster"
    added_post_count = len(group_info["newPostIds"])
    previous_post_count = groups_dict[group_id]["postCountInGroup"] - added_post_count
    # If terms changed, correcting previous counts
    if "removedTermFreqInText" in group_info:
        # Removing counts for removed terms
        for term, frequency in group_info["removedTermFreqInText"].items():
            aggregated_dict[previous_tf_field][term] -= frequency * previous_post_count
            aggregated_dict[df_field][term] -= previous_post_count
            # Deleting term with a count of 0 if aggregated_dict is in a cluster
            # (done after inactivity detection if aggregated_dict is in stream info to update term indexes accordingly)
            if is_cluster:
                if aggregated_dict[previous_tf_field][term] == 0:
                    del aggregated_dict[previous_tf_field][term]
                if aggregated_dict[df_field][term] == 0:
                    del aggregated_dict[df_field][term]
    if "addedTermFreqInText" in group_info:
        # Adding counts for added terms
        add_new_terms_to_aggregated_dict(
            term_freq_in_text_dict=group_info["addedTermFreqInText"],
            aggregated_dict=aggregated_dict,
            tf_field=previous_tf_field,
            df_field=df_field,
            post_count=previous_post_count
        )
    # If initiating status changed, moving counts
    if group_info["wasInitiatingStatusModified"]:
        for term, frequency in groups_dict[group_id]["termFreqInText"].items():
            aggregated_dict[previous_tf_field][term] -= frequency * previous_post_count
            aggregated_dict[current_tf_field][term] = \
                aggregated_dict[current_tf_field].get(term, 0) + frequency * previous_post_count
            # Deleting term with a count of 0 if the aggregated_dict is in a cluster
            # (done after inactivity detection if the aggregated_dict is in the stream info)
            if is_cluster:
                if aggregated_dict[previous_tf_field][term] == 0:
                    del aggregated_dict[previous_tf_field][term]
    # Adding count for new posts
    add_new_terms_to_aggregated_dict(
        term_freq_in_text_dict=groups_dict[group_id]["termFreqInText"],
        aggregated_dict=aggregated_dict,
        tf_field=current_tf_field,
        df_field=df_field,
        post_count=added_post_count,
    )


#################################################################

# Upper level function

def integrate_new_posts_to_groups(current_segment, active_stream):
    """
    Function to add posts in current_segment belonging to groups in active_stream to those groups and
    to add new groups to active_stream with posts in the current_segment belonging to never seen groups

    Updates current_segment and active_stream, returns nothing

    :param current_segment:  dict with list of posts, formatted as a JSON file exported from Twitter standard v1.1 API,
                             and dict with processing information
    :type current_segment: dict
    :param active_stream: active clusters data
    :type active_stream: dict
    """

    # Obtaining normalizedDateTime for posts in current_segment
    for post in current_segment["posts"]:
        post["normalizedDateTime"] = Utils.convert_created_at_to_timestamp(Utils.read_dict_safely(post, "created_at"))
    # Sorting posts in current_segment by normalizedDateTime
    current_segment["posts"].sort(key=lambda x: x["normalizedDateTime"])
    # Ensures that, within groups, the oldest post is processed first. If it happens to be the original one,
    # field updates are avoided for other posts in current_segment belonging to the same groups.

    # ****************************************************************************************************************
    # Begin loop on ordered posts in current_segment

    modified_groups_to_compute_indicators = {}
    for post in current_segment["posts"]:

        # Reading some fields that are needed for sure
        post_id = Utils.read_dict_safely_into_str(post, "id")
        repost_original_id = Utils.read_dict_safely_into_str(post, "retweeted_status", "id")
        original_text = Utils.read_dict_safely(post, "retweeted_status", "text")
        group_text = Utils.read_dict_safely(post, "text") if original_text is None else original_text
        hashtags = Utils.read_dict_safely(post, "entities", "hashtags")  # possibly an empty list
        user_mentions = Utils.read_dict_safely(post, "entities", "user_mentions")
        urls = Utils.read_dict_safely(post, "entities", "urls")
        in_reply_to_status_id = Utils.read_dict_safely_into_str(post, "in_reply_to_status_id")
        quoted_status_id = Utils.read_dict_safely_into_str(post, "quoted_status_id")

        # Initialization of variables
        is_original = len(repost_original_id) == 0
        first_post_id = post_id if is_original else repost_original_id
        group_id = "group|" + str(active_stream["streamInfo"]["normalizedDateTimeLastSegment"]) + "|" + first_post_id
        # Indicator to evaluate if the features "textSubstrings", "termFreqInText",
        # "referredPostIds" and "isInitiating" will have to be updated (which occurs outside the loop on posts)
        to_compute_indicators = {
            "textSubstrings": False,
            "termFreqInText": False,
            "referredPostIds": False,
            "isInitiating": False,
        }

        # Initializing group if not already present
        group = active_stream["groups"].setdefault(group_id, itf.initialize_group(group_id))

        # Updating group's features (except some features updated outside loop on posts)
        group["postCountInGroup"] += 1
        group["postSpecifics"][post_id] = {
            "postId": post_id,
            "normalizedDateTime": Utils.read_dict_safely(post, "normalizedDateTime"),
            "postCoordinates": Utils.read_dict_safely(post, "coordinates"),
            "authorId": str(Utils.read_dict_safely(post, "user", "id")),
            "authorName": Utils.read_dict_safely(post, "user", "name"),
            "authorLocation": Utils.read_dict_safely(post, "user", "location"),
        }
        if is_original or group["postCountInGroup"] == 1:
            # If this post is original, or if it is the first encountered in this group,
            # all other features of the group are extracted from it
            group["isOriginalInGroup"] = is_original
            group["text"] = group_text.lstrip()
            group["isTextFromOriginal"] = is_original if original_text is None else True
            to_compute_indicators["textSubstrings"] = True
            to_compute_indicators["termFreqInText"] = True
            group["language"] = Utils.read_dict_safely(post, "lang")
            if hashtags is not None and len(hashtags) != 0:
                group["hashtags"] = hashtags
            if user_mentions is not None and len(user_mentions) != 0:
                group["mentionedAuthors"] = user_mentions
            if urls is not None and len(urls) != 0:
                group["expandedUrls"] = urls # TODO apply function to expand URL here
                to_compute_indicators["referredPostIds"] = True
            group["inReplyToStatusId"] = in_reply_to_status_id
            group["quotedStatusId"] = quoted_status_id
            to_compute_indicators["isInitiating"] = True
        else:
            # Otherwise features are extracted only if the new post brings new information (should happen
            # only if subsequent segments unexpectedly contain older posts or if fields were unexpectedly missing)
            if is_original:
                group["isOriginalInGroup"] = True
            if not group["isTextFromOriginal"] and (is_original or original_text is not None):
                group["text"] = group_text.lstrip()
                group["isTextFromOriginal"] = True
                to_compute_indicators["textSubstrings"] = True
                to_compute_indicators["termFreqInText"] = True
            if hashtags is not None and len(group["hashtags"]) < len(hashtags):
                group["hashtags"] = hashtags
            if user_mentions is not None and len(group["mentionedAuthors"]) < len(user_mentions):
                group["mentionedAuthors"] = user_mentions
            if urls is not None and len(group["expandedUrls"]) < len(urls):
                group["expandedUrls"] = urls # TODO apply function to expand URL here
                to_compute_indicators["referredPostIds"] = True
                to_compute_indicators["isInitiating"] = True
            if len(group["inReplyToStatusId"]) == 0 and len(in_reply_to_status_id) > 0:
                group["inReplyToStatusId"] = in_reply_to_status_id
                to_compute_indicators["isInitiating"] = True
            if len(group["quotedStatusId"]) == 0 and len(quoted_status_id) > 0:
                group["quotedStatusId"] = quoted_status_id
                to_compute_indicators["isInitiating"] = True

        # Updating field "postCount" in streamInfo
        active_stream["streamInfo"]["postCount"] += 1

        # Keeping track of the processing done
        if group_id in active_stream["relations"][:, 0]:
            # Initialization for groups not encountered for the first time in this segment
            if group_id not in current_segment["processingInfo"]["modifiedGroups"]:
                current_segment["processingInfo"]["modifiedGroups"][group_id] = {
                    "newPostIds": [],
                    "wasInitiatingStatusModified": False,
                }
                modified_groups_to_compute_indicators[group_id] = {}
            # Info kept
            current_segment["processingInfo"]["modifiedGroups"][group_id]["newPostIds"].append(post_id)
            for field_name, indicator in to_compute_indicators.items():
                modified_groups_to_compute_indicators[group_id][field_name] = \
                    modified_groups_to_compute_indicators[group_id].get(field_name, False) or indicator
        else:
            if group_id not in current_segment["processingInfo"]["newGroupIds"]:
                current_segment["processingInfo"]["newGroupIds"].append(group_id)
 
    # End loop on posts
    # ****************************************************************************************************************

    # ****************************************************************************************************************
    # Begin loop on new and modified groups

    # Looping on new and modified groups to replace or add fields derived from other fields to them
    # (not done when looping on post to avoid computing these fields unnecessarily more than once)
    # and to add processing info in current_segment for modified groups
    new_group_ids = current_segment["processingInfo"]["newGroupIds"]
    id_group_needing_computation = new_group_ids + list(current_segment["processingInfo"]["modifiedGroups"].keys())
    for group_id in id_group_needing_computation:
        
        group = active_stream["groups"][group_id]

        # Getting representative text substrings if required
        if group_id in new_group_ids or modified_groups_to_compute_indicators[group_id]["textSubstrings"]:
            text_substrings = tpf.get_representative_substrings(tpf.get_substrings(group["text"]))
            if text_substrings != group["textSubstrings"]:  # nothing to do if the field did not change
                # Updating field in group
                group["textSubstrings"] = text_substrings

        # Getting text term frequencies if required
        if group_id in new_group_ids or modified_groups_to_compute_indicators[group_id]["termFreqInText"]:
            # text term frequencies in original or first arrived post
            substrings_for_terms = tpf.get_substrings(group["text"])
            terms_language = group["language"].lower()
            terms = tpf.get_terms(substrings=substrings_for_terms, language=terms_language)
            term_freq_in_text = {}
            for term in terms:
                term_freq_in_text[term] = term_freq_in_text.get(term, 0) + 1
            if term_freq_in_text != group["termFreqInText"]:
                # Keeping processing info for future steps if termFreqInText changed for a modified group
                if group_id in modified_groups_to_compute_indicators.keys():
                    modified_group = current_segment["processingInfo"]["modifiedGroups"][group_id]
                    inter = set(group["termFreqInText"].keys()).intersection(set(term_freq_in_text.keys()))
                    added = set(term_freq_in_text.keys()) - set(group["termFreqInText"].keys())
                    removed = set(group["termFreqInText"].keys()) - set(term_freq_in_text.keys())
                    for term in inter:
                        freq_difference = group["termFreqInText"][term] - term_freq_in_text[term]
                        if freq_difference < 0:
                            modified_group.setdefault("addedTermFreqInText", {})[term] = -1 * freq_difference
                        elif freq_difference > 0:
                            modified_group.setdefault("removedTermFreqInText", {})[term] = freq_difference
                    for term in added:
                        modified_group.setdefault("addedTermFreqInText", {})[term] = term_freq_in_text[term]
                    for term in removed:
                        modified_group.setdefault("removedTermFreqInText", {})[term] = group["termFreqInText"][term]
                # Updating field in group
                group["termFreqInText"] = term_freq_in_text
                
        # Getting referred post ids if required
        if group_id in new_group_ids or modified_groups_to_compute_indicators[group_id]["referredPostIds"]:
            referred_post_ids = []
            for url in group["expandedUrls"]:
                url_parts = url.split("/")
                if len(url_parts) == 6 and url_parts[2] in ("x.com", "twitter.com") and url_parts[4] == "status":
                    if url_parts[5].isdigit():
                        referred_post_ids.append(str(url_parts[5]))
                    elif url_parts[5].split("?s=")[0].isdigit():
                        referred_post_ids.append(str(url_parts[5].split("?s=")[0]))
            group["referredPostIds"] = list(set(referred_post_ids))  # to remove duplicates, if any
        
        # Getting the list of related post ids (always required in this loop)
        related_post_ids = [] # will contain str
        # Including in the list ids of posts in the group
        for post_id in group["postSpecifics"].keys():
            related_post_ids.append(post_id)
        # Adding the id of the original post, if not in the group
        if group["isOriginalInGroup"] is False:
            related_post_ids.append(repost_original_id)
        # Adding the id of the post replied to, if the group's original post is a reply
        if len(group["inReplyToStatusId"]) > 0:
            related_post_ids.append(group["inReplyToStatusId"])
        # Adding the id of the quoted post, if the group's original post is a quote post
        if len(group["quotedStatusId"]) > 0:
            related_post_ids.append(group["quotedStatusId"])
        # Adding ids of referred posts
        for referred_post_id in group["referredPostIds"]:
            related_post_ids.append(referred_post_id)
        # Keeping processing info for future steps
        if group_id in modified_groups_to_compute_indicators.keys():
            modified_group = current_segment["processingInfo"]["modifiedGroups"][group_id]
            added = set(related_post_ids) - set(group["relatedPostIds"])
            removed = set(group["relatedPostIds"]) - set(related_post_ids)
            for related_post_id in added:
                modified_group.setdefault("addedRelatedPostIds", []).append(related_post_id)
            for related_post_id in removed:
                modified_group.setdefault("removedRelatedPostIds", []).append(related_post_id)
        # Updating field in group
        group["relatedPostIds"] = list(set(related_post_ids))  # to remove duplicates, if any (should not happen)

        # Getting the initiating status if required
        if group_id in new_group_ids or modified_groups_to_compute_indicators[group_id]["isInitiating"]:
            is_a_reply = True if len(group["inReplyToStatusId"]) > 0 else False
            is_a_quote = True if len(group["quotedStatusId"]) > 0 else False
            is_an_informal_quote = True if len(group["referredPostIds"]) > 0 else False
            is_initiating = False if (is_a_reply or is_a_quote or is_an_informal_quote) else True
            if is_initiating != group["isInitiating"]:  # nothing to do if the field did not change
                # Updating field in group
                group["isInitiating"] = is_initiating
                # Keeping processing info for future steps if isInitiating changed for a modified group
                if group_id in modified_groups_to_compute_indicators.keys():
                    current_segment["processingInfo"]["modifiedGroups"][group_id]["wasInitiatingStatusModified"] = True

    # End loop on groups
    # ****************************************************************************************************************

    # ****************************************************************************************************************
    # Begin update of term related fields (name starting with "text") in streamInfo with posts from current_segment
    
    # Stream info update for new posts added to old groups
    for group_id, group_info in current_segment["processingInfo"]["modifiedGroups"].items():
        update_aggregated_text_fields_for_modified_group(
            groups_dict=active_stream["groups"],
            group_id=group_id,
            group_info=group_info,
            aggregated_dict=active_stream["streamInfo"],
            is_cluster=False
        )

    # Stream info update for new groups
    # (We want term related info to account for every post in the active stream, even those not clustered yet.)
    for group_id in current_segment["processingInfo"]["newGroupIds"]:
        group_dict = active_stream["groups"][group_id]
        add_new_terms_to_aggregated_dict(
            term_freq_in_text_dict=group_dict["termFreqInText"],
            aggregated_dict=active_stream["streamInfo"],
            tf_field="textTFInitiating" if group_dict["isInitiating"] else "textTFConstrained",
            df_field="textDF",
            post_count=group_dict["postCountInGroup"]
        )

    # End update of term related fields in streamInfo
    # ****************************************************************************************************************

def apply_constraints_to_new_groups(active_stream, processing_info, detect_informal_reposts, history):
    """
    Function to update bundles formed by must-link constrains (related posts through replying, quoting or referring
    and informal reposts) with posts from current_segment

    Updates active_stream (bundles and some fields in streamInfo) and processing_info, returns nothing

    :param active_stream: active clusters data
    :type active_stream: dict
    :param processing_info: information about processing done during previous step
    :type processing_info: dict
    :param detect_informal_reposts: True if informal reposts detection has to be performed, False otherwise
    :type detect_informal_reposts: bool
    :param history: indicator for adding clustering history to clusters, default is not to add it
    :type history: bool
    """

    # ****************************************************************************************************************
    # Begin definition of functions for tasks needed more than once in the code below

    # Function to add a single new group to a bundle
    def add_group_to_bundle(group_dict, bundle_dict, relations):
        # Updating field "groupCountInBundle"
        bundle_dict["groupCountInBundle"] += 1
        # Updating field "groupIdsInBundle"
        bundle_dict["groupIdsInBundle"].append(group_dict["groupId"])
        # Updating field "relatedPostFreqInBundle" in bundle
        for post_id in group_dict["relatedPostIds"]:
            bundle_dict["relatedPostFreqInBundle"][post_id] = \
                bundle_dict["relatedPostFreqInBundle"].get(post_id, 0) + 1
        # Updating relations
        updated_relations = np.vstack((
            relations,
            np.array([[group_dict["groupId"], bundle_dict["bundleId"], "*"*45]])  # cluster id still unknown
        ))
        return updated_relations
    
    # Function to update field "clusteringJustification" in a bundle for groups added
    def update_clustering_justification(added_unit_ids, unit_type, bundle_dict, constraint, segment_id):
        justification = ""
        if unit_type == "group":
            justification = "group"
            if len(added_unit_ids) > 1:
                justification += "s"
            justification += " "
        justification += ", ".join(added_unit_ids)
        if len(added_unit_ids) > 1:
            justification += " were"
        else:
            justification += " was"
        if unit_type == "group":
            justification += " added to "
        else:
            justification += " merged into "
        justification += bundle_dict["bundleId"] + " due to a constraint for " + constraint
        bundle_dict["clusteringJustification"].setdefault(segment_id, []).append(justification)
        
    # Function to merge a single bundle into another bundle
    def merge_bundle_into_another_one(updated_bundle_dict, merged_bundle_dict, relations):
        # Updating field "groupCountInBundle" in updated bundle
        updated_bundle_dict["groupCountInBundle"] += merged_bundle_dict["groupCountInBundle"]
        # Updating field "groupIdsInBundle" in updated bundle
        updated_bundle_dict["groupIdsInBundle"].extend(merged_bundle_dict["groupIdsInBundle"])
        # Updating field "relatedPostFreqInBundle" in updated bundle
        for post_id, count in merged_bundle_dict["relatedPostFreqInBundle"].items():
            updated_bundle_dict["relatedPostFreqInBundle"][post_id] = \
                updated_bundle_dict["relatedPostFreqInBundle"].get(post_id, 0) + count
        # Updating field "clusteringJustification" in updated bundle
        for segment_id, justifications in merged_bundle_dict["clusteringJustification"].items():
            updated_bundle_dict["clusteringJustification"].setdefault(segment_id, []).extend(justifications)
        # Updating relations
        relations[
            relations[:, 1] == merged_bundle_dict["bundleId"], 1
        ] = updated_bundle_dict["bundleId"]
        
    # Function to update processing info after merging an old bundle
    def update_processing_info_for_old_bundle_merged(id_of_updated_bundle, id_of_merged_bundle,
                                                     processing_info_modified_bundles):
        processing_info_modified_bundles.setdefault(id_of_updated_bundle, {}).setdefault(
            "mergedBundleIds", []).append(id_of_merged_bundle)
        if id_of_merged_bundle in processing_info_modified_bundles:
            for key, value in processing_info_modified_bundles[id_of_merged_bundle].items():
                processing_info_modified_bundles[id_of_updated_bundle].setdefault(key, []).extend(value)
            del processing_info_modified_bundles[id_of_merged_bundle]
        
    # End functions definition
    # ****************************************************************************************************************

    # Variable Initialization
    segment_date_time = active_stream["streamInfo"]["dateTimeLastSegment"]
    
    # ****************************************************************************************************************
    # Begin preliminary updates of field "relatedPostFreqInBundle" in bundles and fields "relatedPostIndexes"
    # and "relatedPostFreq" in streamInfo for processing done during previous step
    
    logger.info("  Preliminary updating bundles for previous step processing")
    
    # Looping on modified groups
    for group_id, group_info in processing_info["modifiedGroups"].items():
        merged_bundle_id = Utils.get_bundle_id_for_group_id(group_id, active_stream["relations"])
        bundle = active_stream["bundles"][merged_bundle_id]
        # Fields "relatedPostFreqInBundle" in bundle + "relatedPostFreq" and "relatedPostIndexes" in streamInfo
        if "addedRelatedPostIds" in group_info.keys():
            for added_post_id in group_info["addedRelatedPostIds"]:
                # Adding one count per group
                bundle["relatedPostFreqInBundle"][added_post_id] = \
                    bundle["relatedPostFreqInBundle"].get(added_post_id, 0) + 1
                if added_post_id not in active_stream["streamInfo"]["relatedPostIndexes"]:
                    active_stream["streamInfo"]["relatedPostIndexes"][added_post_id] = \
                        len(active_stream["streamInfo"]["relatedPostIndexes"])
                active_stream["streamInfo"]["relatedPostFreq"][added_post_id] = \
                    active_stream["streamInfo"]["relatedPostFreq"].get(added_post_id, 0) + 1
        if "removedRelatedPostIds" in group_info.keys():
            for removed_post_id in group_info["removedRelatedPostIds"]:
                # Removing one count per group
                bundle["relatedPostFreqInBundle"][removed_post_id] -= 1
                active_stream["streamInfo"]["relatedPostFreq"][removed_post_id] -= 1
                # Deleting post_id with a count of 0
                if bundle["relatedPostFreqInBundle"][removed_post_id] == 0:
                    del bundle["relatedPostFreqInBundle"][removed_post_id]
                # done after inactivity detection for field "relatedPostFreq" in streamInfo

    # Looping on new groups
    for group_id in processing_info["newGroupIds"]:
        # Updating fields "relatedPostIndexes" and "relatedPostFreq" in streamInfo
        for related_post_id in active_stream["groups"][group_id]["relatedPostIds"]:
            if related_post_id not in active_stream["streamInfo"]["relatedPostIndexes"]:
                active_stream["streamInfo"]["relatedPostIndexes"][related_post_id] = \
                    len(active_stream["streamInfo"]["relatedPostIndexes"])
            active_stream["streamInfo"]["relatedPostFreq"][related_post_id] = \
                active_stream["streamInfo"]["relatedPostFreq"].get(related_post_id, 0) + 1

    # End preliminary updates
    # ****************************************************************************************************************
    
    # *************************************************************************************************************
    # Begin dealing with the constraint for related posts

    logger.info("  Dealing with the constraint for related posts")

    # Computing related post match matrix
    # Starting unit ids: new groups and old bundles
    unit_ids = processing_info["newGroupIds"] + list(active_stream["bundles"].keys())
    match_matrix = cpf.get_related_posts_match_matrix(active_stream, unit_ids)

    # Getting updated bundle partition
    # This gives a list whose elements are other lists, containing unit ids.
    # Units in the same sub-list will be put in the same bundle.
    updated_bundle_partition = cpf.identify_units_to_merge_from_match_matrix(unit_ids, match_matrix)

    # Updating bundles
    for one_bundle_composition in updated_bundle_partition:
        # Splitting unit ids composing updated bundle into:
        new_group_ids = []  # new groups and
        old_bundle_ids = []  # old bundles
        for unit_id in one_bundle_composition:
            if unit_id[:7] == "bundle|":
                old_bundle_ids.append(unit_id)
            else:
                new_group_ids.append(unit_id)
        # Dealing with different cases
        if not (len(old_bundle_ids) == 1 and len(new_group_ids) == 0):
            # there is nothing to do if updated bundle = a single old bundle (it stays unchanged)
            if len(old_bundle_ids) == 0:
                # CREATING NEW BUNDLE
                added_group_ids = sorted(new_group_ids)
                # if the updated bundle contains only new groups, a new bundle is created
                bundle = itf.initialize_bundle(
                    group_ids=added_group_ids,
                    segment_normalized_date_time=active_stream["streamInfo"]["normalizedDateTimeLastSegment"]
                )
                # Adding groups identified in new_group_ids to the bundle
                for group_id in added_group_ids:
                    active_stream["relations"] = add_group_to_bundle(
                        group_dict=active_stream["groups"][group_id],
                        bundle_dict=bundle,
                        relations=active_stream["relations"],
                    )
                # Keeping track of the processing done
                processing_info["newBundles"].setdefault(bundle["bundleId"], []).extend(added_group_ids)
                # Updating field "clusteringJustification" in bundle
                if history:
                    new_group_ids_except_first = added_group_ids[1:]
                    if len(new_group_ids_except_first) > 0:
                        update_clustering_justification(
                            added_unit_ids=new_group_ids_except_first,
                            unit_type="group",
                            bundle_dict=bundle,
                            constraint="related posts",
                            segment_id=segment_date_time
                        )
                # Adding new bundle to active stream
                active_stream["bundles"][bundle["bundleId"]] = bundle
            else:
                if len(old_bundle_ids) > 1:
                    # MERGING BUNDLES
                    # if the updated bundle contains more than one old bundle, they must be merged
                    updated_bundle_id = min(old_bundle_ids)  # updated bundle id = id old bundle with the oldest post
                    merged_bundle_ids = [_id for _id in old_bundle_ids if _id != updated_bundle_id]
                    # Moving other bundles in merged_bundle_ids towards updated_bundle_id
                    for merged_bundle_id in merged_bundle_ids:
                        merge_bundle_into_another_one(
                            updated_bundle_dict=active_stream["bundles"][updated_bundle_id],
                            merged_bundle_dict=active_stream["bundles"][merged_bundle_id],
                            relations=active_stream["relations"]
                        )
                        # Deleting merged bundle
                        del active_stream["bundles"][merged_bundle_id]
                        # Keeping track of the processing done
                        update_processing_info_for_old_bundle_merged(
                            id_of_updated_bundle=updated_bundle_id,
                            id_of_merged_bundle=merged_bundle_id,
                            processing_info_modified_bundles=processing_info["modifiedBundles"]
                        )
                    # Updating field "clusteringJustification" in updated_bundle
                    if history:
                        update_clustering_justification(
                            added_unit_ids=merged_bundle_ids,
                            unit_type="bundle",
                            bundle_dict=active_stream["bundles"][updated_bundle_id],
                            constraint="related posts",
                            segment_id=segment_date_time
                        )
                else:
                    # if the new bundle contains only one old bundle, groups will be added to it
                    updated_bundle_id = old_bundle_ids[0]
                if len(new_group_ids) > 0:
                    # ADDING NEW GROUPS TO OLD BUNDLE
                    # if the updated bundle contains new groups (along with at least one old bundle),
                    # those groups are added to the single old bundle or the old bundle kept after merging
                    added_group_ids = sorted(new_group_ids)
                    for group_id in added_group_ids:
                        active_stream["relations"] = add_group_to_bundle(
                            group_dict=active_stream["groups"][group_id],
                            bundle_dict=active_stream["bundles"][updated_bundle_id],
                            relations=active_stream["relations"],
                        )
                    # Keeping track of the processing done
                    processing_info["modifiedBundles"].setdefault(updated_bundle_id, {}).setdefault(
                        "newGroupIdsInBundle", []).extend(added_group_ids)
                    # Updating field "clusteringJustification" in bundle
                    if history:
                        update_clustering_justification(
                            added_unit_ids=added_group_ids,
                            unit_type="group",
                            bundle_dict=active_stream["bundles"][updated_bundle_id],
                            constraint="related posts",
                            segment_id=segment_date_time
                        )

    # End dealing with the constraint for related posts
    # *************************************************************************************************************

    # *************************************************************************************************************
    # Begin dealing with the constraint for informal reposts
    
    if detect_informal_reposts:

        logger.info("  Dealing with the constraint for informal reposts")
    
        # Computing informal reposts match matrix
        # Starting unit ids: only bundles, because new groups were put into bundles when processing first constraint
        unit_ids = list(active_stream["bundles"].keys())
        logger.info("     get_informal_reposts_match_matrix")
        match_matrix = cpf.get_informal_reposts_match_matrix(active_stream, unit_ids, processing_info)
        
        # Getting updated bundle partition
        # This gives a list whose elements are other lists, containing unit ids.
        # Units in the same sub-list will be put in the same bundle.
        logger.info("     identify_units_to_merge_from_match_matrix")
        updated_bundle_partition = cpf.identify_units_to_merge_from_match_matrix(unit_ids, match_matrix)
        
        # Updating bundles
        logger.info("     updating_bundles")
        for one_bundle_composition in updated_bundle_partition:
            # if one_bundle_composition contains more than one bundle, they must be merged
            if len(one_bundle_composition) > 1:
                # MERGING BUNDLES
                updated_bundle_id = min(one_bundle_composition)  # updated bundle id = id bundle with the oldest post
                merged_bundle_ids = [_id for _id in one_bundle_composition if _id != updated_bundle_id]
                # Moving bundles in merged_bundle_ids towards updated_bundle_id
                group_in_new_bundle_ids = []
                old_bundle_ids = []
                for merged_bundle_id in merged_bundle_ids:
                    merge_bundle_into_another_one(
                        updated_bundle_dict=active_stream["bundles"][updated_bundle_id],
                        merged_bundle_dict=active_stream["bundles"][merged_bundle_id],
                        relations=active_stream["relations"]
                    )
                    # Deleting merged bundle
                    del active_stream["bundles"][merged_bundle_id]
                    # Keeping track of the processing done
                    if merged_bundle_id in processing_info["newBundles"]:
                        # Dealing with the case of a merged bundle that is not a bundle created during the
                        # previous segment processing (it was created when dealing with first constraint)
                        group_in_new_bundle_ids.extend(processing_info["newBundles"][merged_bundle_id])
                        if updated_bundle_id in processing_info["newBundles"]:
                            processing_info["newBundles"][updated_bundle_id].extend(
                                processing_info["newBundles"][merged_bundle_id]
                            )
                        else:
                            processing_info["modifiedBundles"].setdefault(updated_bundle_id, {}).setdefault(
                                "newGroupIdsInBundle", []).extend(processing_info["newBundles"][merged_bundle_id])
                        # Removing bundle_id from processing_info["newBundles"]
                        del processing_info["newBundles"][merged_bundle_id]
                    else:
                        old_bundle_ids.append(merged_bundle_id)
                        update_processing_info_for_old_bundle_merged(
                            id_of_updated_bundle=updated_bundle_id,
                            id_of_merged_bundle=merged_bundle_id,
                            processing_info_modified_bundles=processing_info["modifiedBundles"]
                        )
                # Updating field "clusteringJustification" in updated_bundle
                if history:
                    if len(old_bundle_ids) > 0:
                        update_clustering_justification(
                            added_unit_ids=old_bundle_ids,
                            unit_type="bundle",
                            bundle_dict=active_stream["bundles"][updated_bundle_id],
                            constraint="informal reposts",
                            segment_id=segment_date_time
                        )
                    if len(group_in_new_bundle_ids) > 0:
                        update_clustering_justification(
                            added_unit_ids=group_in_new_bundle_ids,
                            unit_type="group",
                            bundle_dict=active_stream["bundles"][updated_bundle_id],
                            constraint="informal reposts",
                            segment_id=segment_date_time
                        )
                    
    # End bundles update
    # *************************************************************************************************************


def perform_clustering(active_stream, processing_info, constrained_groups_weight, dissimilarity_id,
                       clustering_method, hyperparam_values, history, auto_tuning_node_id=None):
    """
    Function to perform clustering according to clustering_method, creating a flat partition.

    Updates active_stream (clusters and some fields in streamInfo), returns nothing

    :param active_stream: active clusters data
    :type active_stream: dict
    # :type active_stream: dict[str, dict[str, int or str or list or dict[str, dict[str, int or str or list or dict]]]]
    :param processing_info: information about processing done during previous step
    :type processing_info: dict
    :param constrained_groups_weight: weight for groups of replies, quote posts or posts referring to another post
                                      (1 = same impact than any other group, 0 = not taken into account).
    :type constrained_groups_weight: float
    :param dissimilarity_id: identification of the dissimilarity to use in the clustering, valid values are
                             'cosine_tfidf', 'adjusted_cosine_tfidf' or 'jaccard_btf'
    :type dissimilarity_id: str
    :param clustering_method: the clustering method to use, either 'single_linkage_HAC', 'WPGMA_linkage_HAC',
                              'complete_linkage_HAC' (HAC stands for Hierarchical Agglomerative Clustering) or 'DBSCAN'.
    :type clustering_method: str
    :param hyperparam_values: hyperparameter values for the clustering method.
                            For HAC the only hyperparameter is:
                            - 'threshold': height for tree (dendrogram) cutting to form flat partition (e.g. 0.9).
                            For DBSCAN hyperparameters are:
                            - 'eps': the maximum dissimilarity between two samples for them to be considered as in the
                                     same neighborhood (e.g. 0.8),
                            - 'min_samples': the number of samples in a neighborhood for a point to be considered a
                                             core point (e.g. 5).
    :type hyperparam_values: dict[str, str or int or float]
    :param history: indicator for adding clustering history to clusters, default is not to add it
    :type history: bool
    :param auto_tuning_node_id: identification of the node in the grid search for automatic hyperparameters tuning,
                                fields "clusters" and "relations" for those nodes are used in the computations.
                                None (default) if main fields "clusters" and "relations" should be used.
    :type auto_tuning_node_id: str or None
    """

    # ****************************************************************************************************************
    # Begin definition of functions for tasks needed more than once in the code below

    # Function to merge clusters
    def merge_clusters(ids_of_clusters_to_combine, clusters, history_name, date_time_last_segment, relations):
        oldest_cluster_id = min(ids_of_clusters_to_combine)  # updated cluster id = id cluster with the oldest post
        oldest_cluster_dict = clusters[oldest_cluster_id]
        merged_cluster_ids = [_id for _id in ids_of_clusters_to_combine if _id != oldest_cluster_id]
        # Moving clusters in merged_cluster_ids towards oldest_cluster_id
        for merged_cluster_id in merged_cluster_ids:
            merged_cluster_dict = clusters[merged_cluster_id]
            # Updating count fields in updated cluster
            for field_to_increment in ["postCountInCluster", "groupCountInCluster", "bundleCountInCluster"]:
                oldest_cluster_dict[field_to_increment] += merged_cluster_dict[field_to_increment]
            # Updating field "bundleIdsInCluster" in updated cluster
            oldest_cluster_dict["bundleIdsInCluster"].extend(merged_cluster_dict["bundleIdsInCluster"])
            # Updating field "sortedNormalizedDateTimes" in updated cluster (to sort later)
            oldest_cluster_dict["sortedNormalizedDateTimes"].extend(merged_cluster_dict["sortedNormalizedDateTimes"])
            # Updating aggregated fields in updated cluster
            for aggregated_field in ["textTFInitiatingInCluster", "textTFConstrainedInCluster", "textDFInCluster"]:
                for t, count in merged_cluster_dict[aggregated_field].items():
                    oldest_cluster_dict[aggregated_field][t] = oldest_cluster_dict[aggregated_field].get(t, 0) + count
            # Updating cluster history in updated cluster
            if history_name is not None:
                oldest_cluster_dict["clusterHistory"].setdefault(
                    date_time_last_segment, {}
                ).setdefault(
                    oldest_cluster_dict["clusterId"], {}
                ).setdefault(
                    history_name, []
                ).append(merged_cluster_id)
                # merging long histories
                for k, v in merged_cluster_dict["clusterHistory"].items():
                    oldest_cluster_dict["clusterHistory"].setdefault(k, {}).update(v)
                # merging short histories
                ids_in_merged_cluster = set()
                for k, v in merged_cluster_dict["clusterHistorySummary"].items():
                    oldest_cluster_dict["clusterHistorySummary"].setdefault(k, {}).update(v)
                    ids_in_merged_cluster.update(v.keys())
                # Copying info about unchanged clusters for chunk with modifications for another cluster
                modified_chunk_ids = list(oldest_cluster_dict["clusterHistorySummary"].keys())
                modified_chunk_ids.sort()
                for k in sorted(merged_cluster_dict["clusterHistorySummary"].keys()):
                    previous_index = modified_chunk_ids.index(k) - 1
                    if previous_index >= 0:
                        previous_id = modified_chunk_ids[previous_index]
                        ids_already_there = oldest_cluster_dict["clusterHistorySummary"][k]
                        for pk, pv in oldest_cluster_dict["clusterHistorySummary"][previous_id].items():
                            if pk not in ids_already_there and pk not in ids_in_merged_cluster:
                                oldest_cluster_dict["clusterHistorySummary"][k].update({pk: pv})
            # Updating relations
            relations[
                relations[:, 2] == merged_cluster_dict["clusterId"], 2
            ] = oldest_cluster_dict["clusterId"]
            # Deleting merged clusters
            del clusters[merged_cluster_id]
        # Returning the id of the cluster into which other clusters have been added
        return oldest_cluster_id

    # Function to add a single group to a cluster
    def add_group_to_cluster(group_dict, cluster_dict, history_name, date_time_last_segment, relations):
        # Updating count fields
        cluster_dict["postCountInCluster"] += group_dict["postCountInGroup"]
        cluster_dict["groupCountInCluster"] += 1
        # Updating field "sortedNormalizedDateTimes" in updated cluster (to sort later)
        group_normalized_date_times = []
        for post in group_dict["postSpecifics"].values():
            group_normalized_date_times.append(post["normalizedDateTime"])
        cluster_dict["sortedNormalizedDateTimes"].extend(group_normalized_date_times)  # to sort later
        # Updating aggregated fields in updated cluster
        add_new_terms_to_aggregated_dict(
            term_freq_in_text_dict=group_dict["termFreqInText"],
            aggregated_dict=cluster_dict,
            tf_field="textTFInitiatingInCluster" if group_dict["isInitiating"] else "textTFConstrainedInCluster",
            df_field="textDFInCluster",
            post_count=group_dict["postCountInGroup"]
        )
        # Updating cluster history
        if history_name is not None:
            # Adding group id and text to history
            cluster_dict["clusterHistory"].setdefault(
                date_time_last_segment, {}
            ).setdefault(
                cluster_dict["clusterId"], {}
            ).setdefault(
                history_name, {}
            ).update({group_dict["groupId"]: group_dict["text"]})
        # Updating relations
        relations[
            relations[:, 0] == group_dict["groupId"], 2
        ] = cluster_dict["clusterId"]
    
    # Function to add a single new bundle to a cluster
    def add_bundle_to_cluster(bundle_dict, cluster_dict, groups, history_name, date_time_last_segment, relations):
        # Updating bundle count in cluster
        cluster_dict["bundleCountInCluster"] += 1
        # Updating bundle ids in cluster
        cluster_dict["bundleIdsInCluster"].append(bundle_dict["bundleId"])
        # Adding groups in new bundle to cluster
        for added_group_id in bundle_dict["groupIdsInBundle"]:
            add_group_to_cluster(
                group_dict=groups[added_group_id],
                cluster_dict=cluster_dict,
                history_name=history_name,
                date_time_last_segment=date_time_last_segment,
                relations=relations,
            )
        # Updating cluster history
        if (history_name is not None and
                date_time_last_segment in bundle_dict["clusteringJustification"]):
            cluster_dict["clusterHistory"].setdefault(
                date_time_last_segment, {}
            ).setdefault(
                "justification", {}
            ).setdefault(
                history_name, set()
            ).update(bundle_dict["clusteringJustification"][date_time_last_segment])
        
    # End functions definition
    # ****************************************************************************************************************

    # Variable Initialization
    segment_date_time = active_stream["streamInfo"]["dateTimeLastSegment"]

    if auto_tuning_node_id is None:
        active_clusters = active_stream["clusters"]
        active_relations = active_stream["relations"]
    else:
        active_clusters = active_stream["autoTuningClusterings"][auto_tuning_node_id]["clusters"]
        # Updates carried on in previous steps are in R = active_stream["relations"], but not in
        # TR = active_stream["autoTuningClusterings"][auto_tuning_node_id]["relations"].
        # However, during auto-tuning, third column of R contains placeholder. Cluster ids can only be found in TR.
        active_relations = active_stream["relations"].copy()
        active_relations[
            :active_stream["autoTuningClusterings"][auto_tuning_node_id]["relations"].shape[0], 2
        ] = active_stream["autoTuningClusterings"][auto_tuning_node_id]["relations"][:, 2].copy()
        active_stream["autoTuningClusterings"][auto_tuning_node_id]["relations"] = active_relations

    # ****************************************************************************************************************
    # Begin preliminary updates of fields in clusters for processing done during previous steps

    logger.info("  Preliminary updating clusters for previous steps processing")
 
    # Updates for step 1

    # Clusters update for new posts added to old groups
    for group_id, group_info in processing_info["modifiedGroups"].items():
        cluster_id = Utils.get_cluster_id_for_group_id(group_id, active_relations)
        cluster = active_clusters[cluster_id]
        # Updating post count
        cluster["postCountInCluster"] += len(group_info["newPostIds"])
        # Updating sortedNormalizedDateTimes (but no sorting done yet)
        normalized_date_times = []
        for post_id in group_info["newPostIds"]:
            normalized_date_times.append(
                active_stream["groups"][group_id]["postSpecifics"][post_id]["normalizedDateTime"]
            )
        cluster["sortedNormalizedDateTimes"].extend(normalized_date_times)  # to sort later
        # Updating aggregated term freq fields
        update_aggregated_text_fields_for_modified_group(
            groups_dict=active_stream["groups"],
            group_id=group_id,
            group_info=group_info,
            aggregated_dict=cluster,
            is_cluster=True
        )
        # Updating cluster history
        if history:
            cluster["clusterHistory"].setdefault(
                segment_date_time, {}
            ).setdefault(
                cluster["clusterId"], {}
            ).setdefault(
                "groupsReposts", []
            ).append(group_id)

    # Updates for step 2 (bundles merged and new groups added to old bundles)
    
    # Clusters update to take into account bundles merged (clusters merged, bundles info in cluster updated)
    # Building a match matrix between modified bundles (rows) and affected clusters (columns)
    affected_cluster_indexes = {}
    index_vs_value_all_units = []  # dict of (column_index: non_zero_value) pairs per unit
    # Loop on units
    for bundle_id in processing_info["modifiedBundles"].keys():
        cluster_ids = Utils.get_cluster_ids_for_bundle_id(bundle_id, active_relations)
        if len(cluster_ids) > 1:
            index_vs_value_this_unit = {}
            for cluster_id in cluster_ids:
                cluster_index = affected_cluster_indexes.setdefault(cluster_id, len(affected_cluster_indexes))
                index_vs_value_this_unit[cluster_index] = 1
            index_vs_value_all_units.append(index_vs_value_this_unit)
    if len(index_vs_value_all_units) > 0:  # if empty, no bundles were merged
        # Match matrix creation (csr sparse matrix)
        bundle_cluster_match_matrix = Utils.build_csr_matrix(index_vs_value_all_units)
        # Evaluating matches between clusters (ndarray)
        common_bundles_counts = bundle_cluster_match_matrix.transpose() * bundle_cluster_match_matrix
        #    common_bundles_counts > 0 => match, .astype(bool) transforms non-zero values into True
        matches_between_clusters = common_bundles_counts.astype(bool)
        # Identifying constraints on clusters
        cluster_ids = [""] * len(affected_cluster_indexes)
        for cluster_id, cluster_index in affected_cluster_indexes.items():
            cluster_ids[cluster_index] = cluster_id
        constraints_on_clusters = cpf.identify_units_to_merge_from_match_matrix(
            unit_ids=cluster_ids,
            match_matrix=matches_between_clusters
        )
        # Merging clusters
        for list_of_clusters_to_combine in constraints_on_clusters:
            if len(list_of_clusters_to_combine) > 1:
                merge_clusters(
                    ids_of_clusters_to_combine=list_of_clusters_to_combine,
                    clusters=active_clusters,
                    history_name="clustersForced" if history else None,
                    date_time_last_segment=active_stream["streamInfo"]["dateTimeLastSegment"],
                    relations=active_relations,
                )
    # Correcting bundles info in clusters for merged bundles belonging to the same cluster
    # (the bundles merged into another bundle belonging to the same cluster do not exist anymore)
    for bundle_id, bundle_info in processing_info["modifiedBundles"].items():
        if "mergedBundleIds" in bundle_info:
            cluster_id = Utils.get_cluster_ids_for_bundle_id(bundle_id, active_relations)[0]
            # get_cluster_ids_for_bundle_id should now return only one id
            active_clusters[cluster_id]["bundleCountInCluster"] -= len(bundle_info["mergedBundleIds"])
            for merged_bundle_id in bundle_info["mergedBundleIds"]:
                active_clusters[cluster_id]["bundleIdsInCluster"].remove(merged_bundle_id)
    
    # Clusters update to take into account new groups added to old bundles
    for bundle_id, bundle_info in processing_info["modifiedBundles"].items():
        if "newGroupIdsInBundle" in bundle_info:
            cluster_id = Utils.get_cluster_ids_for_bundle_id(bundle_id, active_relations)[0]
            # Adding new groups to the modified bundle's cluster
            for group_id in bundle_info["newGroupIdsInBundle"]:
                add_group_to_cluster(
                    group_dict=active_stream["groups"][group_id],
                    cluster_dict=active_clusters[cluster_id],
                    history_name="groupsForced" if history else None,
                    date_time_last_segment=active_stream["streamInfo"]["dateTimeLastSegment"],
                    relations=active_relations,
                )
            # Adding justification to history
            if history:
                active_clusters[cluster_id]["clusterHistory"][
                    segment_date_time
                ].setdefault(
                    "justification", {}
                ).setdefault(
                    "groupsForced", set()
                ).update(active_stream["bundles"][bundle_id]["clusteringJustification"][segment_date_time])

    # End preliminary updates
    # ****************************************************************************************************************

    logger.info("  Performing clustering")
    
    # Dissimilarity related initialization
    dissimilarity_info = itf.initialize_dissimilarity_info(dissimilarity_id)

    # Starting unit ids: new bundles and old clusters
    unit_ids = list(processing_info["newBundles"].keys()) + list(active_clusters.keys())

    if len(unit_ids) == 1:
        # If there is only one unit, no clustering has to be performed
        updated_cluster_partition = {}
        for i in range(len(unit_ids)):
            updated_cluster_partition[i] = [unit_ids[i]]
    
    else:
        # Getting the representations for every unit, respecting unit order in unit_ids (list)
        logger.info("    Computing unit representations")
        representations = cpf.get_unit_representations(
            unit_ids=unit_ids,
            active_stream=active_stream,
            representation_name=dissimilarity_info["representation"],
            constrained_groups_weight=constrained_groups_weight,
            auto_tuning_node_id=auto_tuning_node_id
        )
    
        # Getting the dissimilarities between every units pair
        logger.info("    Computing dissimilarities")
        dissimilarities = cpf.get_dissimilarities_between_units(
            representations=representations,
            dissimilarity_measure=dissimilarity_info["measure"],
            is_dissimilarity_adjusted=dissimilarity_info["isAdjusted"]
        )
    
        # Clustering
        if clustering_method == 'DBSCAN':
            logger.info("    Performing clustering and identifying partitions")
            clusterer = DBSCAN(metric='precomputed',
                               eps=float(hyperparam_values['eps']),
                               min_samples=int(hyperparam_values['min_samples']))
            sample_weight = []
            for unit_id in unit_ids:
                if unit_id[:8] == "cluster|":
                    weight = active_clusters[unit_id]["groupCountInCluster"]
                else:
                    weight = active_stream["bundles"][unit_id]["groupCountInBundle"]
                sample_weight.append(weight)
            labels = clusterer.fit_predict(X=dissimilarities, sample_weight=np.asarray(sample_weight))
            logger.info("    number of units with tag -1: {}".format(sum(labels == -1)))
        elif clustering_method in ['single_linkage_HAC', 'WPGMA_linkage_HAC', 'complete_linkage_HAC']:
            # Hierarchical Agglomerative Clustering
            logger.info("    Performing clustering")
            dissimilarities_vector = squareform(dissimilarities, force="tovector", checks=False)
            if clustering_method == 'single_linkage_HAC':
                linkage = "single"
            elif clustering_method == 'WPGMA_linkage_HAC':
                linkage = "weighted"
            else:
                linkage = "complete"
            linkage_matrix = sch.linkage(dissimilarities_vector, method=linkage)
            # Getting flat clustering (cutting the tree)
            logger.info("    Identifying partitions")
            labels = sch.fcluster(linkage_matrix, t=float(hyperparam_values['threshold']), criterion="distance")
            # list of int = cluster temporary id
            # or labels = sch.cut_tree(linkage_matrix, height=float(hyperparam_values['threshold']))
            # array, otherwise equivalent results
        else:
            labels = np.arange(1, len(unit_ids))
            # array of int = cluster temporary id
        # logger.info("    labels: {}".format(labels))
        # Formatting clustering output as a dict with key, value pairs where
        # key = cluster number (arbitrary id) and value = list of group of cluster ids in the cluster
        updated_cluster_partition = {}
        max_cluster_id = max(labels)
        for i in range(len(unit_ids)):
            if labels[i] == -1:
                # cluster label = -1 means that the unit is considered as noise (can happen with
                # clustering_method == 'DBSCAN'), we therefore consider it as a separate cluster
                max_cluster_id += 1
                if isinstance(unit_ids[i], list):
                    updated_cluster_partition[max_cluster_id] = unit_ids[i]
                else:
                    updated_cluster_partition[max_cluster_id] = [unit_ids[i]]
            elif isinstance(unit_ids[i], list):
                updated_cluster_partition.setdefault(labels[i], []).extend(unit_ids[i])
                # Note to myself: here is what the setdefault method does in the previous instruction
                # - checks if cut_tree[i] is a key in the dict updated_cluster_partition
                #    > if it is: returns the value associated to that key
                #    > if it is not: adds key to dict, with value [] (second argument = default value)
                #      + returns that value
            else:
                updated_cluster_partition.setdefault(labels[i], []).append(unit_ids[i])
    
    # Updating clusters
    logger.info("    Updating clusters")
    for one_cluster_composition in updated_cluster_partition.values():
        # Splitting unit ids composing updated cluster into:
        new_bundle_ids = []  # new bundles and
        old_cluster_ids = []  # old clusters
        for unit_id in one_cluster_composition:
            if unit_id[:8] == "cluster|":
                old_cluster_ids.append(unit_id)
            else:
                new_bundle_ids.append(unit_id)
        # Dealing with different cases
        if not (len(old_cluster_ids) == 1 and len(new_bundle_ids) == 0):
            # there is nothing to do if updated cluster = a single old cluster (it stays unchanged)
            if len(old_cluster_ids) == 0:
                # CREATING NEW CLUSTER
                added_bundle_ids = sorted(new_bundle_ids)
                # if the updated cluster contains only new bundles, a new cluster is created
                cluster = itf.initialize_cluster(
                    bundle_ids=added_bundle_ids,
                    segment_normalized_date_time=active_stream["streamInfo"]["normalizedDateTimeLastSegment"]
                )
                # Adding bundles identified in new_bundle_ids to the cluster
                for bundle_id in added_bundle_ids:
                    add_bundle_to_cluster(
                        bundle_dict=active_stream["bundles"][bundle_id],
                        cluster_dict=cluster,
                        groups=active_stream["groups"],
                        history_name="groupsCreation" if history else None,
                        date_time_last_segment=active_stream["streamInfo"]["dateTimeLastSegment"],
                        relations=active_relations
                    )
                # Adding new cluster to active stream
                active_clusters[cluster["clusterId"]] = cluster
            else:
                if len(old_cluster_ids) > 1:
                    # MERGING CLUSTERS
                    # if the updated cluster contains more than one old cluster, they must be merged
                    updated_cluster_id = merge_clusters(
                        ids_of_clusters_to_combine=old_cluster_ids,
                        clusters=active_clusters,
                        history_name="clustersAdded" if history else None,
                        date_time_last_segment=active_stream["streamInfo"]["dateTimeLastSegment"],
                        relations=active_relations
                    )
                else:
                    # if the new cluster contains only one old cluster, bundles will be added to it
                    updated_cluster_id = old_cluster_ids[0]
                if len(new_bundle_ids) > 0:
                    # ADDING NEW BUNDLES TO OLD CLUSTER
                    # if the updated cluster contains new bundles (along with at least one old cluster),
                    # those bundles are added to the single old cluster or the old cluster kept after merging
                    added_bundle_ids = sorted(new_bundle_ids)
                    for bundle_id in added_bundle_ids:
                        add_bundle_to_cluster(
                            bundle_dict=active_stream["bundles"][bundle_id],
                            cluster_dict=active_clusters[updated_cluster_id],
                            groups=active_stream["groups"],
                            history_name="groupsAdded" if history else None,
                            date_time_last_segment=active_stream["streamInfo"]["dateTimeLastSegment"],
                            relations=active_relations
                        )

    # Completing cluster histories
    if history:
        for cluster in active_clusters.values():
            # Ordering history dictionaries
            cluster["clusterHistory"] = OrderedDict(sorted(cluster["clusterHistory"].items()))
            cluster["clusterHistorySummary"] = OrderedDict(sorted(cluster["clusterHistorySummary"].items()))
            # Updating clusterHistorySummary
            if segment_date_time in cluster["clusterHistory"].keys():
                cluster["clusterHistorySummary"][segment_date_time] = {
                    cluster["clusterId"]:
                        "# bundles = " + str(cluster["bundleCountInCluster"]) +
                        ", # groups = " + str(cluster["groupCountInCluster"]) +
                        ", # posts = " + str(cluster["postCountInCluster"])
                }


def detect_and_remove_inactive_clusters(active_stream, inactive_stream_info,
                                        probability_threshold=0.05, hour_threshold=24, post_count_threshold=15000):
    """
    Function to detect inactive cluster and remove them from the active stream

    Updates active_stream (activity related fields in clusters updated, inactive clusters removed from clusters,
    bundles, groups and streamInfo), returns data removed from active_stream

    :param active_stream: active clusters data
    :type active_stream: dict
    :param inactive_stream_info: information about inactive clusters
    :type inactive_stream_info: dict
    :param probability_threshold: a cluster is declared inactive when the estimated probability of getting a waiting
                      time before a new post joins the cluster larger than the time elapsed since the last post
                      arrival, according to a homogeneous Poisson process fitted for that cluster, is lower than
                      probability_threshold, provided that at least post_count_threshold posts have been processed
                      and that the stream has been monitored for at least hour_threshold hours (probability_threshold,
                      which default value is 0.05, must be a float between 0 and 1, since it represents a probability)
    :type probability_threshold: float
    :param hour_threshold: a cluster cannot be declared inactive if its oldest post has been published less than
                           hour_threshold hours ago.
    :type hour_threshold: int or float
    :param post_count_threshold: clusters cannot be declared inactive if less than post_count_threshold posts have
                                  been processed in the stream.
    :type post_count_threshold: int
    
    :return: information about clusters declared inactive and removed from active_stream
    :rtype: dict[str, dict or ndarray]
    """

    segment_normalized_date_time = active_stream["streamInfo"]["normalizedDateTimeLastSegment"]
    segment_inactive_clusters = itf.initialize_segment_inactive_clusters()

    # lower bound for threshold on time
    if (active_stream["streamInfo"]["postCount"] > post_count_threshold or
            inactive_stream_info["postCountInactive"] > 0):
        min_threshold = hour_threshold * 60 * 60 * 1000
    else:
        min_threshold = np.inf
    # no inactivity detection if less than post_count_threshold posts have been processed
    # (or if auto-tuning is not done since detect_and_remove_inactive_clusters is not called during auto-tuning)

    for cluster in active_stream["clusters"].values():

        # sorting normalized data times
        cluster["sortedNormalizedDateTimes"].sort()
        # time since last post arrived
        time_since_last_arrival = segment_normalized_date_time - cluster["sortedNormalizedDateTimes"][-1]

        # threshold on time since last post
        if len(cluster["sortedNormalizedDateTimes"]) == 1:
            # min_threshold if only 1 post in the cluster,
            threshold = min_threshold
        else:
            # otherwise max between min_threshold and -1*np.log(probability_threshold)*np.average(times_between);
            # times_between are differences in consecutive normalized date times (consecutive arrivals of a post)
            times_between = np.diff(cluster["sortedNormalizedDateTimes"])
            threshold = max(min_threshold, -1 * np.log(probability_threshold) * np.average(times_between))
        # probability_threshold default value 0.05 insures that the probability that a new post arrives is lower than
        # 0.05 when a cluster is declared inactive, according to a homogeneous Poisson process modeling the arrival
        # of posts in that cluster.

        # detecting inactivity
        is_inactive = time_since_last_arrival >= threshold

        # adding fields to cluster
        cluster["timeSinceLastArrival"] = time_since_last_arrival
        cluster["timeInactivityThreshold"] = threshold
        if is_inactive:
            cluster["whenArchived"] = active_stream["streamInfo"]["normalizedDateTimeLastSegment"]

        # if inactive updating active_stream and storing removed info
        if is_inactive:
            # clusters --->
            # inactive clusters must be removed outside loop on clusters, but here we keep a trace of clusters to remove
            segment_inactive_clusters["removedClusters"][cluster["clusterId"]] = {}
            # fields "postCount" in streamInfo and "postCountInactive" in inactive_stream_info are updated
            active_stream["streamInfo"]["postCount"] -= cluster["postCountInCluster"]
            inactive_stream_info["postCountInactive"] += cluster["postCountInCluster"]
            # counts in text fields of streamInfo and inactive_stream_info are updated
            for field_name in ["textTFInitiating", "textTFConstrained", "textDF"]:
                for term, count in cluster[field_name + "InCluster"].items():
                    active_stream["streamInfo"][field_name][term] -= count
                    inactive_stream_info[field_name + "Inactive"][term] = \
                        inactive_stream_info[field_name + "Inactive"].get(term, 0) + count
            # bundles --->
            bundle_ids_to_remove = cluster["bundleIdsInCluster"]
            group_ids_to_remove = []
            for bundle_id in bundle_ids_to_remove:
                # field "relatedPostFreq" is updated
                for post_id, count in active_stream["bundles"][bundle_id]["relatedPostFreqInBundle"].items():
                    active_stream["streamInfo"]["relatedPostFreq"][post_id] -= count
                # groups in bundle will have to be removed
                group_ids_to_remove.extend(active_stream["bundles"][bundle_id]["groupIdsInBundle"])
                # inactive bundles are removed
                segment_inactive_clusters["removedBundles"][bundle_id] = active_stream["bundles"].pop(bundle_id)
            # groups --->
            all_groups_index_in_relations = []
            for group_id in group_ids_to_remove:
                removed_group_id = "archivedGroup|" + str(segment_normalized_date_time) + "|" + group_id
                group_index_in_relations = np.where(active_stream["relations"][:, 0] == group_id)[0].item()
                # removedRelations is updated
                segment_inactive_clusters["removedRelations"] = np.vstack((
                    segment_inactive_clusters["removedRelations"],
                    np.hstack((
                        np.array([removed_group_id]),  # groups are renamed in removed relations kept in inactive stream
                        active_stream["relations"][group_index_in_relations, 1:3]
                    ))
                ))
                # needed to update relations outside loop
                all_groups_index_in_relations.append(group_index_in_relations)
                # inactive groups are removed but kept in inactive stream (renamed)
                segment_inactive_clusters["removedGroups"][removed_group_id] = active_stream["groups"].pop(group_id)
            # relations are updated
            active_stream["relations"] = np.delete(active_stream["relations"], all_groups_index_in_relations, axis=0)
            # Alternate code: using a boolean mask ss explained in
            # https://docs.scipy.org/doc/numpy/reference/generated/numpy.delete.html
            # mask = np.ones(active_stream["relations"].shape[0], dtype=bool)
            # mask[all_groups_index_in_relations] = False
            # active_stream["relations"] = active_stream["relations"][mask, ...]
    
    # inactive clusters are removed
    for cluster_id in segment_inactive_clusters["removedClusters"].keys():
        segment_inactive_clusters["removedClusters"][cluster_id] = active_stream["clusters"].pop(cluster_id)
        
    # last updates in streamInfo  --->
    # zero frequency items in fields "relatedPostFreq" and text frequency field are removed,
    # item indexes are removed and shifted accordingly
    index_vs_freq_fields = {
        "relatedPostIndexes": ["relatedPostFreq"],
        "textTermIndexes": ["textDF", "textTFInitiating", "textTFConstrained"]  # "textDF" must be first
    }
    for index_field, freq_fields in index_vs_freq_fields.items():
        freq_field_count = 0
        for freq_field in freq_fields:
            freq_field_count += 1
            # ids of items to remove are identified
            ids_to_remove = []
            for item_id, count in active_stream["streamInfo"][freq_field].items():
                if count == 0:
                    ids_to_remove.append(item_id)
            # indexes of removed items are identified
            indexes_removed = []
            for item_id in ids_to_remove:
                # items are removed from index field only if first freq field processed
                if freq_field_count == 1:
                    indexes_removed.append(active_stream["streamInfo"][index_field].pop(item_id))
                # items are removed from frequency field
                del active_stream["streamInfo"][freq_field][item_id]
            # remaining indexes are shifted only if first freq field processed
            if freq_field_count == 1:
                indexes_removed = np.asarray(indexes_removed)
                for item_id, count in active_stream["streamInfo"][index_field].items():
                    active_stream["streamInfo"][index_field][item_id] -= np.count_nonzero(indexes_removed < count)
            # Former code:
            # for index in sorted(indexes_removed, reverse=True):
            #     for item in active_stream["streamInfo"][index_field].keys():
            #         if active_stream["streamInfo"][index_field][item] > index:
            #             active_stream["streamInfo"][index_field][item] -= 1

    return segment_inactive_clusters


def remove_clusters(active_stream, inactive_stream_info, active_group_count_threshold=1e5,
                    hour_threshold=24, hour_threshold_singletons=36, post_count_threshold=15000,
                    arrival_model = ["H", "min_PL_PLEC"], min_arrival_count_for_model = [2, 10],
                    peak_method = ["none", "adaptive"], global_ranking_method = "transformed_time",
                    max_hour_no_proba = 96):
    """
    Function to archive clusters, removing them from the active stream, based on their activity level

    Updates active_stream (activity related fields in clusters updated, inactive clusters removed from clusters,
    bundles, groups and streamInfo), returns data removed from active_stream

    :param active_stream: active clusters data
    :type active_stream: dict
    :param inactive_stream_info: information about inactive clusters
    :type inactive_stream_info: dict
    :param active_group_count_threshold: if the number of groups in the active stream is larger than
                           active_group_count_threshold, provided that at least post_count_threshold posts have been
                           processed, then clusters are archived starting with the least active one, provided that
                           they were created at least hour_threshold or hour_threshold_singletons hours ago, until
                           the number of groups in the active stream is smaller than active_group_count_threshold
                           (default value is 1e5, must be a positive int).
    :type active_group_count_threshold: int
    :param hour_threshold: a cluster containing at least 2 posts cannot be archived if its oldest post has been
                           published less than hour_threshold hours ago (default value is 24, must be a positive
                           int or float, units = hours).
    :type hour_threshold: int or float
    :param hour_threshold_singletons: a cluster containing only 1 message cannot be archived if its single
                           message has been published less than hour_threshold_singletons hours ago (default value
                           is 36, must be a positive int or float, units = hours).
    :type hour_threshold: int or float
    :param post_count_threshold: clusters cannot be archived if less than post_count_threshold posts have been
                                 processed in the stream (default value is 15000, must be a positive int).
    :type post_count_threshold: int
    :param arrival_model: name of the model fitted to arrivals and used to estimate an indicator of activity level.
                          Accepted values are "none", "H_inter", "H", "PL", "PLEC" and "min_PL_PLEC", described below:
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
                          Can be a list of model names among accepted ones (e.g. the default value is ["H", "min_PL_PLEC"]),
                          in which case min_arrival_count_for_model must also be a list. Then, the model used varies
                          according to the number of arrivals in the cluster. For a cluster with a number of arrivals
                          of at least min_arrival_count_for_model[i] but less than min_arrival_count_for_model[i + 1],
                          than model arrival_model[i] is used.
    :type arrival_model: str or list[str]
    :param min_arrival_count_for_model: minimum number of arrivals in a cluster, i.e. cluster size, requested for the model
                          to be fitted. If arrival_model is a list (as its default value [2, 10]), min_arrival_count_for_model
                          must be a list of the same length containing increasing integer values. Each value is the
                          lower bound of the left-closed interval on cluster size associated to the model in
                          arrival_model at the same position. The upper bound of the right-open interval on cluster size
                          for the model at position i in arrival_model is min_arrival_count_for_model[i + 1] (or
                          infinity if i + 1 == length(arrival_model))
    :type min_arrival_count_for_model int or list[int]
    :param peak_method: When peak_method is "none", all arrivals are considered when fitting a model on arrivals.
                        Otherwise, only arrivals from the highest peak in the arrival intensity are considered. The
                        arrival intensity is estimated by Kernel intensity estimation using a method selected via the
                        peak_method parameter, for which accepted values are "none", "adaptive" and "SJ", described below:
                        - "none": no intensity estimation is conducted and all arrivals are considered for model fitting
                                  (the peak in arrival intensity is considered to be at the cluster's temporal origin);
                        - "adaptive" : Silverman's adaptive kernel estimation;
                        - "SJ": kernel estimation with a fixed bandwidth selected with the Sheather & Jones method.
                        If arrival_model is a list (as its default value ["none", "adaptive"]), peak_method can also be
                        a list of the same length, indicating for each model the peak location method to use.
    :type peak_method: str or list[str]
    :param global_ranking_method: method used to get a global ranking of clusters according to their activity level,
                          considering that the activity level might not be measured with the same variable for all
                          clusters. The indicator of activity level for singleton clusters is based on the time elapsed
                          since the last arrival, whereas it is presumably based on an activity probability for other
                          clusters (depending on arrival_model), whose definition might vary according to the number of
                          arrivals in the cluster (depending on min_arrival_count_for_model).
                          Accepted values are as follows:
                          - "percentile": percentile ranks obtained separately by class of clusters with the
                          same definition of activity level then combined (ranking in descending order if activity
                          level is measured with the time since last arrival and in ascending order if an activity
                          probability is used);
                          - "transformed_time" (the default): for clusters using the time since last arrival as activity
                          level indicator, a score ranging between 0 and 1 is obtained by taking the exponential of a
                          linear transformation of the negative time since last arrival (see the description of parameter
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
    :type global_ranking_method: str
    :param max_hour_no_proba: for the "transformed_time" global ranking method only, the values of the coefficients of
                          the linear transformation of the negative time since last arrival are chosen to ensure that
                          the clusters for which no activity probability was calculated are considered first for
                          archiving if their time since last arrival is larger than max_hour_no_proba.
    :type max_hour_no_proba: int or float
    
    :return: information about clusters removed from active_stream (archived)
    :rtype: dict[str, dict or ndarray]
    """
    
    # ****************************************************************************************************************
    # Begin definition of functions for tasks needed more than once in the code below
    
    # Function to archive a single cluster
    def remove_one_cluster(cluster_id, active_stream, inactive_stream_info, segment_inactive_clusters):
        # updating active_stream and storing removed info
        # clusters --->
        active_stream["clusters"][cluster_id]["whenArchived"] = active_stream["streamInfo"]["normalizedDateTimeLastSegment"]
        # fields "postCount" in streamInfo and "postCountInactive" in inactive_stream_info are updated
        active_stream["streamInfo"]["postCount"] -= active_stream["clusters"][cluster_id]["postCountInCluster"]
        inactive_stream_info["postCountInactive"] += active_stream["clusters"][cluster_id]["postCountInCluster"]
        # counts in text fields of streamInfo and inactive_stream_info are updated
        for field_name in ["textTFInitiating", "textTFConstrained", "textDF"]:
            for term, count in active_stream["clusters"][cluster_id][field_name + "InCluster"].items():
                active_stream["streamInfo"][field_name][term] -= count
                inactive_stream_info[field_name + "Inactive"][term] = \
                    inactive_stream_info[field_name + "Inactive"].get(term, 0) + count
        # bundles --->
        bundle_ids_to_remove = active_stream["clusters"][cluster_id]["bundleIdsInCluster"]
        group_ids_to_remove = []
        for bundle_id in bundle_ids_to_remove:
            # field "relatedPostFreq" is updated
            for post_id, count in active_stream["bundles"][bundle_id]["relatedPostFreqInBundle"].items():
                active_stream["streamInfo"]["relatedPostFreq"][post_id] -= count
            # groups in bundle will have to be removed
            group_ids_to_remove.extend(active_stream["bundles"][bundle_id]["groupIdsInBundle"])
            # inactive bundles are removed
            segment_inactive_clusters["removedBundles"][bundle_id] = active_stream["bundles"].pop(bundle_id)
        # groups --->
        all_groups_index_in_relations = []
        for group_id in group_ids_to_remove:
            removed_group_id = "archivedGroup|" + str(segment_normalized_date_time) + "|" + group_id
            group_index_in_relations = np.where(active_stream["relations"][:, 0] == group_id)[0].item()
            # removedRelations is updated
            segment_inactive_clusters["removedRelations"] = np.vstack((
                segment_inactive_clusters["removedRelations"],
                np.hstack((
                    np.array([removed_group_id]),  # groups are renamed in removed relations kept in inactive stream
                    active_stream["relations"][group_index_in_relations, 1:3]
                ))
            ))
            # needed to update relations outside loop
            all_groups_index_in_relations.append(group_index_in_relations)
            # inactive groups are removed but kept in inactive stream (renamed)
            segment_inactive_clusters["removedGroups"][removed_group_id] = active_stream["groups"].pop(group_id)
        # relations are updated
        active_stream["relations"] = np.delete(active_stream["relations"], all_groups_index_in_relations, axis=0)
        # Alternate code: using a boolean mask ss explained in
            # https://docs.scipy.org/doc/numpy/reference/generated/numpy.delete.html
            # mask = np.ones(active_stream["relations"].shape[0], dtype=bool)
            # mask[all_groups_index_in_relations] = False
            # active_stream["relations"] = active_stream["relations"][mask, ...]
        # cluster is removed from active stream but kept in segment_inactive_clusters
        segment_inactive_clusters["removedClusters"][cluster_id] = active_stream["clusters"].pop(cluster_id)
    
    # End functions definition
    # ****************************************************************************************************************
    
    # Initializations and argument conversions
    segment_normalized_date_time = active_stream["streamInfo"]["normalizedDateTimeLastSegment"]
    segment_inactive_clusters = itf.initialize_segment_inactive_clusters()
    original_hour_threshold = hour_threshold
    original_hour_threshold_singletons = hour_threshold_singletons
    were_hour_thresholds_lowered = False
    accepted_models = ["H_inter", "H", "PL", "PLEC", "min_PL_PLEC"]
    if not isinstance(arrival_model, list):
        arrival_model = [arrival_model]
    if not isinstance(peak_method, list):
        peak_method = [peak_method]
    if len(peak_method) < len(arrival_model):
        peak_method = [peak_method[0]] * len(arrival_model)
    if not isinstance(min_arrival_count_for_model, list):
        size_bounds = [min_arrival_count_for_model]
    else:
        size_bounds = min_arrival_count_for_model.copy()
    size_bounds.append(np.iinfo(np.int64).max) # instead of np.inf, which is a float
    # Sorting arrival times in clusters and adding to clusters the time elapsed since the last post arrival
    for cluster in active_stream["clusters"].values():
        cluster["sortedNormalizedDateTimes"].sort()
        cluster["timeSinceLastArrival"] = segment_normalized_date_time - max(cluster["sortedNormalizedDateTimes"])
    
    # Checking if cluster archiving has to be performed
    if (active_stream["streamInfo"]["postCount"] + inactive_stream_info["postCountInactive"] >= post_count_threshold
        and len(active_stream["groups"]) > active_group_count_threshold):
        
        # Looping as long as cluster archiving has to be performed
        while len(active_stream["groups"]) > active_group_count_threshold and hour_threshold >= 0:
            
            # Identifying clusters for which timeSinceLastArrival >= time threshold to protect against early archiving
            ids_clusters_to_consider = []
            time_threshold = int(hour_threshold * 60 * 60 * 1e3)
            time_threshold_singletons = int(hour_threshold_singletons * 60 * 60 * 1e3)
            for cluster in active_stream["clusters"].values():
                if cluster["postCountInCluster"] == 1:
                    if cluster["timeSinceLastArrival"] >= time_threshold_singletons:
                        ids_clusters_to_consider.append(cluster["clusterId"])
                else:
                    if cluster["timeSinceLastArrival"] >= time_threshold:
                        ids_clusters_to_consider.append(cluster["clusterId"])

            # Creating array with variables used to build ranking (one entry per cluster to consider for archiving)
            #print("Number of clusters considered for archiving", len(ids_clusters_to_consider))
            ranking_array = np.empty(len(ids_clusters_to_consider), dtype=[
                ("clusterId", 'U45'), ("arrivalModel", 'U20'), ("negPostCount", int), ("negGroupCount", int),
                ("negLifetime", int), ("negTimeSinceLastArrival", float), ("activityProbability", float),
                ("activityLevel", float)
            ])  # neg prefix = negative value of the variable, to sort in decreasing order for these variables
            i = 0
            for clusterId in ids_clusters_to_consider:
                cluster = active_stream["clusters"][clusterId]
                ranking_array["clusterId"][i] = clusterId
                ranking_array["negPostCount"][i] = -1 * cluster["postCountInCluster"]
                ranking_array["negGroupCount"][i] = -1 * cluster["groupCountInCluster"]
                # time elapsed since the first arrival (= lifetime)
                ranking_array["negLifetime"][i] = -1 * (segment_normalized_date_time -
                                                        min(cluster["sortedNormalizedDateTimes"]))
                # time elapsed since the last arrival
                ranking_array["negTimeSinceLastArrival"][i] = -1 * cluster["timeSinceLastArrival"]
                # activity probability
                index_model = -1  # which arrival_model and peak_method must be used?
                for j in range(len(arrival_model)):
                    if size_bounds[j] <= cluster["postCountInCluster"] < size_bounds[j + 1]:
                        index_model = j
                if index_model >= 0 and arrival_model[index_model] in accepted_models:
                    sorted_arrivals_hours = amf.get_arrivals(cluster["sortedNormalizedDateTimes"], output_units="hours")
                    # location of the intensity peak, if requested and more than size_bounds[index_model] arrivals
                    # (since exactly size_bounds[index_model] arrivals is sure to give a t_peak_hours equals to 0)
                    if (peak_method[index_model] in ["adaptive", "SJ"] and
                            cluster["postCountInCluster"] > size_bounds[index_model] and
                            np.var(sorted_arrivals_hours) > 0):
                            # if all arrival times are equal, peak location is irrelevant and generates errors
                        t_peak_hours = amf.locate_peak(
                            sorted_arrivals_hours=sorted_arrivals_hours,
                            min_arrival_count_from_peak=size_bounds[index_model],
                            bandwidth_method=peak_method[index_model]
                        )
                    else:
                        t_peak_hours = 0
                    cluster["whenIntensityPeak"] = (t_peak_hours * (60 * 60 * 1e3) +
                                                    min(cluster["sortedNormalizedDateTimes"]))
                    cluster["activityProbability"] = amf.get_activity_probability(
                        sorted_arrivals_hours=sorted_arrivals_hours,
                        time_since_last_arrival_hours=cluster["timeSinceLastArrival"] / (60 * 60 * 1e3),
                        peak_location_hours=t_peak_hours,
                        arrival_model=arrival_model[index_model]
                    )
                    ranking_array["activityProbability"][i] = cluster["activityProbability"]
                    ranking_array["arrivalModel"][i] = arrival_model[index_model]
                else:
                    ranking_array["activityProbability"][i] = np.nan
                    ranking_array["arrivalModel"][i] = "none"
                i += 1
            
            # Computing an activity level, on a common scale for all clusters (high value = high level of activity)
            indic_no_proba = np.isnan(ranking_array["activityProbability"])
            if all(indic_no_proba):
                # If an activity probability could not be calculated for any cluster
                ranking_array["activityLevel"] = ranking_array["negTimeSinceLastArrival"]
                #print("no_proba")
            else:
                if global_ranking_method == "transformed_time":
                    # Clusters for which an activity probability could be calculated:
                    # the untransformed activity probability is used as activity level indicator
                    indic_proba = np.logical_not(indic_no_proba)
                    ap_obs = ranking_array["activityProbability"][indic_proba]
                    ranking_array["activityLevel"][indic_proba] = ap_obs
                    # Other clusters: time since last arrival transformed,
                    # so it ranges between 0 and 1 with the value 1 representing the highest activity level
                    min_p = np.min(ap_obs[ap_obs > 0]) if np.var(ap_obs) > 0 else 0.01
                    max_p = np.max(ap_obs) if np.var(ap_obs) > 0 else 0.99
                    delta_min = time_threshold
                    delta_max = int(max_hour_no_proba * 60 * 60 * 1e3)
                    slope = (np.log(max_p) - np.log(min_p)) / (delta_max - delta_min)
                    intercept = (np.log(max_p) * delta_max - np.log(min_p) * delta_min) / (delta_max - delta_min)
                    ranking_array["activityLevel"][indic_no_proba] = np.exp(
                            slope * ranking_array["negTimeSinceLastArrival"][indic_no_proba] + intercept
                    )
                else:
                    # Clusters for which an activity probability could be calculated
                    for model in accepted_models:
                        indic_model = ranking_array["arrivalModel"] == model
                        # indicator for the arrival model used, which determines the probability definition used
                        if global_ranking_method == "minmax_normalize":
                            # min-max normalized activity probabilities, scaled separately per probability definition
                            ranking_array["activityLevel"][indic_model] = amf.minmax_normalize(
                                x=ranking_array["activityProbability"][indic_model]
                            )
                        else:
                            # percentile ranks in ascending order of activity probability,
                            # obtained separately per probability definition
                            raw_rank_proba = rankdata(
                                ranking_array["activityProbability"][indic_model],
                                method="average"
                            )
                            n = np.count_nonzero(indic_model)
                            #print(model, n)
                            ranking_array["activityLevel"][indic_model] = raw_rank_proba / (n + 1)
                    # Other clusters
                    if global_ranking_method == "minmax_normalize":
                        # min-max normalized negative times since last arrival
                        ranking_array["activityLevel"][indic_no_proba] = amf.minmax_normalize(
                            x=ranking_array["negTimeSinceLastArrival"][indic_no_proba]
                        )
                    else:
                        # percentile ranks in descending order of time since last arrival
                        raw_rank_time = rankdata(
                            ranking_array["negTimeSinceLastArrival"][indic_no_proba],
                            method="average"
                        )
                        n = np.count_nonzero(indic_no_proba)
                        #print("Time", n)
                        ranking_array["activityLevel"][indic_no_proba] = raw_rank_time / (n + 1)
            
            # Ordering ranking_array according to global activity level
            ranking_array.sort(
                order = ("activityLevel", "negTimeSinceLastArrival", "negLifetime", "negGroupCount", "negPostCount")
            )
            
            # Archiving clusters until active_group_count_threshold is met
            i = 0
            while len(active_stream["groups"]) > active_group_count_threshold and i < len(ranking_array["clusterId"]):
                remove_one_cluster(
                    cluster_id=ranking_array["clusterId"][i],
                    active_stream=active_stream,
                    inactive_stream_info=inactive_stream_info,
                    segment_inactive_clusters=segment_inactive_clusters
                )
                i += 1
                
            # If active_group_count_threshold is still not met, time thresholds are reduced by 10%
            if len(active_stream["groups"]) > active_group_count_threshold:
                were_hour_thresholds_lowered = True
                hour_threshold -= 0.1 * original_hour_threshold
                hour_threshold_singletons -= 0.1 * original_hour_threshold_singletons

        # Raising warning if thresholds had to be modified
        if were_hour_thresholds_lowered:
            # TODO add warning to inform user that thresholds should be changed
            warn("hour_threshold and hour_threshold_singletons have been lowered to {0} and {1}, respectively".
                 format(round(hour_threshold,2), round(hour_threshold_singletons, 2)))
    
        # last updates in streamInfo  --->
        # zero frequency items in fields "relatedPostFreq" and text frequency field are removed,
        # item indexes are removed and shifted accordingly
        index_vs_freq_fields = {
            "relatedPostIndexes": ["relatedPostFreq"],
            "textTermIndexes": ["textDF", "textTFInitiating", "textTFConstrained"]  # "textDF" must be first
        }
        for index_field, freq_fields in index_vs_freq_fields.items():
            freq_field_count = 0
            for freq_field in freq_fields:
                freq_field_count += 1
                # ids of items to remove are identified
                ids_to_remove = []
                for item_id, count in active_stream["streamInfo"][freq_field].items():
                    if count == 0:
                        ids_to_remove.append(item_id)
                # indexes of removed items are identified
                indexes_removed = []
                for item_id in ids_to_remove:
                    # items are removed from index field only if first freq field processed
                    if freq_field_count == 1:
                        indexes_removed.append(active_stream["streamInfo"][index_field].pop(item_id))
                    # items are removed from frequency field
                    del active_stream["streamInfo"][freq_field][item_id]
                # remaining indexes are shifted only if first freq field processed
                if freq_field_count == 1:
                    indexes_removed = np.asarray(indexes_removed)
                    for item_id, count in active_stream["streamInfo"][index_field].items():
                        active_stream["streamInfo"][index_field][item_id] -= np.count_nonzero(indexes_removed < count)
                # Former code:
                # for index in sorted(indexes_removed, reverse=True):
                #     for item in active_stream["streamInfo"][index_field].keys():
                #         if active_stream["streamInfo"][index_field][item] > index:
                #             active_stream["streamInfo"][index_field][item] -= 1
    
    return segment_inactive_clusters
