
# Overall documentation for code in CoDyClust


## Functions

For now, the functions in CoDyClust do not validate values given to arguments.

A call graph for functions in CoDyClust can be found at the end of the document.

### process_stream_from_json.py and process_stream_from_json_2.py:

Function to run the complete clustering approach on a stream simulated with data read from a local JSON file
(revisited cluster archiving in process_stream_from_json_2.py)
```
> process_stream_from_json
or
> process_stream_from_json_2
```

### select_hyperparameters.py:

Function for automatic tuning of the clustering method hyperparameters
```
> select_hyperparameters
    > get_rolling_mean_smooth
    > get_derivative
    > get_local_maximum_indicator
```

### process_segment.py and process_segment_2.py:

Function to run the complete clustering approach on a stream segment
(revisited cluster archiving in process_segment_2.py)
```
> process_segment
or
> process_segment_2
```

### clustering_approach_functions.py

Functions to implement the clustering approach

```
> add_new_terms_to_aggregated_dict
> update_aggregated_text_fields_for_modified_group
> integrate_new_posts_to_groups
> apply_constraints_to_new_groups
    > add_constrained_group_to_bundle
    > update_clustering_justification
    > merge_bundle_into_another_one
    > update_processing_info_for_old_bundle_merged
> perform_clustering
    > merge_clusters
    > add_group_to_cluster <---\
    > add_bundle_to_cluster ---/

> detect_and_remove_inactive_clusters
or
> remove_clusters
    > remove_one_cluster
```

### initialization_functions.py

Functions for data structure initialization

```
> initialize_processing_info
> initialize_active_stream
> initialize_auto_tuning_results_single_node
> initialize_group
> initialize_bundle
> initialize_cluster
> initialize_inactive_stream
> initialize_segment_inactive_clusters
> initialize_dissimilarity_info
> initialize_hyperparam_grid_nodes
> initialize_stats_per_segment
```

### text_preprocess_functions.py

Text preprocessing functions used to create new features (substrings, representative substrings, extracted URLs and text terms):

```
                      +---------------------------+
> get_substrings ---> | > remove_rt_youtube_intro |
                      | > split_post              |                   /-----------\
                      +--------------+------------+------------------/------+      |
> get_representative_substrings ---> | > normalize_text_preliminarily <-----|--\   |
                                     | > identify_representative_substrings |   |  |
                 +-------------------+----------+---------------------------+   |  |
                 | > recombine_substrings ------|------------------------------/   |
> get_terms ---> | > prepare_for_tokenization   |                                  |
                 | > remove_punct_from_tokens --|---> get_regex_punctuation <-----/
                 +------------------------------+
```

Functions `get_substrings`, `get_representative_substrings` and `get_terms` are called by function `integrate_new_posts_to_groups`.


### comparison_functions.py

Functions called to evaluate dissimilarity (sometimes even distance) and similarity measures between units potentially containing many groups

```
> get_related_posts_match_matrix
> get_informal_reposts_match_matrix
    > get_groups_to_iter_over
> identify_units_to_merge_from_match_matrix
> get_unit_representations
> get_dissimilarities_between_units
```

#### single_unit_representation_functions.py

Functions to obtain a representation for a single unit, called by get_unit_representations

```
> get_representation (calls one of the following function:)
    > get_tfidf_representation
    > get_btf_representation
```

#### many_pairs_dissimilarity_functions.py

Functions to obtain the dissimilarity for a many pairs of units, called by get_dissimilarities_between_units

```
> get_pairwise_dissimilarities (calls one of the following function:)
    > get_cosine_dissimilarities
    > get_jaccard_distances_from_btf
> get_intersection_sizes
```

### cluster_validity_functions.py

Functions to compute cluster validity indexes

```
> get_cluster_validity_indexes
    > get_silhouette
    > get_simplified_silhouette
    > get_generalized_calinski_harabasz
    > get_modified_davies_bouldin
    > get_generalized_dunn
```

### cluster_exploration_functions.py

Functions to aggregate fields from groups in a cluster.

```
> get_sample_sentence
> get_fields_related_to_date_time
> get_authors
> get_text_terms

> get_languages -------\
> get_texts             |
> get_hashtags          | ¯¯¯¯¯\
> get_mentionedAuthors  |       |
> get_urls ------------/        |
    > get_simple_count_field <-/
```

### arrival_model_functions.py:

Functions to fit models on arrivals
```
> get_activity_probability
    > locate_peak
    > get_mle
        > get_mle_h_inter
        > get_mle_h
        > get_mle_pl
        > get_mle_plec
            > nll_plec
    > get_pn
    > get_pa
        > get_pa_h
        > get_pa_pl
```


## Sequence of function calls

When calling the upper level function process_segment to process a stream segment,
lower level functions are called in this order:

### Phase A - Pre-clustering

**Step 1** Updating groups:

`integrate_new_posts_to_groups` is called  
so posts in current_segment belonging to groups of reposts already clustered are added to those groups 
(except for the first segment) and new groups are created for other posts in the segment  
(post count and term related fields in streamInfo are updated during this step);  
this function calls: 
- `initialize_group`;
- `get_representative_substrings`, this function calls:
    - `normalize_text_preliminarily`, this function calls:
        - `get_regex_punctuation`,
    - `identify_representative_substrings`;
- `get_substrings`, this function calls:
    - `remove_rt_youtube_intro` and
    - `split_post`;
- `get_terms`, this function calls:
    - `recombine_substrings`, this function calls:
        - `normalize_text_preliminarily`, this function calls:
            - `get_regex_punctuation`,
    - `prepare_for_tokenization`,
    - `remove_punct_from_tokens`, this function calls:
        - `get_regex_punctuation`;
    - `update_aggregated_text_fields_for_modified_group`, this function calls:
        - `add_new_terms_to_aggregated_dict`;
    - `add_new_terms_to_aggregated_dict`.

**Step 2** Updating bundles:

`apply_constraints_to_new_groups` is called  
so bundles are formed according to must-link constrains (related posts through replying, quoting or referring,
and, if requested, informal reposts) are updated with posts from current_segment;  
this function calls: 
- `get_related_posts_match_matrix`, this function calls:
    - `get_intersection_sizes`;
- `identify_units_to_merge_from_match_matrix`;
- `initialize_bundle`;
- `add_group_to_bundle`;
- `update_clustering_justification`;
- `merge_bundle_into_another_one`;
- `update_processing_info_for_old_bundle_merged`;
- `get_informal_reposts_match_matrix`.

### Phase B - Clustering

**Step 3** Clustering:

`perform_clustering` is called (many times per segment during auto-tuning)  
to perform dissimilarity-based clustering starting with not new bundles from current_segment and 
active clusters (except for the first segment);  
this function calls: 
- `update_aggregated_text_fields_for_modified_group`, this function calls:
    - `add_new_terms_to_aggregated_dict`;
- `identify_units_to_merge_from_match_matrix`;
- `merge_clusters`;
- `add_group_to_cluster`, this function calls:
    - `add_new_terms_to_aggregated_dict`;
- `get_unit_representations`, this function calls:
    - `get_representation`, this function calls:
        - `get_btf_representation` or 
        - `get_tfidf_representation`;
- `get_dissimilarities_between_units`, this function calls:
    - `get_pairwise_dissimilarities`, this function calls:
        - `get_jaccard_distances_from_btf` or 
        - `get_cosine_dissimilarities`;
- `initialize_cluster`;
- `add_bundle_to_cluster`, this function calls:
    - `add_group_to_cluster`, this function calls:
        - `add_new_terms_to_aggregated_dict`.
        
### Phase C - Post-Clustering

**Step 4** Detecting inactivity:
    
`detect_and_remove_inactive_clusters` is called  
to detect and remove inactive clusters;  
this function calls:
- `initialize_segment_inactive_clusters`.

After revision of the cluster archiving method :

**Step 4** Controlling data volume:

`remove_clusters` is called  
to detect and remove inactive clusters;  
this function calls:
- `initialize_segment_inactive_clusters`;
- `remove_one_cluster`;
- `get_activity_probability`, this function calls:
    - `locate_peak`;
    - `get_mle`, this function calls:
        - `get_mle_h_inter` or
        - `get_mle_h` or
        - `get_mle_pl` or
        - `get_mle_plec`, this function calls:
            - `nll_plec`;
    - `get_pn` or
    - `get_pw`, this function calls:
        - `get_pw_h` or
        - `get_pw_pl`.


## Data structures used by these functions

Results produced by functions in CoDyClust are stocked in 
three Python dictionaries:
- `current_segment` containing:
     - `'posts'`: list of posts in current segment and 
     - `'processingInfo'`: dict with information about the processing to pass from one step to another;
- `active_stream` containing sub-dictionaries:
    - `'groups'`: groups belonging to an active clusters,
    - `'bundles'`: bundles belonging to an active clusters,
    - `'clusters'`: active clusters,
    - `'relations'`: relations table for active groups, bundles and clusters,
    - `'streamInfo'`: for global information about the active part of the stream,
    - `'autoTuningClusterings'`: clusters and relations for nodes in the grid search during
                                 automatic tuning of the clustering method's hyperparameters
                                 (present only during auto-tuning period);
- `'inactive_stream_info'`: for global information about the inactive part of the stream.

For all the dictionaries listed above, let's call a key:value pair a field. 
The name of the field is the key and the field's content is the value. 
Functions in CoDyClust need the 
right field names and formats to work properly.
    
The sub-dictionaries `'groups'`, `'bundles'` and `'clusters'` all have the same format: `{(unitId:{})*}`.
This means that each (key:value) pair in those sub-dictionaries is a unit (group, bundle or cluster), 
identified by the key, represented by a dictionary containing many features described above.
A data structure diagram summarizing the information in this section can also be found at the end of the document.

Moreover, the inactive part of the stream is archived by being appended to the following data structures:
- `'archived_groups'`: groups belonging to an inactive clusters,
- `'archived_bundles'`: bundles belonging to an inactive clusters,
- `'archived_clusters'`: inactive clusters and
- `'archived_relations'`: relations table for inactive groups, bundles and clusters.
- `'auto_tuning_clusterings'`: at the end of the auto-tuning period, `active_stream['autoTuningResults']`
                               is moved here.

The structures `'archived_groups'`, `'archived_bundles'`, `'archived_clusters'`, `'archived_relations'` have the same 
format as the sub-dictionaries with an equivalent name (`archived_` removed) in `active_stream`.


#### Legend:

```
- format: format description in which
    - "" = string
    - # = number (int or float)
    - bool = True or False
    - [] = Python list
    - {} = Python dict
    - {()*} = Python dict in which each (key:value) pair has the same structure
    - ? = format might vary
- content: content description
- writing: for a field in a dict, enumeration of functions in codyclust
           (omitting functions in cluster_aggregation_functions.py) potentially modifying the field's content
- reading: for a field in a dict, enumeration of functions in codyclust
           (omitting functions in cluster_aggregation_functions.py) reading the field's content
```

### Sub-dictionaries documentation:

The field called `'posts'` in the dictionary `current_segment` is a list. Each element of this list is a 
dictionary representing a post in the current segment. Fields in a post's dictionary are not described above, 
but are enumerated in the data structure diagram in appendix.

#### `'processingInfo'`

```
- 'modifiedGroups':
    - format:  {("": {})*}
    - content: dict of (key:value) pairs, one pair per modified group, with key = group id, 
               value = dict with these fields (fields preceded by ~ are included only if applicable):
        - 'newPostIds': list containing ids of the new posts added to the group;
        - 'wasInitiatingStatusModified': True if initiating status was modified, False otherwise
        ~ 'removedRelatedPostIds' : list containing ids of related posts removed from 'relatedPostIds'
        ~ 'addedRelatedPostIds' : list containing ids of related posts added to 'relatedPostIds'
        ~ 'removedTermFreqInText' : dict of term:freq removed from 'termFreqInText'
        ~ 'addedTermFreqInText' : dict of term:freq added to 'termFreqInText'
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups, apply_constraints_to_new_groups, perform_clustering
- 'newGroupIds':
    - format:  [""]
    - content: list containing ids of new groups
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups, apply_constraints_to_new_groups, perform_clustering, 
               get_informal_reposts_match_matrix
- 'modifiedBundles':
    - format:  {("": {})*}
    - content: dict of (key:value) pairs, one pair per modified bundle, with key = bundle id, 
               value = dict with these fields, if applicable:
        ~ 'mergedBundleIds' : list containing ids of old bundles merged into the bundle
        ~ 'newGroupIdsInBundle' : list containing ids of new groups added to the bundle
    - writing: apply_constraints_to_new_groups
    - reading: apply_constraints_to_new_groups, perform_clustering, get_informal_reposts_match_matrix
- 'newBundles':
    - format:  {("": [])*}
    - content: dict of (key:value) pairs, one pair per new bundle, with key = bundle id, 
               value = list containing ids of groups (necessarily new) in the bundle
    - writing: apply_constraints_to_new_groups
    - reading: apply_constraints_to_new_groups, perform_clustering, get_informal_reposts_match_matrix
```

#### `'groups'`, `'bundles'`, `'clusters'`, `'archived_groups'`, `'archived_bundles'` and `'archived_clusters'`

All these dictionaries have the same structure.

```
- format: {("": {})*}
- content: dict of (key:value) pairs (one pair for each unit) with
    - key = group, bundle or cluster id,
    - value = dict containing group, bundle or cluster data
```

##### single group (active or inactive)

A dict structure for a single group in `'groups'` or `'archived_groups'` has the following fields:

```
- 'groupId':
    - format:  ""
    - content: group id (extracted from post)
    - writing: initialize_group
    - reading: apply_constraints_to_new_groups, perform_clustering
- 'postCountInGroup':
    - format:  #
    - content: number of posts in group
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups, perform_clustering, get_tfidf_representation
- 'isOriginalInGroup':
    - format: bool
    - content: True if the original post is in the group, False otherwise
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups
- 'text':
    - format:  ""
    - content: group's text from the original post
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups, perform_clustering
- 'isTextFromOriginal':
    - format: bool
    - content: True if the the text of the group is the text of the original post, False otherwise
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups
- 'textSubstrings':
    - format:  [""]
    - content: list of formatted text substrings used to identify groups looking like reposts
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups, get_informal_reposts_match_matrix
- 'termFreqInText':
    - format:  {("": #)*}
    - content: dict of (key:value) pairs (one pair for each unique term in group text) with
        - key = term,
        - value = term frequency (tf) in group text, defined as the number of occurrences in original post,
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups, perform_clustering, 
               get_tfidf_representation, get_btf_representation
- 'language':
    - format:  ""
    - content: language of the group's text
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups
- 'hashtags':
    - format:  [""]
    - content: list of hashtags in the group's original post or the post containing the most information
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups
- 'mentionedAuthors':
    - format:  [""]
    - content: list of names of authors mentioned in the group's original post or the post containing the most information
     - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups
- 'expandedUrls':
    - format:  [""]
    - content: list of once expanded urls in the group's original post or the post containing the most information
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups
- 'inReplyToStatusId':
    - format:  ""
    - content: an empty string if the group's original post is not a reply,
               otherwise the id of the post replied to by the group's original post
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups,
- 'quotedStatusId':
    - format:  ""
    - content: an empty string if the group's original post is not a quote post,
               otherwise the numerical id of the post quoted by the group's original post
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups,
- 'referredPostIds':
    - format:  [""]
    - content: list containing the ids of the posts (rarely more than one) referred by the group, 
               empty if the group's original post does not informaly refer to any post
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups
- 'relatedPostIds':
    - format:  [""]
    - content: list containing the ids of the posts related to the group (never empty)
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups, get_related_posts_match_matrix
- 'isInitiating':
    - format:  bool
    - content: True if the group initiates a conversation (therefore will not be forced into a cluster
               under a must-link constraint), False otherwise
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups, perform_clustering,
               get_representation, get_tfidf_representation, get_btf_representation,
               get_silhouette_index, get_davies_bouldin_index
- 'postSpecifics':
    - format:  {("": {})*}
    - content: content: dict of (key:value) pairs, one pair per post in the group, with key = post id, 
      value = dict with these fields:
        - 'postId': post id ("")
        - 'normalizedDateTime': publication normalized date time (#)
        - 'postCoordinates': geographical coordinates (longitude, latitude) as reported by the application used to publish the post ([#, #] or None)
        - 'authorId': author's id ("")
        - 'authorName': author's name ("")
        - 'authorLocation': author's profile location ("" or None)
    - writing: integrate_new_posts_to_groups
    - reading: integrate_new_posts_to_groups, perform_clustering
```

##### single bundle (active or inactive)

A dict structure for a single bundle in `'bundles'` or `'archived_bundles'` has the following fields:

```
- 'bundleId':
    - format:  ""
    - content: bundle id ("bundle|" + str(segment_normalized_date_time) + "|" + min(group_ids).split("_")[0])
    - writing: initialize_bundle
    - reading: apply_constraints_to_new_groups, perform_clustering
- 'groupCountInBundle':
    - format:  #
    - content: number of groups in bundle
    - writing: apply_constraints_to_new_groups
    - reading: apply_constraints_to_new_groups, perform_clustering, get_tfidf_representation
- 'groupIdsInBundle':
    - format: [""]
    - content: list containing ids of groups in bundle
    - writing: apply_constraints_to_new_groups
    - reading: apply_constraints_to_new_groups, perform_clustering, detect_and_remove_inactive_clusters,
               get_informal_reposts_match_matrix, get_unit_representations, get_silhouette_index, get_davies_bouldin_index
- 'relatedPostFreqInBundle':
    - format:  {("": #)*}
    - content: dict of (key:value) pairs (one pair for each unique related post in bundle) with
        - key = post id,
        - value = number of groups in the bundle having the post in its relatedPostIds field
    - writing: apply_constraints_to_new_groups
    - reading: apply_constraints_to_new_groups, detect_and_remove_inactive_clusters, get_related_posts_match_matrix
- 'clusteringJustification':
    - format:  {("": [""])*}
    - content: dict of (key:value) pairs, one pair per segment that had an impact on the bundle, with
        - key = segment date time,
        - value = list of strings explaining constrains that have influenced the bundle formation, if any;
                  strings have the following format:
                  ["group"("s")] + unit_id(s) + "was"|"were" + "added to"|"merged into" +
                  bundle_id + "due to a constraint for" + "related posts"|"informal reposts"
    - writing: apply_constraints_to_new_groups
    - reading: apply_constraints_to_new_groups, perform_clustering
```

##### single cluster (active or inactive)

A dict structure for a single cluster in `'clusters'` or `'archived_clusters'` has the following fields:

```
- 'clusterId':
    - format:  ""
    - content: cluster id ("cluster|" + str(segment_normalized_date_time) + "|" + min(bundle_ids).split("|")[2])
    - writing: initialize_cluster
    - reading: perform_clustering, detect_and_remove_inactive_clusters
- 'postCountInCluster':
    - format:  #
    - content: number of posts in the cluster
    - writing: perform_clustering
    - reading: perform_clustering, detect_and_remove_inactive_clusters
- 'groupCountInCluster':
    - format:  #
    - content: number of groups in the cluster
    - writing: perform_clustering
    - reading: perform_clustering, get_davies_bouldin_index
- 'bundleCountInCluster':
    - format:  #
    - content: number of bundles in the cluster
    - writing: perform_clustering
    - reading: perform_clustering
- 'bundleIdsInCluster':
    - format: [""]
    - content: list containing ids of bundles in cluster
    - writing: perform_clustering
    - reading: perform_clustering, detect_and_remove_inactive_clusters, get_unit_representations,
               get_silhouette_index, get_davies_bouldin_index
- 'sortedNormalizedDateTimes':
    - format:  [#]
    - content: list of publication date times for every post in cluster, sorted in ascending order
               (first = oldest, last = latest)
    - writing: perform_clustering, detect_and_remove_inactive_clusters
    - reading: perform_clustering, detect_and_remove_inactive_clusters
- 'textTFInitiatingInCluster':
    - format:  {("": #)*}
    - content: dict of (key:value) pairs (one pair for each unique term in cluster) with
        - key = term,
        - value = total number of occurrences in groups initiating a conversation (therefore unconstrained)
                  belonging to the cluster (group contribution = group['termFreqInText'][term]*group['postCountInGroup'])
    - writing: perform_clustering
    - reading: perform_clustering, get_tfidf_representation, get_btf_representation   
- 'textTFConstrainedInCluster':
    - format:  {("": #)*}
    - content: dict of (key:value) pairs (one pair for each unique term in cluster) with
        - key = term,
        - value = total number of occurrences in groups not initiating a conversation belonging to the cluster 
                  (group contribution = group['termFreqInText'][term]*group['postCountInGroup'])
    - writing: perform_clustering
    - reading: perform_clustering, get_tfidf_representation, get_btf_representation, get_davies_bouldin_index   
- 'textDFInCluster':
    - format:  {("": #)*}
    - content: dict of (key:value) pairs (one pair for each unique term in cluster) with
        - key = term,
        - value = number of posts (in constrained groups or not) in cluster containing the term, 
                  = term's Document Frequency (DF) within cluster only, not in whole corpus
    - writing: perform_clustering
    - reading: perform_clustering, detect_and_remove_inactive_clusters   
- 'timeSinceLastArrival':
    - format:  #
    - content: time since last post arrived, on normalizedDateTimes scale
    - writing: detect_and_remove_inactive_clusters
    - reading: -
- 'timeInactivityThreshold':
    - format:  #
    - content: threshold on time since last post (on normalizedDateTimes scale) to declare cluster inactive
    - writing: detect_and_remove_inactive_clusters
    - reading: -
- 'whenArchived':
    - format:  #
    - content: -1 for an active cluster, 
               otherwise normalized date time of the segment that was processed when declared inactive 
    - writing: initialize_cluster, detect_and_remove_inactive_clusters
    - reading: -
- 'clusterHistory':
    - format:  {("": {("": {})*})*}
    - content: dict of (key:value) pairs, one pair per segment that had an impact on the cluster, with
        - key = segment date time,
        - value = dict of (key:value) pairs, one pair per cluster (the cluster, or another cluster eventually
                  merged with the cluster) modified during that segment processing, with
            - key = cluster id,
            - value = dict with one or more of the following ('key': value) pairs, depending on the
                      modification that occurred :
                * Always present :
                    + 'justification': dict of (key, value) pairs, for each modification justified,
                        - key = 'groupsCreation' or 'groupsForced' or 'groupsAdded'
                        - value = list of constraint justifications, if any
                        * Ideas for improvement in : "C:\Users\Sophie\Dropbox\MesDossiers\ProjetDoctorat\DeveloppementMethodeCode\clusterHistoryDescription.txt"
                * In case of first cluster creation
                    + 'groupsCreation': dict of (key, value) pairs, for each group in the new cluster, with
                        - key = group_id of a group in cluster,
                        - value = text (sentence) for that group
                * In case of reposts added :
                    + 'groupsReposts': list of group ids for the groups to which belong the reposts added
                * In case of groups added because of constraints
                    + 'groupsForced': dict of (key, value) pairs, for each group constrained to be in the
                                      cluster, with
                        - key = group_id of a group added to cluster,
                        - value = text (sentence) for that group
                    + 'clustersForced': list of cluster ids for clusters constrained to be merged into cluster
                * In case of groups added during the clustering phase
                    + 'groupsAdded' = dict of (key, value) pairs, for each group added to the cluster, with
                        - key = group_id of a group added to cluster,
                        - value = text (sentence) for that group
                    + 'clustersAdded': list of cluster ids for clusters merged into cluster, if any
    - writing: perform_clustering
    - reading: -
- 'clusterHistorySummary':
    - format:  {("": {("": "")*})*}
    - content: dict of (key:value) pairs, one pair per segment that had an impact on the cluster, with
        - key = segment date time,
        - value = dict of (key:value) pairs, one pair per cluster (the cluster, or another cluster eventually
                  merged with the cluster) modified during that segment processing, with
            - key = cluster id,
            - value = "# bundles = " + str(cluster["bundleCountInCluster"]) +
                      ", # groups = " + str(cluster["groupCountInCluster"]) +
                      ", # posts = " + str(cluster["postCountInCluster"])
    - writing: perform_clustering
    - reading: -
```

#### `'relations'`

```
- format:  2D numpy array of ""
- content: relational table with one row per group in the active stream, 
           the first column (index 0) contains the group id,
           the second column (index 1) contains the id of the bundle to which the group belongs,
           the third column (index 2) contains the id of the cluster to which the group belongs
- writing: apply_constraints_to_new_groups, perform_clustering, detect_and_remove_inactive_clusters
- reading: apply_constraints_to_new_groups, perform_clustering, detect_and_remove_inactive_clusters, 
           integrate_new_posts_to_groups, get_silhouette_index
```

#### `'streamInfo'`

A dict structure to stock global stream information (active part only) with the following fields:

```
- 'algorithmConfiguration':
    - format:  {"sizeFirstSegment": #, "sizeOtherSegments": #,   "detectInformalReposts": bool, 
                "constrainedGroupsWeight": #, "dissimilarityId": "", "clusteringMethod": "", 
                "methodHyperparamTuning": {}}
    - content: description of the segment-incremental clustering algorithm configuration
    - writing: initialize_active_stream, process_stream_from_json
    - reading: process_stream_from_json
- 'normalizedDateTimeLastSegment':
    - format:  #
    - content: normalized date time when the last segment processing started or,
               when simulating a stream, normalized date time of the most recent post in the last segment
    - writing: process_segment
    - reading: apply_constraints_to_new_groups, perform_clustering, detect_and_remove_inactive_clusters
- 'dateTimeLastSegment':
    - format:  ""
    - content: same as normalizedDateTimeLastSegment, but in non normalized data time format
    - writing: process_segment
    - reading: -
- 'postCount':
    - format:  #
    - content: total number of posts in active clusters
    - writing: integrate_new_posts_to_groups, detect_and_remove_inactive_clusters
    - reading: detect_and_remove_inactive_clusters, get_tfidf_representation, process_stream_from_json
- 'textTermIndexes':
    - format:  [{"": #}]
    - content: dict of (key:value) pairs (one for each term in stream, from any active or inactive cluster) with
        - key = term,
        - value = index for term in document-term matrix for dissimilarity computation (column number, starting at 0)
    - writing: update_stream_term_info_with_new_posts, detect_and_remove_inactive_clusters
    - reading: update_stream_term_info_with_new_posts, detect_and_remove_inactive_clusters, 
               get_unit_representations, get_silhouette_index, get_davies_bouldin_index
- 'textTFInitiating':
    - format:  {("": #)*}
    - content: dict of (key:value) pairs (one pair for each unique term in cluster) with
        - key = term,
        - value = total number of occurrences in groups initiating a conversation (therefore unconstrained)
                  belonging to any active cluster (group contribution = group['termFreqInText'][term]*group['postCountInGroup'])
    - writing: update_stream_term_info_with_new_posts, detect_and_remove_inactive_clusters
    - reading: update_stream_term_info_with_new_posts, detect_and_remove_inactive_clusters   
- 'textTFConstrained':
    - format:  {("": #)*}
    - content: dict of (key:value) pairs (one pair for each unique term in cluster) with
        - key = term,
        - value = total number of occurrences in groups not initiating a conversation belonging to any 
                  active cluster (group contribution = group['termFreqInText'][term]*group['postCountInGroup'])
    - writing: update_stream_term_info_with_new_posts, detect_and_remove_inactive_clusters
    - reading: update_stream_term_info_with_new_posts, detect_and_remove_inactive_clusters  
- 'textDF':
    - format:  [{"": #}]
    - content: dict of (key:value) pairs (one for each term in stream, from any active or inactive cluster) with
        - key = term,
        - value = number of posts in active clusters containing the term
    - writing: update_stream_term_info_with_new_posts, detect_and_remove_inactive_clusters
    - reading: update_stream_term_info_with_new_posts, detect_and_remove_inactive_clusters, get_tfidf_representation
- 'relatedPostIndexes':
    - format:  [{"": #}]
    - content: dict of (key:value) pairs (one pair for each unique related post in stream) with
        - key = post id,
        - value = index for the post in the document-post matrix (column number, starting at 0) constructed
                  to identify groups forced to be together according to the related posts constrain
    - writing: apply_constraints_to_new_groups, detect_and_remove_inactive_clusters
    - reading: apply_constraints_to_new_groups, get_related_posts_match_matrix, detect_and_remove_inactive_clusters
- 'relatedPostFreq':
    - format:  [{"": #}]
    - content: dict of (key:value) pairs (one pair for each unique related post in stream) with
        - key = post id,
        - value = number of groups in active clusters having the post in its relatedPostIds field
    - writing: apply_constraints_to_new_groups, detect_and_remove_inactive_clusters
    - reading: apply_constraints_to_new_groups, detect_and_remove_inactive_clusters
- 'autoTuningOptimResults':
    - format:  {"aggRatioPerNode": {}, "cviPerNode": {}, "selectedNodeIds": []}
    - content: trace of the hyperparameters automatic tuning results
    - writing: initialize_active_stream, select_hyperparameters
    - reading: -
```

#### `'autoTuningClusterings'`

Clusters and relations for nodes in the grid search during automatic tuning of the clustering method's hyperparameters
(moved to archive when auto-tuning is done). A node represents a combination of hyperparameter values.

```
- format: {("": {})*}
- content: dict of (key:value) pairs (one pair for each node) with
    - key = node id (e.g. "eps: 0.8, min_samples: 5"),
    - value = dict containing the sub-dictionaries 'hyperparamValues' (format: {(paramName: paramValue)*}), 
              'clusters' and relations (both formatted as in main `'active_stream'`).
- writing: process_stream_from_json, process_segment, perform_clustering
- reading: process_stream_from_json, perform_clustering, get_unit_representations, 
           get_silhouette_index, get_davies_bouldin_index
```

### `'inactive_stream_info'`

A dict structure to stock global information about the inactive part of the stream, with the following fields:

```
- 'postCountInactive':
    - format:  #
    - content: total number of posts in inactive clusters
    - writing: detect_and_remove_inactive_clusters
    - reading: detect_and_remove_inactive_clusters, process_stream_from_json
- 'textTFInitiatingInactive':
    - format:  {("": #)*}
    - content: dict of (key:value) pairs (one pair for each unique term in cluster) with
        - key = term,
        - value = total number of occurrences in groups initiating a conversation (therefore unconstrained)
                  belonging to any inactive cluster (group contribution = group['termFreqInText'][term]*group['postCountInGroup'])
    - writing: detect_and_remove_inactive_clusters
    - reading: detect_and_remove_inactive_clusters   
- 'textTFConstrainedInactive':
    - format:  {("": #)*}
    - content: dict of (key:value) pairs (one pair for each unique term in cluster) with
        - key = term,
        - value = total number of occurrences in groups not initiating a conversation belonging to any 
                  inactive cluster (group contribution = group['termFreqInText'][term]*group['postCountInGroup'])
    - writing: detect_and_remove_inactive_clusters
    - reading: detect_and_remove_inactive_clusters  
- 'textDFInactive':
    - format:  [{"": #}]
    - content: dict of (key:value) pairs (one for each term in stream, from any active or inactive cluster) with
        - key = term,
        - value = number of posts in inactive clusters containing the term
    - writing: detect_and_remove_inactive_clusters
    - reading: detect_and_remove_inactive_clusters
```

## Potential code improvement

Potential improvement avenues for the code in CoDyClust:

- Creating new classes designed to stock group, bundle, cluster or stream information.
- Validating values passed to arguments.

