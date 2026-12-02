# CoDyClust

Constrained dynamic clustering for microblog streams
        
## Installation

```bash
pip install codyclust
```

The NLTK resources 'punkt' and 'stopwords' are required by the functions 
`get_terms` but are not installed by default. 
Please run the following to download it :
```bash
python -m nltk.downloader punkt stopwords
```

## Modules overview

- process_stream_from_json.py and process_stream_from_json_2.py:
    Function to run the complete clustering approach on a stream simulated with data read from a local json file
    (revisited cluster archiving in process_stream_from_json_2.py)
- process_segment.py and process_segment_2.py:
    Function to run the complete clustering approach on a stream segment
    (revisited cluster archiving in process_segment_2.py)
- select_hyperparameters.py
    Function for automatic tuning of the clustering method hyperparameters
- clustering_approach_functions.py:
    Functions to implement the clustering approach
- initialization_functions.py
    Functions for data structure initialization
- text_preprocess_functions.py:
    Text preprocessing functions
- comparison_functions.py:
    Functions called to evaluate dissimilarity (sometimes even distance) and similarity measures
- single_unit_representation_functions.py:
    Functions to obtain a representation for a single unit, called by get_unit_representations
- many_pairs_dissimilarity_functions.py
    Functions to obtain the dissimilarity for a many pairs of units, called by get_dissimilarities_between_units
- cluster_validity_functions.py:
    Functions to compute internal cluster validity indexes
- cluster_aggregation_functions.py:
    Functions to aggregate fields from groups in a cluster
- arrival_model_functions.py:
    Functions to fit models on arrivals


## Quick Start

ToDo: Add code example here  


## Acknowledgments

This code was developed primarily during Mitacs Accelerate internships in partnership
with Thales Canada.

## Citing CoDyclust

If you use CoDyClust in your work, please cite:

> Baillargeon, S., Duchesne, T., Gagné, C. and Hallé, S. (2026). CoDyClust: Constrained Dynamic Clustering for Microblog Streams. *In preparation*

```bibtex
@article{codyclust2026,
  title   = {{CoDyClust}: A {Python} Constrained Dynamic Clustering for Microblog Streams},
  author  = {Baillargeon, S. and Duchesne, T. and Gagné, C. and Hallé, S.},
  journal = {In preparation},
  year    = {2026}
}
```

## License

This code is licensed under the [MIT License](https://github.com/asmahani/ogboost/blob/main/LICENSE).



