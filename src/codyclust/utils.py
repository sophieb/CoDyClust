# User functions

import logging
from datetime import datetime, timezone, UTC
import json
import os
import numpy as np
from scipy.sparse import csr_matrix

logger = logging.getLogger('Utils')


# To have a JSON encoder able to serialize sets and ndarray
# Source : https://stackoverflow.com/questions/8230315/how-to-json-serialize-sets
# Added feature : able to serialize np.bool_
class SetEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, set):
            return list(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.int32):
            return int(o)
        if isinstance(o, np.int64):
            return int(o)
        return json.JSONEncoder.default(self, o)
    

class Utils(object):
    @staticmethod
    def convert_timestamp_to_date(timestamp):
        return datetime.fromtimestamp(timestamp / 1e3, tz=UTC).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + "+00:00"

    @staticmethod
    def convert_date_to_timestamp(date):
        return datetime.strptime(date, '%Y-%m-%dT%H:%M:%S').replace(tzinfo=timezone.utc).timestamp() * 1e3

    @staticmethod
    def convert_created_at_to_timestamp(created_at_date):
        return datetime.strptime(created_at_date,'%a %b %d %H:%M:%S +0000 %Y').replace(tzinfo=timezone.utc).timestamp() * 1e3

    @staticmethod
    def time_difference_in_minutes(start_timestamp, end_timestamp):
        return float(end_timestamp - start_timestamp) / float(1e3 * 60)

    @staticmethod
    def flatten_list(outer_list):
        return [val for sublist in outer_list for val in sublist]

    @staticmethod
    def combine_field_per_group_in_flatten_list(cluster, field_name):
        outer_list = [cluster["groups"][group_id][field_name] for group_id in cluster["groups"].keys()]
        return Utils.flatten_list(outer_list)

    @staticmethod
    def combine_dict_field_per_group_in_flatten_list(cluster, field_name):
        outer_list = [cluster["groups"][group_id][field_name].values() for group_id in cluster["groups"].keys()]
        return Utils.flatten_list(outer_list)

    @staticmethod
    def convert_counter_to_list_of_dict(counter, field_name):
        list_of_dict = []
        for element in counter.keys():
            list_of_dict.append({
                field_name: element,
                "count": counter[element]
            })
        return list_of_dict

    @staticmethod
    def read_dict_safely(dico, *args):
        if dico is None:
            return None
        elif isinstance(dico, dict):
            if len(args) == 1:
                return dico.get(args[0], None)
            else:
                return Utils.read_dict_safely(dico.get(args[0], None), *args[1:])
        else:
            return dico

    @staticmethod
    def read_dict_safely_into_str(dico, *args):
        rds_out = Utils.read_dict_safely(dico, *args)
        return str() if rds_out is None else str(rds_out)

    @staticmethod
    def make_constraints_list_comparable(list_of_lists):
        return sorted([sorted(x) for x in list_of_lists])

    @staticmethod
    def transform_dissimilarity_matrix_to_vector_index(n, i, j):
        """
        Function to transform a pair of indexes in dissimilarity matrix format to
        the corresponding index in dissimilarity vector format

        :param n: the number of units in the dissimilarity matrix or vector
        :type n: int
        :param i: line index
        :type i: int
        :param j: column index
        :type j: int

        :return: corresponding index in dissimilarity vector format
        :rtype: int
        """

        # Not verified because this function is internal, but these constraints should be met
        # i integer in {0, ..., n-2}
        # j integer in {i+1, ..., n-1}
        # n integer > 1
        return int(n * i - i * (i + 1) / 2 + j - i - 1)

    @staticmethod
    def read_one_line_json(file_name):
        with open(file_name, encoding="utf8") as data_file:
            data = json.load(data_file)
        return data

    @staticmethod
    def read_multi_line_json(file_name):
        data = []
        with open(file_name, mode='r', encoding="utf8") as file:
            line = file.readline()
            while line:
                dico = json.loads(line)
                new_dico = dico['_source'].copy()
                new_dico['_id'] = dico['_id']
                data.append(new_dico)
                line = file.readline()
        return data

    @staticmethod
    def read_folder(folder_path):
        for root, dirs, files in os.walk(folder_path):
            files.sort()
            print(files)
            for file in files:
                if 'json' in file:
                    data = Utils.read_multi_line_json(os.path.join(root, file))
                    data.sort(key=lambda t: t['normalizedDateTime'])
                    yield data

    @staticmethod
    def write_dict(dict_to_write, file_name, mode="w"):
        # write to JSON file
        with open(file_name, mode, encoding="utf8") as out_file:
            if "a" in mode:                                                 # If append mode asked for
                if dict_to_write:                                           # Nothing written if dict_to_write is empty
                    out_file.seek(0, 2)                                     # Go to the end of file
                    if out_file.tell() == 0:                                # Check if file is empty
                        json.dump(dict_to_write, out_file, cls=SetEncoder)  # Dump dictionary with all clusters
                    else:                                                   # If file is not empty
                        out_file.seek(0, 2)                                 # Go to the end of file
                        out_file.seek(out_file.tell()-1, 0)                 # Go before last character in file
                        out_file.truncate()                                 # Remove last character ("}")
                        out_file.write(', ')                                # Write separator
                        for key, value in dict_to_write.items():            # Iterate over items in dict_to_write
                            out_file.write('"' + key + '"')                 # Dump key
                            out_file.write(': ')                            # Write separator
                            json.dump(value, out_file, cls=SetEncoder)      # Dump dictionary for a single cluster
                            out_file.write(', ')                            # Write separator
                        out_file.seek(0, 2)                                 # Go to the end of file
                        out_file.seek(out_file.tell()-2, 0)                 # Go before last two characters in file
                        out_file.truncate()                                 # Remove last two characters (", ")
                        out_file.write('}')                                 # Write closing curly bracket
            else:
                json.dump(dict_to_write, out_file, cls=SetEncoder)
    # Modification of a solution proposed in :
    # https://stackoverflow.com/questions/12994442/appending-data-to-a-json-file-in-python
    
    @staticmethod
    def build_csr_matrix(index_vs_value_all_rows, shape=None):
        """
        Function to transform an index_vs_value_all_units in a sparse csr matrix
        https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html#scipy.sparse.csr_matrix

        :param index_vs_value_all_rows: list in which an element corresponds to a row in the matrix to build,
                                     each element is a dict containing the non-zero values in the corresponding row
                                     in the format (key = index of the column for the value, value = value)
        :type index_vs_value_all_rows: list[dict[int, bool or int or float]]
        :param shape shape of the output sparse matrix (useful when the last columns could contain only zero values)
        :type shape tuple[int]

        :return: sparse matrix with one row per element in index_vs_value_all_rows
        :rtype: csr_matrix
        """
        indptr = [0]
        indices = []
        data = []
        for one_row_dict in index_vs_value_all_rows:
            for col_index, value in one_row_dict.items():
                indices.append(col_index)
                data.append(value)
            indptr.append(len(indices))
        return csr_matrix((data, indices, indptr), shape=shape)

    # not used in code since bundles contain a field groupIdsInBundle, but might be useful while testing
    @staticmethod
    def get_group_ids_for_bundle_id(bundle_id, relations):
        return relations[:, 0][relations[:, 1] == bundle_id].tolist()
    
    # not used in code since bundles contain a field groupIdsInBundle and clusters contain a field bundleIdsInCluster,
    # but might be useful while testing
    @staticmethod
    def get_group_ids_for_cluster_id(cluster_id, relations):
        return relations[relations[:, 2] == cluster_id, 0].tolist()

    @staticmethod
    def get_bundle_id_for_group_id(group_id, relations):
        return str(relations[relations[:, 0] == group_id, 1].item())

    # not used in code since clusters contain a field bundleIdsInCluster, but might be useful while testing
    @staticmethod
    def get_bundle_ids_for_cluster_id(cluster_id, relations):
        return list(set(relations[relations[:, 2] == cluster_id, 1]))
    
    @staticmethod
    def get_cluster_id_for_group_id(group_id, relations):
        return str(relations[relations[:, 0] == group_id, 2].item())

    @staticmethod
    def get_cluster_ids_for_bundle_id(bundle_id, relations):
        cluster_ids = set(relations[relations[:, 1] == bundle_id, 2])
        cluster_ids.discard("*"*45)
        return list(cluster_ids)
