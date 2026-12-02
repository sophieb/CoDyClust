import unittest
import numpy as np
from codyclust.utils import Utils


class UtilsTest(unittest.TestCase):

    def test_convert_timestamp_to_date(self):
        timestamp_in_ms = 1506701309000
        date = Utils().convert_timestamp_to_date(timestamp_in_ms)

        self.assertEqual("2017-09-29T16:08:29.000+00:00", date)

    def test_convert_created_at_to_timestamp(self):
        created_at_date_a = "Thu Feb 02 12:19:18 +0000 2012"
        timestamp_a = Utils().convert_created_at_to_timestamp(created_at_date_a)
        created_at_date_b = "Mon Aug 25 11:57:38 +0000 2014"
        timestamp_b = Utils().convert_created_at_to_timestamp(created_at_date_b)

        self.assertEqual(1328185158000, timestamp_a)
        self.assertEqual(1408967858000, timestamp_b)

    def test_flatten_list(self):
        list_to_flat = [
            ["post1", "post2"],
            ["post3", "post4"]
        ]

        flatted_list = Utils().flatten_list(list_to_flat)

        self.assertEqual(4, len(flatted_list))
        self.assertEqual("post1", flatted_list[0])
        self.assertEqual("post2", flatted_list[1])
        self.assertEqual("post3", flatted_list[2])
        self.assertEqual("post4", flatted_list[3])

    def test_build_csr_matrix(self):
        index_vs_value_all_units = [{1: 3, 0: 2}, {3: 5}, {}, {0: 4}]
        self.assertTrue(np.all(Utils().build_csr_matrix(index_vs_value_all_units).toarray() ==
                               np.array([[2, 3, 0, 0],
                                         [0, 0, 0, 5],
                                         [0, 0, 0, 0],
                                         [4, 0, 0, 0]])))


if __name__ == '__main__':
    unittest.main()
