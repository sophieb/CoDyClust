import unittest
import numpy as np
from codyclust import arrival_model_functions as amf

# https://www.freecodecamp.org/news/how-to-write-unit-tests-for-instance-methods-in-python/

class ArrivalModelTest(unittest.TestCase):

    def setUp(self):
        print("\nRunning setUp method...")
        # First example : Cluster #160 from inactive clusters used in experiments conducted in R
        self.cluster_160 = {
            "sortedNormalizedDateTimes": [
                1538593047000, 1538593137000, 1538593167000, 1538594036000, 1538595294000, 1538595853000, 1538597648000,
                1538597703000, 1538597749000, 1538597783000, 1538597799000, 1538597851000, 1538597965000, 1538597987000,
                1538598159000, 1538598198000, 1538598475000, 1538598554000, 1538598583000, 1538598612000, 1538598697000,
                1538598741000, 1538598871000, 1538599221000, 1538599340000, 1538599780000, 1538599786000, 1538599811000,
                1538599969000, 1538600473000, 1538601254000, 1538601370000, 1538601432000, 1538601782000, 1538613006000,
                1538613114000, 1538613372000, 1538613562000, 1538613676000, 1538613702000, 1538613719000, 1538614104000,
                1538614234000, 1538614244000, 1538614444000, 1538615667000, 1538616347000, 1538616363000, 1538621517000,
                1538622107000, 1538652257000, 1538658078000, 1538670381000
            ],
            "timeSinceLastArrival": 172969000
        }
        self.arrivals_160 = amf.get_arrivals(normalized_date_times=self.cluster_160["sortedNormalizedDateTimes"])
        self.t_peak_160 = amf.locate_peak(sorted_arrivals_hours=self.arrivals_160, bandwidth_method="SJ")
        self.arrivals_to_model_160 = amf.adjust_arrivals(
            sorted_arrivals_hours=self.arrivals_160[self.arrivals_160 >= self.t_peak_160] - self.t_peak_160
        )
        self.arrival_count_160 = len(self.arrivals_to_model_160)
        self.time_since_last_arrival_hours_160 = self.cluster_160["timeSinceLastArrival"] / (60 * 60 * 1e3)
        self.end_obs_160 = self.arrivals_to_model_160[-1] + self.time_since_last_arrival_hours_160
        self.mle_h_inter_160 = amf.get_mle_h_inter(arrivals_to_model=self.arrivals_to_model_160)
        self.mle_h_160 = amf.get_mle_h(
            arrivals_to_model=self.arrivals_to_model_160,
            end_obs=self.end_obs_160
        )
        self.mle_pl_160 = amf.get_mle_pl(
            arrivals_to_model=self.arrivals_to_model_160,
            end_obs=self.end_obs_160
        )
        self.mle_plec_160 = amf.get_mle_plec(
            arrivals_to_model=self.arrivals_to_model_160,
            end_obs=self.end_obs_160
        )
        self.pw_h_inter_160 = amf.get_pw_h(
            par=self.mle_h_inter_160,
            time_since_last_arrival=self.time_since_last_arrival_hours_160
        )
        self.apw_h_160 = amf.get_apw_h(
            par=self.mle_h_160,
            time_since_last_arrival=self.time_since_last_arrival_hours_160,
            arrival_count=self.arrival_count_160
        )
        self.apw_pl_160 = amf.get_apw_pl(
            par=self.mle_pl_160,
            end_obs=self.end_obs_160,
            time_since_last_arrival=self.time_since_last_arrival_hours_160,
            arrival_count=self.arrival_count_160
        )
        self.pn_160 = amf.get_pn_plec(par=self.mle_plec_160, end_obs=self.end_obs_160)

        # Second example : Cluster #19 from inactive clusters used in experiments conducted in R
        self.cluster_19 = {
            "sortedNormalizedDateTimes": [
                1538562109000, 1538588397000, 1538592754000, 1538599370000, 1538599445000, 1538599684000, 1538610717000
            ],
            "timeSinceLastArrival": 60 * 60 * 1e3  # one hour after the last arrival
        }
        self.arrivals_19 = amf.get_arrivals(normalized_date_times=self.cluster_19["sortedNormalizedDateTimes"])
        self.t_peak_19 = amf.locate_peak(sorted_arrivals_hours=self.arrivals_19, bandwidth_method="SJ")
        self.arrivals_to_model_19 = amf.adjust_arrivals(
            sorted_arrivals_hours=self.arrivals_19[self.arrivals_19 >= self.t_peak_19] - self.t_peak_19
        )
        self.arrival_count_19 = len(self.arrivals_to_model_19)
        self.time_since_last_arrival_hours_19 = self.cluster_19["timeSinceLastArrival"] / (60 * 60 * 1e3)
        self.end_obs_19 = self.arrivals_to_model_19[-1] + self.time_since_last_arrival_hours_19
        self.mle_h_inter_19 = amf.get_mle_h_inter(arrivals_to_model=self.arrivals_to_model_19)
        self.mle_h_19 = amf.get_mle_h(
            arrivals_to_model=self.arrivals_to_model_19,
            end_obs=self.end_obs_19
        )
        self.mle_pl_19 = amf.get_mle_pl(
            arrivals_to_model=self.arrivals_to_model_19,
            end_obs=self.end_obs_19
        )
        self.mle_plec_19 = amf.get_mle_plec(
            arrivals_to_model=self.arrivals_to_model_19,
            end_obs=self.end_obs_19
        )
        
        # Third example : Cluster #3 from inactive clusters used in experiments conducted in R
        self.cluster_3 = {
            "sortedNormalizedDateTimes": [1538540565000, 1538540620000, 1538540911000],
            "timeSinceLastArrival": 244639000
        }
        self.arrivals_3 = amf.get_arrivals(normalized_date_times=self.cluster_3["sortedNormalizedDateTimes"])
        self.t_peak_3 = 0
        self.arrivals_to_model_3 = amf.adjust_arrivals(
            sorted_arrivals_hours=self.arrivals_3[self.arrivals_3 >= self.t_peak_3] - self.t_peak_3
        )
        self.arrival_count_3 = len(self.arrivals_to_model_3)
        self.time_since_last_arrival_hours_3 = self.cluster_3["timeSinceLastArrival"] / (60 * 60 * 1e3)
        self.end_obs_3 = self.arrivals_to_model_3[-1] + self.time_since_last_arrival_hours_3
        self.mle_h_inter_3 = amf.get_mle_h_inter(arrivals_to_model=self.arrivals_to_model_3)
        self.mle_h_3 = amf.get_mle_h(
            arrivals_to_model=self.arrivals_to_model_3,
            end_obs=self.end_obs_3
        )
        self.mle_pl_3 = amf.get_mle_pl(
            arrivals_to_model=self.arrivals_to_model_3,
            end_obs=self.end_obs_3
        )
        self.mle_plec_3 = amf.get_mle_plec(
            arrivals_to_model=self.arrivals_to_model_3,
            end_obs=self.end_obs_3
        )
        
        # Forth example : used to raise the runtime warnings overflow and invalid value encountered in double_scalars
        # at line: x[0] * x[1] * (x[2]**(-x[1])) * gamma_fct(x[1]) * gamma_rv.cdf(x[2] * T, a = x[1])
        self.cluster_4 = {
            "sortedNormalizedDateTimes": [
                1543037291000, 1543161282000, 1543239628000, 1543242725000, 1543270190000, 1543274798000,
                1543276307000, 1543276679000, 1543287213000, 1543288658000, 1543299553000, 1543461118000,
                1543509452000, 1543509502000, 1543515668000, 1543546858000
            ],
            "timeSinceLastArrival": 86363000
        }
        self.arrivals_4 = amf.get_arrivals(normalized_date_times=self.cluster_4["sortedNormalizedDateTimes"])
        self.t_peak_4 = 0
        self.arrivals_to_model_4 = amf.adjust_arrivals(
            sorted_arrivals_hours=self.arrivals_4[self.arrivals_4 >= self.t_peak_4] - self.t_peak_4
        )
        self.time_since_last_arrival_hours_4 = self.cluster_4["timeSinceLastArrival"] / (60 * 60 * 1e3)
        self.end_obs_4 = self.arrivals_to_model_4[-1] + self.time_since_last_arrival_hours_4
        
        # Fifth example : runtime warning invalid value encountered in double_scalars raised by optimize
        self.cluster_5 = {
            "sortedNormalizedDateTimes": [
                1543183722000, 1543331787000, 1543338884000, 1543340509000, 1543359814000, 1543416298000,
                1543416398000, 1543416632000, 1543416795000, 1543418654000, 1543454791000, 1543455135000,
                1543457856000, 1543488564000, 1543495542000, 1543496088000, 1543500022000, 1543500324000,
                1543533904000
            ],
            "timeSinceLastArrival": 99317000
        }
        self.arrivals_5 = amf.get_arrivals(normalized_date_times=self.cluster_5["sortedNormalizedDateTimes"])
        self.t_peak_5 = 0
        self.arrivals_to_model_5 = amf.adjust_arrivals(
            sorted_arrivals_hours=self.arrivals_5[self.arrivals_5 >= self.t_peak_5] - self.t_peak_5
        )
        self.time_since_last_arrival_hours_5 = self.cluster_5["timeSinceLastArrival"] / (60 * 60 * 1e3)
        self.end_obs_5 = self.arrivals_to_model_5[-1] + self.time_since_last_arrival_hours_5
        
        
    def tearDown(self):
        print("Running tearDown method...")
    
    def test_get_arrivals(self):
        print("Running test_get_arrivals...")
        arrivals_160_test = (self.cluster_160["sortedNormalizedDateTimes"] -
                             np.min(self.cluster_160["sortedNormalizedDateTimes"])) / (60 * 60 * 1e3)
        np.testing.assert_array_equal(arrivals_160_test, self.arrivals_160)

    def test_adjust_arrivals(self):
        print("Running test_adjust_arrivals...")
        arrivals_test = np.array([0, 0, 5, 5, 6]) / (60 * 60 * 1e3)
        adjusted_arrival_test = amf.adjust_arrivals(sorted_arrivals_hours=arrivals_test) * (60 * 60 * 1e3)
        np.testing.assert_array_almost_equal(np.array([1, 2, 6, 7, 8]), adjusted_arrival_test)

    def test_hsj(self):
        print("Running test_hsj...")
        reflective_arrivals_hours_160 = np.concatenate((-np.flip(self.arrivals_160), self.arrivals_160))
        self.assertAlmostEqual(0.35413367960072045237, amf.hsj(reflective_arrivals_hours_160))
        reflective_arrivals_hours_19 = np.concatenate((-np.flip(self.arrivals_19), self.arrivals_19))
        self.assertAlmostEqual(4.2880537445056026158, amf.hsj(reflective_arrivals_hours_19))

    def test_ake(self):
        print("Running test_ake...")
        reflective_arrivals_hours_160 = np.concatenate((-np.flip(self.arrivals_160), self.arrivals_160))
        f_160 = amf.ake(x=reflective_arrivals_hours_160, z=self.arrivals_160)
        target_f_160 = [0.0832754854568943103654, 0.0833086907567034962163, 0.0833345107624673120394,
                    0.0872178573258161199400, 0.1020702111933190353588, 0.1108081962768701217437,
                    0.1346932501059548425992, 0.1350882271081729202322, 0.1353956491408435380830,
                    0.1356092118965808168696, 0.1357056446949782002598, 0.1360008513591992596048,
                    0.1365486218173663501840, 0.1366383034563834197872, 0.1371556155795866371871,
                    0.1372267398784860481520, 0.1372258924080786146593, 0.1370603286418695943016,
                    0.1369809371403471753847, 0.1368915273766171669667, 0.1365716778833113986824,
                    0.1363722449968538252829, 0.1356482739963627004443, 0.1327115044702837087787,
                    0.1313937216113113259919, 0.1252120407338744856318, 0.1251143749234780444546,
                    0.1247038024401737194014, 0.1219775185925232319217, 0.1119484070081792764784,
                    0.0937007094318475092232, 0.0908471166072770536237, 0.0893165606949598012143,
                    0.0806727167708416736946, 0.0445452874265278644939, 0.0448568207748180000638,
                    0.0454966827309872257068, 0.0458708820782963294649, 0.0460549023962156245382,
                    0.0460925683445392309068, 0.0461163277236223828615, 0.0464688106122367744488,
                    0.0465069495454986797656, 0.0465081865651743378565, 0.0464820974255415603205,
                    0.0442935640143904477140, 0.0417383611875329213481, 0.0416686434249763787419,
                    0.0140500270140460469664, 0.0118495268232868353891, 0.0023689880377226369031,
                    0.0025758293155786517181, 0.0019689960511436108148]
        np.testing.assert_array_almost_equal(np.array(target_f_160), f_160, decimal=4)
        reflective_arrivals_hours_19 = np.concatenate((-np.flip(self.arrivals_19), self.arrivals_19))
        f_19 = amf.ake(x=reflective_arrivals_hours_19, z=self.arrivals_19)
        target_f_19 = [0.019971742135765052639, 0.033357634364892856105, 0.034916390162672630848,
                       0.034554908202201813083, 0.034530235843899248493, 0.034448557777526263302,
                       0.026405537841676214594]
        np.testing.assert_array_almost_equal(np.array(target_f_19), f_19, decimal=6)
        
    def test_locate_peak(self):
        print("Running test_locate_peak...")
        self.assertAlmostEqual(1.537777777777777688, self.t_peak_160)
        t_peak_ake_160= amf.locate_peak(sorted_arrivals_hours=self.arrivals_160, bandwidth_method="adaptive")
        self.assertAlmostEqual(1.5077777777777778834, t_peak_ake_160)
        self.assertAlmostEqual(10.350277777777778354, self.t_peak_19)
        t_peak_ake_19= amf.locate_peak(sorted_arrivals_hours=self.arrivals_19, bandwidth_method="adaptive")
        self.assertAlmostEqual(8.5124999999999992895, t_peak_ake_19)

    def test_get_mle_h_inter(self):
        print("Running test_get_mle_h_inter...")
        self.assertAlmostEqual(1.704782863032396012, self.mle_h_inter_160["lambda"])
        self.assertAlmostEqual(0.95179342557504198474, self.mle_h_inter_19["lambda"])
        self.assertAlmostEqual(20.809248554913295948, self.mle_h_inter_3["lambda"])

    def test_get_mle_h(self):
        print("Running test_get_mle_h...")
        self.assertAlmostEqual(0.51477527397575950641, self.mle_h_160["lambda"])
        self.assertAlmostEqual(0.96340396310938902769, self.mle_h_19["lambda"])
        self.assertAlmostEqual(0.04408433151383010784, self.mle_h_3["lambda"])

    def test_get_mle_pl(self):
        print("Running test_get_mle_pl...")
        self.assertAlmostEqual(13.32971007313871147915, self.mle_pl_160["lambda"])
        self.assertAlmostEqual(0.22879055756002256161, self.mle_pl_160["phi"])
        
        self.assertAlmostEqual(3.2119804715786730576, self.mle_pl_19["lambda"])
        self.assertAlmostEqual(0.1541235006895940729, self.mle_pl_19["phi"])
        
        self.assertAlmostEqual(2.07360063244202175170, self.mle_pl_3["lambda"])
        self.assertAlmostEqual(0.08751249483702715215, self.mle_pl_3["phi"])

    def test_get_mle_plec(self):
        print("Running test_get_mle_plec...")
        self.assertAlmostEqual(15.39703495767887453383, self.mle_plec_160["lambda"], places = 3)
        self.assertAlmostEqual(0.44043542472522800857, self.mle_plec_160["phi"], places = 3)
        self.assertAlmostEqual(0.11766224651297739479, self.mle_plec_160["theta"], places = 3)
        
        self.assertAlmostEqual(3.2134165235194420695564, self.mle_plec_19["lambda"], places = 3)
        self.assertAlmostEqual(0.1541981766396285924436, self.mle_plec_19["phi"], places = 3)
        self.assertAlmostEqual(0.0010000000000000000208, self.mle_plec_19["theta"], places = 3)
        
        self.assertAlmostEqual(4.43756028285286063806, self.mle_plec_3["lambda"], places = 3)
        self.assertAlmostEqual(0.18961781088462381639, self.mle_plec_3["phi"], places = 3)
        self.assertAlmostEqual(5.10687776807141613489, self.mle_plec_3["theta"], places = 3)
        
        mle_plec_4 = amf.get_mle_plec(
            arrivals_to_model=self.arrivals_to_model_4,
            end_obs=self.end_obs_4
        )
        self.assertAlmostEqual(1.1309245158250016416446, mle_plec_4["lambda"], places = 3)
        self.assertAlmostEqual(0.5295661059862042385760, mle_plec_4["phi"], places = 3)
        self.assertAlmostEqual(0.0010000000000000000208, mle_plec_4["theta"], places = 3)

        mle_plec_5 = amf.get_mle_plec(
            arrivals_to_model=self.arrivals_to_model_5,
            end_obs=self.end_obs_5
        )
        self.assertAlmostEqual(0.9419715201769038870339, mle_plec_5["lambda"], places = 3)
        self.assertAlmostEqual(0.6322264385262008623556, mle_plec_5["phi"], places = 3)
        self.assertAlmostEqual(0.0010000000000000000208, mle_plec_5["theta"], places = 3)

    def test_get_pw_h(self):
        print("Running test_get_pw_h...")
        self.assertAlmostEqual(2.673680099497158074e-36, self.pw_h_inter_160)
        pw_h_inter_19 = amf.get_pw_h(
            par=self.mle_h_inter_19,
            time_since_last_arrival=self.time_since_last_arrival_hours_19
        )
        self.assertAlmostEqual(0.38604805379261469822, pw_h_inter_19)
        pw_h_3 = amf.get_pw_h(par=self.mle_h_3, time_since_last_arrival=self.time_since_last_arrival_hours_3)
        self.assertAlmostEqual(0.04999846401779406424, pw_h_3)

    def test_get_apw_h(self):
        print("Running test_get_apw_h...")
        self.assertAlmostEqual(0.000000000018130712990587086214, self.apw_h_160)
        apw_h_inter_19 = amf.get_apw_h(
            par=self.mle_h_19,
            time_since_last_arrival=self.time_since_last_arrival_hours_19,
            arrival_count=self.arrival_count_19
        )
        self.assertAlmostEqual(0.37005388288431545485, apw_h_inter_19)
        apw_h_3 = amf.get_apw_h(
            par=self.mle_h_3,
            time_since_last_arrival=self.time_since_last_arrival_hours_3,
            arrival_count=self.arrival_count_3
        )
        self.assertAlmostEqual(0.00022247187224343011698, apw_h_3)

    def test_get_apw_pl(self):
        print("Running test_get_apw_pl...")
        self.assertAlmostEqual(0.00019096079238943599568, self.apw_pl_160)
        apw_pl_19 = amf.get_apw_pl(
            par=self.mle_pl_19,
            end_obs=self.end_obs_19,
            time_since_last_arrival=self.time_since_last_arrival_hours_19,
            arrival_count=self.arrival_count_19
        )
        self.assertAlmostEqual(0.83348882857248807188, apw_pl_19)
        apw_pl_3 = amf.get_apw_pl(
            par=self.mle_pl_3,
            end_obs=self.end_obs_3,
            time_since_last_arrival=self.time_since_last_arrival_hours_3,
            arrival_count=self.arrival_count_3
        )
        self.assertAlmostEqual(0.14062565651311234594, apw_pl_3)
    
    def test_get_pn_plec(self):
        print("Running test_get_pn_plec...")
        self.assertAlmostEqual(0.0017139690422897091437, self.pn_160, places=6)
        pn_19 = amf.get_pn_plec(par=self.mle_plec_19, end_obs=self.end_obs_19)
        self.assertAlmostEqual(0.99077681180770593716, pn_19, places=6)
        pn_3 = amf.get_pn_plec(par=self.mle_plec_3, end_obs=self.end_obs_3)
        self.assertAlmostEqual(0.0, pn_3)

    def test_get_activity_probability(self):
        print("Running test_get_activity_probability...")
        p_h_inter_160 = amf.get_activity_probability(
            sorted_arrivals_hours=self.arrivals_160,
            time_since_last_arrival_hours=self.cluster_160["timeSinceLastArrival"] / (60 * 60 * 1e3),
            peak_location_hours=self.t_peak_160,
            arrival_model="H_inter"
        )
        self.assertAlmostEqual(self.pw_h_inter_160, p_h_inter_160)
        p_h_160 = amf.get_activity_probability(
            sorted_arrivals_hours=self.arrivals_160,
            time_since_last_arrival_hours=self.cluster_160["timeSinceLastArrival"] / (60 * 60 * 1e3),
            peak_location_hours=self.t_peak_160,
            arrival_model="H"
        )
        self.assertAlmostEqual(self.apw_h_160, p_h_160)
        p_pl_160 = amf.get_activity_probability(
            sorted_arrivals_hours=self.arrivals_160,
            time_since_last_arrival_hours=self.cluster_160["timeSinceLastArrival"] / (60 * 60 * 1e3),
            peak_location_hours=self.t_peak_160,
            arrival_model="PL"
        )
        self.assertAlmostEqual(self.apw_pl_160, p_pl_160)
        p_plec_160 = amf.get_activity_probability(
            sorted_arrivals_hours=self.arrivals_160,
            time_since_last_arrival_hours=self.cluster_160["timeSinceLastArrival"] / (60 * 60 * 1e3),
            peak_location_hours=self.t_peak_160,
            arrival_model="PLEC"
        )
        self.assertAlmostEqual(self.pn_160, p_plec_160)
        p_plec_nopeakloc_160 = amf.get_activity_probability(
            sorted_arrivals_hours=self.arrivals_160,
            time_since_last_arrival_hours=self.cluster_160["timeSinceLastArrival"] / (60 * 60 * 1e3),
            peak_location_hours=0,
            arrival_model="PLEC"
        )
        self.assertAlmostEqual(0.000037800856193759280188, p_plec_nopeakloc_160)
        p_plec_nopeakloc_19 = amf.get_activity_probability(
            sorted_arrivals_hours=self.arrivals_19,
            time_since_last_arrival_hours=self.cluster_19["timeSinceLastArrival"] / (60 * 60 * 1e3),
            peak_location_hours=0,
            arrival_model="PLEC"
        )
        self.assertAlmostEqual(0.99999999879866630081, p_plec_nopeakloc_19)

    def test_minmax_normalize(self):
        print("Running test_minmax_normalize...")
        x = np.array([self.cluster_160["timeSinceLastArrival"], self.cluster_19["timeSinceLastArrival"],
                      self.cluster_3["timeSinceLastArrival"], self.cluster_4["timeSinceLastArrival"],
                      self.cluster_5["timeSinceLastArrival"]])
        z = amf.minmax_normalize(x=-x)
        target_z = [0.29733777521479926031, 1.00000000000000000000, 0.00000000000000000000,
                    0.65664062662058841902, 0.60289828616945806417]
        np.testing.assert_array_almost_equal(np.array(target_z), z)

if __name__ == '__main__':
    unittest.main()
