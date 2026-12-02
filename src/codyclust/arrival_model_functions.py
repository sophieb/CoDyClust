# Functions to fit models on sorted_arrivals_hours

import numpy as np
from scipy.stats import norm
from scipy.stats import gaussian_kde
# from sklearn.neighbors import KernelDensity
from scipy.stats import gamma as gamma_rv  # gamma random variable
from scipy.special import gamma as gamma_fct  # gamma function
from scipy.optimize import minimize
import warnings


def get_arrivals(normalized_date_times, output_units="hours"):
    """
    Function to transform normalized_date_times into arrival times using the first arrival as time origin.
    Upon request, units of measurement are converted.
    
    :param normalized_date_times: arrival times in a cluster, in milliseconds
    :type normalized_date_times: list
    :param output_units: units of measurement for output sorted_arrivals_hours, accepted values are "hours" (default),
                        "minutes", "seconds" or "milliseconds"
    :type output_units: str

    :return: arrival times, using the first arrival as time origin, in the requested units
    :rtype: ndarray
    """
    # First arrival used as time origin (and conversion to numpy array)
    arrivals = np.array(normalized_date_times) - min(normalized_date_times)
    
    # Unit conversion, if necessary
    if output_units == "hours":
        arrivals = arrivals / (60*60*1e3)
    elif output_units == "minutes":
        arrivals = arrivals / (60*1e3)
    elif output_units == "seconds":
        arrivals = arrivals / 1e3

    return arrivals


def locate_peak(sorted_arrivals_hours, min_arrival_count_from_peak=2, bandwidth_method="adaptive"):
    """
    Function to locate the time at which arrival intensity reaches its highest peak (global maximum).
    This time is taken from the arrival times, excluding the last (min_arrival_count_from_peak - 1) arrivals
    to ensure that the arrival model is fitted on at least min_arrival_count_from_peak observations.
    The intensity is estimated by kernel intensity estimation using a gaussian kernel and a bandwidth selected
    with the method specified via the bandwidth_method parameter.
    
    Note: The highest peak is often located at time 0, the origin of the cluster.

    :param sorted_arrivals_hours: sorted arrival times, using the first arrival as time origin, in hours
    :type sorted_arrivals_hours: ndarray
    :param min_arrival_count_from_peak: minimum number of arrivals from the peak for a location to be considered
                                       (default value of 2)
    :type min_arrival_count_from_peak: int
    :param bandwidth_method: method to automatically select a value for the smoothing kernel bandwidth, either:
                             - "adaptive" (the default): adaptive bandwidth as proposed by Silverman (1986), or
                             - "SJ": fixed bandwidth as proposed by Sheather and Jones (1991).
    :type bandwidth_method: str
    
    :return: time location of the highest peak in the arrival intensity, using the first arrival as time origin,
             in hours
    :rtype: float
    """
    
    # Reflection method to reduce boundary bias
    reflective_arrivals_hours = np.concatenate((-np.flip(sorted_arrivals_hours), sorted_arrivals_hours))
    # Density estimates will be multiplied by 2 to compensate for the fact that the number of observations has been
    # doubled, even though this factor has no impact on the position of the maximum.
    
    if bandwidth_method == "SJ":
        # Kernel density estimation, with Gaussian kernel and bandwidth selected with the Sheather & Jones method
        
        # Bandwidth value calculation
        with warnings.catch_warnings():  # https://docs.python.org/3/library/warnings.html#temporarily-suppressing-warnings
            warnings.simplefilter('ignore')  # https://safjan.com/python-ignore-warnings/
            bw = hsj(x=reflective_arrivals_hours)
        
        # Kernel density estimator
        if np.isnan(bw):
            # If the Sheather & Jones method did not work, Silverman's rule is used
            kde = gaussian_kde(reflective_arrivals_hours, bw_method="silverman")
        else:
            kde = gaussian_kde(reflective_arrivals_hours, bw_method=bw / reflective_arrivals_hours.std(ddof=1))
            # SciPy weights its bandwidth by the covariance of the input data.
            # So the bandwidth is divided by the sample standard deviation.
            # References :
            # https://jakevdp.github.io/blog/2013/12/01/kernel-density-estimation/
            # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html
    
        # Density estimation at arrival times
        density = 2 * kde.evaluate(sorted_arrivals_hours)
        
        # -- To get the same results with sklearn : --
        # if np.isnan(bw):
        #     kde = KernelDensity(kernel='gaussian', bandwidth="silverman").fit(reflective_arrivals_hours[:, np.newaxis])
        # else:
        #     kde = KernelDensity(kernel='gaussian', bandwidth=bw).fit(reflective_arrivals_hours[:, np.newaxis])
        # density = 2 * np.exp(kde.score_samples(sorted_arrivals_hours[:, np.newaxis]))
        # https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KernelDensity.html
        # https://scikit-learn.org/stable/auto_examples/neighbors/plot_kde_1d.html
    
    else:
        
        density = 2 * ake(x=reflective_arrivals_hours, z=sorted_arrivals_hours)
    
    # Intensity estimation, omitting the last (min_arrival_count_from_peak - 1) arrivals.
    # To get the intensity from the density, the latter is multiplied by the number of observations used for estimation.
    intensity = len(reflective_arrivals_hours) * density[:-(min_arrival_count_from_peak - 1)]
    
    # Peak location
    indexes_max = np.where(intensity == np.max(intensity))[0].tolist()
    index_peak = indexes_max[-1]
    # if there is, at the end of indexes_max, a sequence of consecutive arrivals reaching the maximum estimated
    # intensity, then the first arrival of this sequence is chosen as x_peak
    if len(indexes_max) > 1:
        step = 1
        i = len(indexes_max) - 1
        while step == 1 and i > 0:
            step = indexes_max[i] - indexes_max[i - 1]
            if step == 1:
                index_peak = indexes_max[i - 1]
            i -= 1
    x_peak = sorted_arrivals_hours[index_peak]
    
    return x_peak


def hsj(x):
    """
    Function to select a value for the smoothing kernel bandwidth using the method of Sheather and Jones (1991)
    
    Sheather, S. J., and Jones, M. C. (1991). A reliable data‐based bandwidth selection method for kernel density
    estimation. Journal of the Royal Statistical Society: Series B (Methodological), 53(3), 683-690.

    Source : https://github.com/Neojume/pythonABC/blob/master/hselect.py
    Functions ported from the R package sm
    Modifications :
    - uses scipy.stats.norm.pdf instead of distributions.normal.pdf,
    - no more weights argument, deals only with the one dimensional case

    :param x: vector of numerical observations from which kernel intensity estimation is to be performed
    :type x: ndarray

    :return: the smoothing bandwidth value
    :rtype: float
    """
    
    # ****************************************************************************************************************
    # Begin definition of a function for a task needed more than once in the code below
    def sj(x, h):
        
        phi6 = lambda x: (x ** 6 - 15 * x ** 4 + 45 * x ** 2 - 15) * norm.pdf(x)
        phi4 = lambda x: (x ** 4 - 6 * x ** 2 + 3) * norm.pdf(x)
        
        n = len(x)
        one = np.ones((1, n))
        
        lam = np.percentile(x, 75) - np.percentile(x, 25)
        a = 0.92 * lam * n ** (-1 / 7.0)
        b = 0.912 * lam * n ** (-1 / 9.0)
        
        W = np.tile(x, (n, 1))
        W = W - W.T
        
        W1 = phi6(W / b)
        tdb = np.dot(np.dot(one, W1), one.T)
        tdb = -tdb / (n * (n - 1) * b ** 7)
        
        W1 = phi4(W / a)
        sda = np.dot(np.dot(one, W1), one.T)
        sda = sda / (n * (n - 1) * a ** 5)
        
        alpha2 = 1.357 * (abs(sda / tdb)) ** (1 / 7.0) * h ** (5 / 7.0)
        
        W1 = phi4(W / alpha2)
        sdalpha2 = np.dot(np.dot(one, W1), one.T)
        sdalpha2 = sdalpha2 / (n * (n - 1) * alpha2 ** 5)
        
        return (norm.pdf(0, 0, np.sqrt(2)) /
                (n * abs(sdalpha2[0, 0]))) ** 0.2 - h
    # End function definition
    # ****************************************************************************************************************
    
    h0 = np.std(x, ddof=1) * (4 / (3 * len(x))) ** (1 / 5.0)
    v0 = sj(x, h0)
    
    if v0 > 0:
        hstep = 1.1
    else:
        hstep = 0.9
    
    h1 = h0 * hstep
    v1 = sj(x, h1)
    
    while v1 * v0 > 0:
        h0 = h1
        v0 = v1
        h1 = h0 * hstep
        v1 = sj(x, h1)
    
    return h0 + (h1 - h0) * abs(v0) / (abs(v0) + abs(v1))


def ake(x, z):
    """
    Function for adaptive kernel density estimation as proposed by Silverman (1986, section 5.3).

    Silverman, B. W. (1986). Density estimation for statistics and data analysis. Chapman and Hall.
    
    It uses the following parametrization:
    - d = 1 (it only performs univariate kernel density estimation)
    - alpha = 0.5
    - K: gaussian kernel
    - h: bandwidth value according to Silverman's rule of thumb (Silverman, 1986, equation 3.31)

    :param x: vector of numerical observations from which density is estimated
    :type x: ndarray
    :param z: vector of points at which density is to be calculated
    :type z: ndarray

    :return: the estimated density at points in z
    :rtype: ndarray
    """
    # Initializations
    alpha = 0.5
    kernel = lambda u: np.exp(-(u ** 2) / 2) / np.sqrt(2 * np.pi)
    n = len(x)
    sigma = x.std(ddof=0)
    IQR = np.percentile(x, q=75) - np.percentile(x, q=25)
    if IQR == 0:
        # if IQR is equal to zero (should rarely happen), Scott's rule of thumb is used
        h = 1.06 * sigma / (n ** (1 / 5))
    else:
        # otherwise, Silverman’s rule of thumb is used
        h = 0.9 * min(sigma, IQR / 1.34) / (n ** (1 / 5))
    
    # Pilot estimate evaluated at x
    pilot_at_x = np.sum(kernel((x[:, None] - x[None, :]) / h), axis=1) / (n * h)
    # does the same thing then the following, but presumably faster (computational time not compared)
    # pilot_at_x = np.empty(n)
    # for j in range(n):
    #     pilot_at_x[j] = np.sum(kernel((x[j] - x) / h)) / (n * h)
    
    # Local bandwidth factor
    g = np.exp(np.sum(np.log(pilot_at_x)) / n)
    lbwf = (pilot_at_x / g) ** -alpha  # local bandwidth factors lambda
    
    # Adaptive kernel estimate evaluated at z
    f_at_z = np.sum(kernel((z[:, None] - x[None, :]) / (h * lbwf[None, :])) / (h * lbwf[None, :]), axis=1) / n
    # does the same thing then the following, but presumably faster (computational time not compared)
    # f_at_z = np.empty(len(z))
    # for j in range(len(z)):
    #     f_at_z[j] = np.sum(kernel((z[j] - x) / (h * lbwf)) / (h * lbwf)) / n
    
    return f_at_z


def get_activity_probability(sorted_arrivals_hours, time_since_last_arrival_hours, peak_location_hours, arrival_model):
    """
    Function to estimate the activity probability of a cluster from its arrival times

    :param sorted_arrivals_hours: sorted arrival times, using the first arrival as time origin, in hours
    :type sorted_arrivals_hours: ndarray
    :param time_since_last_arrival_hours: the time elapsed since the last instance arrival, in hours
    :type time_since_last_arrival_hours: float
    :param peak_location_hours: time location of the highest peak in the arrival intensity, using the first arrival
                                as time origin, in hours
    :type peak_location_hours: float
    :param arrival_model: name of the model fitted to sorted_arrivals_hours and used to estimate an indicator of
                          activity level, accepted values are "none", "H_inter", "H", "PL", "PLEC" and "min_PL_PLEC",
                          described below:
                          - "H_inter": homogeneous Poisson process, with parameter estimated from interarrival times
                          - "H": homogeneous Poisson process
                          - "PL": non-homogeneous Poisson process with power law intensity function
                          - "PLEC": non-homogeneous Poisson process with power law with exponential cutoff intensity
                                    function
                          - "min_PL_PLEC": the indicator of activity level used is the minimum value between the
                                    indicators obtained with the PL and PLEC models
    :type arrival_model: str
    
    :return: activity probability
    :rtype: float
    """
    # Data preparation
    kept_arrivals = sorted_arrivals_hours[sorted_arrivals_hours >= peak_location_hours]  # dropping arrivals before peak
    kept_arrivals_origin_at_peak = kept_arrivals - peak_location_hours  # moving time origin to peak_location
    arrivals_to_model = adjust_arrivals(sorted_arrivals_hours=kept_arrivals_origin_at_peak)  # adjusting kept arrivals
    end_obs = np.max(arrivals_to_model) + time_since_last_arrival_hours  # upper bound of the observation period
    n = len(arrivals_to_model)
    
    # Activity probability estimation
    if arrival_model == "H_inter":
        MLE = get_mle_h_inter(arrivals_to_model=arrivals_to_model)
        p = get_pw_h(par=MLE, time_since_last_arrival=time_since_last_arrival_hours)
    elif arrival_model == "H":
        MLE = get_mle_h(arrivals_to_model=arrivals_to_model, end_obs=end_obs)
        p = get_apw_h(par=MLE, time_since_last_arrival=time_since_last_arrival_hours, arrival_count=n)
    elif arrival_model == "PL":
        MLE = get_mle_pl(arrivals_to_model=arrivals_to_model, end_obs=end_obs)
        p = get_apw_pl(par=MLE, end_obs=end_obs, time_since_last_arrival=time_since_last_arrival_hours, arrival_count=n)
    elif arrival_model == "PLEC":
        MLE = get_mle_plec(arrivals_to_model=arrivals_to_model, end_obs=end_obs)
        p = get_pn_plec(par=MLE, end_obs=end_obs)
    elif arrival_model == "min_PL_PLEC":
        MLE_PL = get_mle_pl(arrivals_to_model=arrivals_to_model, end_obs=end_obs)
        p_PL = get_apw_pl(par=MLE_PL, end_obs=end_obs, time_since_last_arrival=time_since_last_arrival_hours,
                          arrival_count=n)
        MLE_PLEC = get_mle_plec(arrivals_to_model=arrivals_to_model, end_obs=end_obs)
        p_PLEC = get_pn_plec(par=MLE_PLEC, end_obs=end_obs)
        p = min(p_PL, p_PLEC)
    else:
        p = np.nan
    
    return p


def adjust_arrivals(sorted_arrivals_hours):
    """
    Function to adjust sorted arrival times to ensure that all arrivals are positive and unique (non duplicated).

    :param sorted_arrivals_hours: sorted arrival times in a cluster, in hours
    :type sorted_arrivals_hours: ndarray

    :return: adjusted positive arrival times, without duplicates
    :rtype: ndarray
    """
    # Shifting the time origin one millisecond before the first arrival, if necessary
    if np.min(sorted_arrivals_hours) <= 0:
        sorted_arrivals_hours = sorted_arrivals_hours - np.min(sorted_arrivals_hours) + 1 / (60 * 60 * 1e3)
    
    # Adding a millisecond to duplicated sorted_arrivals_hours so all arrival times are unique, if necessary
    n = len(sorted_arrivals_hours)
    if n >= 2:
        for i in range(1, n):
            if sorted_arrivals_hours[i] <= sorted_arrivals_hours[i - 1]:
                sorted_arrivals_hours[i] = sorted_arrivals_hours[i - 1] + 1 / (60 * 60 * 1e3)
    
    return sorted_arrivals_hours


def get_mle_h_inter(arrivals_to_model):
    """
    Function to estimate homogeneous (H) intensity model parameters by maximum likelihood estimation (MLE)
    considering the distribution of interarrival times (method used in CoDyClust paper, which ignores
    end_obs)

    H intensity model: H(t) = lambda

    :param arrivals_to_model: arrival times to fit the model to
    :type arrivals_to_model: ndarray

    :return: MLE values for the parameter lambda of the H model
    :rtype: dict[str, float]
    """
    interarrivals_hours = np.diff(arrivals_to_model)
    MLE_lambda = 1 / np.average(interarrivals_hours)
    return {"lambda": MLE_lambda}


def get_mle_h(arrivals_to_model, end_obs):
    """
    Function to estimate homogeneous (H) intensity model parameters by maximum likelihood estimation (MLE)
    (considering sorted_arrivals_hours times and the entire observation period)

    H intensity model: H(t) = lambda

    :param arrivals_to_model: arrival times to fit the model to
    :type arrivals_to_model: ndarray
    :param end_obs: upper bound of the observation period, using the same time unit and time origin as for arrivals
    :type end_obs: float

    :return: MLE values for the parameter lambda of the H_inter model
    :rtype: dict[str, float]
    """
    MLE_lambda = len(arrivals_to_model) / end_obs
    return {"lambda": MLE_lambda}


def get_mle_pl(arrivals_to_model, end_obs):
    """
    Function to estimate power law (PL) intensity model parameters by maximum likelihood estimation (MLE)

    PL intensity model: PL(t) = lambda * phi * (t**(phi - 1))

    :param arrivals_to_model: arrival times to fit the model to
    :type arrivals_to_model: ndarray
    :param end_obs: upper bound of the observation period, using the same time unit and time origin as for arrivals
    :type end_obs: float

    :return: MLE values for the parameters lambda and phi of the PL model
    :rtype: dict[str, float]
    """
    if np.min(arrivals_to_model) <= 0:  # to avoid evaluation of log(x) with x <= 0
        # this should never happen when the call to get_mle_pl comes from a call to get_activity_probability
        ts = arrivals_to_model - np.min(arrivals_to_model) + 1 / (60 * 60 * 1e3)
        T = end_obs - np.min(arrivals_to_model) + 1 / (60 * 60 * 1e3)
    else:
        ts = arrivals_to_model
        T = end_obs
    n = len(ts)
    MLE_phi = n / (n * np.log(T) - np.sum(np.log(ts)))
    MLE_lambda = n / (T ** MLE_phi)
    return {"lambda": MLE_lambda, "phi": MLE_phi}


def get_mle_plec(arrivals_to_model, end_obs):
    """
    Function to estimate power law with exponential cutoff (PLEC) intensity model parameters by maximum likelihood
    estimation (MLE)

    PLEC intensity model: PLEC(t) = lambda * phi * (t**(phi - 1)) * exp(-theta * t)

    :param arrivals_to_model: arrival times to fit the model to
    :type arrivals_to_model: ndarray
    :param end_obs: upper bound of the observation period, using the same time unit and time origin as for arrivals
    :type end_obs: float

    :return: MLE values for the parameters lambda, phi and theta of the PLEC model
    :rtype: dict[str, float]
    """
    # Negative log of the conditional likelihood function (conditioning on N_T = n)
    def nlcl_plec(x, ts, n, T):
        # x must be a ndarray containing the values of parameters phi and theta, in that order
        # ts must not contain the value 0
        ll = (
            (x[0] - 1) * np.sum(np.log(ts)) - x[1] * np.sum(ts) + n * x[0] * np.log(x[1]) -
            n * np.log(gamma_fct(x[0])) - n * np.log(gamma_rv.cdf(x[1] * T, a = x[0]))
        )
        return -ll
        
    # Initializations
    if np.min(arrivals_to_model) <= 0:  # to avoid evaluation of log(x) with x <= 0
        # this should never happen when the call to get_mle_pl comes from a call to get_activity_probability
        ts = arrivals_to_model - np.min(arrivals_to_model) + 1 / (60 * 60 * 1e3)
        T = end_obs - np.min(arrivals_to_model) + 1 / (60 * 60 * 1e3)
    else:
        ts = arrivals_to_model
        T = end_obs
    n = len(ts)
    
    # Optimization, repeated with 5 vectors of initial parameter values
    MLE_PL = get_mle_pl(arrivals_to_model=arrivals_to_model, end_obs=end_obs)
    set_par_init = np.array([
        [MLE_PL["phi"], 0.1],
        [0.09, 0.01],
        [0.09, 4],
        [0.3, 0.01],
        [0.3, 4]
    ])
    minimum_value_reached = []
    optimal_parameter_values = []
    for i in range(set_par_init.shape[0]):
        try:
            optim = minimize(
                fun=nlcl_plec,
                x0=set_par_init[i],
                args=(ts, n, T),
                method='L-BFGS-B',
                bounds=((0.001, 10), (0.001, None))
            )
            did_minimize_raise_error = False
        except:
            optim = None
            did_minimize_raise_error = True
        if not did_minimize_raise_error:
            if optim.success:  # if optimization terminated successfully
                minimum_value_reached.append(optim.fun)
                optimal_parameter_values.append(optim.x)
            
    # Getting the parameter values reaching the lowest negative loglikelihood
    if len(minimum_value_reached) > 0:
        opt = optimal_parameter_values[np.nonzero(minimum_value_reached == np.min(minimum_value_reached))[0][0]]
    else:
        opt = [MLE_PL["phi"], 0.001]  # which gives pn ~= 1, so a very low chance of archiving
    
    # Estimating lambda from the estimates of phi and theta
    ol = n / (opt[0] * (opt[1] ** (-opt[0])) * gamma_fct(opt[0]) * gamma_rv.cdf(opt[1] * T, a = opt[0]))
    
    return {"lambda":ol, "phi":opt[0], "theta":opt[1]}


def get_pw_h(par, time_since_last_arrival):
    """
    Function to estimate the probability of waiting as long as the time already waited before the arrival of a new
    instance for a Homogeneous Poisson process (to use with the H_inter model)

    :param par: MLE values for the parameter lambda of the homogeneous model
    :type par: dict[str, float]
    :param time_since_last_arrival: the time elapsed since the last instance arrival
    :type time_since_last_arrival: float

    :return: the probability
    :rtype: float
    """
    pw = np.exp(-par["lambda"] * time_since_last_arrival)
    return pw


def get_apw_h(par, time_since_last_arrival, arrival_count):
    """
    Function to estimate the adjusted probability of waiting as long as the time already waited before the arrival of a
    new instance for a Homogeneous Poisson process (to use with the H model)
    Note: The adjustment brings the lowest possible value of the probability to 0.

    :param par: MLE values for the parameter lambda of the homogeneous model
    :type par: dict[str, float]
    :param time_since_last_arrival: the time elapsed since the last instance arrival
    :type time_since_last_arrival: float
    :param arrival_count: number of arrivals used to estimate parameters
    :type arrival_count: int

    :return: the probability
    :rtype: float
    """
    pw = get_pw_h(par=par, time_since_last_arrival=time_since_last_arrival)
    min_pw = np.exp(-arrival_count)
    apw = (pw - min_pw) / (1 - min_pw)
    return apw


def get_apw_pl(par, end_obs, time_since_last_arrival, arrival_count):
    """
    Function to estimate the adjusted probability of waiting as long as the time already waited before the arrival of a
    new instance for the PL model
    Note: The adjustment brings the lowest possible value of the probability to 0.

    :param par: MLE values for the parameters lambda and phi of the PL model
    :type par: dict[str, float]
    :param end_obs: upper bound of the observation period
    :type end_obs: float
    :param time_since_last_arrival: the time elapsed since the last instance arrival
    :type time_since_last_arrival: float
    :param arrival_count: number of arrivals used to estimate parameters
    :type arrival_count: int

    :return: the probability
    :rtype: float
    """
    pw = np.exp(-par["lambda"] * (end_obs ** par["phi"] - (end_obs - time_since_last_arrival) ** par["phi"]))
    min_pw = np.exp(-arrival_count * (1 - np.exp(-1)))
    apw = (pw - min_pw) / (1 - min_pw)
    return apw


def get_pn_plec(par, end_obs):
    """
    Function to estimate the probability that new instances arrive in the cluster for the PLEC model

    :param par: MLE values for the parameters lambda, phi and theta of the PLEC model
    :type par: dict[str, float]
    :param end_obs: upper bound of the observation period
    :type end_obs: float

    :return: the probability of new arrivals
    :rtype: float
    """
    mu_future = (par["lambda"] * par["phi"] * (par["theta"]**(-par["phi"])) * gamma_fct(par["phi"]) *
                 (1 - gamma_rv.cdf(par["theta"] * end_obs, a = par["phi"])))
    pn = 1 - np.exp(-mu_future)
    return pn


def minmax_normalize(x):
    """
    Function to scale observations by transforming them by min-max normalization

    z = (x - min(x)) / (max(x) - min(x))
    
    Note: similar to sklearn.preprocessing.minmax_scale, but returns 0.5 for a single observation
           
    :param x: vector of numerical observations
    :type x: list or ndarray

    :return: the normalized observations, 0.5 for a single observation
    :rtype: ndarray
    """
    x = np.asarray(x)
    if len(x) == 0:
        z = x
    else:
        range_len = np.max(x) - np.min(x)
        if range_len == 0:
            z = np.full_like(a=x, fill_value=0.5, dtype=float)
        else:
            z = (x - np.min(x)) / range_len
    return z
