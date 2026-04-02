import math
from enum import Enum
from typing import Optional, Dict
from scipy.stats import norm


class CallOrPut(Enum):

    CALL = "call"
    PUT = "put"
    INVALID = "invalid"

    @classmethod
    def from_string(cls, value: str) -> "CallOrPut":
        if not isinstance(value, str):
            raise TypeError("value must be a string")
        try:
            return cls(value.lower())
        except ValueError:
            raise ValueError(f"Invalid token: {value}")

    def to_string(self) -> str:
        return self.value


class SimpleMetrics(Enum):

    ## valuations
    PV = "pv"
    ## vol
    IMPLIED_NORMAL_VOL = "implied_normal_vol"
    IMPLIED_LOG_NORMAL_VOL = "implied_log_normal_vol"
    ## pv sensitivities
    DELTA = "delta"
    GAMMA = "gamma"
    VEGA = "vega"
    TTE_RISK = "tte_risk"
    STRIKE_RISK = "strike_risk"
    STRIKE_RISK_2 = "strike_risk_2"
    THETA = "theta"

    ## vol sensitivities
    # nv = f(ln_vol, f, k, tte)
    D_N_VOL_D_LN_VOL = "d_n_vol_d_ln_vol"
    D_N_VOL_D_FORWARD = "d_n_vol_d_forward"
    D_N_VOL_D_TTE = "d_n_vol_d_tte"
    D_N_VOL_D_STRIKE = "d_n_vol_d_strike"
    # ln_vol = f^-1(nv, f, k, tte)
    D_LN_VOL_D_N_VOL = "d_ln_vol_d_n_vol"
    D_LN_VOL_D_FORWARD = "d_ln_vol_d_forward"
    D_LN_VOL_D_TTE = "d_ln_vol_d_tte"
    D_LN_VOL_D_STRIKE = "d_ln_vol_d_strike"

    @classmethod
    def from_string(cls, value: str) -> "SimpleMetrics":
        if not isinstance(value, str):
            raise TypeError("value must be a string")
        try:
            return cls(value.lower())
        except ValueError:
            raise ValueError(f"Invalid token: {value}")

    def to_string(self) -> str:
        return self.value


class EuropeanOptionAnalytics:

    @staticmethod
    def european_option_log_normal(
        forward: float,
        strike: float,
        time_to_expiry: float,
        log_normal_sigma: float,
        option_type: Optional[CallOrPut] = CallOrPut.CALL,
        calc_risk: Optional[bool] = False,
    ) -> Dict[SimpleMetrics, float]:
        """
        Computes the Black-76 price and analytic Greeks of a European call or put option
        in the forward measure, using lognormal implied volatility.

        res should include
        - SimpleMetrics.PV: present value
        - SimpleMetrics.DELTA: delta
        - SimpleMetrics.GAMMA: gamma
        - SimpleMetrics.VEGA: vega
        - SimpleMetrics.THETA: theta
        - SimpleMetrics.TTE_RISK: time to expiry risk
        - SimpleMetrics.STRIKE_RISK: strike risk

        use calc_risk to control whether to compute the risk metrics or not
        """

        if time_to_expiry <= 0 or log_normal_sigma <= 0:
            raise ValueError("Time to expiry and implied log-normal sigma must be positive")

        res: Dict[SimpleMetrics, float] = {}

        # pricing
        f = forward
        k = strike
        t = time_to_expiry
        sigma = log_normal_sigma
        cp = 1.0 if option_type == CallOrPut.CALL else -1.0

        #Black
        vol_t = sigma * math.sqrt(t)
        if vol_t == 0:
            raise ValueError("Zero vol")
        
        d1 = (math.log(f / k) +0.5 * sigma * sigma * t) / vol_t
        d2 = d1 - vol_t

        Nd1 = norm.cdf(cp * d1)
        Nd2 = norm.cdf(cp * d2)
        nd1 = norm.pdf(d1)

        #PV
        pv = cp * (f * Nd1 - k * Nd2)
        res[SimpleMetrics.PV] = pv
        
        # risk
        if not calc_risk:
            return res
        
        delta = cp * Nd1
        res[SimpleMetrics.DELTA] = delta

        gamma = nd1 / (f*vol_t)
        res[SimpleMetrics.GAMMA] = gamma

        vega = f * nd1 * math.sqrt(t)
        res[SimpleMetrics.VEGA] = vega

        theta = -0.5 * f * nd1 * sigma / math.sqrt(t)
        res[SimpleMetrics.THETA] = theta
        res[SimpleMetrics.TTE_RISK] = theta

        strike_risk = - cp * norm.cdf(cp*d2)
        res[SimpleMetrics.STRIKE_RISK] = strike_risk
        return res

    @staticmethod
    def european_option_normal(
        forward: float,
        strike: float,
        time_to_expiry: float,
        normal_sigma: float,
        option_type: Optional[CallOrPut] = CallOrPut.CALL,
        calc_risk: Optional[bool] = False,
    ) -> Dict[SimpleMetrics, float]:
        """
        Computes the Bachelier (normal) price and analytic Greeks of a European call or put option
        in the forward measure, using normal implied volatility.

        res should include
        - SimpleMetrics.PV: present value
        - SimpleMetrics.DELTA: delta
        - SimpleMetrics.GAMMA: gamma
        - SimpleMetrics.VEGA: vega
        - SimpleMetrics.THETA: theta
        - SimpleMetrics.TTE_RISK: time to expiry risk
        - SimpleMetrics.STRIKE_RISK: strike risk

        use calc_risk to control whether to compute the risk metrics or not
        """

        if time_to_expiry <= 0 or normal_sigma <= 0:
            raise ValueError("Time to expiry and implied normal sigma must be positive")

        res: Dict[SimpleMetrics, float] = {}

        # pricing

        f = forward
        k = strike
        t = time_to_expiry
        sigma = normal_sigma
        cp = 1.0 if option_type == CallOrPut.CALL else -1.0

        denom = sigma*math.sqrt(t)
        if denom == 0:
            raise ValueError("Zero denom encountered")
        
        x = cp * (f-k)
        d = x / denom

        Nd = norm.cdf(d)
        nd = norm.pdf(d)

        pv = cp * (x * Nd + denom *nd)
        res[SimpleMetrics.PV] = pv

        # risk
        if not calc_risk:
            return res
        delta = cp*Nd
        res[SimpleMetrics.DELTA] = delta

        gamma = nd/denom
        res[SimpleMetrics.GAMMA] = gamma

        vega = math.sqrt(t) * nd
        res[SimpleMetrics.VEGA] = vega

        theta = -0.5 * nd * (x/(t*denom) + denom/t)
        res[SimpleMetrics.THETA] = theta
        res[SimpleMetrics.TTE_RISK] = theta

        strike_risk = -delta
        res[SimpleMetrics.STRIKE_RISK] = strike_risk
        return res

    @staticmethod
    def implied_lognormal_vol_sensitivities(
        pv: float,
        forward: float,
        strike: float,
        time_to_expiry: float,
        option_type: Optional[CallOrPut] = CallOrPut.CALL,
        calc_risk: Optional[bool] = False,
        tol: Optional[float] = 1e-8,
    ) -> Dict[SimpleMetrics, float]:
        """
        Computes the implied lognormal volatility from option PV under the Black-76 model and its sensitivities.

        res should include
        - SimpleMetrics.IMPLIED_LOG_NORMAL_VOL: implied lognormal volatility
        - SimpleMetrics.D_LN_VOL_D_FORWARD: sensitivity of implied lognormal volatility to forward
        - SimpleMetrics.D_LN_VOL_D_TTE: sensitivity of implied lognormal volatility to time to expiry
        - SimpleMetrics.D_LN_VOL_D_STRIKE: sensitivity of implied lognormal volatility to strike

        use calc_risk to control whether to compute the risk metrics or not

        """
        res: Dict[SimpleMetrics, float] = {}

        # 1) compute implied vol
        sigma_imp = EuropeanOptionAnalytics._implied_lognormal_vol_black(pv, forward, strike, time_to_expiry, option_type=option_type, tol=tol)
        res[SimpleMetrics.IMPLIED_LOG_NORMAL_VOL] = sigma_imp
        
        if not calc_risk:
            return res
        # 2) compute greeks at implied vol
        greeks = EuropeanOptionAnalytics.european_option_log_normal(forward, strike, time_to_expiry, sigma_imp, option_type=option_type, calc_risk=True)
        vega = greeks[SimpleMetrics.VEGA]
        delta = greeks[SimpleMetrics.DELTA]
        theta = greeks[SimpleMetrics.THETA]
        strike_risk = greeks[SimpleMetrics.STRIKE_RISK]
        # 3) compute sensitivities of implied vol using implicit function theorem
        # G(\sigma_imp(f, k, tte, pv), f, k, tte) = pv, where G is the pricing function
        # For instance, for f risk, we have
        # dG/dsigma * dsigma / df = - dG/df => - dG/df / dG/dsigma
        if abs(vega) < 1e-12:
            d_sigma_df = 0.0
            d_sigma_dt = 0.0
            d_sigma_dk = 0.0
        else: 
            dG_df = delta
            dG_dt = theta
            dG_dk = strike_risk

            d_sigma_df = - dG_df / vega
            d_sigma_dt = - dG_dt / vega
            d_sigma_dk = - dG_dk / vega

        res[SimpleMetrics.D_LN_VOL_D_FORWARD] = d_sigma_df
        res[SimpleMetrics.D_LN_VOL_D_TTE] = d_sigma_dt
        res[SimpleMetrics.D_LN_VOL_D_STRIKE] = d_sigma_dk
        return res

    @staticmethod
    def implied_normal_vol_sensitivities(
        pv: float,
        forward: float,
        strike: float,
        time_to_expiry: float,
        option_type: Optional[CallOrPut] = CallOrPut.CALL,
        calc_risk: Optional[bool] = False,
        tol: Optional[float] = 1e-8,
    ) -> Dict[SimpleMetrics, float]:
        """
        Computes the implied normal volatility from option PV under the Bachelier model and,
        optionally, its sensitivities using the implicit function theorem.

        res should include
        - SimpleMetrics.IMPLIED_NORMAL_VOL: implied normal volatility
        - SimpleMetrics.D_N_VOL_D_FORWARD: sensitivity of implied normal volatility to forward
        - SimpleMetrics.D_N_VOL_D_TTE: sensitivity of implied normal volatility to time to expiry
        - SimpleMetrics.D_N_VOL_D_STRIKE: sensitivity of implied normal volatility to strike

        use calc_risk to control whether to compute the risk metrics or not
        """

        res = {}

        sigma_imp = EuropeanOptionAnalytics._implied_normal_vol_bachelier(pv, forward, strike, time_to_expiry, option_type=option_type, tol=tol)
        res[SimpleMetrics.IMPLIED_NORMAL_VOL] = sigma_imp
        
        if not calc_risk:
            return res
        # 2) compute greeks at implied vol
        greeks = EuropeanOptionAnalytics.european_option_normal(forward, strike, time_to_expiry, sigma_imp, option_type=option_type, calc_risk=True)
        vega = greeks[SimpleMetrics.VEGA]
        delta = greeks[SimpleMetrics.DELTA]
        theta = greeks[SimpleMetrics.THETA]
        strike_risk = greeks[SimpleMetrics.STRIKE_RISK]
        # 3) compute sensitivities of implied vol using implicit function theorem
        # G(\sigma_imp(f, k, tte, pv), f, k, tte) = pv, where G is the pricing function
        # For instance, for f risk, we have
        # dG/dsigma * dsigma / df = - dG/df => - dG/df / dG/dsigma
        if abs(vega) < 1e-12:
            d_sigma_df = 0.0
            d_sigma_dt = 0.0
            d_sigma_dk = 0.0
        else: 
            dG_df = delta
            dG_dt = theta
            dG_dk = strike_risk

            d_sigma_df = - dG_df / vega
            d_sigma_dt = - dG_dt / vega
            d_sigma_dk = - dG_dk / vega

        res[SimpleMetrics.D_N_VOL_D_FORWARD] = d_sigma_df
        res[SimpleMetrics.D_N_VOL_D_TTE] = d_sigma_dt
        res[SimpleMetrics.D_N_VOL_D_STRIKE] = d_sigma_dk
        return res

        

    @staticmethod
    def lognormal_vol_to_normal_vol(
        forward: float,
        strike: float,
        time_to_expiry: float,
        log_normal_sigma: float,
        calc_risk: Optional[bool] = False,
        shift: Optional[float] = 0.0,
        tol: Optional[float] = 1e-8,
    ) -> Dict[SimpleMetrics, float]:
        """
        Converts lognormal implied volatility into normal (Bachelier) implied volatility
        via price equivalence, and compute sensitivities.

        res should include
        - SimpleMetrics.IMPLIED_NORMAL_VOL: equivalent normal implied volatility
        - SimpleMetrics.D_N_VOL_D_LN_VOL: sensitivity of normal vol to lognormal vol
        - SimpleMetrics.D_N_VOL_D_FORWARD: sensitivity of normal vol to forward
        - SimpleMetrics.D_N_VOL_D_STRIKE: sensitivity of normal vol to strike
        - SimpleMetrics.D_N_VOL_D_TTE: sensitivity of normal vol to time to expiry
        """

        res: Dict[SimpleMetrics, float] = {}

        option_type = CallOrPut.PUT if forward > strike else CallOrPut.CALL

        f = forward + shift
        k = strike + shift
        # 1) black price (BS'76)
        # V = BS(f, k, tte, log_normal_sigma)
        black_res = EuropeanOptionAnalytics.european_option_log_normal(f, k, time_to_expiry, log_normal_sigma, option_type=option_type, calc_risk=True)
        pv = black_res[SimpleMetrics.PV]
        # 2) implied normal vol (Bachelier)
        # nv = Imp(f, k, tte, V)
        # notice dnv/dV = 1 / vega
        normal_res = EuropeanOptionAnalytics.implied_normal_vol_sensitivities(
            pv, f, k, time_to_expiry, option_type=option_type, calc_risk=True,
            tol=tol
        )
        normal_sigma = normal_res[SimpleMetrics.IMPLIED_NORMAL_VOL]
        res[SimpleMetrics.IMPLIED_NORMAL_VOL] = normal_sigma

        if not calc_risk:
            return res
        
        bachelier_greeks = EuropeanOptionAnalytics.european_option_normal(f, k, time_to_expiry, normal_sigma, option_type= option_type, calc_risk=True)
        vega_n = bachelier_greeks[SimpleMetrics.VEGA]

        if abs(vega_n) < 1e-12:
            dnv_dV = 0.0
        else: 
            dnv_dV = 1.0 / vega_n

        vega_black = black_res[SimpleMetrics.VEGA]
        dnv_d_ln_vol = dnv_dV * vega_black

        res[SimpleMetrics.D_N_VOL_D_LN_VOL] = dnv_d_ln_vol
        res[SimpleMetrics.D_N_VOL_D_FORWARD] = normal_res[SimpleMetrics.D_N_VOL_D_FORWARD]
        res[SimpleMetrics.D_N_VOL_D_STRIKE] = normal_res[SimpleMetrics.D_N_VOL_D_STRIKE]
        res[SimpleMetrics.D_N_VOL_D_TTE] = normal_res[SimpleMetrics.D_N_VOL_D_TTE]
        return res

    @staticmethod
    def normal_vol_to_lognormal_vol(
        forward: float,
        strike: float,
        time_to_expiry: float,
        normal_sigma: float,
        calc_risk: Optional[bool] = False,
        shift: Optional[float] = 0.0,
        tol: Optional[float] = 1e-8,
    ) -> Dict[SimpleMetrics, float]:
        """
        Converts normal implied volatility into lognormal implied volatility
        via price equivalence, and computes sensitivities.

        res should include
        - SimpleMetrics.IMPLIED_LOG_NORMAL_VOL: equivalent lognormal implied volatility
        - SimpleMetrics.D_LN_VOL_D_N_VOL: sensitivity of lognormal vol to normal vol
        - SimpleMetrics.D_LN_VOL_D_FORWARD: sensitivity of lognormal vol to forward
        - SimpleMetrics.D_LN_VOL_D_STRIKE: sensitivity of lognormal vol to strike
        - SimpleMetrics.D_LN_VOL_D_TTE: sensitivity of lognormal vol to time to expiry
        """

        res: Dict[SimpleMetrics, float] = {}

        option_type = CallOrPut.PUT if forward > strike else CallOrPut.CALL

        f = forward + shift
        k = strike + shift
        # 1) black price (BS'76)
        # V = BS(f, k, tte, log_normal_sigma)
        bach_res = EuropeanOptionAnalytics.european_option_normal(f, k, time_to_expiry, normal_sigma, option_type=option_type, calc_risk=True)
        pv = bach_res[SimpleMetrics.PV]
        # 2) implied normal vol (Bachelier)
        # nv = Imp(f, k, tte, V)
        # notice dnv/dV = 1 / vega
        ln_res = EuropeanOptionAnalytics.implied_lognormal_vol_sensitivities(
            pv, f, k, time_to_expiry, option_type=option_type, calc_risk=True,
            tol=tol
        )
        ln_sigma = ln_res[SimpleMetrics.IMPLIED_LOG_NORMAL_VOL]
        res[SimpleMetrics.IMPLIED_LOG_NORMAL_VOL] = ln_sigma

        if not calc_risk:
            return res
        
        black_greeks = EuropeanOptionAnalytics.european_option_log_normal(f, k, time_to_expiry, ln_sigma, option_type= option_type, calc_risk=True)
        vega_black = black_greeks[SimpleMetrics.VEGA]

        if abs(vega_black) < 1e-12:
            dlnvol_dV = 0.0
        else: 
            dlnvol_dV = 1.0 / vega_black

        vega_n = bach_res[SimpleMetrics.VEGA]
        dlnvol_d_n_vol = dlnvol_dV * vega_n

        res[SimpleMetrics.D_LN_VOL_D_N_VOL] = dlnvol_d_n_vol
        res[SimpleMetrics.D_LN_VOL_D_FORWARD] = ln_res[SimpleMetrics.D_LN_VOL_D_FORWARD]
        res[SimpleMetrics.D_LN_VOL_D_STRIKE] = ln_res[SimpleMetrics.D_LN_VOL_D_STRIKE]
        res[SimpleMetrics.D_LN_VOL_D_TTE] = ln_res[SimpleMetrics.D_LN_VOL_D_TTE]

        return res

    ### utilities below

    @staticmethod
    def _implied_lognormal_vol_black(
        pv: float,
        forward: float,
        strike: float,
        time_to_expiry: float,
        option_type: Optional[CallOrPut] = CallOrPut.CALL,
        tol: Optional[float] = 1e-8,
        vol_min: Optional[float] = 0.0,
        vol_max: Optional[float] = 10.0,
        max_iter: Optional[int] = 1000,
    ) -> float:
        """
        Solves for the Black-76 implied lognormal volatility from a European option price using a
        hybrid Newton-Raphson and bisection method, subject to arbitrage bounds and convergence
        controls.

        Return "sigma" implied lognormal volatility
        """

        if time_to_expiry <=0:
            raise ValueError("Time to expiry must be positive")
        
        if option_type == CallOrPut.CALL:
            if pv <0 or pv > forward:
                raise ValueError("Outside bounds")
        elif option_type == CallOrPut.PUT:
            if pv < 0 or pv > strike:
                raise ValueError("Outside bounds")
        sigma = EuropeanOptionAnalytics._initial_log_normal_implied_vol_guess(forward, time_to_expiry, pv)
        sigma = max(vol_min + 1e-8, min(sigma, vol_max - 1e-8 ))

        f = forward
        k = strike
        t = time_to_expiry
        cp = option_type
        def price_and_vega(s):
            res = EuropeanOptionAnalytics.european_option_log_normal(f, k, t, s, option_type=cp, calc_risk=True)
            return res[SimpleMetrics.PV], res[SimpleMetrics.VEGA]
        
        pv_low, _ = price_and_vega(max(vol_min + 1e-8, 1e-8))
        pv_high, _ = price_and_vega(vol_max)

        if (pv < pv_low and option_type == CallOrPut.CALL) or (pv > pv_high and option_type == CallOrPut.PUT):
            pass

        a = vol_min + 1e-8
        b = vol_max

        for _ in range(max_iter):
            pv_sigma, vega_sigma = price_and_vega(sigma)
            diff = pv_sigma - pv 
            if abs(diff) < tol:
                return sigma
            if vega_sigma > 1e-12:
                sigma_new = sigma - diff/vega_sigma
            else:
                sigma_new = None

            if sigma_new is None or sigma_new <= a or sigma_new >= b:
                if diff > 0:
                    b = sigma
                else:
                    a = sigma
                sigma = 0.5 * (a+b)
            else:
                sigma = sigma_new
            sigma = max(a, min(sigma, b))

        return sigma
        

    @staticmethod
    def _implied_normal_vol_bachelier(
        pv: float,
        forward: float,
        strike: float,
        time_to_expiry: float,
        option_type: Optional[CallOrPut] = CallOrPut.CALL,
        tol: Optional[float] = 1e-8,
        vol_min: Optional[float] = 1e-8,
        vol_max: Optional[float] = 0.1,
        max_iter: Optional[int] = 100,
    ) -> float:
        """
        Solves for the Bachelier implied normal volatility from a European option price using a
        hybrid Newton-Raphson and bisection method, subject to arbitrage bounds and convergence
        controls.

        Return "sigma" implied lognormal volatility
        """

        if time_to_expiry <= 0:
            raise ValueError("T should be positive")
        if pv < -1e-12 :
            raise ValueError("PV must be non-negative")
        pv = max(pv, 0.0)
        sigma = EuropeanOptionAnalytics._initial_normal_implied_vol_guess(time_to_expiry, pv)
        sigma = max(vol_min + 1e-8, min(sigma, vol_max-1e-8))

        f = forward
        k = strike
        t = time_to_expiry
        cp = option_type
        
        def price_and_vega(s):
            res = EuropeanOptionAnalytics.european_option_normal(
                f, k, t, s, option_type=cp, calc_risk=True
            )
            return res[SimpleMetrics.PV], res[SimpleMetrics.VEGA]
        a = vol_min
        b = vol_max

        for _ in range(max_iter):
            pv_sigma, vega_sigma = price_and_vega(sigma)
            diff = pv_sigma - pv

            if abs(diff) < tol:
                return sigma
            
            if vega_sigma > 1e-12:
                sigma_new = sigma - diff / vega_sigma
            else:
                sigma_new = None

            if sigma_new is None or sigma_new <=a or sigma_new >= b:
                if diff > 0:
                    b= sigma
                else:
                    a = sigma
                sigma = 0.5 * (a+b)
            else:
                sigma = sigma_new
                sigma = max(a, min(sigma, b))

        return sigma

    @staticmethod
    def _initial_log_normal_implied_vol_guess(forward: float, time_to_expiry: float, pv: float):
        return math.sqrt(2 * math.pi / time_to_expiry) * pv / forward

    @staticmethod
    def _initial_normal_implied_vol_guess(time_to_expiry: float, pv: float):
        return pv * math.sqrt(2 * math.pi / time_to_expiry)
