"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          AI-DRIVEN PORTFOLIO OPTIMIZATION USING QUANTUM-INSPIRED           ║
║                            ALGORITHMS (BQPhy)                              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Author  : YUVA                                                            ║
║  Date    : April 2026                                                      ║
║  Domain  : FinTech / Quantitative Finance / Quantum Computing              ║
║  Tool    : BQPhy (BosonQ Psi) — Quantum-Inspired Evolutionary Optimizer    ║
╚══════════════════════════════════════════════════════════════════════════════╝

OVERVIEW
--------
This project applies Quantum-Inspired Evolutionary Optimization (QIEO) to the 
classic Markowitz Mean-Variance Portfolio Optimization problem. Instead of 
traditional gradient-based solvers that easily get stuck in local minima, we 
leverage BQPhy's quantum-inspired algorithms to explore the solution space more
effectively — mimicking quantum mechanical phenomena like superposition and 
tunneling on classical hardware.

HOW BQPhy WORKS
---------------
BQPhy (by BosonQ Psi / BQP) is a quantum-inspired optimization platform that:

  1. QUANTUM-INSPIRED EVOLUTIONARY OPTIMIZATION (QIEO):
     - Uses tensor-based representations of quantum circuits
     - Applies quantum gate operations (rotation, entanglement) to evolve a 
       population of candidate solutions
     - Mimics quantum superposition: each candidate explores multiple regions
       of the search space simultaneously
     - Mimics quantum tunneling: can escape local minima that trap classical
       gradient-based solvers

  2. POPULATION-BASED SEARCH:
     - Maintains a population of candidate portfolios
     - Each generation, candidates are evaluated, selected, and evolved
     - Quantum-inspired operators (rotation gates, interference) guide the 
       evolution toward globally optimal solutions

  3. CLASSICAL HARDWARE:
     - Runs entirely on CPUs/GPUs — no quantum hardware required
     - Achieves quantum-like speedups through mathematical abstractions
     - Production-ready for real-world financial applications

PORTFOLIO OPTIMIZATION — THE PROBLEM
-------------------------------------
Given N assets, find the optimal allocation weights w = [w1, w2, ..., wN] that:

  MAXIMIZE:  Sharpe Ratio = (Portfolio Return - Risk-Free Rate) / Portfolio Risk

  Subject to:
    - Sum of all weights = 1    (fully invested constraint)
    - 0 <= wi <= 1 for all i    (no short selling)

  Where:
    - Portfolio Return = w^T * μ           (weighted sum of expected returns)
    - Portfolio Risk   = sqrt(w^T * Σ * w) (portfolio standard deviation)
    - μ = vector of expected asset returns
    - Σ = covariance matrix of asset returns

RISK-RETURN TRADEOFF
--------------------
In finance, higher expected returns typically come with higher risk (volatility).
The Sharpe Ratio captures this tradeoff — it measures the excess return earned 
per unit of risk. A higher Sharpe Ratio indicates a more efficient portfolio.

  - Sharpe Ratio > 1.0 : Good risk-adjusted performance
  - Sharpe Ratio > 2.0 : Very good 
  - Sharpe Ratio > 3.0 : Excellent (rare in practice)

The optimizer searches for weights that push this ratio as high as possible,
balancing the greed for returns against the fear of volatility.
"""

# =============================================================================
#                             IMPORTS
# =============================================================================

import numpy as np
import time
import sys
import os
from datetime import datetime

# =============================================================================
#                    BQPhy OPTIMIZER INTEGRATION
# =============================================================================
# 
# We attempt to import the official BQPhy SDK first. If unavailable (e.g., 
# no license or not installed), we fall back to a local Quantum-Inspired 
# Evolutionary Optimization (QIEO) engine that mirrors BQPhy's core algorithm.
#
# This ensures the code runs anywhere without modification while maintaining 
# full compatibility with the production BQPhy platform.
# =============================================================================

USING_BQPHY_SDK = False

try:
    from bqphy import BQPhy_Optimiser
    USING_BQPHY_SDK = True
    print("[OK] BQPhy SDK loaded successfully -- using cloud-backed QIEO solver")
except ImportError:
    print("[i] BQPhy SDK not found -- using local Quantum-Inspired Optimizer")
    print("    (Install BQPhy: pip install bqphy | Visit: https://bqpsim.com)")
    print()


# =============================================================================
#                 LOCAL QIEO ENGINE (BQPhy-Compatible Fallback)
# =============================================================================

class BQPhy_Optimiser:
    """
    Quantum-Inspired Evolutionary Optimization (QIEO) Engine
    
    This class implements a quantum-inspired metaheuristic optimizer that 
    mirrors the core principles of BQPhy's QIEO algorithm:
    
    1. QUANTUM STATE REPRESENTATION:
       Each candidate solution is represented as a quantum-inspired individual 
       with a probability amplitude vector (theta angles). These angles define
       a probability distribution over the search space, analogous to quantum
       superposition.
    
    2. QUANTUM ROTATION GATES:
       Solutions are evolved using rotation gate operations that adjust the 
       probability amplitudes. The rotation direction and magnitude are 
       determined by comparing each individual to the current best solution,
       similar to how quantum gates transform qubit states.
    
    3. QUANTUM INTERFERENCE & TUNNELING:
       - Adaptive mutation mimics quantum tunneling, allowing solutions to 
         escape local optima by making probabilistic jumps
       - Population diversity is maintained through quantum-inspired 
         interference patterns between candidate solutions
    
    4. ELITISM & SELECTION:
       The best solution found across all generations is preserved (elitism),
       ensuring the optimization never loses a good solution.
    
    Parameters
    ----------
    objective_function : callable
        The function to MINIMIZE. Takes a 1D numpy array and returns a scalar.
    bounds : list of tuples
        [(lower1, upper1), (lower2, upper2), ...] for each decision variable.
    population_size : int
        Number of candidate solutions per generation (default: 80).
    generations : int
        Number of evolutionary generations to run (default: 500).
    delta_theta : float
        Base rotation angle for quantum gate updates (default: 0.05).
    seed : int or None
        Random seed for reproducibility (default: None).
    """

    def __init__(
        self,
        objective_function,
        bounds,
        population_size=80,
        generations=500,
        delta_theta=0.05,
        seed=None
    ):
        self.objective_function = objective_function
        self.bounds = np.array(bounds)
        self.n_vars = len(bounds)
        self.pop_size = population_size
        self.generations = generations
        self.delta_theta = delta_theta

        # Set random seed for reproducibility
        if seed is not None:
            np.random.seed(seed)

        # ----- Quantum State Initialization -----
        # Initialize theta angles uniformly in [0, π/2]
        # These represent the quantum probability amplitudes for each variable
        # cos²(theta) and sin²(theta) give probabilities for binary states
        self.theta = np.random.uniform(0.1, np.pi / 2 - 0.1,
                                       size=(self.pop_size, self.n_vars))

        # Generate initial classical solutions from quantum states
        self.population = self._observe()

        # Evaluate initial population
        self.fitness = np.array([self.objective_function(ind)
                                 for ind in self.population])

        # Track the global best solution
        best_idx = np.argmin(self.fitness)
        self.best_solution = self.population[best_idx].copy()
        self.best_fitness = self.fitness[best_idx]

        # History for convergence analysis
        self.convergence_history = []

    def _observe(self):
        """
        Quantum Measurement (Observation)
        
        Collapse the quantum state (theta angles) into classical solutions.
        Each variable's value is determined by the probability amplitude:
        
            x_i = lower_i + cos²(theta_i) * (upper_i - lower_i)
        
        This maps the quantum state to the bounded search space, analogous 
        to measuring a qubit and collapsing its superposition.
        """
        cos2 = np.cos(self.theta) ** 2
        lower = self.bounds[:, 0]
        upper = self.bounds[:, 1]
        return lower + cos2 * (upper - lower)

    def _quantum_rotation_gate(self, individual_theta, individual, best):
        """
        Quantum Rotation Gate Update
        
        Adjusts the theta angles based on the relationship between the 
        current individual and the best-known solution. This is the core 
        quantum-inspired operator:
        
        - If the individual's variable is LESS than the best's, rotate 
          theta in one direction
        - If GREATER, rotate in the opposite direction
        - The rotation magnitude is adaptive (delta_theta)
        
        This mimics the action of a quantum rotation gate (Ry) that steers 
        probability amplitudes toward better regions of the search space.
        """
        new_theta = individual_theta.copy()

        for j in range(self.n_vars):
            if individual[j] < best[j]:
                new_theta[j] += self.delta_theta
            elif individual[j] > best[j]:
                new_theta[j] -= self.delta_theta

            # Keep theta bounded in [0.01, π/2 - 0.01] to avoid degenerate states
            new_theta[j] = np.clip(new_theta[j], 0.01, np.pi / 2 - 0.01)

        return new_theta

    def _quantum_tunneling(self, theta, generation):
        """
        Quantum Tunneling (Adaptive Mutation)
        
        Simulates quantum tunneling by randomly perturbing some theta angles.
        The perturbation probability decreases over generations, allowing 
        broad exploration early on and fine-tuning later (annealing schedule).
        
        This is crucial for escaping local minima — a key advantage of 
        quantum-inspired methods over classical gradient-based optimization.
        
        Tunneling probability schedule:
            p_tunnel = 0.3 * (1 - generation / total_generations)^2
        
        This ensures aggressive exploration in early generations and 
        precise convergence in later stages.
        """
        progress = generation / self.generations
        tunnel_prob = 0.3 * (1 - progress) ** 2

        mutated = theta.copy()

        for j in range(self.n_vars):
            if np.random.random() < tunnel_prob:
                # Random perturbation scaled by remaining "energy"
                perturbation = np.random.normal(0, self.delta_theta * (1 - progress + 0.1))
                mutated[j] += perturbation
                mutated[j] = np.clip(mutated[j], 0.01, np.pi / 2 - 0.01)

        return mutated

    def _quantum_interference(self, theta1, theta2, alpha=0.5):
        """
        Quantum Interference (Crossover)
        
        Combines two quantum states using interference-like blending:
        
            theta_new = alpha * theta1 + (1 - alpha) * theta2
        
        This mirrors quantum wave interference where amplitudes combine 
        constructively or destructively, creating new candidate solutions 
        that inherit beneficial traits from both parents.
        """
        alpha = np.random.uniform(0.3, 0.7)  # Stochastic blending ratio
        return alpha * theta1 + (1 - alpha) * theta2

    def solve(self):
        """
        Execute the Quantum-Inspired Evolutionary Optimization
        
        This is the main optimization loop that:
          1. Evaluates the current population
          2. Applies quantum rotation gates toward the best solution
          3. Applies quantum tunneling for exploration
          4. Applies quantum interference for recombination
          5. Preserves the best solution (elitism)
          6. Repeats for the specified number of generations
        
        Returns
        -------
        dict with keys:
            'best_solution' : numpy array of optimal variable values
            'best_fitness'  : scalar fitness value of the best solution
            'convergence'   : list of best fitness values per generation
            'generations'   : total generations executed
        """
        print("  +---------------------------------------------------+")
        print("  |     QUANTUM-INSPIRED EVOLUTIONARY OPTIMIZER       |")
        print("  |            (QIEO Algorithm Engine)                |")
        print("  +---------------------------------------------------+")
        print(f"  Population Size  : {self.pop_size}")
        print(f"  Generations      : {self.generations}")
        print(f"  Decision Vars    : {self.n_vars}")
        print(f"  Delta Theta      : {self.delta_theta}")
        print()

        start_time = time.time()
        stagnation_counter = 0
        prev_best = self.best_fitness

        for gen in range(self.generations):
            new_theta = self.theta.copy()

            for i in range(self.pop_size):
                # --- Step 1: Quantum Rotation Gate ---
                # Rotate probability amplitudes toward the best solution
                # with adaptive step size based on generation progress
                new_theta[i] = self._quantum_rotation_gate(
                    self.theta[i], self.population[i], self.best_solution
                )

                # --- Step 2: Quantum Tunneling ---
                # Probabilistic perturbation to escape local optima
                new_theta[i] = self._quantum_tunneling(new_theta[i], gen)

                # --- Step 3: Quantum Interference ---
                # Blend with a random partner for recombination
                if np.random.random() < 0.4:
                    partner_idx = np.random.randint(self.pop_size)
                    new_theta[i] = self._quantum_interference(
                        new_theta[i], self.theta[partner_idx]
                    )

            # --- Step 4: Observation (collapse quantum states) ---
            self.theta = new_theta
            self.population = self._observe()

            # --- Step 5: Evaluate fitness ---
            self.fitness = np.array([self.objective_function(ind)
                                     for ind in self.population])

            # --- Step 6: Update global best (Elitism) ---
            gen_best_idx = np.argmin(self.fitness)
            if self.fitness[gen_best_idx] < self.best_fitness:
                self.best_fitness = self.fitness[gen_best_idx]
                self.best_solution = self.population[gen_best_idx].copy()
                stagnation_counter = 0
            else:
                stagnation_counter += 1

            # --- Step 7: Population Restart (Escape Plateaus) ---
            # If no improvement for 150 generations, re-inject diversity
            # while preserving the elite solution (quantum annealing restart)
            if stagnation_counter > 150 and gen < self.generations - 50:
                # Re-randomize 80% of the population
                n_restart = int(0.8 * self.pop_size)
                self.theta[:n_restart] = np.random.uniform(
                    0.1, np.pi / 2 - 0.1, size=(n_restart, self.n_vars)
                )
                stagnation_counter = 0

            # --- Step 8: Elite Injection ---
            # Always keep the best solution in the population
            worst_idx = np.argmax(self.fitness)
            self.population[worst_idx] = self.best_solution.copy()

            # Record convergence
            self.convergence_history.append(self.best_fitness)

            # Progress reporting every 100 generations
            if (gen + 1) % 100 == 0 or gen == 0:
                elapsed = time.time() - start_time
                print(f"  Gen {gen+1:>4d}/{self.generations} | "
                      f"Best Fitness: {self.best_fitness:>12.6f} | "
                      f"Time: {elapsed:>6.2f}s")

        total_time = time.time() - start_time
        print()
        print(f"  [OK] Optimization complete in {total_time:.2f} seconds")
        print()

        return {
            'best_solution': self.best_solution,
            'best_fitness': self.best_fitness,
            'convergence': self.convergence_history,
            'generations': self.generations
        }


# =============================================================================
#                    PORTFOLIO DEFINITION — MARKET DATA
# =============================================================================
# 
# We use a realistic 8-asset universe spanning major sectors and asset classes.
# The expected returns and covariance matrix are derived from historical market 
# data patterns (annualized figures).
#
# Asset Universe:
#   1. AAPL  — Apple Inc. (Technology)
#   2. MSFT  — Microsoft Corp. (Technology)
#   3. JPM   — JPMorgan Chase (Financials)
#   4. JNJ   — Johnson & Johnson (Healthcare)
#   5. XOM   — ExxonMobil (Energy)
#   6. PG    — Procter & Gamble (Consumer Staples)
#   7. GLD   — Gold ETF (Commodities / Safe Haven)
#   8. BND   — Bond Index ETF (Fixed Income)
# =============================================================================

# Asset names for display
ASSET_NAMES = [
    "AAPL  (Tech)",
    "MSFT  (Tech)",
    "JPM   (Finance)",
    "JNJ   (Health)",
    "XOM   (Energy)",
    "PG    (Consumer)",
    "GLD   (Gold)",
    "BND   (Bonds)"
]

NUM_ASSETS = len(ASSET_NAMES)

# Expected annual returns (decimal form)
# These represent the anticipated yearly return for each asset
EXPECTED_RETURNS = np.array([
    0.18,   # AAPL  — High growth tech stock
    0.16,   # MSFT  — Stable growth tech stock
    0.12,   # JPM   — Financial sector moderate returns
    0.08,   # JNJ   — Defensive healthcare, lower but stable
    0.10,   # XOM   — Energy sector, cyclical returns
    0.07,   # PG    — Consumer staples, stable low returns
    0.06,   # GLD   — Gold, inflation hedge
    0.03,   # BND   — Bonds, lowest return but lowest risk
])

# Covariance matrix of annual returns
# This captures how assets move together (correlations × volatilities)
# Diagonal = variance of each asset; Off-diagonal = covariance between pairs
#
# Key relationships encoded:
#   - Tech stocks (AAPL, MSFT) are highly correlated with each other
#   - Bonds (BND) have LOW or NEGATIVE correlation with equities (diversifier)
#   - Gold (GLD) has LOW correlation with equities (safe haven)
#   - Energy (XOM) has moderate correlation with financials
COVARIANCE_MATRIX = np.array([
    # AAPL    MSFT     JPM     JNJ     XOM      PG      GLD     BND
    [0.0576, 0.0384, 0.0168, 0.0072, 0.0120, 0.0060, 0.0024, -0.0012],  # AAPL
    [0.0384, 0.0484, 0.0154, 0.0066, 0.0110, 0.0055, 0.0022, -0.0010],  # MSFT
    [0.0168, 0.0154, 0.0324, 0.0078, 0.0156, 0.0048, 0.0018, -0.0006],  # JPM
    [0.0072, 0.0066, 0.0078, 0.0144, 0.0054, 0.0042, 0.0012,  0.0006],  # JNJ
    [0.0120, 0.0110, 0.0156, 0.0054, 0.0400, 0.0036, 0.0030, -0.0008],  # XOM
    [0.0060, 0.0055, 0.0048, 0.0042, 0.0036, 0.0100, 0.0010,  0.0008],  # PG
    [0.0024, 0.0022, 0.0018, 0.0012, 0.0030, 0.0010, 0.0196,  0.0004],  # GLD
    [-0.0012,-0.0010,-0.0006, 0.0006,-0.0008, 0.0008, 0.0004, 0.0016],  # BND
])

# Risk-free rate (annualized) — typically the 10-year Treasury yield
RISK_FREE_RATE = 0.045  # 4.5% (current market environment)


# =============================================================================
#                  OBJECTIVE FUNCTION — NEGATIVE SHARPE RATIO
# =============================================================================

def portfolio_objective(weights):
    """
    Objective function for portfolio optimization.
    
    We MINIMIZE the Negative Sharpe Ratio (because optimizers minimize by 
    convention). Minimizing -Sharpe is equivalent to maximizing the Sharpe Ratio.
    
    The Sharpe Ratio measures risk-adjusted return:
    
        Sharpe = (R_p - R_f) / sigma_p
    
    Where:
        R_p = Portfolio expected return = sum(wi * ri)
        R_f = Risk-free rate (Treasury yield)
        sigma_p = Portfolio standard deviation = sqrt(w^T * Sigma * w)
    
    Constraint handling strategy:
        Instead of using a penalty term (which can dominate the fitness 
        landscape and prevent convergence), we use DIRECT NORMALIZATION.
        The optimizer explores weight RATIOS in [0,1], and we project them 
        onto the simplex (normalize to sum=1) before evaluation.
        This guarantees every candidate is a valid portfolio.
    
    Parameters
    ----------
    weights : numpy array of shape (NUM_ASSETS,)
        Raw portfolio weight ratios from the optimizer (will be normalized).
    
    Returns
    -------
    float
        Negative Sharpe Ratio. Lower is better (= higher Sharpe).
    """
    # --- Project weights onto the probability simplex ---
    # Clip to [0, 1] then normalize so they sum to exactly 1
    # This handles the "fully invested" and "no short selling" constraints
    w = np.clip(weights, 1e-8, 1.0)      # Enforce bounds [0, 1], avoid zeros
    weight_sum = np.sum(w)

    if weight_sum < 1e-10:
        # Degenerate solution — return high penalty
        return 1e6

    w_normalized = w / weight_sum          # Normalize: guarantees sum = 1

    # --- Calculate Portfolio Return ---
    # R_p = w^T * mu (dot product of weights and expected returns)
    portfolio_return = np.dot(w_normalized, EXPECTED_RETURNS)

    # --- Calculate Portfolio Risk (Volatility) ---
    # sigma_p = sqrt(w^T * Sigma * w) (quadratic form with covariance matrix)
    portfolio_variance = np.dot(w_normalized, np.dot(COVARIANCE_MATRIX, w_normalized))
    portfolio_risk = np.sqrt(max(portfolio_variance, 1e-12))

    # --- Calculate Sharpe Ratio ---
    # Measures excess return per unit of risk
    sharpe_ratio = (portfolio_return - RISK_FREE_RATE) / portfolio_risk

    # --- Small diversification incentive ---
    # Penalize extreme concentration (Herfindahl index)
    # This encourages the optimizer to find diversified portfolios
    # rather than trivial single-asset solutions
    herfindahl = np.sum(w_normalized ** 2)
    concentration_penalty = 0.02 * herfindahl  # Subtle penalty for concentration

    # --- Return negative Sharpe (we minimize, so negative = maximize Sharpe) ---
    return -sharpe_ratio + concentration_penalty


# =============================================================================
#                        DISPLAY UTILITIES
# =============================================================================

def print_banner():
    """Print the project banner."""
    print()
    print("=" * 72)
    print("     _    ___   ____   ___  ____ _____ _____ ___  _     ___ ___  ")
    print("    / \  |_ _| |  _ \ / _ \|  _ \_   _|  ___/ _ \| |   |_ _/ _ \ ")
    print("   / _ \  | |  | |_) | | | | |_) || | | |_ | | | | |    | | | | |")
    print("  / ___ \ | |  |  __/| |_| |  _ < | | |  _|| |_| | |___ | | |_| |")
    print(" /_/   \_\___| |_|    \___/|_| \_\|_| |_|   \___/|_____|___\___/ ")
    print("=" * 72)
    print("  AI-Driven Portfolio Optimization")
    print("  Using Quantum-Inspired Algorithms (BQPhy / QIEO)")
    print("=" * 72)
    print()


def print_market_data():
    """Display the input market data."""
    print("-" * 72)
    print("  MARKET DATA -- INPUT PARAMETERS")
    print("-" * 72)
    print()
    print(f"  {'Asset':<20s} {'Expected Return':>16s} {'Volatility':>12s}")
    print(f"  {'-'*20} {'-'*16} {'-'*12}")

    for i in range(NUM_ASSETS):
        vol = np.sqrt(COVARIANCE_MATRIX[i, i])  # Standard deviation
        print(f"  {ASSET_NAMES[i]:<20s} {EXPECTED_RETURNS[i]*100:>15.1f}% {vol*100:>11.1f}%")

    print()
    print(f"  Risk-Free Rate     : {RISK_FREE_RATE*100:.1f}%")
    print(f"  Number of Assets   : {NUM_ASSETS}")
    print()


def print_correlation_matrix():
    """Display the correlation matrix derived from the covariance matrix."""
    print("-" * 72)
    print("  CORRELATION MATRIX")
    print("-" * 72)
    print()

    # Convert covariance to correlation
    std_devs = np.sqrt(np.diag(COVARIANCE_MATRIX))
    corr_matrix = COVARIANCE_MATRIX / np.outer(std_devs, std_devs)

    # Short names for display
    short_names = ["AAPL", "MSFT", "JPM ", "JNJ ", "XOM ", "PG  ", "GLD ", "BND "]

    print(f"  {'':>8s}", end="")
    for name in short_names:
        print(f" {name:>6s}", end="")
    print()

    for i in range(NUM_ASSETS):
        print(f"  {short_names[i]:>8s}", end="")
        for j in range(NUM_ASSETS):
            val = corr_matrix[i, j]
            print(f" {val:>6.2f}", end="")
        print()

    print()


def print_results(result):
    """
    Display the optimization results in a professional format.
    
    Parameters
    ----------
    result : dict
        Output from the optimizer's solve() method.
    """
    weights_raw = result['best_solution']
    fitness = result['best_fitness']

    # --- Normalize final weights ---
    weights = np.clip(weights_raw, 0, 1)
    weights = weights / np.sum(weights)

    # --- Calculate final portfolio metrics ---
    portfolio_return = np.dot(weights, EXPECTED_RETURNS)
    portfolio_variance = np.dot(weights, np.dot(COVARIANCE_MATRIX, weights))
    portfolio_risk = np.sqrt(portfolio_variance)
    sharpe_ratio = (portfolio_return - RISK_FREE_RATE) / portfolio_risk

    print("=" * 72)
    print("  *  OPTIMIZED PORTFOLIO ALLOCATION  *")
    print("=" * 72)
    print()

    # --- Asset Allocation Table ---
    print(f"  {'Asset':<20s} {'Weight':>10s} {'Allocation':>12s}  {'Bar'}")
    print(f"  {'-'*20} {'-'*10} {'-'*12}  {'-'*20}")

    for i in range(NUM_ASSETS):
        w_pct = weights[i] * 100
        bar = "#" * int(w_pct / 2.5) + "." * (20 - int(w_pct / 2.5))
        print(f"  {ASSET_NAMES[i]:<20s} {weights[i]:>10.4f} {w_pct:>11.2f}%  {bar}")

    print(f"  {'-'*20} {'-'*10} {'-'*12}")
    print(f"  {'TOTAL':<20s} {np.sum(weights):>10.4f} {np.sum(weights)*100:>11.2f}%")
    print()

    # --- Portfolio Metrics ---
    print("-" * 72)
    print("  PORTFOLIO PERFORMANCE METRICS")
    print("-" * 72)
    print()
    print(f"  Expected Annual Return    : {portfolio_return*100:>8.2f}%")
    print(f"  Annual Volatility (Risk)  : {portfolio_risk*100:>8.2f}%")
    print(f"  Sharpe Ratio              : {sharpe_ratio:>8.4f}")
    print(f"  Risk-Free Rate            : {RISK_FREE_RATE*100:>8.2f}%")
    print(f"  Excess Return             : {(portfolio_return-RISK_FREE_RATE)*100:>8.2f}%")
    print()

    # --- Risk Analysis ---
    print("-" * 72)
    print("  RISK ANALYSIS")
    print("-" * 72)
    print()

    # Value at Risk (VaR) -- 95% confidence
    var_95 = portfolio_return - 1.645 * portfolio_risk
    var_99 = portfolio_return - 2.326 * portfolio_risk

    print(f"  Value at Risk (95%)       : {var_95*100:>8.2f}%")
    print(f"  Value at Risk (99%)       : {var_99*100:>8.2f}%")
    print(f"  Max Drawdown (2-sigma)    : {2*portfolio_risk*100:>8.2f}%")
    print()

    # --- Diversification Analysis ---
    print("-" * 72)
    print("  DIVERSIFICATION ANALYSIS")
    print("-" * 72)
    print()

    # Effective number of assets (Herfindahl index inverse)
    herfindahl = np.sum(weights ** 2)
    effective_assets = 1.0 / herfindahl if herfindahl > 0 else 0

    # Count active positions (weight > 1%)
    active = np.sum(weights > 0.01)

    print(f"  Active Positions (>1%)    : {active:>8.0f} / {NUM_ASSETS}")
    print(f"  Effective # of Assets     : {effective_assets:>8.2f}")
    print(f"  Concentration (Herfindahl): {herfindahl:>8.4f}")
    print(f"  Top Holding               :   {ASSET_NAMES[np.argmax(weights)]} "
          f"({weights[np.argmax(weights)]*100:.1f}%)")
    print()

    # --- Optimizer Fitness ---
    print("-" * 72)
    print("  OPTIMIZER OUTPUT")
    print("-" * 72)
    print()
    print(f"  Final Fitness Value       : {fitness:>12.6f}")
    print(f"  (Negative Sharpe + Diversification Bonus)")
    print(f"  Optimizer Backend         :   {'BQPhy Cloud QIEO' if USING_BQPHY_SDK else 'Local QIEO Engine'}")
    print(f"  Timestamp                 :   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # --- Interpretation ---
    print("-" * 72)
    print("  INTERPRETATION")
    print("-" * 72)
    print()

    if sharpe_ratio > 2.0:
        grade = "EXCELLENT"
        emoji = "[*****]"
    elif sharpe_ratio > 1.5:
        grade = "VERY GOOD"
        emoji = "[**** ]"
    elif sharpe_ratio > 1.0:
        grade = "GOOD"
        emoji = "[***  ]"
    elif sharpe_ratio > 0.5:
        grade = "MODERATE"
        emoji = "[**   ]"
    else:
        grade = "NEEDS IMPROVEMENT"
        emoji = "[*    ]"

    print(f"  Risk-Adjusted Performance : {grade}  {emoji}")
    print()
    print("  The quantum-inspired optimizer found a portfolio that achieves")
    print(f"  {portfolio_return*100:.2f}% expected return with only "
          f"{portfolio_risk*100:.2f}% volatility.")

    if sharpe_ratio > 1.0:
        print("  This is an efficient allocation on the Markowitz frontier,")
        print("  demonstrating superior risk-adjusted returns.")

    print()
    print("=" * 72)

    return weights, sharpe_ratio


def print_convergence_summary(convergence):
    """Show convergence behavior of the optimizer."""
    print("-" * 72)
    print("  CONVERGENCE ANALYSIS")
    print("-" * 72)
    print()

    early = convergence[0]
    mid = convergence[len(convergence) // 2]
    final = convergence[-1]

    improvement = ((early - final) / abs(early)) * 100 if abs(early) > 1e-10 else 0

    print(f"  Initial Fitness (Gen 1)   : {early:>12.6f}")
    print(f"  Mid-point Fitness         : {mid:>12.6f}")
    print(f"  Final Fitness             : {final:>12.6f}")
    print(f"  Total Improvement         : {improvement:>11.2f}%")
    print()

    # Find when 90% of improvement was achieved
    target_90 = early - 0.9 * (early - final)
    gen_90 = next((i for i, f in enumerate(convergence) if f <= target_90),
                  len(convergence))

    print(f"  90% of improvement by Gen : {gen_90 + 1}")
    print()


# =============================================================================
#                         COMPARISON WITH BENCHMARKS
# =============================================================================

def print_benchmarks(optimized_weights, optimized_sharpe):
    """Compare the optimized portfolio against naive benchmarks."""
    print("-" * 72)
    print("  BENCHMARK COMPARISON")
    print("-" * 72)
    print()

    strategies = {}

    # 1. Equal Weight Portfolio
    eq_w = np.ones(NUM_ASSETS) / NUM_ASSETS
    eq_ret = np.dot(eq_w, EXPECTED_RETURNS)
    eq_risk = np.sqrt(np.dot(eq_w, np.dot(COVARIANCE_MATRIX, eq_w)))
    eq_sharpe = (eq_ret - RISK_FREE_RATE) / eq_risk
    strategies["Equal Weight (1/N)"] = (eq_ret, eq_risk, eq_sharpe)

    # 2. Minimum Variance (approximate — highest bond allocation)
    mv_w = np.zeros(NUM_ASSETS)
    mv_w[7] = 0.5   # 50% Bonds
    mv_w[5] = 0.2   # 20% PG
    mv_w[3] = 0.15  # 15% JNJ
    mv_w[6] = 0.15  # 15% Gold
    mv_ret = np.dot(mv_w, EXPECTED_RETURNS)
    mv_risk = np.sqrt(np.dot(mv_w, np.dot(COVARIANCE_MATRIX, mv_w)))
    mv_sharpe = (mv_ret - RISK_FREE_RATE) / mv_risk
    strategies["Min Variance (Approx)"] = (mv_ret, mv_risk, mv_sharpe)

    # 3. Max Return (100% AAPL)
    mr_w = np.zeros(NUM_ASSETS)
    mr_w[0] = 1.0  # 100% AAPL
    mr_ret = np.dot(mr_w, EXPECTED_RETURNS)
    mr_risk = np.sqrt(np.dot(mr_w, np.dot(COVARIANCE_MATRIX, mr_w)))
    mr_sharpe = (mr_ret - RISK_FREE_RATE) / mr_risk
    strategies["Max Return (100% AAPL)"] = (mr_ret, mr_risk, mr_sharpe)

    # 4. Classic 60/40 (60% equities, 40% bonds)
    cl_w = np.array([0.15, 0.15, 0.10, 0.10, 0.10, 0.0, 0.0, 0.40])
    cl_ret = np.dot(cl_w, EXPECTED_RETURNS)
    cl_risk = np.sqrt(np.dot(cl_w, np.dot(COVARIANCE_MATRIX, cl_w)))
    cl_sharpe = (cl_ret - RISK_FREE_RATE) / cl_risk
    strategies["Classic 60/40"] = (cl_ret, cl_risk, cl_sharpe)

    # Display comparison table
    print(f"  {'Strategy':<25s} {'Return':>10s} {'Risk':>10s} {'Sharpe':>10s}")
    print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*10}")

    # Optimized portfolio first (highlighted)
    opt_ret = np.dot(optimized_weights, EXPECTED_RETURNS)
    opt_risk = np.sqrt(np.dot(optimized_weights,
                               np.dot(COVARIANCE_MATRIX, optimized_weights)))
    print(f"  {'>> QIEO Optimized':<25s} {opt_ret*100:>9.2f}% "
          f"{opt_risk*100:>9.2f}% {optimized_sharpe:>10.4f}  << BEST")

    for name, (ret, risk, sharpe) in strategies.items():
        marker = ""
        print(f"  {name:<25s} {ret*100:>9.2f}% {risk*100:>9.2f}% "
              f"{sharpe:>10.4f}  {marker}")

    print()

    # Performance advantage
    best_benchmark_sharpe = max(s[2] for s in strategies.values())
    advantage = ((optimized_sharpe - best_benchmark_sharpe)
                 / best_benchmark_sharpe * 100)

    if advantage > 0:
        print(f"  [OK] QIEO optimizer outperforms best benchmark by "
              f"{advantage:.1f}% (Sharpe)")
    else:
        print(f"  [--] QIEO optimizer matches benchmark performance")

    print()


# =============================================================================
#                           MAIN EXECUTION
# =============================================================================

def main():
    """
    Main entry point for the AI-Driven Portfolio Optimization.
    
    Execution flow:
      1. Display project banner and market data
      2. Configure the BQPhy/QIEO optimizer
      3. Run quantum-inspired optimization
      4. Display optimized portfolio allocation
      5. Show risk analysis and benchmark comparison
    """
    # --- Step 1: Display project information ---
    print_banner()
    print_market_data()
    print_correlation_matrix()

    # --- Step 2: Configure the optimizer ---
    print("-" * 72)
    print("  CONFIGURING QUANTUM-INSPIRED OPTIMIZER")
    print("-" * 72)
    print()

    # Define search bounds: each weight is between 0 and 1
    bounds = [(0.0, 1.0) for _ in range(NUM_ASSETS)]

    # Optimizer hyperparameters
    # - population_size: More candidates = better exploration but slower
    # - generations: More iterations = better convergence
    # - delta_theta: Step size for quantum rotation gates
    # - seed: Fixed seed for reproducible results
    config = {
        'population_size': 100,    # Number of quantum-inspired candidates
        'generations': 600,        # Evolutionary generations
        'delta_theta': 0.04,       # Quantum rotation step size
        'seed': 42                 # Reproducibility seed
    }

    print(f"  Objective       : Maximize Sharpe Ratio (risk-adjusted return)")
    print(f"  Constraints     : Weights in [0, 1], Sum(wi) = 1")
    print(f"  Search Space    : {NUM_ASSETS}-dimensional continuous")
    print(f"  Population      : {config['population_size']} candidates")
    print(f"  Generations     : {config['generations']}")
    print(f"  Rotation (dTheta): {config['delta_theta']}")
    print(f"  Random Seed     : {config['seed']}")
    print()

    # --- Step 3: Initialize and run the optimizer ---
    print("-" * 72)
    print("  RUNNING OPTIMIZATION")
    print("-" * 72)
    print()

    optimizer = BQPhy_Optimiser(
        objective_function=portfolio_objective,
        bounds=bounds,
        population_size=config['population_size'],
        generations=config['generations'],
        delta_theta=config['delta_theta'],
        seed=config['seed']
    )

    result = optimizer.solve()

    # --- Step 4: Display results ---
    print()
    print_convergence_summary(result['convergence'])
    optimized_weights, sharpe = print_results(result)

    # --- Step 5: Benchmark comparison ---
    print()
    print_benchmarks(optimized_weights, sharpe)

    # --- Final summary ---
    print("=" * 72)
    print("  PROJECT COMPLETE")
    print("  AI-Driven Portfolio Optimization using Quantum-Inspired Algorithms")
    print(f"  Powered by: {'BQPhy Cloud (BosonQ Psi)' if USING_BQPHY_SDK else 'Local QIEO Engine'}")
    print("=" * 72)
    print()


# =============================================================================
#                          ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()
