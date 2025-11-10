import numpy as np
from itertools import product
from typing import List, Dict, Tuple, Any, Optional
from .constants import (
    L4_BASE, L8_BASE, L16_BASE, L9_BASE, L27_BASE,
    UNSUPPORTED_DESIGN_ERROR, LEVEL_COUNT_ERROR, MIN_FACTOR_ERROR,
    MAX_FACTOR_ERROR, INVALID_LEVELS_ERROR
)

def generate_taguchi_array(levels_per_factor: List[List[Any]]) -> List[List[int]]:
    """
    Generate Taguchi experimental design array based on factor levels.
    
    Args:
        levels_per_factor: List of level configurations for each factor
        
    Returns:
        List of experiment configurations as index arrays
    
    Raises:
        ValueError: For unsupported configurations
    """
    n_factors = len(levels_per_factor)
    n_levels = [len(levels) for levels in levels_per_factor]
    uniform_level = n_levels[0]
    
    # Validate uniform levels
    if not all(nl == uniform_level for nl in n_levels):
        raise ValueError(UNSUPPORTED_DESIGN_ERROR)
    
    # Handle 2-level designs
    if uniform_level == 2:
        if n_factors < 2:
            raise ValueError(MIN_FACTOR_ERROR.format(2))
        if n_factors > 31:
            raise ValueError(MAX_FACTOR_ERROR[2])
        
        if n_factors <= 3:
            base = L4_BASE
        elif n_factors <= 7:
            base = L8_BASE
        elif n_factors <= 15:
            base = L16_BASE
        else:
            raise NotImplementedError("L32 array not implemented in this version")
    
    # Handle 3-level designs
    elif uniform_level == 3:
        if n_factors < 2:
            raise ValueError(MIN_FACTOR_ERROR.format(3))
        if n_factors > 13:
            raise ValueError(MAX_FACTOR_ERROR[3])
        
        if n_factors <= 4:
            base = L9_BASE
        else:
            base = L27_BASE
    else:
        raise ValueError(f"Unsupported number of levels: {uniform_level}. Only 2 or 3 levels supported.")
    
    return [row[:n_factors] for row in base]

def newton_minimization_local_refinement(
    factors: List[str],
    levels: List[List[Any]],
    level_means_per_factor: List[Dict[Any, float]],
    best_levels: List[Any],
    optimization_direction: str = "higher_is_better"
) -> Dict[str, float]:
    """
    Perform Newton minimization for continuous factor refinement.
    
    Args:
        factors: Factor names
        levels: Level values for each factor
        level_means_per_factor: Mean results per level per factor
        best_levels: Current best discrete levels
        optimization_direction: "higher_is_better" or "lower_is_better"
    
    Returns:
        Dictionary of optimal continuous values per factor
    """
    optimal_points = {}
    direction_multiplier = -1 if optimization_direction == "lower_is_better" else 1
    
    for i, factor_name in enumerate(factors):
        factor_levels = levels[i]
        # Skip non-numeric or insufficient levels
        if not (all(isinstance(l, (int, float)) for l in factor_levels) and len(factor_levels) >= 3):
            continue
        
        current_level_means = level_means_per_factor[i]
        sorted_levels = sorted(current_level_means.keys())
        sorted_means = np.array([current_level_means[level] for level in sorted_levels])
        x_vals = np.array(sorted_levels)
        y_vals = sorted_means * direction_multiplier
        
        try:
            coeffs = np.polyfit(x_vals, y_vals, deg=2)
            a, b, _ = coeffs
        except (np.linalg.LinAlgError, TypeError):
            continue
        
        # Handle near-linear cases
        if abs(a) < 1e-12:
            optimal_x = best_levels[i]
        else:
            optimal_x = -b / (2 * a)
        
        # Clamp to factor bounds
        min_bound, max_bound = min(factor_levels), max(factor_levels)
        optimal_x = np.clip(optimal_x, min_bound, max_bound)
        optimal_points[factor_name] = float(optimal_x)
    
    return optimal_points

def generate_new_levels_from_ranges(
    factors: List[str],
    original_levels: List[List[Any]],
    log_flags: List[bool],
    suggested_ranges: Dict[str, Tuple[float, float]],
    num_levels: int = 3
) -> List[List[float]]:
    """
    Generate new factor levels based on refined ranges.
    
    Args:
        factors: Factor names
        original_levels: Original level configurations
        log_flags: Log-scale flags per factor
        suggested_ranges: Refined ranges from optimization
        num_levels: Number of new levels to generate
    
    Returns:
        New level configurations
    
    Raises:
        ValueError: For inconsistent level counts
    """
    new_levels_list = []
    
    for i, factor in enumerate(factors):
        orig_lvls = original_levels[i]
        is_numeric = all(isinstance(x, (int, float)) for x in orig_lvls)
        
        if not is_numeric:
            new_levels_list.append(orig_lvls)
            continue
        
        low, high = suggested_ranges.get(
            factor, 
            (min(orig_lvls), max(orig_lvls))
        )
        low = max(low, min(orig_lvls))
        high = min(high, max(orig_lvls))
        
        if log_flags[i]:
            log_low = np.log10(low)
            log_high = np.log10(high)
            new_lvls = np.power(10, np.linspace(log_low, log_high, num_levels))
        else:
            new_lvls = np.linspace(low, high, num_levels)
        
        new_levels_list.append([float(f"{x:.8g}") for x in new_lvls])
    
    # Validate uniform level counts
    level_counts = [len(l) for l in new_levels_list]
    if len(set(level_counts)) != 1:
        raise ValueError("Mixed number of levels - cannot generate Taguchi array")
    
    return new_levels_list

def analyze_experiments(
    factors: List[str],
    levels: List[List[Any]],
    experiment_indices: List[List[int]],
    results: List[float],
    optimization_direction: str = "higher_is_better",
    log_scale_flags: Optional[List[bool]] = None,
    num_new_levels: int = 3
) -> Tuple[Dict[str, Dict[Any, float]], List[Any], Dict[str, Tuple[float, float]]]:
    """
    Analyze experimental results and suggest refinements.
    
    Args:
        factors: Factor names
        levels: Level configurations
        experiment_indices: Experimental design indices
        results: Measured results
        optimization_direction: "higher_is_better" or "lower_is_better"
        log_scale_flags: Log-scale indicators per factor
        num_new_levels: Number of levels for refined experiments
    
    Returns:
        Tuple containing:
        - Level mean analysis per factor
        - Best discrete levels
        - Suggested continuous ranges
    """
    if log_scale_flags is None:
        log_scale_flags = [False] * len(factors)
    
    # Adjust results based on optimization direction
    adjusted_results = [
        -result if optimization_direction == "lower_is_better" else result
        for result in results
    ]
    
    analysis = {}
    best_levels = []
    level_means_per_factor = []
    
    for i, factor in enumerate(factors):
        level_means = {}
        for level_idx, level_val in enumerate(levels[i]):
            # Filter results for this level
            relevant_results = [
                res for exp_idx, res in zip(experiment_indices, adjusted_results)
                if exp_idx[i] == level_idx
            ]
            level_means[level_val] = np.mean(relevant_results) if relevant_results else 0.0
        
        analysis[factor] = level_means
        best_level = max(level_means, key=level_means.get)
        best_levels.append(best_level)
        level_means_per_factor.append(level_means)
    
    # Perform Newton refinement
    optimal_points = newton_minimization_local_refinement(
        factors, levels, level_means_per_factor, best_levels, optimization_direction
    )
    
    # Generate suggested ranges
    suggested_ranges = {}
    for i, factor in enumerate(factors):
        orig_lvls = levels[i]
        if factor not in optimal_points:
            continue
        
        opt_x = optimal_points[factor]
        span = (max(orig_lvls) - min(orig_lvls)) * 0.3
        low = max(min(orig_lvls), opt_x - span)
        high = min(max(orig_lvls), opt_x + span)
        suggested_ranges[factor] = (low, high)
    
    return analysis, best_levels, suggested_ranges