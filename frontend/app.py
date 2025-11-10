import streamlit as st
import pandas as pd
import numpy as np
from itertools import product
import json

# ----------------------------
# Helper: Generate Taguchi-like array
# ----------------------------
def generate_taguchi_array(levels_per_factor):
    n_factors = len(levels_per_factor)
    n_levels = [len(levels) for levels in levels_per_factor]

    if all(nl == 2 for nl in n_levels) and 2 <= n_factors <= 3:
        L4_base = [[0,0,0], [0,1,1], [1,0,1], [1,1,0]]
        return [row[:n_factors] for row in L4_base]
    elif all(nl == 2 for nl in n_levels) and 2 <= n_factors <= 7:
        L8_base = [
            [0,0,0,0,0,0,0],
            [0,0,0,1,1,1,1],
            [0,1,1,0,0,1,1],
            [0,1,1,1,1,0,0],
            [1,0,1,0,1,0,1],
            [1,0,1,1,0,1,0],
            [1,1,0,0,1,1,0],
            [1,1,0,1,0,0,1]
        ]
        return [row[:n_factors] for row in L8_base]
    elif all(nl == 2 for nl in n_levels) and 2 <= n_factors <= 15:
        L16_base = [
            [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
            [0,0,0,0,0,0,0,1,1,1,1,1,1,1,1],
            [0,0,0,1,1,1,1,0,0,0,0,1,1,1,1],
            [0,0,0,1,1,1,1,1,1,1,1,0,0,0,0],
            [0,1,1,0,0,1,1,0,0,1,1,0,0,1,1],
            [0,1,1,0,0,1,1,1,1,0,0,1,1,0,0],
            [0,1,1,1,1,0,0,0,0,1,1,1,1,0,0],
            [0,1,1,1,1,0,0,1,1,0,0,0,0,1,1],
            [1,0,1,0,1,0,1,0,1,0,1,0,1,0,1],
            [1,0,1,0,1,0,1,1,0,1,0,1,0,1,0],
            [1,0,1,1,0,1,0,0,1,0,1,1,0,1,0],
            [1,0,1,1,0,1,0,1,0,1,0,0,1,0,1],
            [1,1,0,0,1,1,0,0,1,1,0,0,1,1,0],
            [1,1,0,0,1,1,0,1,0,0,1,1,0,0,1],
            [1,1,0,1,0,0,1,0,1,1,0,1,0,0,1],
            [1,1,0,1,0,0,1,1,0,0,1,0,1,1,0]
        ]
        return [row[:n_factors] for row in L16_base]
    elif all(nl == 3 for nl in n_levels) and 2 <= n_factors <= 4:
        L9_base = [
            [0,0,0,0],
            [0,1,1,1],
            [0,2,2,2],
            [1,0,1,2],
            [1,1,2,0],
            [1,2,0,1],
            [2,0,2,1],
            [2,1,0,2],
            [2,2,1,0]
        ]
        return [row[:n_factors] for row in L9_base]
    elif all(nl == 3 for nl in n_levels) and 5 <= n_factors <= 13:
        L27_base = [
            [0,0,0,0,0,0,0,0,0,0,0,0,0],
            [0,0,0,1,1,1,1,1,1,1,1,1,1],
            [0,0,0,2,2,2,2,2,2,2,2,2,2],
            [0,1,1,0,0,0,1,1,1,2,2,2,2],
            [0,1,1,1,1,1,2,2,2,0,0,0,0],
            [0,1,1,2,2,2,0,0,0,1,1,1,1],
            [0,2,2,0,0,0,2,2,2,1,1,1,1],
            [0,2,2,1,1,1,0,0,0,2,2,2,2],
            [0,2,2,2,2,2,1,1,1,0,0,0,0],
            [1,0,1,0,1,2,0,1,2,0,1,2,0],
            [1,0,1,1,2,0,1,2,0,1,2,0,1],
            [1,0,1,2,0,1,2,0,1,2,0,1,2],
            [1,1,2,0,1,2,1,2,0,2,0,1,2],
            [1,1,2,1,2,0,2,0,1,0,1,2,0],
            [1,1,2,2,0,1,0,1,2,1,2,0,1],
            [1,2,0,0,1,2,2,0,1,1,2,0,1],
            [1,2,0,1,2,0,0,1,2,2,0,1,2],
            [1,2,0,2,0,1,1,2,0,0,1,2,0],
            [2,0,2,0,2,1,0,2,1,0,2,1,0],
            [2,0,2,1,0,2,1,0,2,1,0,2,1],
            [2,0,2,2,1,0,2,1,0,2,1,0,2],
            [2,1,0,0,2,1,1,0,2,2,1,0,2],
            [2,1,0,1,0,2,2,1,0,0,2,1,0],
            [2,1,0,2,1,0,0,2,1,1,0,2,1],
            [2,2,1,0,2,1,2,1,0,1,0,2,1],
            [2,2,1,1,0,2,0,2,1,2,1,0,2],
            [2,2,1,2,1,0,1,0,2,0,2,1,0]
        ]
        return [row[:n_factors] for row in L27_base]
    elif all(nl == 2 for nl in n_levels) and 2 <= n_factors <= 31:
        L32_base = [
            [0]*31,
            [0]*15 + [1]*16,
            [0]*7 + [1]*8 + [0]*8 + [1]*8,
            # ... simplified; in practice use full L32
        ]
        # For brevity, we'll fall back to L16 if >15 factors (or error)
        st.error("L32 array not fully implemented in demo. Reduce to ≤15 factors.")
        return []
    else:
        if all(nl == 2 for nl in n_levels):
            if n_factors < 2:
                st.error("❌ At least 2 factors required for 2-level arrays.")
            elif n_factors > 15:
                st.error("❌ This demo supports up to 15 two-level factors (L16).")
            else:
                st.error(f"❌ No Taguchi design for {n_factors} two-level factors.")
        elif all(nl == 3 for nl in n_levels):
            if n_factors < 2:
                st.error("❌ At least 2 factors required for 3-level arrays.")
            elif n_factors > 13:
                st.error("❌ Max 13 three-level factors (L27).")
            else:
                st.error(f"❌ No Taguchi design for {n_factors} three-level factors.")
        else:
            st.error("❌ Mixed-level designs not supported. All factors must have same number of levels (2 or 3).")
        return []


# ----------------------------
# Newton Minimization
# ----------------------------
def newton_minimization_local_refinement(factors, levels, level_means_per_factor, best_levels, optimization_direction="higher_is_better"):
    """
    For each numeric factor (with >=3 levels), fit a quadratic model to (level, mean_result).
    Use the model to compute the Newton optimum (vertex of parabola).
    Returns a dict: {factor_name: optimal_x}.
    Note: Assumes higher_is_better; flips sign internally if lower_is_better.
    """
    optimal_points = {}
    for i, factor_name in enumerate(factors):
        factor_levels = levels[i]
        if not (all(isinstance(l, (int, float)) for l in factor_levels) and len(factor_levels) >= 3):
            continue  # Skip categorical or low-level factors

        current_level_means = level_means_per_factor[i]
        sorted_levels = sorted(current_level_means.keys())
        sorted_means = np.array([current_level_means[level] for level in sorted_levels])
        x_vals = np.array(sorted_levels)

        # Adjust for optimization direction
        if optimization_direction == "lower_is_better":
            y_vals = -sorted_means  # Maximize negative = minimize original
        else:
            y_vals = sorted_means

        try:
            # Fit quadratic: y = a*x^2 + b*x + c
            coeffs = np.polyfit(x_vals, y_vals, deg=2)
            a, b, _ = coeffs
        except np.linalg.LinAlgError:
            continue  # Skip if fit fails

        # Newton optimum: vertex of parabola
        if abs(a) < 1e-12:
            # Nearly linear → use best observed level
            optimal_x = best_levels[i]
        else:
            optimal_x = -b / (2 * a)

        # Clamp to original factor bounds
        min_bound, max_bound = min(factor_levels), max(factor_levels)
        optimal_x = np.clip(optimal_x, min_bound, max_bound)

        optimal_points[factor_name] = float(optimal_x)

    return optimal_points

# ----------------------------
# Generate new levels from Newton ranges
# ----------------------------
def generate_new_levels_from_ranges(factors, original_levels, log_flags, suggested_ranges, num_levels=3):
    new_levels_list = []
    for i, factor in enumerate(factors):
        orig_lvls = original_levels[i]
        is_numeric = all(isinstance(x, (int, float)) for x in orig_lvls)
        if not is_numeric:
            new_levels_list.append(orig_lvls)
            continue
        if factor in suggested_ranges:
            low, high = suggested_ranges[factor]
            low = max(low, min(orig_lvls))
            high = min(high, max(orig_lvls))
        else:
            low, high = min(orig_lvls), max(orig_lvls)
        if log_flags[i]:
            log_low = np.log10(low)
            log_high = np.log10(high)
            new_lvls = np.power(10, np.linspace(log_low, log_high, num_levels)).tolist()
        else:
            new_lvls = np.linspace(low, high, num_levels).tolist()
        new_lvls = [float(f"{x:.8g}") for x in new_lvls]
        new_levels_list.append(new_lvls)
    # Validate uniformity
    n_per_factor = [len(l) for l in new_levels_list]
    if len(set(n_per_factor)) != 1:
        raise ValueError("Mixed number of levels – cannot generate Taguchi array.")
    return new_levels_list


# ----------------------------
# Analyze Experiments
# ----------------------------
def analyze_experiments(factors, levels, experiment_indices, results, optimization_direction="higher_is_better", log_scale_flags=None, num_new_levels=3):
    if log_scale_flags is None:
        log_scale_flags = [False] * len(factors)
    results_for_analysis = [-r for r in results] if optimization_direction == "lower_is_better" else results
    analysis = {}
    best_levels = []
    level_means_per_factor = []
    for i, factor in enumerate(factors):
        level_means = {}
        for level_idx, level_val in enumerate(levels[i]):
            relevant_results = [
                res for exp_idx, res in zip(experiment_indices, results_for_analysis)
                if exp_idx[i] == level_idx
            ]
            level_means[level_val] = np.mean(relevant_results) if relevant_results else 0.0
        analysis[factor] = level_means
        best_level = max(level_means, key=level_means.get)
        best_levels.append(best_level)
        level_means_per_factor.append(level_means)
    optimal_points = newton_minimization_local_refinement(
        factors, levels, level_means_per_factor, best_levels, optimization_direction
    )

    new_levels_list = {}
    for i, factor in enumerate(factors):
        orig_lvls = levels[i]
        if factor in optimal_points:
            opt_x = optimal_points[factor]
            span = (max(orig_lvls) - min(orig_lvls)) * 0.3  # 30% of original span
            low = max(min(orig_lvls), opt_x - span)
            high = min(max(orig_lvls), opt_x + span)
            if log_scale_flags[i]:
                new_lvls = np.power(10, np.linspace(np.log10(low), np.log10(high), num_new_levels)).tolist()
            else:
                new_lvls = np.linspace(low, high, num_new_levels).tolist()
            new_lvls = [float(f"{x:.8g}") for x in new_lvls]
        else:
            new_lvls = orig_lvls  # fallback
        new_levels_list[factor] = (min(new_lvls), max(new_lvls))    
    print("Suggested Ranges from Newton Minimization:", new_levels_list)
    return analysis, best_levels, new_levels_list


# ----------------------------
# Streamlit App
# ----------------------------
st.set_page_config(page_title="Interactive Experiment Optimizer", layout="wide")
st.title("🧪 Interactive Experiment Optimizer")
st.markdown("Design experiments, log results, and iteratively refine your search space.")

# Initialize session state
for key, default in {
    "experiments_submitted": False,
    "experiment_data": None,
    "results": [],
    "analysis_done": False,
    "optimization_direction": "higher_is_better",
    "experiment_history": [],
    "suggested_ranges": {},
    "log_scale_flags": [],
    "discretization_preferences": [],
    "newton_refinement_applied": False,  # NEW flag
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ----------------------------
# Step 1: Define Variables
# ----------------------------
st.header("1. Define Your Variables")
num_vars = st.number_input("Number of variables (factors)", min_value=2, max_value=13, value=3, step=1)
factors = []
levels_list = []
discretization_prefs = []
for i in range(num_vars):
    with st.expander(f"Variable {i+1}", expanded=True):
        name = st.text_input(f"Name", value=f"Var_{i+1}", key=f"name_{i}")
        var_type = st.selectbox("Type", ["Numeric", "Categorical"], key=f"type_{i}")
        if var_type == "Numeric":
            use_log = st.checkbox("Log scale", key=f"log_{i}")
            min_val = st.number_input("Min", value=0.0, key=f"min_{i}", format="%.6f")
            max_val = st.number_input("Max", value=1.0, key=f"max_{i}", format="%.6f")
            num_levels = st.slider("Number of levels", 2, 3, 3, key=f"nlev_{i}")
            if (min_val <= 0 or max_val <= 0) and use_log:
                st.error("Log scale requires positive values")
                levels = []
            elif use_log:
                log_levels = np.linspace(np.log10(min_val), np.log10(max_val), num_levels)
                levels = np.power(10, log_levels).tolist()
            else:
                levels = np.linspace(min_val, max_val, num_levels).tolist()
            levels = [float(f"{x:.8g}") for x in levels]
            snap_to_level = st.checkbox("Round suggested values to nearest defined level", value=False, key=f"snap_{i}")
        else:
            options_str = st.text_input("Options (comma-separated)", value="A,B,C", key=f"cat_{i}")
            levels = [opt.strip() for opt in options_str.split(",") if opt.strip()]
            if len(levels) < 2:
                st.error("At least 2 options required")
            snap_to_level = False
        factors.append(name)
        levels_list.append(levels)
        discretization_prefs.append(snap_to_level)
st.session_state.discretization_preferences = discretization_prefs

# ----------------------------
# Step 2: Generate Experiments
# ----------------------------
st.header("2. Generate Experiments")
if st.button("Generate Experiment Plan"):
    if all(len(levels) >= 2 for levels in levels_list):
        log_scale_flags = []
        for i in range(num_vars):
            var_type = st.session_state.get(f"type_{i}", "Numeric")
            log_scale_flags.append(st.session_state.get(f"log_{i}", False) if var_type == "Numeric" else False)
        experiment_indices = generate_taguchi_array(levels_list)
        if not experiment_indices:
            st.error("Could not generate Taguchi array – check factor levels.")
        else:
            experiment_configs = [[levels_list[i][idx] for i, idx in enumerate(row)] for row in experiment_indices]
            st.session_state.update({
                "experiment_data": {
                    "factors": factors,
                    "levels": levels_list,
                    "indices": experiment_indices,
                    "configs": experiment_configs
                },
                "results": [None] * len(experiment_configs),
                "experiments_submitted": False,
                "analysis_done": False,
                "suggested_ranges": {},
                "log_scale_flags": log_scale_flags,
                "newton_refinement_applied": False
            })
            st.success(f"Generated {len(experiment_configs)} experiments!")
    else:
        st.error("Each variable must have at least 2 valid levels.")

# Display plan
if st.session_state.experiment_data:
    df_plan = pd.DataFrame(st.session_state.experiment_data["configs"], columns=st.session_state.experiment_data["factors"])
    df_plan.insert(0, "Experiment ID", range(1, len(df_plan)+1))
    st.dataframe(df_plan, hide_index=True)

# ----------------------------
# Step 3: Input Results
# ----------------------------
st.header("3. Input Results")
if st.session_state.experiment_data:
    col1, col2 = st.columns(2)
    with col1:
        is_higher_better = st.radio(
            "Optimization Direction",
            options=["higher_is_better", "lower_is_better"],
            format_func=lambda x: "Higher is Better" if x == "higher_is_better" else "Lower is Better"
        )
        st.session_state.optimization_direction = is_higher_better

    df_edit = pd.DataFrame(st.session_state.experiment_data["configs"], columns=st.session_state.experiment_data["factors"])
    df_edit.insert(0, "Experiment ID", range(1, len(df_edit)+1))
    df_edit["Result"] = st.session_state.results if len(st.session_state.results) == len(df_edit) else [0.0] * len(df_edit)

    column_config = {
        col: st.column_config.NumberColumn(col, disabled=True)
        for col in st.session_state.experiment_data["factors"]
    }
    column_config["Result"] = st.column_config.NumberColumn("Result", required=True, format="%.6f")

    edited_df = st.data_editor(df_edit, column_config=column_config, hide_index=True)

    if st.button("✅ Submit Results and Generate Analysis"):
        st.session_state.results = edited_df["Result"].tolist()
        st.session_state.experiments_submitted = True

        analysis, best_levels, suggested_ranges = analyze_experiments(
            st.session_state.experiment_data["factors"],
            st.session_state.experiment_data["levels"],
            st.session_state.experiment_data["indices"],
            st.session_state.results,
            st.session_state.optimization_direction,
            st.session_state.log_scale_flags,
            num_new_levels=st.session_state.get("num_new_levels", 3)
        )

        st.session_state.update({
            "analysis": analysis,
            "best_levels": best_levels,
            "suggested_ranges": suggested_ranges,
            "analysis_done": True,
            "next_experiments": []  # Not used anymore
        })

        st.session_state.experiment_history.append({
            "round": len(st.session_state.experiment_history) + 1,
            "factors": st.session_state.experiment_data["factors"],
            "configs": st.session_state.experiment_data["configs"],
            "results": st.session_state.results,
            "best_levels": best_levels,
            "suggested_ranges": suggested_ranges,
            "optimization_direction": st.session_state.optimization_direction
        })
        st.success("✅ Analysis complete! Go to Step 4.")

# ----------------------------
# Step 4: Analyze & Optimize
# ----------------------------
st.header("4. Analysis & Optimization")
if st.session_state.analysis_done:
    st.subheader("📊 Optimal Settings (Discrete)")
    best_df = pd.DataFrame({
        "Variable": st.session_state.experiment_data["factors"],
        "Optimal Value": st.session_state.best_levels
    })
    st.dataframe(best_df, hide_index=True)

    if st.session_state.suggested_ranges:
        st.subheader("🔍 Refined Continuous Ranges")
        refined_df = pd.DataFrame([
            {"Variable": k, "Suggested Range": f"({v[0]:.4g}, {v[1]:.4g})"}
            for k, v in st.session_state.suggested_ranges.items()
        ])
        st.dataframe(refined_df, hide_index=True)

    # Sensitivity
    sensitivity_data = []
    for factor, level_means in st.session_state.analysis.items():
        sorted_means = sorted(level_means.values())
        sensitivity = sorted_means[-1] - sorted_means[0] if len(sorted_means) > 1 else 0
        best_level = max(level_means, key=level_means.get)
        worst_level = min(level_means, key=level_means.get)
        sensitivity_data.append({
            "Variable": factor,
            "Sensitivity (Δ)": sensitivity,
            "Best Level": best_level,
            "Worst Level": worst_level
        })
    sensitivity_df = pd.DataFrame(sensitivity_data).sort_values("Sensitivity (Δ)", ascending=False)
    st.subheader("📈 Sensitivity Analysis")
    st.dataframe(sensitivity_df, hide_index=True)

    st.subheader("Level Performance")
    for factor, level_means in st.session_state.analysis.items():
        perf_df = pd.DataFrame(list(level_means.items()), columns=["Level", "Mean Result"])
        if st.session_state.optimization_direction == "lower_is_better":
            perf_df["Mean Result"] = -perf_df["Mean Result"]
        st.write(f"**{factor}**")
        st.bar_chart(perf_df.set_index("Level")["Mean Result"])

    # Button to generate refined Taguchi plan
    if st.session_state.suggested_ranges:
        st.subheader("🔄 Generate Refined Experiment Plan")
        num_new_levels = st.radio("Number of levels per factor in refined plan", [2, 3], index=1, horizontal=True)
        if st.button("🚀 Generate Refined Taguchi Plan", type="primary"):
            try:
                new_levels = generate_new_levels_from_ranges(
                    st.session_state.experiment_data["factors"],
                    st.session_state.experiment_data["levels"],
                    st.session_state.log_scale_flags,
                    st.session_state.suggested_ranges,
                    num_levels=num_new_levels
                )
                new_indices = generate_taguchi_array(new_levels)
                if not new_indices:
                    st.error("Failed to generate new Taguchi array.")
                else:
                    new_configs = [[new_levels[i][idx] for i, idx in enumerate(row)] for row in new_indices]
                    st.session_state.experiment_data = {
                        "factors": st.session_state.experiment_data["factors"],
                        "levels": new_levels,
                        "indices": new_indices,
                        "configs": new_configs
                    }
                    st.session_state.results = [0.0] * len(new_configs)
                    st.session_state.experiments_submitted = False
                    st.session_state.analysis_done = False
                    st.session_state.suggested_ranges = {}
                    st.session_state.newton_refinement_applied = True
                    st.rerun()
            except Exception as e:
                st.error(f"Error generating new plan: {e}")
    else:
        st.warning("No refined ranges available. Run initial analysis first.")

# ----------------------------
# Export
# ----------------------------
with st.sidebar:
    st.header("💾 Export History")
    if st.session_state.experiment_history:
        all_dfs = []
        for run in st.session_state.experiment_history:
            df = pd.DataFrame(run["configs"], columns=run["factors"])
            df.insert(0, "Round", run["round"])
            df["Result"] = run["results"]
            all_dfs.append(df)
        full_df = pd.concat(all_dfs, ignore_index=True)
        st.download_button("Download Full History", full_df.to_csv(index=False), "experiment_history.csv")