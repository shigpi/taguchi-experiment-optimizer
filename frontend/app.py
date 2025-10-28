import streamlit as st
import pandas as pd
import numpy as np
from itertools import product
import json

# ----------------------------
# Helper: Generate Taguchi-like L9 array for up to 4 factors
# ----------------------------
def generate_taguchi_array(levels_per_factor):
    """
    Generate a valid Taguchi orthogonal array.
    Supported designs:
      - L8:  2 to 7 factors, each with exactly 2 levels  → 8 experiments
      - L9:  2 to 4 factors, each with exactly 3 levels  → 9 experiments
      - L27: 5 to 13 factors, each with exactly 3 levels → 27 experiments

    Returns a list of level index combinations (e.g., [[0,0], [0,1], ...]).
    Returns empty list if the design is not supported.
    """
    import streamlit as st
    n_factors = len(levels_per_factor)
    n_levels = [len(levels) for levels in levels_per_factor]

    # --- L8 Array: 2-level factors (2 to 7 factors) ---
    if all(nl == 2 for nl in n_levels) and 2 <= n_factors <= 7:
        L8_base = [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 1, 1, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 1, 1, 1, 1, 0, 0],
            [1, 0, 1, 0, 1, 0, 1],
            [1, 0, 1, 1, 0, 1, 0],
            [1, 1, 0, 0, 1, 1, 0],
            [1, 1, 0, 1, 0, 0, 1]
        ]
        return [row[:n_factors] for row in L8_base]

    # --- L9 Array: 3-level factors (2 to 4 factors) ---
    elif all(nl == 3 for nl in n_levels) and 2 <= n_factors <= 4:
        L9_base = [
            [0, 0, 0, 0],
            [0, 1, 1, 1],
            [0, 2, 2, 2],
            [1, 0, 1, 2],
            [1, 1, 2, 0],
            [1, 2, 0, 1],
            [2, 0, 2, 1],
            [2, 1, 0, 2],
            [2, 2, 1, 0]
        ]
        return [row[:n_factors] for row in L9_base]

    # --- L27 Array: 3-level factors (5 to 13 factors) ---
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

    # --- Unsupported design ---
    else:
        if all(nl == 2 for nl in n_levels):
            st.error(
                f"❌ Invalid Taguchi design: L8 supports 2-7 factors with 2 levels. "
                f"You have {n_factors} factor(s)."
            )
        elif all(nl == 3 for nl in n_levels):
            if n_factors < 2:
                st.error("❌ At least 2 factors are required.")
            elif n_factors > 13:
                st.error("❌ L27 supports up to 13 factors with 3 levels. Reduce factors or combine levels.")
            else:
                st.error(
                    f"❌ Gap in Taguchi designs: 3-level arrays require:\n"
                    f"• 2-4 factors → L9 (9 runs), or\n"
                    f"• 5-13 factors → L27 (27 runs).\n"
                    f"You have {n_factors} factor(s)."
                )
        else:
            st.error(
                "❌ Mixed-level designs (e.g., some 2-level, some 3-level) are not supported.\n"
                "Use one of the following:\n"
                "• 2-7 factors with 2 levels each → L8 (8 runs)\n"
                "• 2-4 factors with 3 levels each → L9 (9 runs)\n"
                "• 5-13 factors with 3 levels each → L27 (27 runs)"
            )
        return []
# ----------------------------
# Helper: Analyze results and find optimum
# ----------------------------
def analyze_experiments(factors, levels, experiment_indices, results, optimization_direction="higher_is_better"):
    """
    Perform Taguchi-style analysis:
    - Compute mean response for each level of each factor
    - Recommend best level per factor
    - Suggest next-step experiments around the optimum
    """
    if optimization_direction == "lower_is_better":
        results = [-r for r in results]  # flip sign
    else:
        results = results
    n_factors = len(factors)
    analysis = {}
    best_levels = []
    
    for i, factor in enumerate(factors):
        level_means = {}
        for level_idx, level_val in enumerate(levels[i]):
            # Get results where this factor was at this level
            relevant_results = [
                res for exp_idx, res in zip(experiment_indices, results)
                if exp_idx[i] == level_idx
            ]
            level_means[level_val] = np.mean(relevant_results) if relevant_results else 0.0
        analysis[factor] = level_means
        # Pick level with highest mean (assuming we maximize)
        best_level = max(level_means, key=level_means.get)
        best_levels.append(best_level)
    
    # Suggest refined experiments: ±1 around best levels (if numeric)
    next_experiments = []
    for i, (factor, best_val) in enumerate(zip(factors, best_levels)):
        if isinstance(best_val, (int, float)):
            # Try neighbors
            current_levels = levels[i]
            idx = current_levels.index(best_val)
            for offset in [-1, 0, 1]:
                new_idx = idx + offset
                if 0 <= new_idx < len(current_levels):
                    new_val = current_levels[new_idx]
                    if new_val != best_val:
                        # Create a new config that tweaks only this factor
                        new_config = best_levels.copy()
                        new_config[i] = new_val
                        if new_config not in next_experiments and new_config not in [list(exp) for exp in experiment_indices]:
                            next_experiments.append(new_config)
    
    return analysis, best_levels, next_experiments

# ----------------------------
# Streamlit App
# ----------------------------
st.set_page_config(page_title="Interactive Experiment Optimizer", layout="wide")
st.title("🧪 Interactive Experiment Optimizer")
st.markdown("Design experiments, log results, and find optimal variable settings.")


# Initialize session state
if "experiments_submitted" not in st.session_state:
    st.session_state.experiments_submitted = False
if "experiment_data" not in st.session_state:
    st.session_state.experiment_data = None
if "results" not in st.session_state:
    st.session_state.results = []
if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False
if "optimization_direction" not in st.session_state:
    st.session_state.optimization_direction = "higher_is_better"  # default
if "experiment_history" not in st.session_state:
    st.session_state.experiment_history = []
# ----------------------------
# Step 1: Define Variables
# ----------------------------
st.header("1. Define Your Variables")
num_vars = st.number_input("Number of variables (factors)", min_value=2, max_value=13, value=3, step=1)

factors = []
levels_list = []

for i in range(num_vars):
    with st.expander(f"Variable {i+1}", expanded=True):
        name = st.text_input(f"Name", value=f"Var_{i+1}", key=f"name_{i}")
        var_type = st.selectbox("Type", ["Numeric", "Categorical"], key=f"type_{i}")
        
        if var_type == "Numeric":
            use_log = st.checkbox("Log scale (e.g., for learning rate/ small values)", key=f"log_{i}")
            min_val = st.number_input("Min", value=0.0, key=f"min_{i}", format="%.6f")
            max_val = st.number_input("Max", value=1.0, key=f"max_{i}", format="%.6f")
            num_levels = st.slider("Number of levels", 2, 3, 3, key=f"nlev_{i}")
            if (min_val <= 0 or max_val <= 0) and use_log:
                st.error("Log scale requires positive values")
                levels = []
            elif use_log:
                # Generate log-spaced levels
                log_min = np.log10(min_val)
                log_max = np.log10(max_val)
                log_levels = np.linspace(log_min, log_max, num_levels)
                levels = np.power(10, log_levels).tolist()
            else:
                levels = np.linspace(min_val, max_val, num_levels).tolist()

            # Round to avoid floating noise
            levels = [float(f"{x:.8g}") for x in levels]  # 8g keeps precision without trailing zeros
        else:  # Categorical
            options_str = st.text_input("Options (comma-separated)", value="A,B,C", key=f"cat_{i}")
            levels = [opt.strip() for opt in options_str.split(",") if opt.strip()]
            if len(levels) < 2:
                st.error("At least 2 options required")
        
        factors.append(name)
        levels_list.append(levels)

# ----------------------------
# Step 2: Generate Experiments
# ----------------------------
st.header("2. Generate Experiments")

if st.button("Generate Experiment Plan"):
    if all(len(levels) >= 2 for levels in levels_list):
        # Map indices to actual values
        experiment_indices = generate_taguchi_array(levels_list)
        experiment_configs = []
        for idx_tuple in experiment_indices:
            config = [levels_list[i][idx] for i, idx in enumerate(idx_tuple)]
            experiment_configs.append(config)
        
        st.session_state.experiment_data = {
            "factors": factors,
            "levels": levels_list,
            "indices": experiment_indices,
            "configs": experiment_configs
        }
        st.session_state.results = [None] * len(experiment_configs)
        st.session_state.experiments_submitted = False
        st.session_state.analysis_done = False
        st.success(f"Generated {len(experiment_configs)} experiments!")
    else:
        st.error("Each variable must have at least 2 valid levels.")

if st.session_state.experiment_data:
    df_plan = pd.DataFrame(
        st.session_state.experiment_data["configs"],
        columns=st.session_state.experiment_data["factors"]
    )
    df_plan.insert(0, "Experiment ID", range(1, len(df_plan)+1))

    column_config = {
        "Experiment ID": st.column_config.NumberColumn(
            "Experiment ID",
            width="small",  # Options: "small", "medium", "large", or None (default)
            help="Experiment number"
        )
    }

    st.dataframe(df_plan, hide_index=True, column_config=column_config)

# ----------------------------
# Step 3: Input Results (as an editable table)
# ----------------------------
st.header("3. Input Results")

if st.session_state.experiment_data:
    # Optimization direction toggle
    col1, col2 = st.columns(2)
    with col1:
        is_higher_better = st.radio(
            "Optimization Direction",
            options=["higher_is_better", "lower_is_better"],
            format_func=lambda x: "Higher is Better (e.g., accuracy)" if x == "higher_is_better" else "Lower is Better (e.g., loss)",
            key="opt_dir"
        )
        st.session_state.optimization_direction = is_higher_better

    # Create a DataFrame for editing
    df_edit = pd.DataFrame(
        st.session_state.experiment_data["configs"],
        columns=st.session_state.experiment_data["factors"]
    )
    df_edit.insert(0, "Experiment ID", range(1, len(df_plan)+1))
    # Add a "Result" column (load existing results if available)
    if len(st.session_state.results) == len(df_edit):
        df_edit["Result"] = st.session_state.results
    else:
        df_edit["Result"] = 0.0  # default

    # Make all factor columns read-only, only "Result" editable
    column_config = {}
    for col in st.session_state.experiment_data["factors"]:
        column_config[col] = st.column_config.NumberColumn(col, disabled=True)
    column_config["Result"] = st.column_config.NumberColumn(
        "Result",
        help="Enter the outcome (e.g., accuracy, loss)",
        required=True,
        format="%.6f"
    )

    st.write("✏️ **Edit the 'Result' column below**, then click **'Submit Results'**.")
    edited_df = st.data_editor(
        df_edit,
        column_config=column_config,
        hide_index=True
    )

    if st.button("✅ Submit Results and Generate Analysis"):
        st.session_state.results = edited_df["Result"].tolist()
        st.session_state.experiments_submitted = True
        st.success("Results saved! Go to **Step 4** to analyze.")
        if st.session_state.experiments_submitted and st.session_state.experiment_data:
            analysis, best_levels, next_exps = analyze_experiments(
                st.session_state.experiment_data["factors"],
                st.session_state.experiment_data["levels"],
                st.session_state.experiment_data["indices"],
                st.session_state.results,
                st.session_state.optimization_direction
            )
            st.session_state.analysis = analysis
            st.session_state.best_levels = best_levels
            st.session_state.next_experiments = next_exps
            st.session_state.analysis_done = True

# ----------------------------
# Step 4: Analyze & Optimize
# ----------------------------
st.header("4. Analysis & Optimization")

if st.session_state.analysis_done:
    st.subheader("📊 Optimal Settings")
    best_df = pd.DataFrame({
        "Variable": st.session_state.experiment_data["factors"],
        "Optimal Value": st.session_state.best_levels
    })
    st.dataframe(best_df, width='content', hide_index=True)

    # --- NEW: Sensitivity Analysis ---
    st.subheader("🔍 Sensitivity Analysis")
    
    sensitivity_data = []
    for factor, level_means in st.session_state.analysis.items():
        # Convert to list of (level, mean_result) and sort by result
        sorted_levels = sorted(level_means.items(), key=lambda x: x[1])
        
        if len(sorted_levels) >= 2:
            min_result = sorted_levels[0][1]  # lowest mean
            max_result = sorted_levels[-1][1]  # highest mean
            sensitivity = max_result - min_result  # range of impact
        else:
            sensitivity = 0.0  # only one level
        
        sensitivity_data.append({
            "Variable": factor,
            "Sensitivity (Max - Min)": sensitivity,
            "Best Level": max(level_means, key=level_means.get),
            "Worst Level": min(level_means, key=level_means.get)
        })
    
    # Sort by sensitivity (most impactful first)
    sensitivity_df = pd.DataFrame(sensitivity_data).sort_values(
        "Sensitivity (Max - Min)", ascending=False
    )
    
    st.dataframe(sensitivity_df, use_container_width=True)
    
    # Insight text
    top_var = sensitivity_df.iloc[0]["Variable"]
    top_sensitivity = sensitivity_df.iloc[0]["Sensitivity (Max - Min)"]
    st.info(
        f"💡 **{top_var}** is the most sensitive factor "
        f"(sensitivity = {top_sensitivity:.4f}). "
        f"Changing this variable has the biggest impact on your result."
    )

    st.subheader("📈 Level Performance")
    for factor, level_means in st.session_state.analysis.items():
        st.write(f"**{factor}**")
        
        # Create DataFrame
        perf_df = pd.DataFrame(list(level_means.items()), columns=["Level", "Mean Result"])
        
        # If optimization direction was "lower is better", flip the signs back for display
        if st.session_state.optimization_direction == "lower_is_better":
            perf_df["Mean Result"] = -perf_df["Mean Result"]  # Flip back to original scale
        
        # Sort by the displayed (original) values
        perf_df = perf_df.sort_values("Mean Result", ascending=False)
        
        # Display the chart (this will show original scale)
        st.bar_chart(perf_df.set_index("Level")["Mean Result"])
    
    # Suggest next experiments
    if st.session_state.next_experiments:
        st.subheader("🔍 Suggested Next Experiments")
        next_df = pd.DataFrame(
            st.session_state.next_experiments,
            columns=st.session_state.experiment_data["factors"]
        )
        next_df.insert(0, "Exp ID", range(1, len(next_df)+1))
        st.dataframe(next_df, use_container_width=True, hide_index=True)
        
        st.info("Run these experiments to refine the optimum further.")
        # Button to apply suggested experiments as new plan
        if st.button("📋 Apply Suggested Experiments", type="secondary"):
            # Save current experiment to history (include configs!)
            current_run = {
                "round": len(st.session_state.experiment_history) + 1,
                "factors": st.session_state.experiment_data["factors"],
                "configs": st.session_state.experiment_data["configs"],  # ← Add this line
                "results": st.session_state.results,
                "best_levels": st.session_state.best_levels,
                "optimization_direction": st.session_state.optimization_direction
            }
            st.session_state.experiment_history.append(current_run)
            
            # Create new experiment plan from suggestions
            st.session_state.experiment_data = {
                "factors": st.session_state.experiment_data["factors"],
                "levels": st.session_state.experiment_data["levels"],
                "indices": [list(range(len(levels))) for levels in st.session_state.experiment_data["levels"]],
                "configs": st.session_state.next_experiments
            }
            st.session_state.results = [0.0] * len(st.session_state.next_experiments)
            st.session_state.experiments_submitted = False
            st.session_state.analysis_done = False
            
            # Rerun to scroll to input section
            st.rerun()
    else:
        st.success("✅ No further refinement needed. You've found a strong optimum!")
# ----------------------------
# Optional: Export
# ----------------------------
with st.sidebar:
    st.header("💾 Export History")
    if st.session_state.experiment_history:
        # Combine all rounds into one CSV
        all_rounds_data = []
        for run in st.session_state.experiment_history:
            # Create DataFrame with configs and results
            round_df = pd.DataFrame(run["configs"], columns=run["factors"])
            round_df.insert(0, "Round", run["round"])
            round_df.insert(1, "Exp ID", range(1, len(run["configs"])+1))
            round_df["Result"] = run["results"]
            round_df["Optimization Direction"] = run["optimization_direction"]
            all_rounds_data.append(round_df)
        
        full_history_df = pd.concat(all_rounds_data, ignore_index=True)
        
        st.download_button(
            label="Download Full History",
            data=full_history_df.to_csv(index=False),
            file_name="experiment_history.csv",
            mime="text/csv"
        )
    else:
        st.write("No experiments run yet.")