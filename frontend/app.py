import streamlit as st
import pandas as pd
import numpy as np

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
print("Project root:", project_root)   
sys.path.insert(0, str(project_root))

from taguchi_optimizer.core import (
    generate_taguchi_array,
    analyze_experiments,
    generate_new_levels_from_ranges
)
from taguchi_optimizer.constants import (
    INVALID_LEVELS_ERROR,
    LEVEL_COUNT_ERROR,
    MIN_FACTOR_ERROR,
    MAX_FACTOR_ERROR
)

# ----------------------------
# Streamlit App Configuration
# ----------------------------
st.set_page_config(
    page_title="Interactive Experiment Optimizer",
    layout="wide",
    page_icon="🧪"
)

st.title("🧪 Interactive Experiment Optimizer")
st.markdown("Design experiments, log results, and iteratively refine your search space.")

# ----------------------------
# Session State Initialization
# ----------------------------
DEFAULT_STATE = {
    "experiments_submitted": False,
    "experiment_data": None,
    "results": [],
    "analysis_done": False,
    "optimization_direction": "higher_is_better",
    "experiment_history": [],
    "suggested_ranges": {},
    "log_scale_flags": [],
    "discretization_preferences": [],
    "newton_refinement_applied": False,
}

for key, default in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ----------------------------
# UI Components
# ----------------------------
def render_variable_definition():
    """Render variable definition section"""
    st.header("1. Define Your Variables")
    num_vars = st.number_input(
        "Number of variables (factors)",
        min_value=2,
        max_value=13,
        value=3,
        step=1,
        help="Taguchi designs support 2-13 factors depending on levels"
    )
    
    factors = []
    levels_list = []
    discretization_prefs = []
    log_scale_flags = []
    
    for i in range(num_vars):
        with st.expander(f"Variable {i+1}", expanded=(i < 3)):  # Expand first 3 by default
            name = st.text_input(
                "Name",
                value=f"Var_{i+1}",
                key=f"name_{i}",
                help="Descriptive name for the factor"
            )
            
            var_type = st.selectbox(
                "Type",
                ["Numeric", "Categorical"],
                key=f"type_{i}",
                help="Numeric factors support continuous optimization"
            )
            
            if var_type == "Numeric":
                use_log = st.checkbox(
                    "Log scale",
                    key=f"log_{i}",
                    help="Use logarithmic spacing for levels"
                )
                log_scale_flags.append(use_log)
                
                col1, col2 = st.columns(2)
                with col1:
                    min_val = st.number_input(
                        "Min",
                        value=0.0,
                        key=f"min_{i}",
                        format="%.6f",
                        help="Minimum value for the factor"
                    )
                with col2:
                    max_val = st.number_input(
                        "Max",
                        value=1.0,
                        key=f"max_{i}",
                        format="%.6f",
                        help="Maximum value for the factor"
                    )
                
                if use_log and (min_val <= 0 or max_val <= 0):
                    st.error("Log scale requires positive values > 0")
                
                num_levels = st.slider(
                    "Number of levels",
                    2, 3, 3,
                    key=f"nlev_{i}",
                    help="Taguchi designs support 2-3 levels per factor"
                )
                
                # Generate levels
                if use_log and min_val > 0 and max_val > 0:
                    log_levels = np.linspace(np.log10(min_val), np.log10(max_val), num_levels)
                    levels = np.power(10, log_levels).tolist()
                else:
                    levels = np.linspace(min_val, max_val, num_levels).tolist()
                
                levels = [float(f"{x:.8g}") for x in levels]
                snap_to_level = st.checkbox(
                    "Round suggested values to nearest defined level",
                    value=False,
                    key=f"snap_{i}",
                    help="Useful for hardware constraints"
                )
            else:
                log_scale_flags.append(False)
                options_str = st.text_input(
                    "Options (comma-separated)",
                    value="A,B,C",
                    key=f"cat_{i}",
                    help="Categories for discrete factors"
                )
                levels = [opt.strip() for opt in options_str.split(",") if opt.strip()]
                if len(levels) < 2:
                    st.error("At least 2 options required")
                snap_to_level = False
            
            factors.append(name)
            levels_list.append(levels)
            discretization_prefs.append(snap_to_level)
    
    st.session_state.log_scale_flags = log_scale_flags
    st.session_state.discretization_preferences = discretization_prefs
    return factors, levels_list

def generate_experiment_plan(factors, levels_list):
    """Generate Taguchi experimental design"""
    try:
        experiment_indices = generate_taguchi_array(levels_list)
        experiment_configs = [
            [levels_list[i][idx] for i, idx in enumerate(row)]
            for row in experiment_indices
        ]
        return experiment_indices, experiment_configs
    except ValueError as e:
        st.error(f"❌ {str(e)}")
        return None, None
    except NotImplementedError as e:
        st.error(f"❌ {str(e)}")
        return None, None

def render_experiment_generation(factors, levels_list):
    """Render experiment generation section"""
    st.header("2. Generate Experiments")
    
    if st.button(
        "Generate Experiment Plan",
        type="primary",
        help="Creates Taguchi orthogonal array design"
    ):
        if all(len(levels) >= 2 for levels in levels_list):
            indices, configs = generate_experiment_plan(factors, levels_list)
            if indices and configs:
                st.session_state.update({
                    "experiment_data": {
                        "factors": factors,
                        "levels": levels_list,
                        "indices": indices,
                        "configs": configs
                    },
                    "results": [0.0] * len(configs),
                    "experiments_submitted": False,
                    "analysis_done": False,
                    "suggested_ranges": {},
                    "newton_refinement_applied": False
                })
                st.success(f"✅ Generated {len(configs)} experiments!")
        else:
            st.error("❌ Each variable must have at least 2 valid levels.")

def render_results_input():
    """Render results input section"""
    st.header("3. Input Results")
    
    if not st.session_state.experiment_data:
        st.info("👉 Generate an experiment plan first")
        return
    
    col1, col2 = st.columns([1, 3])
    with col1:
        direction = st.radio(
            "Optimization Direction",
            options=["higher_is_better", "lower_is_better"],
            format_func=lambda x: "Higher is Better ✅" if x == "higher_is_better" 
                                 else "Lower is Better 📉",
            key="optimization_direction_radio"
        )
        st.session_state.optimization_direction = direction
    
    # Prepare results table
    df_edit = pd.DataFrame(
        st.session_state.experiment_data["configs"],
        columns=st.session_state.experiment_data["factors"]
    )
    df_edit.insert(0, "Experiment ID", range(1, len(df_edit) + 1))
    
    # Initialize or update results
    if len(st.session_state.results) != len(df_edit):
        st.session_state.results = [0.0] * len(df_edit)
    df_edit["Result"] = st.session_state.results
    
    # Configure editable columns
    column_config = {
        col: st.column_config.NumberColumn(col, disabled=True)
        for col in st.session_state.experiment_data["factors"]
    }
    column_config["Result"] = st.column_config.NumberColumn(
        "Result",
        required=True,
        format="%.6f",
        help="Measured outcome for this experiment"
    )
    
    edited_df = st.data_editor(
        df_edit,
        column_config=column_config,
        hide_index=True,
        use_container_width=True
    )
    
    if st.button(
        "✅ Submit Results and Generate Analysis",
        type="primary",
        help="Analyze results and suggest optimal settings"
    ):
        st.session_state.results = edited_df["Result"].tolist()
        st.session_state.experiments_submitted = True
        
        try:
            analysis, best_levels, suggested_ranges = analyze_experiments(
                st.session_state.experiment_data["factors"],
                st.session_state.experiment_data["levels"],
                st.session_state.experiment_data["indices"],
                st.session_state.results,
                st.session_state.optimization_direction,
                st.session_state.log_scale_flags
            )
            
            st.session_state.update({
                "analysis": analysis,
                "best_levels": best_levels,
                "suggested_ranges": suggested_ranges,
                "analysis_done": True
            })
            
            # Record experiment history
            st.session_state.experiment_history.append({
                "round": len(st.session_state.experiment_history) + 1,
                "factors": st.session_state.experiment_data["factors"],
                "configs": st.session_state.experiment_data["configs"],
                "results": st.session_state.results.copy(),
                "best_levels": best_levels.copy(),
                "suggested_ranges": suggested_ranges.copy(),
                "optimization_direction": st.session_state.optimization_direction
            })
            
            st.success("✅ Analysis complete! Proceed to Step 4 for optimization insights.")
        except Exception as e:
            st.exception(f"Analysis failed: {str(e)}")

def render_analysis():
    """Render analysis and optimization section"""
    st.header("4. Analysis & Optimization")
    
    if not st.session_state.analysis_done:
        st.info("👈 Submit experiment results to see analysis")
        return
    
    # Best discrete settings
    st.subheader("📊 Optimal Discrete Settings")
    best_df = pd.DataFrame({
        "Variable": st.session_state.experiment_data["factors"],
        "Optimal Value": st.session_state.best_levels
    })
    st.dataframe(best_df, hide_index=True, use_container_width=True)
    
    # Sensitivity analysis
    st.subheader("📈 Factor Sensitivity")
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
    
    sensitivity_df = pd.DataFrame(sensitivity_data).sort_values(
        "Sensitivity (Δ)", 
        ascending=False
    )
    st.dataframe(sensitivity_df, hide_index=True, use_container_width=True)
    
    # Level performance charts
    st.subheader("🔍 Level Performance")
    for factor, level_means in st.session_state.analysis.items():
        perf_df = pd.DataFrame(list(level_means.items()), columns=["Level", "Mean Result"])
        if st.session_state.optimization_direction == "lower_is_better":
            perf_df["Mean Result"] = -perf_df["Mean Result"]
        
        with st.expander(f"{factor} Performance"):
            st.bar_chart(perf_df.set_index("Level")["Mean Result"])
    
    # Continuous refinement
    if st.session_state.suggested_ranges:
        st.subheader("🔄 Continuous Refinement")
        refined_df = pd.DataFrame([
            {"Variable": k, "Suggested Range": f"({v[0]:.4g}, {v[1]:.4g})"}
            for k, v in st.session_state.suggested_ranges.items()
        ])
        st.dataframe(refined_df, hide_index=True, use_container_width=True)
        
        # Refined experiment generation
        st.subheader("🧪 Generate Refined Experiment Plan")
        num_new_levels = st.radio(
            "Levels per factor in refined plan",
            [2, 3],
            index=1,
            horizontal=True,
            help="2-level for screening, 3-level for detailed optimization"
        )
        
        if st.button(
            "🚀 Generate Refined Taguchi Plan",
            type="primary",
            help="Creates new experiments in refined ranges"
        ):
            try:
                new_levels = generate_new_levels_from_ranges(
                    st.session_state.experiment_data["factors"],
                    st.session_state.experiment_data["levels"],
                    st.session_state.log_scale_flags,
                    st.session_state.suggested_ranges,
                    num_levels=num_new_levels
                )
                
                new_indices, new_configs = generate_experiment_plan(
                    st.session_state.experiment_data["factors"],
                    new_levels
                )
                
                if new_indices and new_configs:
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
                st.error(f"Error generating refined plan: {str(e)}")
    else:
        st.warning("No continuous refinement available. Requires numeric factors with ≥3 levels.")

def render_export_sidebar():
    """Render export sidebar"""
    with st.sidebar:
        st.header("💾 Export & Utilities")
        
        # Clear state button
        if st.button("↺ Reset All State", use_container_width=True):
            for key in DEFAULT_STATE:
                del st.session_state[key]
            st.rerun()
        
        # Export history
        if st.session_state.experiment_history:
            st.subheader("Experiment History")
            all_dfs = []
            for run in st.session_state.experiment_history:
                df = pd.DataFrame(run["configs"], columns=run["factors"])
                df.insert(0, "Round", run["round"])
                df["Result"] = run["results"]
                all_dfs.append(df)
            
            full_df = pd.concat(all_dfs, ignore_index=True)
            csv = full_df.to_csv(index=False).encode('utf-8')
            
            st.download_button(
                label="📥 Download Full History (CSV)",
                data=csv,
                file_name="experiment_history.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        # Help section
        with st.expander("ℹ️ Help & Tips"):
            st.markdown("""
            **Optimization Workflow:**
            1. Define factors and levels
            2. Generate initial experiment plan
            3. Run experiments and record results
            4. Analyze results and identify improvements
            5. Generate refined experiments in optimal regions
            6. Repeat until convergence
            
            **Best Practices:**
            - Start with 2-level designs for screening
            - Use 3-level designs for final optimization
            - Enable log scale for exponential relationships
            - Use ≥3 levels for continuous factors to enable Newton refinement
            """)

# ----------------------------
# Main Application Flow
# ----------------------------
render_export_sidebar()
factors, levels_list = render_variable_definition()
render_experiment_generation(factors, levels_list)
render_results_input()
render_analysis()

# Footer
st.markdown("---")
st.caption("🔬 Taguchi Optimizer v1.0 | Robust Design Methodology")