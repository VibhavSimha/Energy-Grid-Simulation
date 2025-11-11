import streamlit as st
import pandas as pd
import joblib
import numpy as np
import random
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Energy Load Prediction & Distribution",
    page_icon="⚡",
    layout="wide"
)

selected_features = [
    "hour", "price day ahead", "day_of_week", "day", "month", "year",
    "temp_Barcelona", "pressure_Seville", "temp_max_Barcelona", "price actual",
    "temp_min_Seville", "temp_min_Barcelona", "temp_min_Valencia",
    "humidity_Barcelona", "pressure_Bilbao", "pressure_Barcelona",
    "temp_max_Seville", "temp_Madrid", "temp_max_Madrid", "temp_max_Bilbao",
]

generation_data = {
    "generation solar": {"avg_load": 4432.81, "impact_value": 5, "damage_value": 0},
    "generation wind onshore": {"avg_load": 5464.98, "impact_value": 4, "damage_value": 0},
    "generation hydro run-of-river and poundage": {"avg_load": 1972.20, "impact_value": 3, "damage_value": 0},
    "generation hydro water reservoir": {"avg_load": 3605.53, "impact_value": 2, "damage_value": 0},
    "generation hydro pumped storage consumption": {"avg_load": 1475.58, "impact_value": 2, "damage_value": 0},
    "generation other renewable": {"avg_load": 885.63, "impact_value": 1, "damage_value": 0},
    "generation biomass": {"avg_load": 1383.53, "impact_value": 1, "damage_value": 0},
    "generation fossil hard coal": {"avg_load": 4256.53, "impact_value": -6, "damage_value": -6},
    "generation fossil brown coal/lignite": {"avg_load": 6448.09, "impact_value": -5, "damage_value": -5},
    "generation fossil oil": {"avg_load": 1298.34, "impact_value": -4, "damage_value": -4},
    "generation fossil gas": {"avg_load": 7622.70, "impact_value": -3, "damage_value": -3},
    "generation waste": {"avg_load": 869.41, "impact_value": -2, "damage_value": -2},
    "generation nuclear": {"avg_load": 8263.48, "impact_value": -1, "damage_value": -1},
    "generation other": {"avg_load": 560.22, "impact_value": 0, "damage_value": 0}
}

generation_cost_values = {
    "generation solar": 2,
    "generation wind onshore": 1,
    "generation hydro run-of-river and poundage": 3,
    "generation hydro water reservoir": 4,
    "generation hydro pumped storage consumption": 5,
    "generation other renewable": 6,
    "generation biomass": 7,
    "generation fossil hard coal": 8,
    "generation fossil brown coal/lignite": 9,
    "generation fossil oil": 10,
    "generation fossil gas": 6,
    "generation waste": 7,
    "generation nuclear": 8,
    "generation other": 0
}

ALPHA = 0.1
GAMMA = 0.9
EPSILON = 0.1
EPISODES = 1000
Q_TABLE = {}

def load_model():
    
    try:
        model = joblib.load("hgb_model.pkl")
        return model
    except FileNotFoundError:
        st.warning("No pre-trained model found. Please ensure the model file is in the correct directory.")
        return None

def get_possible_actions(selected: set) -> List[str]:
    
    return [action for action in generation_data.keys() if action not in selected]

def get_reward(source: str, load_remaining: float, optimization_type: str = "cost") -> float:
   
    data = generation_data[source]
    if optimization_type == "cost":
        cost = generation_cost_values[source]
        reward = -cost
        if load_remaining <= data["avg_load"]:
            reward += 10
        reward += data["impact_value"] 
    else:
        reward = abs(data["impact_value"]- data["damage_value"])
    return reward

def choose_action(state: Tuple[str, float], epsilon: float, selected: set, optimization_type: str = "cost") -> str:
    
    possible_actions = get_possible_actions(selected)
    if not possible_actions:
        return None
    
    if optimization_type == "cost":
        if random.random() < epsilon:
            return random.choice(possible_actions)
        return max(Q_TABLE.get(state, {}), key=Q_TABLE.get(state, {}).get, default=random.choice(possible_actions))
    else:
        return max(possible_actions, key=lambda action: generation_data[action]["impact_value"])

def update_q_table(state: Tuple[str, float], action: str, reward: float, next_state: Tuple[str, float]):
    
    current_q = Q_TABLE.get(state, {}).get(action, 0.0)
    next_max_q = max(Q_TABLE.get(next_state, {}).values(), default=0.0)
    Q_TABLE.setdefault(state, {})[action] = (1 - ALPHA) * current_q + ALPHA * (reward + GAMMA * next_max_q)

def train_rl_agent(user_load: float, optimization_type: str = "cost"):
   
    global EPSILON
    for _ in range(EPISODES):
        state = ("start", user_load)
        load_remaining = user_load
        selected = set()

        while load_remaining > 0:
            action = choose_action(state, EPSILON, selected, optimization_type)
            if not action:
                break
            
            selected.add(action)
            reward = get_reward(action, load_remaining, optimization_type)
            load_consumed = min(load_remaining, generation_data[action]["avg_load"])
            load_remaining -= load_consumed

            if optimization_type == "cost":
                next_state = (action, load_remaining)
                update_q_table(state, action, reward, next_state)
                state = next_state
            else:
                state = (action, load_remaining)

        EPSILON = max(0.01, EPSILON * 0.995)

def get_optimal_policy(user_load: float, optimization_type: str = "cost") -> Tuple[str, List[Tuple[str, float]]]:
    
    state = ("start", user_load)
    load_remaining = user_load
    selected_sources = []
    selected = set()
    total_cost = 0
    total_impact = 0
    unique_resources = set()

    while load_remaining > 0:
        action = choose_action(state, 0.0, selected, optimization_type)
        if not action:
            break
        
        selected.add(action)
        unique_resources.add(action)
        load_consumed = min(load_remaining, generation_data[action]["avg_load"])
        load_remaining -= load_consumed
        selected_sources.append((action, load_consumed))
        
        cost = generation_cost_values[action] * (load_consumed / generation_data[action]["avg_load"])
        impact = generation_data[action]["impact_value"] * (load_consumed / generation_data[action]["avg_load"])
        total_cost += cost
        total_impact += impact
        
        state = (action, load_remaining)

    return (total_cost, total_impact, selected_sources)

def main():
    st.title("⚡ Energy Load Prediction & Distribution Optimizer")
    st.image(r"img1.jpg",  use_container_width=True)
    st.image(r"img2.jpg",  use_container_width=True)
    st.image(r"img3.jpg",  use_container_width=True)
    st.image(r"img4.jpg",  use_container_width=True)
    
    
    st.sidebar.header("Input Features")
    
    input_data = {}
    
    
    st.sidebar.subheader("Temporal Features")
    input_data["hour"] = st.sidebar.slider("Hour", 0, 23, 12)
    input_data["day"] = st.sidebar.slider("Day", 1, 31, 15)
    input_data["month"] = st.sidebar.slider("Month", 1, 12, 6)
    input_data["year"] = st.sidebar.number_input("Year", 2000, 2030, 2015)
    input_data["day_of_week"] = st.sidebar.slider("Day of Week", 0, 6, 3)

    
    st.sidebar.subheader("Price Features")
    input_data["price day ahead"] = st.sidebar.number_input("Price Day Ahead", 0.0, 1000.0, 50.0)
    input_data["price actual"] = st.sidebar.number_input("Price Actual", 0.0, 1000.0, 50.0)

    
    cities = ["Barcelona", "Madrid", "Seville", "Valencia", "Bilbao"]
    for feature in selected_features:
        if any(city in feature for city in cities):
            if "temp" in feature:
                input_data[feature] = st.sidebar.slider(f"{feature.replace('_', ' ').title()}", -10.0, 45.0, 20.0)
            elif "pressure" in feature:
                input_data[feature] = st.sidebar.slider(f"{feature.replace('_', ' ').title()}", 900.0, 1100.0, 1013.0)
            elif "humidity" in feature:
                input_data[feature] = st.sidebar.slider(f"{feature.replace('_', ' ').title()}", 0.0, 100.0, 50.0)

    
    input_df = pd.DataFrame([input_data])
    input_df = input_df[selected_features]

    
    model = load_model()
    
    if st.button("Predict and Optimize", type="primary"):
        if model is not None:
            try:
              
                prediction = model.predict(input_df)[0]
                
                
                train_rl_agent(prediction, "cost")
                cost_results = get_optimal_policy(prediction, "cost")
                
                global Q_TABLE
                Q_TABLE = {}  
                train_rl_agent(prediction, "impact")
                impact_results = get_optimal_policy(prediction, "impact")

                col1, col2 = st.columns(2)
                
                st.subheader("Load Prediction")
                st.metric("Predicted Total Load", f"{prediction:,.2f} MWh")
                
                st.markdown("---")
                
                st.subheader("Energy Distribution Strategies")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Cost optimized Distribution")
                    cost_total, cost_impact, cost_sources = cost_results
                    st.write(f"Avg cost: {cost_impact:.2f}")
                    fig1, ax1 = plt.subplots(figsize=(8, 8))
                    sizes = [load for _, load in cost_sources]
                    labels = [source.replace('generation ', '') for source, _ in cost_sources]
                    ax1.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
                    ax1.axis('equal')
                    st.pyplot(fig1)
                
                with col2:
                    st.subheader("Eco- Friendly Distribution")
                    impact_total, impact_impact, impact_sources = impact_results
                    st.write(f"Avg impact: {impact_impact:.2f}")
                    
                    fig2, ax2 = plt.subplots(figsize=(8, 8))
                    sizes = [load for _, load in impact_sources]
                    labels = [source.replace('generation ', '') for source, _ in impact_sources]
                    ax2.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
                    ax2.axis('equal')
                    st.pyplot(fig2)
                
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
        else:
            st.error("Model not loaded. Please check the files.")
        st.image(r"img5.jpg",  use_container_width=True)
        st.image(r"img6.jpg",  use_container_width=True)
        st.image(r"img7.jpg",  use_container_width=True)
        st.image(r"img8.jpg",  use_container_width=True)

if __name__ == "__main__":
    main()