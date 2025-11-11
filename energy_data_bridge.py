"""
Energy Grid Data Bridge
Connects the RL optimization model with 3D visualization
"""

import pandas as pd
import numpy as np
import json
import time
from threading import Thread
import queue

class EnergyDataBridge:
    def __init__(self, csv_file_path='CleanedData.csv'):
        self.csv_path = csv_file_path
        self.data_queue = queue.Queue()
        self.is_running = False
        
        # Load your existing energy generation data
        try:
            self.df = pd.read_csv(csv_file_path)
            self.df['time'] = pd.to_datetime(self.df['time'])
            print(f"Loaded {len(self.df)} data points from {csv_file_path}")
        except Exception as e:
            print(f"Error loading data: {e}")
            self.df = None
        
        # Energy source mappings (from your optimization.ipynb)
        self.energy_sources = {
            "generation solar": {"color": (1.0, 0.8, 0.2), "position": (0.0, 0.0, 0.0)},
            "generation wind onshore": {"color": (0.3, 0.7, 1.0), "position": (-3.0, 0.0, 0.0)},
            "generation hydro run-of-river and poundage": {"color": (0.2, 0.8, 0.4), "position": (3.0, 0.0, 0.0)},
            "generation hydro water reservoir": {"color": (0.1, 0.6, 0.8), "position": (1.5, 0.0, 2.0)},
            "generation biomass": {"color": (0.6, 0.4, 0.2), "position": (-1.5, 0.0, 2.0)},
            "generation nuclear": {"color": (0.8, 0.2, 0.2), "position": (0.0, 0.0, 4.0)},
            "generation fossil gas": {"color": (0.5, 0.5, 0.5), "position": (-3.0, 0.0, 4.0)},
            "generation fossil hard coal": {"color": (0.3, 0.3, 0.3), "position": (3.0, 0.0, 4.0)}
        }
        
        self.current_index = 0
        
    def get_real_time_data(self):
        """Get current energy generation data (simulates real-time feed)"""
        if self.df is None:
            return self.get_simulated_data()
        
        # Cycle through historical data to simulate real-time
        row = self.df.iloc[self.current_index % len(self.df)]
        self.current_index += 1
        
        energy_data = {}
        total_load = row.get('total load actual', 25000)
        
        for source_name in self.energy_sources.keys():
            if source_name in row:
                energy_data[source_name] = {
                    'generation': float(row[source_name]) if not pd.isna(row[source_name]) else 0.0,
                    'percentage': (float(row[source_name]) / total_load * 100) if not pd.isna(row[source_name]) and total_load > 0 else 0.0,
                    'color': self.energy_sources[source_name]['color'],
                    'position': self.energy_sources[source_name]['position']
                }
        
        return {
            'timestamp': str(row['time']) if 'time' in row else str(pd.Timestamp.now()),
            'total_load': total_load,
            'sources': energy_data,
            'optimization_recommendations': self.get_optimization_suggestions(energy_data)
        }
    
    def get_simulated_data(self):
        """Generate simulated data when CSV is not available"""
        current_time = time.time()
        
        # Simulate daily patterns
        hour_factor = np.sin((current_time % 86400) / 86400 * 2 * np.pi) * 0.3 + 0.7
        solar_factor = max(0, np.sin((current_time % 86400) / 86400 * 2 * np.pi - np.pi/6))
        
        simulated_sources = {
            'generation solar': 2000 * solar_factor * hour_factor,
            'generation wind onshore': 1500 + 800 * np.sin(current_time * 0.1) * hour_factor,
            'generation hydro run-of-river and poundage': 800 + 200 * np.sin(current_time * 0.05) * hour_factor,
            'generation nuclear': 5000 * hour_factor,
            'generation fossil gas': 3000 * (1.5 - hour_factor)  # More gas when renewables are low
        }
        
        total_load = sum(simulated_sources.values())
        energy_data = {}
        
        for source_name, generation in simulated_sources.items():
            if source_name in self.energy_sources:
                energy_data[source_name] = {
                    'generation': generation,
                    'percentage': (generation / total_load * 100) if total_load > 0 else 0.0,
                    'color': self.energy_sources[source_name]['color'],
                    'position': self.energy_sources[source_name]['position']
                }
        
        return {
            'timestamp': str(pd.Timestamp.now()),
            'total_load': total_load,
            'sources': energy_data,
            'optimization_recommendations': self.get_optimization_suggestions(energy_data)
        }
    
    def get_optimization_suggestions(self, energy_data):
        """Get optimization recommendations based on current data"""
        # Simple optimization logic - prefer renewables
        suggestions = []
        
        total_generation = sum(source['generation'] for source in energy_data.values())
        renewable_percentage = 0
        
        renewable_sources = ['generation solar', 'generation wind onshore', 
                           'generation hydro run-of-river and poundage', 'generation hydro water reservoir']
        
        for source_name in renewable_sources:
            if source_name in energy_data:
                renewable_percentage += energy_data[source_name]['percentage']
        
        if renewable_percentage < 30:
            suggestions.append("Increase renewable energy sources")
        if renewable_percentage > 70:
            suggestions.append("High renewable mix achieved!")
            
        return suggestions
    
    def start_data_stream(self, update_interval=1.0):
        """Start real-time data streaming in a separate thread"""
        self.is_running = True
        
        def data_worker():
            while self.is_running:
                try:
                    data = self.get_real_time_data()
                    self.data_queue.put(data)
                    time.sleep(update_interval)
                except Exception as e:
                    print(f"Data stream error: {e}")
                    time.sleep(update_interval)
        
        self.data_thread = Thread(target=data_worker)
        self.data_thread.daemon = True
        self.data_thread.start()
        print("Data stream started")
    
    def stop_data_stream(self):
        """Stop the data stream"""
        self.is_running = False
        print("Data stream stopped")
    
    def get_latest_data(self):
        """Get the latest data from the queue (non-blocking)"""
        try:
            return self.data_queue.get_nowait()
        except queue.Empty:
            return None
    
    def export_live_data_json(self, filename='live_energy_data.json'):
        """Export current data to JSON for external visualization tools"""
        data = self.get_real_time_data()
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        return data

# Integration with your existing optimization code
class OptimizationBridge:
    """Bridge to connect with your RL optimization model"""
    
    def __init__(self):
        # Import your existing optimization functions
        # This would connect to your optimization.ipynb code
        pass
    
    def get_optimal_energy_mix(self, target_load):
        """Get optimal energy mix for given load using your RL agent"""
        # This would call your existing get_optimal_policy function
        # For now, return a simple mock
        return {
            'generation solar': target_load * 0.3,
            'generation wind onshore': target_load * 0.25,
            'generation hydro run-of-river and poundage': target_load * 0.15,
            'generation nuclear': target_load * 0.2,
            'generation fossil gas': target_load * 0.1
        }

if __name__ == "__main__":
    # Test the bridge
    bridge = EnergyDataBridge()
    
    print("Testing energy data bridge...")
    
    # Test real-time data
    for i in range(5):
        data = bridge.get_real_time_data()
        print(f"\nTime step {i+1}:")
        print(f"Total Load: {data['total_load']:.2f}")
        print("Energy Sources:")
        for source, info in data['sources'].items():
            print(f"  {source}: {info['generation']:.2f} ({info['percentage']:.1f}%)")
        
        if data['optimization_recommendations']:
            print("Recommendations:", ", ".join(data['optimization_recommendations']))
        
        time.sleep(1)
    
    # Export sample data
    bridge.export_live_data_json()
    print("\nSample data exported to live_energy_data.json")
