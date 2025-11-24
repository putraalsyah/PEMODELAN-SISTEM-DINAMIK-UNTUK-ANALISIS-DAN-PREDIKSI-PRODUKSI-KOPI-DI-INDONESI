"""
APLIKASI WEB PEMODELAN SISTEM DINAMIK PRODUKSI KOPI INDONESIA
Flask Web Application untuk UTS Pemodelan dan Simulasi
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
from scipy.integrate import odeint
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

app = Flask(__name__)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# MODEL SISTEM DINAMIK
# ============================================================================

def coffee_production_model(state, t, params):
    """
    Model Sistem Dinamik untuk Produksi Kopi
    
    State Variables:
    - P: Produksi (production)
    - L: Luas Lahan (land area)
    - Y: Produktivitas (yield)
    
    Parameters:
    - alpha: Koefisien pengaruh harga terhadap investasi lahan
    - beta: Koefisien pengaruh curah hujan terhadap produktivitas
    - gamma: Koefisien pengaruh suhu terhadap produktivitas
    - delta: Rate degradasi lahan
    - epsilon: Rate peningkatan teknologi
    """
    
    P, L, Y = state
    alpha, beta, gamma, delta, epsilon, rainfall, temp, price = params
    
    # Auxiliary variables
    optimal_rainfall = 2500  # mm/tahun (optimal untuk kopi)
    optimal_temp = 27.0  # Celsius
    
    # Climate effect on productivity
    rainfall_effect = 1 - abs(rainfall - optimal_rainfall) / optimal_rainfall * beta
    temp_effect = 1 - abs(temp - optimal_temp) / optimal_temp * gamma
    climate_factor = rainfall_effect * temp_effect
    
    # Price effect on land investment
    price_factor = (price / 100) ** alpha
    
    # Differential equations
    dP_dt = L * Y * 0.1
    
    # Land area change
    land_investment = alpha * price_factor * 2
    land_degradation = delta * L
    dL_dt = land_investment - land_degradation
    
    # Productivity change
    climate_impact = epsilon * climate_factor * 0.05
    tech_improvement = epsilon * 0.02
    dY_dt = climate_impact + tech_improvement - 0.01 * Y
    
    return [dP_dt, dL_dt, dY_dt]

# ============================================================================
# PARAMETER DEFAULT
# ============================================================================

DEFAULT_PARAMS = {
    'alpha': 0.15,
    'beta': 0.08,
    'gamma': 0.12,
    'delta': 0.02,
    'epsilon': 0.10
}

# Data historis (simplified)
HISTORICAL_DATA = {
    'years': list(range(2010, 2025)),
    'production': [686, 639, 691, 676, 646, 639, 663, 660, 756, 774, 762, 765, 771, 774, 780],
    'land_area': [1245, 1235, 1243, 1240, 1238, 1233, 1248, 1250, 1260, 1265, 1268, 1270, 1273, 1275, 1278],
    'rainfall': [2450, 2380, 2520, 2410, 2350, 2390, 2480, 2510, 2540, 2490, 2460, 2505, 2530, 2485, 2520],
    'temperature': [26.8, 27.1, 26.9, 27.3, 27.5, 27.2, 27.0, 26.8, 27.1, 27.4, 27.6, 27.5, 27.7, 27.8, 27.6],
    'price_index': [100, 105, 98, 112, 118, 115, 120, 125, 130, 128, 135, 142, 138, 145, 150]
}

# ============================================================================
# FUNGSI SIMULASI
# ============================================================================

def run_simulation(scenario_name, years_ahead=10):
    """Jalankan simulasi untuk skenario tertentu"""
    
    # Skenario parameters
    scenarios = {
        'baseline': {
            'rainfall': 2500,
            'temperature': 27.5,
            'price_growth': 1.03,
            'description': 'Kondisi normal, pertumbuhan moderat'
        },
        'optimistic': {
            'rainfall': 2550,
            'temperature': 27.0,
            'price_growth': 1.05,
            'description': 'Iklim optimal, harga naik, investasi tinggi'
        },
        'pessimistic': {
            'rainfall': 2350,
            'temperature': 28.0,
            'price_growth': 1.01,
            'description': 'Perubahan iklim negatif, harga stagnan'
        }
    }
    
    scenario = scenarios[scenario_name]
    
    # Initial state dari data terakhir
    initial_state = [
        HISTORICAL_DATA['production'][-1],
        HISTORICAL_DATA['land_area'][-1],
        HISTORICAL_DATA['production'][-1] / HISTORICAL_DATA['land_area'][-1]
    ]
    
    # Simulasi
    forecast_years = list(range(2025, 2025 + years_ahead))
    forecast_production = []
    forecast_land = []
    forecast_productivity = []
    
    current_state = initial_state
    current_price = HISTORICAL_DATA['price_index'][-1]
    
    for _ in range(years_ahead):
        current_price *= scenario['price_growth']
        
        params = [
            DEFAULT_PARAMS['alpha'],
            DEFAULT_PARAMS['beta'],
            DEFAULT_PARAMS['gamma'],
            DEFAULT_PARAMS['delta'],
            DEFAULT_PARAMS['epsilon'],
            scenario['rainfall'],
            scenario['temperature'],
            current_price
        ]
        
        t_step = [0, 1]
        result = odeint(coffee_production_model, current_state, t_step, args=(params,))
        current_state = result[-1]
        
        forecast_production.append(current_state[0])
        forecast_land.append(current_state[1])
        forecast_productivity.append(current_state[2])
    
    return {
        'years': forecast_years,
        'production': forecast_production,
        'land_area': forecast_land,
        'productivity': forecast_productivity,
        'description': scenario['description']
    }

def generate_plot(plot_type='prediction'):
    """Generate plot sebagai base64 string"""
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if plot_type == 'prediction':
        # Simulasi 3 skenario
        baseline = run_simulation('baseline', 10)
        optimistic = run_simulation('optimistic', 10)
        pessimistic = run_simulation('pessimistic', 10)
        
        # Plot historical
        ax.plot(HISTORICAL_DATA['years'], HISTORICAL_DATA['production'], 
                'o-', linewidth=2, markersize=6, label='Data Historis', color='black')
        
        # Plot predictions
        ax.plot(baseline['years'], baseline['production'], 
                's--', linewidth=2, markersize=5, label='Baseline')
        ax.plot(optimistic['years'], optimistic['production'], 
                '^--', linewidth=2, markersize=5, label='Optimistic')
        ax.plot(pessimistic['years'], pessimistic['production'], 
                'v--', linewidth=2, markersize=5, label='Pessimistic')
        
        ax.axvline(x=2024.5, color='red', linestyle=':', linewidth=2, alpha=0.7)
        ax.set_title('Prediksi Produksi Kopi Indonesia 2025-2035', 
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Tahun', fontsize=12)
        ax.set_ylabel('Produksi (Ribu Ton)', fontsize=12)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
    elif plot_type == 'historical':
        # Plot trend historis
        ax.plot(HISTORICAL_DATA['years'], HISTORICAL_DATA['production'], 
                'o-', linewidth=2, markersize=8, color='#2ecc71')
        ax.set_title('Trend Produksi Kopi Historis (2010-2024)', 
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Tahun', fontsize=12)
        ax.set_ylabel('Produksi (Ribu Ton)', fontsize=12)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Convert to base64
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
    plt.close()
    
    return image_base64

# ============================================================================
# ROUTES
# ============================================================================

@app.route('/')
def index():
    """Homepage"""
    return render_template('index.html')

@app.route('/simulate', methods=['POST'])
def simulate():
    """API endpoint untuk simulasi"""
    try:
        data = request.get_json()
        scenario = data.get('scenario', 'baseline')
        years = int(data.get('years', 10))
        
        # Run simulation
        result = run_simulation(scenario, years)
        
        # Generate summary
        final_production = result['production'][-1]
        current_production = HISTORICAL_DATA['production'][-1]
        growth_percent = ((final_production / current_production) - 1) * 100
        
        summary = {
            'scenario': scenario,
            'description': result['description'],
            'current_production': round(current_production, 2),
            'final_production': round(final_production, 2),
            'growth_percent': round(growth_percent, 2),
            'years_ahead': years
        }
        
        return jsonify({
            'success': True,
            'data': result,
            'summary': summary
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/plot/<plot_type>')
def plot(plot_type):
    """Generate plot"""
    try:
        image_base64 = generate_plot(plot_type)
        return jsonify({
            'success': True,
            'image': image_base64
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/compare')
def compare():
    """Compare all scenarios"""
    try:
        baseline = run_simulation('baseline', 10)
        optimistic = run_simulation('optimistic', 10)
        pessimistic = run_simulation('pessimistic', 10)
        
        comparison = {
            'years': baseline['years'],
            'scenarios': {
                'baseline': {
                    'production': baseline['production'],
                    'description': baseline['description']
                },
                'optimistic': {
                    'production': optimistic['production'],
                    'description': optimistic['description']
                },
                'pessimistic': {
                    'production': pessimistic['production'],
                    'description': pessimistic['description']
                }
            }
        }
        
        return jsonify({
            'success': True,
            'data': comparison
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/historical')
def historical():
    """Get historical data"""
    return jsonify({
        'success': True,
        'data': HISTORICAL_DATA
    })

# ============================================================================
# RUN APP
# ============================================================================

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)