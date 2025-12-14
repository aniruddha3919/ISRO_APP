from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Global variables for models
models = {}
scalers = {}
feature_names = {}

# Load models on startup
def load_models():
    '''Load all trained models for 7 sites'''
    for site in range(1, 8):
        try:
            # Load O3 model
            with open(f'models/best_o3_model_site{site}.pkl', 'rb') as f:
                o3_model = pickle.load(f)

            # Load NO2 model
            with open(f'models/best_no2_model_site{site}.pkl', 'rb') as f:
                no2_model = pickle.load(f)

            # Load scaler
            with open(f'models/scaler_site{site}.pkl', 'rb') as f:
                scaler = pickle.load(f)

            # Load feature names
            with open(f'models/feature_names_site{site}.txt', 'r') as f:
                features = [line.strip() for line in f.readlines()]

            models[site] = {'o3': o3_model, 'no2': no2_model}
            scalers[site] = scaler
            feature_names[site] = features

            print(f"✓ Loaded models for Site {site}")
        except Exception as e:
            print(f"✗ Error loading Site {site}: {e}")

# Helper function to create features
def create_features(data):
    '''Create all required features from input data'''
    df = pd.DataFrame([data])

    # Temporal features
    df['day_of_week'] = pd.to_datetime(f"{data['year']}-{data['month']}-{data['day']}").dayofweek
    df['day_of_year'] = pd.to_datetime(f"{data['year']}-{data['month']}-{data['day']}").dayofyear
    df['is_weekend'] = 1 if df['day_of_week'].values[0] >= 5 else 0

    # Season
    month = data['month']
    if month in [11, 12, 1, 2]:
        df['season'] = 1  # Winter
    elif month in [3, 4, 5, 6]:
        df['season'] = 2  # Summer
    else:
        df['season'] = 3  # Monsoon

    # Hour bin
    hour = data['hour']
    if 6 <= hour < 12:
        df['hour_bin'] = 1
    elif 12 <= hour < 17:
        df['hour_bin'] = 2
    elif 17 <= hour < 22:
        df['hour_bin'] = 3
    else:
        df['hour_bin'] = 4

    # Cyclic encodings
    df['hour_sin'] = np.sin(2 * np.pi * hour / 24)
    df['hour_cos'] = np.cos(2 * np.pi * hour / 24)
    df['month_sin'] = np.sin(2 * np.pi * month / 12)
    df['month_cos'] = np.cos(2 * np.pi * month / 12)
    df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'].values[0] / 7)
    df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'].values[0] / 7)

    # Meteorological interactions
    df['wind_speed'] = np.sqrt(data['u_forecast']**2 + data['v_forecast']**2)
    df['wind_direction'] = np.arctan2(data['v_forecast'], data['u_forecast'])
    df['temp_humidity'] = data['T_forecast'] * data['q_forecast']
    df['stability'] = data['T_forecast'] * data['w_forecast']

    # Chemistry interactions
    df['o3_no2_ratio'] = data['O3_forecast'] / (data['NO2_forecast'] + 1)
    df['no2_hcho_ratio'] = data['NO2_satellite'] / (data['HCHO_satellite'] + 1)
    df['o3_temp_interaction'] = data['O3_forecast'] * data['T_forecast']
    df['no2_temp_interaction'] = data['NO2_forecast'] * data['T_forecast']
    df['o3_wind_interaction'] = data['O3_forecast'] * df['wind_speed'].values[0]
    df['no2_wind_interaction'] = data['NO2_forecast'] * df['wind_speed'].values[0]

    # Time-based features
    df['is_rush_hour'] = 1 if hour in [7, 8, 9, 17, 18, 19] else 0
    df['is_night'] = 1 if hour in [22, 23, 0, 1, 2, 3, 4, 5] else 0
    df['is_morning_peak'] = 1 if hour in [7, 8, 9, 10] else 0
    df['is_evening_peak'] = 1 if hour in [17, 18, 19, 20] else 0
    df['is_workday'] = 1 if (df['day_of_week'].values[0] < 5 and 9 <= hour <= 18) else 0

    # Products
    df['o3_no2_product'] = data['O3_forecast'] * data['NO2_forecast']
    df['satellite_product'] = data['NO2_satellite'] * data['HCHO_satellite']

    # Temperature category (simplified - use middle category if no history)
    df['temp_category'] = 3

    # Lag features (use provided values or defaults)
    for lag in ['12h', '1d', '3d', '7d']:
        df[f'O3_lag_{lag}'] = data.get(f'O3_lag_{lag}', data['O3_forecast'])
        df[f'NO2_lag_{lag}'] = data.get(f'NO2_lag_{lag}', data['NO2_forecast'])

    # Rolling features (use provided values or defaults)
    for window in ['3d', '7d', '14d']:
        df[f'O3_rolling_mean_{window}'] = data.get(f'O3_rolling_mean_{window}', data['O3_forecast'])
        df[f'O3_rolling_std_{window}'] = data.get(f'O3_rolling_std_{window}', 0)
        df[f'O3_rolling_max_{window}'] = data.get(f'O3_rolling_max_{window}', data['O3_forecast'])
        df[f'O3_rolling_min_{window}'] = data.get(f'O3_rolling_min_{window}', data['O3_forecast'])

        df[f'NO2_rolling_mean_{window}'] = data.get(f'NO2_rolling_mean_{window}', data['NO2_forecast'])
        df[f'NO2_rolling_std_{window}'] = data.get(f'NO2_rolling_std_{window}', 0)
        df[f'NO2_rolling_max_{window}'] = data.get(f'NO2_rolling_max_{window}', data['NO2_forecast'])
        df[f'NO2_rolling_min_{window}'] = data.get(f'NO2_rolling_min_{window}', data['NO2_forecast'])

    return df

@app.route('/')
def home():
    return jsonify({
        'service': 'ISRO Air Pollution Forecasting API',
        'version': '1.0',
        'endpoints': {
            '/predict': 'POST - Make predictions for O3 and NO2',
            '/health': 'GET - Check API health',
            '/sites': 'GET - Get available sites'
        }
    })

@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy',
        'models_loaded': len(models),
        'sites_available': list(models.keys())
    })

@app.route('/sites')
def get_sites():
    site_info = []
    # Load site locations
    try:
        sites_df = pd.read_csv('models/lat_lon_sites.txt', sep='\t')
        for _, row in sites_df.iterrows():
            site_info.append({
                'site': int(row['Site']),
                'latitude': float(row['Latitude N']),
                'longitude': float(row['Longitude E'])
            })
    except:
        site_info = [{'site': i, 'status': 'available'} for i in range(1, 8)]

    return jsonify({'sites': site_info})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json

        # Validate required fields
        required_fields = ['site', 'year', 'month', 'day', 'hour',
                          'O3_forecast', 'NO2_forecast', 'T_forecast',
                          'q_forecast', 'u_forecast', 'v_forecast', 'w_forecast',
                          'NO2_satellite', 'HCHO_satellite', 'ratio_satellite']

        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({
                'error': f'Missing required fields: {missing_fields}'
            }), 400

        site = data['site']

        if site not in models:
            return jsonify({'error': f'Site {site} not available'}), 404

        # Create features
        features_df = create_features(data)

        # Get feature columns for this site
        feature_cols = feature_names[site]

        # Reindex to match training features
        X = features_df.reindex(columns=feature_cols, fill_value=0)

        # Check if model needs scaling
        model_type = type(models[site]['o3']).__name__
        needs_scaling = model_type in ['LinearRegression', 'Ridge', 'Lasso']

        if needs_scaling:
            X = scalers[site].transform(X)

        # Make predictions
        o3_pred = float(models[site]['o3'].predict(X)[0])
        no2_pred = float(models[site]['no2'].predict(X)[0])

        # Ensure non-negative
        o3_pred = max(0, o3_pred)
        no2_pred = max(0, no2_pred)

        return jsonify({
            'site': site,
            'datetime': f"{data['year']}-{data['month']:02d}-{data['day']:02d} {data['hour']:02d}:00",
            'predictions': {
                'O3_ugm3': round(o3_pred, 2),
                'NO2_ugm3': round(no2_pred, 2)
            },
            'model': model_type
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    '''Predict for multiple time points'''
    try:
        data = request.json

        if 'data' not in data:
            return jsonify({'error': 'Provide data as array'}), 400

        predictions = []
        for item in data['data']:
            # Use single predict endpoint logic
            features_df = create_features(item)
            site = item['site']

            if site not in models:
                continue

            feature_cols = feature_names[site]
            X = features_df.reindex(columns=feature_cols, fill_value=0)

            model_type = type(models[site]['o3']).__name__
            if model_type in ['LinearRegression', 'Ridge', 'Lasso']:
                X = scalers[site].transform(X)

            o3_pred = max(0, float(models[site]['o3'].predict(X)[0]))
            no2_pred = max(0, float(models[site]['no2'].predict(X)[0]))

            predictions.append({
                'site': site,
                'datetime': f"{item['year']}-{item['month']:02d}-{item['day']:02d} {item['hour']:02d}:00",
                'O3_ugm3': round(o3_pred, 2),
                'NO2_ugm3': round(no2_pred, 2)
            })

        return jsonify({'predictions': predictions, 'count': len(predictions)})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Loading models...")
    load_models()
    print(f"API ready with {len(models)} sites")

    # For local development
    app.run(host='0.0.0.0', port=5000, debug=False)