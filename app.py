# Streamlit ML web app: bike-share demand prediction
# Loads a model saved with pickle and predicts hourly bike rentals.

import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

# --- Page setup ---
st.set_page_config(page_title='Capital Bikeshare Demand & Revenue Planner', layout='centered')

# --- Open the file and load the model ---
file_to_load = Path(__file__).with_name('model.pkl')
with open(file_to_load, 'rb') as file:
    loaded_model = pickle.load(file)

# Load aggregated test results (not training data).
summary = pd.read_csv(Path(__file__).with_name('historical_test_summary.csv'), dtype={'Group': str})

# --- Streamlit UI ---
st.title('Capital Bikeshare Demand & Revenue Planner')
st.markdown('Enter the time and weather conditions to predict hourly bike rentals.')

# User input
hours = ['12:00 AM', '1:00 AM', '2:00 AM', '3:00 AM', '4:00 AM', '5:00 AM',
         '6:00 AM', '7:00 AM', '8:00 AM', '9:00 AM', '10:00 AM', '11:00 AM',
         '12:00 PM', '1:00 PM', '2:00 PM', '3:00 PM', '4:00 PM', '5:00 PM',
         '6:00 PM', '7:00 PM', '8:00 PM', '9:00 PM', '10:00 PM', '11:00 PM']
hour = st.selectbox('Hour to predict', hours, index=12)
hr = hours.index(hour)
months = ['January', 'February', 'March', 'April', 'May', 'June',
          'July', 'August', 'September', 'October', 'November', 'December']
month = st.selectbox('Month', months)
days = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']
day = st.selectbox('Day of the week', days, index=1)
holiday = st.checkbox('Public holiday?')
workingday = int(day not in ['Saturday', 'Sunday'] and not holiday)
temp = st.slider('Temperature (°F)', 18, 102, 68)
hum = st.slider('Humidity (%)', 0, 100, 50)
weather = st.selectbox('Weather conditions', ['Clear', 'Mist or cloudy', 'Rain or snow'])

# Convert inputs to match the training data
weather_codes = {'Clear': 1, 'Mist or cloudy': 2, 'Rain or snow': 3}
temp_c = (temp - 32) * 5 / 9

# --- Prediction ---
if st.button('Predict Bike Rentals'):
    st.session_state['prediction_inputs'] = (hour, month, day, holiday, temp, hum, weather)
    # Column names and order must match the training data
    new_hour = pd.DataFrame({
        'hr': [hr],
        'mnth': [months.index(month) + 1],
        'workingday': [workingday],
        'temp': [(temp_c + 8) / 47],
        'hum': [hum / 100],
        'weathersit': [weather_codes[weather]],
        'weekday': [days.index(day)],
        'holiday': [int(holiday)]
    })

    prediction = loaded_model.predict(new_hour)[0]
    st.session_state['prediction'] = prediction

if 'prediction' in st.session_state and st.session_state['prediction_inputs'] == (hour, month, day, holiday, temp, hum, weather):
    prediction = st.session_state['prediction']
    st.success(f'Predicted hourly rentals: {prediction:.0f} rentals')
    st.write('This is the estimated number of rentals across the entire system during the selected hour.')
    st.write('Average absolute error on the test data: 49.43 rentals per hour.')
    st.write(f'Conservative planning scenario: {prediction + 49:.0f} rentals.')
    st.caption('Actual rentals were at or below the forecast plus 49 in 84% of historical test hours. This is not a guaranteed range or a bike inventory target.')
    st.write('Use these estimates to plan operational resources and rental revenue scenarios.')


    st.markdown('---')
    st.header('Historical Demand and Model Reliability')
    st.write('These comparisons use the 3,476 historical test hours from 2011–2012. Each row summarizes a subset of those hours, not an exact match to every selected input.')
    work_label = 'Mon–Fri, nonholiday' if workingday else 'Weekend / holiday'
    combined = summary[(summary['Predictor'] == 'Hour and working day') & (summary['Group'] == f'{hr}:00 | {work_label}')].iloc[0]
    st.subheader(f'{hour} — {work_label}')
    st.caption(f"Based on {int(combined['Hours'])} historical test observations, across all months and weather conditions.")
    a, b, c = st.columns(3)
    a.metric('Historical actual average', f"{combined['Avg_actual']:.1f}")
    b.metric('Historical predicted average', f"{combined['Avg_predicted']:.1f}")
    c.metric('Current model prediction', f'{prediction:.0f}')
    a, b = st.columns(2)
    a.metric('Historical average absolute error', f"{combined['MAE']:.1f} rentals")
    b.metric('Historical relative MAE', f"{combined['Relative MAE (%)']:.1f}%")
    st.caption('Historical averages are not individual forecasts. Relative MAE is average absolute error divided by average actual demand, not an accuracy percentage.')

    # Match each selected input to its own historical condition.
    temp_normalized = (temp_c + 8) / 47
    temp_groups = ['0–0.2', '>0.2–0.4', '>0.4–0.6', '>0.6–0.8', '>0.8–1.0']
    hum_groups = ['0–20%', '>20–40%', '>40–60%', '>60–80%', '>80–100%']
    temp_group = temp_groups[sum(temp_normalized > x for x in [0.2, 0.4, 0.6, 0.8])]
    hum_group = hum_groups[sum(hum > x for x in [20, 40, 60, 80])]
    weather_group = {'Clear': 'Clear', 'Mist or cloudy': 'Mist / cloud', 'Rain or snow': 'Rain / snow'}[weather]
    conditions = {'Hour of day': str(hr), 'Month': month[:3], 'Day of week': day[:3],
                  'Public holiday': 'Yes' if holiday else 'No', 'Working day': work_label,
                  'Temperature (normalized)': temp_group, 'Humidity (%)': hum_group,
                  'Weather conditions': weather_group}
    st.subheader('Historical results for each selected condition')
    rows = []
    for variable, group in conditions.items():
        match = summary[(summary['Predictor'] == variable) & (summary['Group'] == group)].iloc[0].copy()
        if variable == 'Hour of day':
            match['Group'] = hour
        rows.append(match)
    selected = pd.DataFrame(rows)
    st.dataframe(selected.rename(columns={'Predictor': 'Variable analyzed', 'Group': 'Historical condition',
                 'Hours': 'Observations', 'Avg_actual': 'Actual average', 'Avg_predicted': 'Predicted average',
                 'MAE': 'Absolute error', 'Bias': 'Signed error'}).round(2), hide_index=True)
    st.caption('Each row is a separate comparison. Observations overlap across rows. Positive signed error means underprediction; negative means overprediction. Small groups provide less evidence. Temperature ranges use the original normalized model scale.')
    variable = st.selectbox('Explore historical results by variable', list(conditions))
    chart = summary[summary['Predictor'] == variable].copy()
    if variable == 'Hour of day':
        chart['Group'] = chart['Group'].astype(int).map(dict(enumerate(hours)))
    chart = chart.set_index('Group')
    st.write('Actual vs. predicted average hourly rentals')
    st.bar_chart(chart[['Avg_actual', 'Avg_predicted']].rename(columns={'Avg_actual': 'Actual', 'Avg_predicted': 'Predicted'}))
    st.write('Relative mean absolute error (%)')
    st.bar_chart(chart[['Relative MAE (%)']])
    st.caption('Differences between groups describe historical performance; they do not establish that a variable causes prediction errors.')

    st.markdown('---')
    st.header('Demand-Based Pricing')
    # Proposed pilot pricing rules, not learned by the model.
    if prediction < 100:
        tier, fee = 'Low', 0.50
        advice = 'Consider off-peak promotions and schedule routine maintenance.'
    elif prediction < 300:
        tier, fee = 'Normal', 1.00
        advice = 'Maintain normal operations and standard pricing.'
    elif prediction < 500:
        tier, fee = 'High', 1.25
        advice = 'Prepare for higher demand and review bike redistribution needs.'
    else:
        tier, fee = 'Peak', 1.50
        advice = 'Prioritize bike availability and avoid nonessential maintenance.'

    left, right = st.columns(2)
    left.metric('Demand classification', tier)
    right.metric('Proposed unlock fee', f'${fee:.2f}', f'{fee - 1:+.2f} vs. standard')
    st.caption('Illustrative pilot thresholds: below 100, 100 to below 300, 300 to below 500, and 500 or more rentals. Existing membership benefits remain unchanged.')
    st.write(advice)

    st.header('Hourly Revenue Scenario')
    st.write('Adjust the assumptions to compare standard and proposed single-ride pricing.')
    share = st.slider('Single-ride share of all rentals (%)', 0, 100, 25, 5)
    duration = st.slider('Average ride duration (minutes)', 1, 60, 20)
    ebike = st.slider('E-bike share of single rides (%)', 0, 100, 30, 5)
    response = st.slider('Assumed change in single-ride demand (%)', -50, 50, 0)
    # Prices and customer behavior are scenario assumptions.
    minute_rate = 0.15 * (1 - ebike / 100) + 0.35 * ebike / 100
    single_rides = prediction * share / 100
    proposed_rides = single_rides * (1 + response / 100)
    current_revenue = single_rides * (1 + duration * minute_rate)
    proposed_revenue = proposed_rides * (fee + duration * minute_rate)
    difference = proposed_revenue - current_revenue
    left, right = st.columns(2)
    left.metric('Standard single-ride revenue', f'${current_revenue:,.2f}')
    right.metric('Proposed single-ride revenue', f'${proposed_revenue:,.2f}')
    st.metric('Potential hourly revenue change', f'${difference:+,.2f}')
    st.bar_chart(pd.DataFrame({'Revenue ($)': [current_revenue, proposed_revenue]}, index=['Standard', 'Proposed']))
    st.caption('Assumed standard rates: $1 unlock, $0.15/min classic and $0.35/min e-bike. See https://capitalbikeshare.com/pricing for current rates.')
    st.info('This is a scenario, not a revenue forecast or profit estimate. Customer mix, ride duration and price response are assumptions. Membership revenue and operating costs are excluded. The model does not estimate price elasticity. Validate pricing with a controlled pilot and consider affordability before implementation.')

elif 'prediction' in st.session_state:
    st.info('Inputs changed. Click Predict Bike Rentals to update the forecast and revenue scenario.')

st.caption('Based on Capital Bikeshare data from 2011–2012. Current demand may differ.')

st.markdown('---')
st.markdown('**Developed by Joshua Gomes & Valeria Lopez** | Powered by Streamlit')
