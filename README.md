# RentAhead

RentAhead is a Streamlit app that estimates London rental prices using property details, postcode information, TabPFN machine learning predictions, and ONS median-rent fallback data.

## Features

- Predict monthly rent from property details.
- Compare two rental scenarios side by side.
- View model and estimate guidance in the insights page.
- Save predictions to Supabase when signed in.
- Fall back to ONS median rent data when postcode-level ML data is unavailable.

## Project Structure

```text
.
├── app.py                  # Streamlit UI and app controller
├── prediction_service.py   # Prediction input handling, postcode logic, and fallback estimates
├── tabpfn_model.py         # TabPFN model loading/training helpers
├── supabase_utils.py       # Supabase auth and saved-prediction helpers
├── supabase_config.py      # Supabase project configuration
├── requirements.txt        # Python dependencies
├── data/
│   └── cleaned_data.csv    # Training data
├── ons_lookup.csv          # ONS fallback rent lookup data
└── assets/
    └── rentahead-logo.png  # App logo
```

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a local `.env` file and add your TabPFN and Supabase values:

```text
TABPFN_TOKEN=your_token_here
SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_publishable_key
```

Run the app:

```bash
streamlit run app.py
```

## Notes

- `.env`, `.venv`, cache folders, and local runtime files are ignored by Git.
- Supabase is used for authentication and saved predictions.
- The app expects `data/cleaned_data.csv` and `ons_lookup.csv` to be present.
