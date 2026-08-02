# PSU Apartment Fairness Tool

A tool that tells you if a State College apartment listing is priced fairly, or if the landlord is trying to pull one over on you.

I built this bc every fall I'd hear the same complaint from friends. Is $900 for a studio near campus normal, or am I getting scammed? Nobody actually knew, since rent data for State College is scattered across four different listing sites and nobody's put it in one place. So I scraped it myself and trained a model on it.

## How it works

You enter bedrooms, bathrooms, distance to campus, and amenities (parking, laundry, pets, gym), and it predicts what that apartment should rent for based on ~145 real State College listings. If your actual asking rent is way above the prediction, you've got leverage to negotiate or should prob keep looking.

Try it: [live demo](#) · [repo](#)

## Where the data came from

I scraped listings from ApartmentGuide, Apartments.com, Craigslist, and Rent.com (`scrapers/`), which was honestly the most annoying part of this project. Rate limits, inconsistent HTML, listings that disappear mid scrape. Ended up with 105 raw listings, cleaned and geocoded down to 145 usable rows after some listings turned into multiple unit type entries.

Distance to campus isn't one number. If your classes are at Old Main vs the HUB vs Westgate, "close to campus" means something different. So I geocoded every listing with `geopy` and computed distance to all three landmarks, and the app trains a separate model per landmark instead of one generic "distance" feature.

## Modeling

This is a small, noisy dataset (145 rows, real world listings where stuff like utilities included pricing and roommate specials get baked in), so I didn't trust a single train/test split. I ran 8 models (Linear, Ridge, Lasso, ElasticNet, Random Forest, Gradient Boosting, XGBoost) through 5 fold CV repeated 3 times (`model.py`), and separately tried log transforming rent since it's right skewed (`try_log_transform` in `model.py`). I also hand tuned hyperparameters in `tune_model.py` instead of using GridSearchCV, since with this few rows a full grid search would just overfit to noise.

Best model lands around **CV R2 of 0.46** and **MAE of ~$198**. That R2 looks low if you're used to Kaggle datasets, but for real rent listings scraped from the wild, two "identical" units can rent $150 apart just bc one includes utilities. I'd be suspicious of anything that claimed way higher without overfitting.

## Stack

Python, BeautifulSoup, SQLite, Pandas, scikit learn, XGBoost, geopy, Streamlit, Plotly

## Running it locally

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# scrape + build the dataset (optional, data/ already has a snapshot)
python scrape_all.py
python clean_data.py
python geocode.py
python feature_engineering.py

# train models
python model.py

# run the app
streamlit run app.py
```

## What's next

- Refresh the scrape each semester. Prices from a year ago aren't that useful by spring.
- More listings would help the CV numbers a lot, this dataset is small.
- Right now "amenities" is just a checklist. Parsing amenities out of free text descriptions would catch more signal.
