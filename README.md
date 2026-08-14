# PSU Apartment Fairness Tool

A tool that will tell you whether or not an apartment for rent in State College is being priced fairly, or if the landlord is trying to scam you.

Built this because every fall I'd hear the same conversation among students asking each other where they are living off campus and how much they're paying. This is what inspired me to try and make a model to create a tool that can tell someone whether the rent they're going to pay is actually fair. 

How it works
You provide the number of bedrooms, bathrooms, distance to the campus, and amenities (parking, laundry, pets, gym), and it predicts the rent of that apartment based on ~145 real State College listings. If your actual asking rent is way above the prediction, you know to keep looking for other places.

Try it: live demo · repo

## Where the data came from

I scraped listings from ApartmentGuide, Apartments.com, Craigslist, and Rent.com (scrapers/), which took a bit of time since there were rate limits, inconsistent HTML and listings that disappeared mid scraping. I ended up with 105 raw listings and after cleaning and geocoding there were 145 usable rows as some listings had multiple unit entries.

Distance to campus is not a uniform metric. If someone's class is near Old Main or HUB or Westgate, "close to campus" means very different things. I geocoded each listing with geopy and found distances to all three locations. The app trains a dedicated model for each location instead of a generic distance metric.

## Modeling

The data collected is small and noisy. Since there are listings where utilities are included and listings where prices are for all roommates, I didn't want to rely on a single train/test split. I performed 8 models (Linear, Ridge, Lasso, ElasticNet, Random Forest, Gradient Boosting, XGBoost) through 5 fold CV with 3 repetitions (model.py). I also manually tuned some hyperparameters in tune_model.py instead of GridSearchCV because the little amount of data would most likely result in overfitting.

The best model comes somewhere around CV $R^2$ of 0.46 and MAE of ~$198. That $R^2$ looks really low if you are used to Kaggle datasets, but in the case of real rent listings scraped from online, "identical" apartments can cost $150 extra just because something like utilities are included. Any model with a ridiculously high $R^2$ is most definitely caused by overfitting.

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

