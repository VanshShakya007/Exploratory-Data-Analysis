# Exploratory Data Analysis — Jupyter Notebooks

Four Jupyter notebooks for data cleaning, exploratory analysis, and feature engineering on three datasets: **Google Play Store apps**, **domestic flight prices**, and **red wine quality**.

## Notebooks overview

| Notebook | Dataset | Input file | Main focus |
|----------|---------|------------|------------|
| `googleplaystore.ipynb` | Google Play Store | `Playstore.csv` | Data cleaning & type conversion |
| `googleplaystore2.ipynb` | Google Play Store (cleaned) | `newplaystore.csv` | EDA & visualizations |
| `flight_price.ipynb` | Flight prices | `flight_price_clean.csv` | Feature engineering & one-hot encoding |
| `redwineEDA.ipynb` | Red wine quality | `red_wine_data.csv` | EDA, correlation, distributions |

**Play Store workflow:** Run `googleplaystore.ipynb` first (creates `newplaystore.csv`), then `googleplaystore2.ipynb`.

---

## 1. `googleplaystore.ipynb` — Data cleaning

**Goal:** Prepare raw Play Store data for analysis and export a cleaned CSV.

**Steps performed:**

1. **Load & inspect** — `Playstore.csv` (10,841 rows × 14 columns): `head()`, `info()`, `describe()`, `isnull().sum()`.
2. **Missing values noted** — Rating (1,474), Type (1), Content Rating (1), Current Ver (8), Android Ver (3).
3. **Bad row removal** — One malformed row (index 10472, non-numeric `Reviews`) dropped → **10,840 rows**.
4. **`Reviews`** — Cast to `int`.
5. **`Size`** — `M` → `000`, remove `k`, `"Varies with device"` → `NaN`, cast to `float` (~1,695 nulls).
6. **`Installs` & `Price`** — Strip `+`, `,`, `$`; cast to `int` and `float`.
7. **`Last Updated`** — `pd.to_datetime()`; extract **Day**, **Month**, **Year**.
8. **Export** — `df_copy.to_csv('newplaystore.csv')` (17 columns after date features).

**Not done in this notebook:** Imputing missing ratings/sizes; duplicate app names (handled in notebook 2).

---

## 2. `googleplaystore2.ipynb` — Exploratory data analysis

**Goal:** Explore cleaned Play Store data visually and summarize patterns.

**Steps performed:**

1. **Load** — `newplaystore.csv` (10,840 × 18).
2. **Duplicates** — 1,181 duplicate `App` names → `drop_duplicates(subset=['App'], keep='first')` → **9,659 unique apps**.
3. **Feature types** — Split into 10 numeric (e.g. Rating, Reviews, Size, Installs, Price, Day, Month, Year) and 8 categorical/date columns.
4. **Categorical proportions** — `value_counts(normalize=True)` for each categorical column.
5. **Univariate plots**
   - Numeric: KDE subplots (“Univariate analysis of Numerical features”).
   - Categorical: count plots for `Type` and `Content Rating`.
6. **Distribution notes (your observations)**
   - Reviews, Installs, Price: **right-skewed**
   - Size: **moderately right-skewed**
   - Rating, Year: **left-skewed**
7. **Category analysis** — Pie chart of category share; bar chart of top 10 categories.

**Key findings (from your markdown cells):**

- Family, Games, and Tools have the most apps; Beauty, Comics, Art, and Weather have fewer.
- Top categories by count: **Family** and **Games** lead; **Beauty** has the fewest.

---

## 3. `flight_price.ipynb` — Feature engineering

**Goal:** Transform flight booking data into a numeric, model-ready dataframe (preprocessing more than plotting).

**Dataset:** `flight_price_clean.csv` — 10,683 rows; target column **`Price`**.

**Steps performed:**

1. **Initial exploration** — `head()`, `tail()`, `info()`, `describe()`.
2. **Journey date** — Split `Date_of_Journey` into `Date`, `Month`, `Year` (int); drop original column.
3. **Arrival time** — Strip day suffix from `Arrival_Time`; split into `Arrival_hour`, `Arrival_min` (int); drop `Arrival_Time`.
4. **Departure time** — `Dept_hour`, `Dept_min` from `Dep_Time`; drop `Dep_Time`.
5. **`Total_Stops`** — Map to integers: `non-stop`→0, `1 stop`→1, … `4 stops`→4; nulls mapped to 1.
6. **`Duration`** — Split into `Duration_hour` and `Duration_min`; drop `Duration`.
7. **Drop `Route`** — Removed after extracting useful fields.
8. **One-hot encoding** — `OneHotEncoder` on `Airline`, `Source`, `Destination` → dataframe `dff`.
9. **Final dataset** — `pd.concat([df, dff], axis=1)` → **`final_df`** with **37 columns** (11 numeric features + 23 OHE columns + `Additional_Info`).

**Airlines encoded (examples):** IndiGo, Air India, Jet Airways, SpiceJet, GoAir, Vistara, Air Asia, etc.  
**Cities:** Source/Destination includes Bangalore, Delhi, Kolkata, Mumbai, Chennai, Cochin, Hyderabad, New Delhi.

---

## 4. `redwineEDA.ipynb` — Red wine quality EDA

**Goal:** Understand physicochemical features and their relationship to wine **quality** (3–8 scale).

**Dataset:** `red_wine_data.csv` — 1,599 rows × 12 columns; **no missing values**.

**Steps performed:**

1. **Load & summarize** — `head()`, `info()`, `describe()`, `shape`, column list.
2. **Quality values** — Unique scores: 3, 4, 5, 6, 7, 8 (mean quality ≈ 5.64).
3. **Duplicates** — 240 duplicate rows removed → **1,359 rows**.
4. **Correlation** — `df.corr()`; heatmaps (with and without annotations).
5. **Class balance** — `quality.value_counts()` → **imbalanced** (most wines rated 5–6).
6. **Visualizations**
   - Bar chart: frequency by quality.
   - Histogram + KDE per column (loop over all features).
   - Focused histogram: `alcohol`.
   - `sns.pairplot(df)` — multivariate view.
   - Box plot: `quality` vs `alcohol`.
   - Scatter: `alcohol` vs `pH`, colored by `quality`.

---

## Data files

| File | Used by | Description |
|------|---------|-------------|
| `Playstore.csv` | `googleplaystore.ipynb` | Raw Play Store scrape |
| `newplaystore.csv` | `googleplaystore2.ipynb` | Output of cleaning notebook |
| `flight_price_clean.csv` | `flight_price.ipynb` | Pre-cleaned flight data |
| `red_wine_data.csv` | `redwineEDA.ipynb` | UCI-style red wine dataset |

---

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate    # Windows
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn beautifulsoup4 requests jupyter