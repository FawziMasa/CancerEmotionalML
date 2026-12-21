# -*- coding: utf-8 -*-
"""
Cancer-care survey
"""
# %% 1. Configuration and imports
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.preprocessing import OneHotEncoder, MultiLabelBinarizer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from scipy.stats import zscore
from sklearn.model_selection import train_test_split

# Keep the Excel file in the same folder as this script.
BASE = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
SOURCE = os.path.join(BASE, 'Untitled form (Responses).xlsx')
OUT = os.path.join(BASE, 'CancerCare_ML_Output')
PLOTS = os.path.join(OUT, 'figures')
os.makedirs(PLOTS, exist_ok=True)
SHOW_PLOTS = os.environ.get('CANCERCARE_NO_SHOW') != '1'
SEED = 42
np.random.seed(42)
sns.set_theme(style='whitegrid')
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})

# %% 2. Load and validate schema
raw = pd.read_excel(SOURCE)
expected = ['Timestamp','Q1','Q2','Q3','Q4','Q5','Q6','Q7','Q8','Q9','Q9','Q9','Q9','Q9','Q10','Q11','Q12','Q13','Q13','Q13','14.','Q15','Q16','Q17','Q18','Q19','Q20']
assert raw.shape[1] == len(expected) and all(str(c).strip().startswith(p) for c,p in zip(raw.columns,expected)), 'Unexpected workbook schema; inspect columns before continuing.'
names = ['timestamp','role','age','gender','phone','language','app_usage','problems','easier_app','design_clear','access_easier','trustworthy_design','unified_app','khcc_view','recommendation','preferred_features','clinician_features','ai_comfort','privacy_trust','emotional_support','mood_helpfulness','promotion_channels','content_preferences','download_factors','search_text','participation','one_feature_text']

pd.DataFrame({'original_question':raw.columns,'variable':names}).to_csv(os.path.join(OUT, 'data_dictionary.csv'),index=False)
raw.columns = names
print('Original shape:',raw.shape)
raw.info()
def tokens(v):
    if pd.isna(v):
        return []
    return sorted(set(t.strip() for t in str(v).split(',') if t.strip()))

def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, name + '.png'),dpi=180,bbox_inches='tight')
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

def bars(s,title,name, xlabel='Respondents'):
    fig,ax=plt.subplots(figsize=(9,max(3,min(12,len(s)*.35+1.5))))
    s.sort_values().plot.barh(ax=ax,color='#287b91')
    ax.set(title=title,xlabel=xlabel)
    save(fig,name)

def missing(df,name):
    bars(df.isna().mean()*100, name+' missing values',name+'_missing','Missing (%)')

def multi_counts(s):
    return pd.Series([t for v in s for t in tokens(v)],dtype='object').value_counts()

# %% 3. Before-cleaning audit and plots
missing(raw,'01_before')
raw.isna().sum().rename('missing_before').to_csv(os.path.join(OUT, 'missing_before.csv'))
for c in ['role','age','gender','phone','language','app_usage','easier_app','recommendation','mood_helpfulness']:
    bars(raw[c].fillna('Missing').value_counts(), 'Before cleaning: '+c,'before_'+c)
for c in ['problems','preferred_features','clinician_features','promotion_channels','content_preferences','download_factors','participation']:
    # Participation contains commas inside one fixed option; handled separately below.
    if c!='participation': bars(multi_counts(raw[c]),'Before cleaning: '+c,'before_'+c)

# %% 4. Cleaning (retain original workbook unchanged)
def normalize(v):
    if not isinstance(v, str):
        return v
    v = ' '.join(v.split())
    return v if v else np.nan
clean=raw.copy()
for c in clean.select_dtypes(include=['object','string']).columns:
    clean[c]=clean[c].map(normalize)
# Canonicalize order and remove repeated selections for known comma-safe questions.
multis=['problems','preferred_features','clinician_features','promotion_channels','content_preferences','download_factors']
for c in multis:
    clean[c]=clean[c].map(lambda v: ', '.join(tokens(v)) if pd.notna(v) else np.nan)
# Q19 has an embedded comma; protect it before parsing.
def participation_tokens(v):
    if pd.isna(v):
        return []
    return [t.replace('Zakat; Sadaqah','Zakat, Sadaqah') for t in tokens(str(v).replace('Zakat, Sadaqah','Zakat; Sadaqah'))]
clean['participation']=clean['participation'].map(lambda v: ' | '.join(participation_tokens(v)) if pd.notna(v) else np.nan)
# Exact response duplicates ignoring timestamp are candidates, not proven duplicate people.
# Keep first identical response as a documented conservative rule.
dup=clean.drop(columns='timestamp').duplicated(keep='first')
clean=clean.loc[~dup].copy()
conflict=clean.problems.map(lambda v: 'I have not faced problems' in tokens(v) and len(tokens(v))>1)
clean['problem_conflict_flag']=conflict.astype(int)
# Retain specific reported problems; remove contradictory no-problem choice.
clean.loc[conflict,'problems']=clean.loc[conflict,'problems'].map(lambda v: ', '.join(t for t in tokens(v) if t!='I have not faced problems'))
for c,lo,hi in [('recommendation',1,10),('mood_helpfulness',1,5)]:
    v=pd.to_numeric(clean[c],errors='coerce')
    clean[c]=v.where(v.between(lo,hi)&(v%1==0))
for c,limit in [('preferred_features',4),('clinician_features',2),('content_preferences',2),('download_factors',2)]:
    clean[c+'_count']=clean[c].map(lambda v: len(tokens(v)) if pd.notna(v) else np.nan)
    clean[c+'_over_limit']=clean[c+'_count'].gt(limit).astype(int)
# Do not truncate selections or impute targets; preserve optional missing answers.
clean=clean.loc[clean.preferred_features.map(lambda v: len(tokens(v))>0)].copy()
clean=clean.drop(columns='timestamp').reset_index(drop=True)
clean.index.name='row_id'
clean.to_csv(os.path.join(OUT, 'cleaned_survey.csv'))
audit=pd.DataFrame({'stage':['Original rows','Exact duplicate candidates removed','Contradictory Q7 rows corrected','Final rows','Q11 over-limit retained'], 'count':[len(raw),int(dup.sum()),int(conflict.sum()),len(clean),int(clean.preferred_features_over_limit.sum())]})
audit.to_csv(os.path.join(OUT, 'cleaning_audit.csv'),index=False)
print(audit.to_string(index=False))

# %% 5. Before/after visual comparisons
missing(clean,'02_after')
common=[c for c in clean if c in raw and c!='timestamp']
fig,ax=plt.subplots(figsize=(11,8))
pd.DataFrame({'Before':raw[common].isna().mean()*100,'After':clean[common].isna().mean()*100}).plot.barh(ax=ax)
ax.set(xlabel='Missing (%)',title='Missingness before and after cleaning')
save(fig,'comparison_missing')
fig,ax=plt.subplots(figsize=(7,4))
ax.bar(['Before','After'],[len(raw),len(clean)])
ax.set(ylabel='Rows',title='Sample retention')
save(fig,'comparison_rows')
for c in ['problems','preferred_features','clinician_features','content_preferences','download_factors']:
    fig,ax=plt.subplots(figsize=(10,6))
    pd.DataFrame({'Before':multi_counts(raw[c])/len(raw)*100,'After':multi_counts(clean[c])/len(clean)*100}).fillna(0).plot.barh(ax=ax)
    ax.set(xlabel='% of all respondents',title='Before vs after: '+c)
    save(fig,'comparison_'+c)

# %% 6. Comprehensive cleaned-data EDA
likert=['design_clear','access_easier','trustworthy_design','unified_app','khcc_view','ai_comfort','privacy_trust','emotional_support']

order=['Strongly Disagree','Disagree','Neutral','Agree','Strongly Agree']

for c in ['role','age','gender','phone','language','app_usage','easier_app','recommendation','mood_helpfulness']:
    bars(clean[c].fillna('Missing').value_counts(),'Cleaned: '+c,'after_'+c)
for c in multis:
    bars(multi_counts(clean[c]),'Cleaned: '+c,'after_'+c)
bars(pd.Series([t for v in clean.participation.dropna() for t in v.split(' | ')]).value_counts(),'Participation preferences','after_participation')
fig,ax=plt.subplots(figsize=(10,5))
pd.DataFrame({c:clean[c].value_counts(normalize=True).reindex(order,fill_value=0)*100 for c in likert}).T.plot.barh(stacked=True,ax=ax)
ax.set(xlabel='Valid responses (%)',title='Likert response distributions')
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=3)
save(fig,'likert_stacked')
for c in ['recommendation','mood_helpfulness']:
    fig,ax=plt.subplots(figsize=(7,4))
    ax.hist(clean[c].dropna(),bins=np.arange(.5,11.5 if c=='recommendation' else 6.5,1),edgecolor='white')
    ax.set(title=c+' distribution',xlabel='Rating',ylabel='Frequency')
    save(fig,'hist_'+c)
fig,ax=plt.subplots(figsize=(9,5))
clean.boxplot(column='recommendation',by='age',ax=ax)
fig.suptitle('')

ax.set(title='Recommendation rating by age',ylabel='Rating')
save(fig,'boxplot_age')
ordinal=clean[likert].apply(lambda s:s.map(dict(zip(order,range(1,6)))))
ordinal['recommendation']=clean.recommendation
ordinal['mood_helpfulness']=clean.mood_helpfulness

def heat(mat,title,name,lo=-1,hi=1):
    fig,ax=plt.subplots(figsize=(10,8))
    im=ax.imshow(mat,cmap='RdBu_r' if lo<0 else 'Blues',vmin=lo,vmax=hi)
    ax.set_xticks(range(len(mat.columns)),mat.columns,rotation=55,ha='right')
    ax.set_yticks(range(len(mat.index)),mat.index)
    ax.set_title(title)
    fig.colorbar(im,ax=ax,shrink=.75)
    save(fig,name)
heat(ordinal.corr(method='spearman'),'Spearman correlation: ordinal ratings','ordinal_correlation')
fig,ax=plt.subplots(figsize=(7,5))
rng=np.random.default_rng(42)
pair=clean[['recommendation','mood_helpfulness']].dropna()
ax.scatter(pair.recommendation+rng.uniform(-.12,.12,len(pair)),pair.mood_helpfulness+rng.uniform(-.12,.12,len(pair)),alpha=.18)
ax.set(xlabel='Recommendation rating',ylabel='Mood helpfulness',title='Rating relationship (jittered for visibility)')
save(fig,'rating_scatter')

# %% 7. Multi-label target construction and analysis
labels=sorted({t for v in clean.preferred_features for t in tokens(v)})
assert len(labels)==10, f'Expected ten labels, found {labels}'
label_encoder = MultiLabelBinarizer(classes=labels)
Y = pd.DataFrame(
    label_encoder.fit_transform(clean['preferred_features'].map(tokens)),
    columns=labels,
    index=clean.index
)
Y.to_csv(os.path.join(OUT, 'target_labels.csv'))
Y.columns.name='Q11 label'
card=Y.sum(axis=1)
print('Label cardinality:',card.mean(),'Density:',Y.values.mean(),'Unique combinations:',len(Y.drop_duplicates()))
bars(Y.sum(),'Q11 label frequencies','target_frequency')
bars(card.value_counts().sort_index(),'Number of selected labels','target_cardinality')
co=Y.T@Y
co.to_csv(os.path.join(OUT, 'label_cooccurrence.csv'))
heat(co,'Label co-occurrence counts','label_cooccurrence',0,int(co.values.max()))
heat(Y.corr(),'Label phi correlations','label_correlation')
for c in ['age','role','app_usage','gender']:
    rates=Y.groupby(clean[c]).mean()
    heat(rates,'Label selection rates by '+c,'label_by_'+c,0,1)
clean.loc[card.le(4)].to_csv(os.path.join(OUT, 'sensitivity_at_most_four.csv'))
clean.loc[card.eq(4)].to_csv(os.path.join(OUT, 'sensitivity_exactly_four.csv'))

# %% 8. Build the input features (X) and target labels (Y)
# Only questions Q1-Q10 are inputs. Q11 is the target.
categorical = ['role', 'gender', 'phone', 'language', 'app_usage', 'easier_app']
numerical = ['age_code', 'recommendation'] + likert[:5]
X = clean[categorical + ['recommendation']].copy()
X['age_code'] = clean['age'].map({'18–24': 1, '25–34': 2, '35–44': 3, '45–54': 4, '55+': 5})
for column in likert[:5]:
    X[column] = ordinal[column]

# Convert each reported problem into a separate 0/1 column.
problem_labels = sorted(multi_counts(clean['problems']).index)
binary = []
for problem in problem_labels:
    column = 'problem__' + problem
    binary.append(column)
    X[column] = clean['problems'].map(lambda value: int(problem in tokens(value)) if pd.notna(value) else np.nan)
X.to_csv(os.path.join(OUT, 'features_unscaled.csv'))

# %% 9. Split before filling missing values, scaling or oversampling
try:
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_rows, test_rows = next(splitter.split(X, Y))
    print('Multi-label stratified split')
except ImportError:
    train_rows, test_rows = train_test_split(np.arange(len(X)), test_size=0.2, random_state=42)
    print('Random split: install iterative-stratification for multi-label stratification.')

X_train = X.iloc[train_rows].copy()
X_test = X.iloc[test_rows].copy()
Y_train = Y.iloc[train_rows].copy()
Y_test = Y.iloc[test_rows].copy()
X_train.to_csv(os.path.join(OUT, 'X_train_raw.csv'))
X_test.to_csv(os.path.join(OUT, 'X_test_raw.csv'))

# %% 10. Fill missing values using training statistics only
missing_train = X_train.isna().sum()
# Fit each imputer on training data, then reuse it on testing data.
numeric_imputer = SimpleImputer(strategy='median')
category_imputer = SimpleImputer(strategy='most_frequent')

X_train[numerical] = numeric_imputer.fit_transform(X_train[numerical])
X_test[numerical] = numeric_imputer.transform(X_test[numerical])

other_columns = categorical + binary
X_train[other_columns] = category_imputer.fit_transform(X_train[other_columns])
X_test[other_columns] = category_imputer.transform(X_test[other_columns])
X_train[binary] = X_train[binary].astype(int)
X_test[binary] = X_test[binary].astype(int)
fig, ax = plt.subplots(figsize=(10, 8))
pd.DataFrame({'Before': missing_train, 'After': X_train.isna().sum()}).plot.barh(ax=ax)
ax.set_title('Training missing values before and after imputation')
save(fig, 'imputation_comparison')

# %% 11. Z-score column and outlier inspection
# Z-score is based on the recommendation rating, not the target labels.
# Use the training mean and population standard deviation for both sets.
mean = X_train['recommendation'].mean()
std = X_train['recommendation'].std(ddof=0)
if std == 0:
    std = 1
X_train['recommendation_zscore'] = zscore(X_train['recommendation'], ddof=0) if X_train['recommendation'].nunique() > 1 else 0.0
X_test['recommendation_zscore'] = (X_test['recommendation'] - mean) / std
print('Training ratings with absolute Z-score > 3:', (X_train['recommendation_zscore'].abs() > 3).sum())
# Valid extreme ratings are not errors; do not delete them automatically.
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(X_train['recommendation_zscore'], bins=15, edgecolor='white')
ax.axvline(-3, color='red', linestyle='--')
ax.axvline(3, color='red', linestyle='--')
ax.set_title('Recommendation Z-score (training)')
save(fig, 'zscore_distribution')
X_train[['recommendation', 'recommendation_zscore']].to_csv(os.path.join(OUT, 'train_zscores.csv'))
X_test[['recommendation', 'recommendation_zscore']].to_csv(os.path.join(OUT, 'test_zscores.csv'))
# Keep the Z-score as an audit column, not a duplicate model feature.
X_train = X_train.drop(columns='recommendation_zscore')
X_test = X_test.drop(columns='recommendation_zscore')

# Keep unscaled copies for the separate StandardScaler experiment.
train_unscaled = X_train.copy()
test_unscaled = X_test.copy()

# %% 12. MinMax scaling from 0 to 10
before_scaling = X_train[numerical].copy()
scaler = MinMaxScaler(feature_range=(0, 10), clip=True)
X_train[numerical] = scaler.fit_transform(X_train[numerical])
X_test[numerical] = scaler.transform(X_test[numerical])
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
before_scaling.boxplot(ax=axes[0], rot=70)
axes[0].set_title('Before MinMax scaling')
X_train[numerical].boxplot(ax=axes[1], rot=70)
axes[1].set_title('After MinMax scaling (0–10)')
save(fig, 'minmax_comparison')

# %% 13. One-hot encoding and alternative standardization
# OneHotEncoder learns categories from training data only.
try:
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
except TypeError:
    encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)

train_categories = encoder.fit_transform(X_train[categorical])
test_categories = encoder.transform(X_test[categorical])
encoded_names = encoder.get_feature_names_out(categorical)

train_categories = pd.DataFrame(train_categories, columns=encoded_names,
                                index=X_train.index)
test_categories = pd.DataFrame(test_categories, columns=encoded_names,
                               index=X_test.index)

X_train = pd.concat([X_train[numerical + binary], train_categories], axis=1)
X_test = pd.concat([X_test[numerical + binary], test_categories], axis=1)

# Standardization is an alternative to MinMax, not a second scaling step.
standard_scaler = StandardScaler()
X_train_standard = X_train.copy()
X_test_standard = X_test.copy()
X_train_standard[numerical] = standard_scaler.fit_transform(train_unscaled[numerical])
X_test_standard[numerical] = standard_scaler.transform(test_unscaled[numerical])
X_train_standard.to_csv(os.path.join(OUT, 'X_train_standard.csv'))
X_test_standard.to_csv(os.path.join(OUT, 'X_test_standard.csv'))

fig, ax = plt.subplots(figsize=(10, 5))
X_train_standard[numerical].boxplot(ax=ax, rot=45)
ax.set_title('StandardScaler: training numerical features')
save(fig, 'standard_scaling')

X_train.to_csv(os.path.join(OUT, 'X_train.csv'))
X_test.to_csv(os.path.join(OUT, 'X_test.csv'))
Y_train.to_csv(os.path.join(OUT, 'Y_train.csv'))
Y_test.to_csv(os.path.join(OUT, 'Y_test.csv'))
fig, ax = plt.subplots(figsize=(10, 6))
pd.DataFrame({'Train': Y_train.mean(), 'Test': Y_test.mean()}).plot.barh(ax=ax)
ax.set_title('Train and test label prevalence')
save(fig, 'split_balance')

# %% 14. Check label imbalance
# Each label has its own positive and negative class.
positive = Y_train.sum()
negative = len(Y_train) - positive
balance = pd.DataFrame({'Positive': positive, 'Negative': negative})
balance['Imbalance_ratio'] = balance[['Positive', 'Negative']].max(axis=1) / balance[['Positive', 'Negative']].min(axis=1).replace(0, np.nan)
print(balance)
balance.to_csv(os.path.join(OUT, 'label_balance_before.csv'))
fig, ax = plt.subplots(figsize=(10, 7))
balance[['Positive', 'Negative']].plot.barh(ax=ax)
ax.set_title('Label balance before oversampling')
save(fig, 'balance_before')

# %% 15. Multi-label random oversampling (whole rows)
# Copy complete training samples, preserving all ten labels together.
# Aim for at least 40% minority prevalence per label, with a size limit.
# Exact 50/50 for every label may be impossible due to label dependencies.
X_balanced = X_train.copy().reset_index(drop=True)
Y_balanced = Y_train.copy().reset_index(drop=True)
rng = np.random.RandomState(42)
max_rows = 2 * len(Y_train)
while len(Y_balanced) < max_rows:
    prevalence = Y_balanced.mean()
    minority_rate = np.minimum(prevalence, 1 - prevalence)
    label = minority_rate.idxmin()
    if minority_rate[label] >= 0.40:
        break
    minority_value = int(prevalence[label] < 0.5)
    candidates = np.flatnonzero(Y_train[label].to_numpy() == minority_value)
    if len(candidates) == 0:
        break
    # Prefer rows that improve the balance of several labels at once.
    desired = (prevalence < 0.5).astype(int).to_numpy()
    weights = np.maximum(0, 0.40 - minority_rate.to_numpy())
    scores = ((Y_train.iloc[candidates].to_numpy() == desired) * weights).sum(axis=1)
    best = candidates[scores == scores.max()]
    chosen = rng.choice(best)
    X_balanced = pd.concat([X_balanced, X_train.iloc[[chosen]]], ignore_index=True)
    Y_balanced = pd.concat([Y_balanced, Y_train.iloc[[chosen]]], ignore_index=True)
X_balanced.to_csv(os.path.join(OUT, 'X_train_oversampled.csv'), index=False)
Y_balanced.to_csv(os.path.join(OUT, 'Y_train_oversampled.csv'), index=False)
after = pd.DataFrame({'Positive': Y_balanced.sum(), 'Negative': len(Y_balanced) - Y_balanced.sum()})
after['Imbalance_ratio'] = after[['Positive', 'Negative']].max(axis=1) / after[['Positive', 'Negative']].min(axis=1).replace(0, np.nan)
after.to_csv(os.path.join(OUT, 'label_balance_after.csv'))
fig, ax = plt.subplots(figsize=(10, 7))
after[['Positive', 'Negative']].plot.barh(ax=ax)
ax.set_title('Label balance after whole-row oversampling')
save(fig, 'balance_after')
fig, ax = plt.subplots(figsize=(10, 7))
pd.DataFrame({'Before': Y_train.mean()*100, 'After': Y_balanced.mean()*100}).plot.barh(ax=ax)
ax.axvline(50, color='black', linestyle='--')
ax.set(xlabel='Positive prevalence (%)', title='Before and after oversampling')
save(fig, 'balance_comparison')
print('Original training rows:', len(Y_train), 'Oversampled rows:', len(Y_balanced))
print(after)

# %% 16. Feature selection (training data only)
# SelectKBest expects one target at a time. Rank features for each label.
# These rankings are exploratory; repeat selection within each CV fold.
def mutual_information(features, target):
    discrete = [column not in numerical for column in X_train.columns]
    return mutual_info_classif(features, target, discrete_features=discrete,
                               random_state=42)

feature_scores = pd.DataFrame(index=X_train.columns)
for label in Y_train.columns:
    selector = SelectKBest(score_func=mutual_information, k=min(10, X_train.shape[1]))
    selector.fit(X_train, Y_train[label])
    feature_scores[label] = selector.scores_

feature_scores['mean_score'] = feature_scores.mean(axis=1)
feature_scores.to_csv(os.path.join(OUT, 'feature_selection_scores.csv'))
bars(feature_scores['mean_score'].nlargest(15),
     'Top features by mean mutual information', 'feature_selection', 'Mean MI')

# %% 17. Final checks
assert not X_train.isna().any().any()
assert not X_test.isna().any().any()
assert set(X_train.index).isdisjoint(X_test.index)
assert len(X_balanced) == len(Y_balanced)
assert X_train[numerical].min().min() >= -1e-9
assert X_test[numerical].max().max() <= 10 + 1e-9
print('Training:', X_train.shape, 'Testing:', X_test.shape)
print('Saved outputs:', OUT)
# For model cross-validation, repeat imputation, encoding, scaling and
# oversampling inside each training fold. Never oversample validation/test data.
# Compare original vs oversampled training using the same untouched test set.
