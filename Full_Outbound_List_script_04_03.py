### Author: Vinson Chang
### Date Created: 01/24/2025
### Date Updated: 04/03/2025
### Objective: Output Outbound Call List csv file for the sales team
### Content: This python script gets the data from "derived_datasets.calling_algorithm_inputs", did all the data preprocessing job, 
###          calculated the score, produced the recommend product, and output a csv for the sales team with specific columns.

import re
import pandas as pd 
import numpy as np
import redshift_connector
from sklearn.preprocessing import MinMaxScaler

def query_redshift(query, 
                   host="bi-dw.cxbumohsmgpg.us-east-2.redshift.amazonaws.com", 
                   port=5439, 
                   database="bidb", 
                   user="tableau_admin", 
                   password="TableauAdmin123!@#"):
    """
    Connects to a Redshift database, executes a query, and returns the results as a pandas DataFrame.

    Parameters:
        host (str): The Redshift host.
        port (int): The Redshift port.
        database (str): The Redshift database name.
        user (str): The username for Redshift.
        password (str): The password for Redshift.
        query (str): The SQL query to execute.

    Returns:
        pd.DataFrame: A DataFrame containing the query results.
    """
    try:
        # Connect to Redshift
        conn = redshift_connector.connect(
            host=host,
            port=port,
            database=database,
            user=user,
            password=password
        )
        print("Connected to Redshift")

        # Create a cursor object
        cursor = conn.cursor()

        # Execute the query
        cursor.execute(query)

        # Fetch the results
        data = cursor.fetchall()

        # Retrieve column names
        column_names = [desc[0] for desc in cursor.description]

        # Convert to a Pandas DataFrame
        df = pd.DataFrame(data, columns=column_names)

        # Close the cursor and connection
        cursor.close()
        conn.close()

        return df

    except Exception as e:
        print(f"Error: {e}")
        return None
    
df = query_redshift("SELECT * FROM derived_datasets.calling_algorithm_inputs;")

# Set up Filter Column
# At least one of the primary buyer flags must be 1
primary_buyer_columns = [
    'primary_buyer_policyrecall',
    'primary_buyer_policy',
    'primary_buyer_recall',
    'primary_buyer_readytimeengage',
    'primary_buyer_ready',
    'primary_buyer_time',
    'primary_buyer_engage',
    'primary_buyer_vetted',
    'primary_buyer_pss',
    'primary_buyer_action',
    'primary_buyer_vitals',
    'primary_buyer_ia'
]

secondary_buyer_columns = [
    'secondary_buyer_policyrecall',
    'secondary_buyer_policy', 
    'secondary_buyer_recall',
    'secondary_buyer_readytimeengage', 
    'secondary_buyer_ready',
    'secondary_buyer_time', 
    'secondary_buyer_engage',
    'secondary_buyer_vetted', 
    'secondary_buyer_pss',
    'secondary_buyer_action', 
    'secondary_buyer_vitals',
    'secondary_buyer_ia'
]

df['exclude'] = [1 if (i==1) or (j<=60) else 0 for i,j in zip(df['contact_open_opportunity'], df['days_since_last_demo_completed_con'])]
df['exclude_dup_account'] = [1 if "do not use" in name.lower() else 0 for name in df['account_name']]

# I used i and (xxx or xxx) to make sure when it iterate on a null value, it will return 0
df['eligible_to_call'] = [
    1 if i and ('cold untouched' in i.lower() or 'recycle' in i.lower()) else 0
    for i in df['lead_contact_status']
]

# Convert state_penetration to int
df['state_penetration'] = df['state_penetration'].str.replace('%', '').astype(float)/100

# Create whether an Account has a primary buyers
df['Contact is Primary Buyer'] = df[primary_buyer_columns].any(axis=1)
account_has_buyer = df.groupby('account_id')['Contact is Primary Buyer'].sum() >=1
df['Account Has Primary Buyer'] = df['account_id'].map(account_has_buyer)

# Create whether an Account has a secondary buyers
df['Contact is Secondary Buyer'] = df[secondary_buyer_columns].any(axis=1)
account_has_secondary_buyer = df.groupby('account_id')['Contact is Secondary Buyer'].sum() >=1
df['Account Has Secondary Buyer'] = df['account_id'].map(account_has_secondary_buyer)

df['exclude_nonadmin'] = [ 1 if buyer == 0 and (policy==1 or standards==1) and master==0 and sync == True else 0
                for buyer, policy, standards, master, sync in 
                zip( df['Contact is Primary Buyer'], df['owns_policy'], df['owns_standards'], df['is_primary_master_admin'], df['created_by_admin_sync'])]

# Assign Weight

# Define the function for logarithmic scaling and assign weights for ftes
def log_scale_weight(employees, e_min, e_max, w_min=1, w_max=30):
    # Avoid log(0) by ensuring employees > 0
    employees = max(employees, 1)
    e_min = max(e_min, 1)  # Ensure e_min is also greater than 0
    return w_min + (np.log(employees) - np.log(e_min)) / (np.log(e_max) - np.log(e_min)) * (w_max - w_min)

e_min = df['account_ftes'].min()  # Minimum number of employees
e_max = df['account_ftes'].max()  # Maximum number of employees

df['account_ftes_weight'] = df['account_ftes'].apply(lambda x: log_scale_weight(x, e_min, e_max))

owns_standards_weight = 15
accred_affiliated_weight = 15
previous_opportunity_ttm_weight = 30
# current_open_opportunity_weight = 10 # Undecided yet
previous_opportunity_ttm_weight = 30 # Need to reconsider

# Only Prospect account and owns Standards =1 earns the weight. 
df['owns_standards_weight'] = [
    owns_standards_weight if (i == 1) and (j=='Prospect')  else 0 
    for i,j in zip(df['owns_standards'],df['account_type'])
    ]

df['accred_affiliated_weight'] = [
    accred_affiliated_weight if (i == 1) else 0 
    for i in df['accred_affiliated']
    ]

df['previous_opportunity_ttm_weight'] = [
    previous_opportunity_ttm_weight if (i == 1) else 0 
    for i in df['previous_opportunity_ttm']
    ]

# df['current_open_opportunity_weight'] = [
#     current_open_opportunity_weight if (i == 1) else 0 
#     for i in df['current_open_opportunity']
#     ]

df['state_penetration_weight'] = [
    0 if i<=0.2 else 5 if i<=0.4 else 10
    for i in df['state_penetration']
    ]

df['num_products_owned_weight'] = [
    (100/7)*i if (i <=7) and (j=='Customer') else 0 
    for i,j in zip(df['num_products_owned'],df['account_type'])
    ]

df['days_since_last_call_weight'] = [
    10 if (i <=60) else 50 if i<=180 else 90 if i<=363 else 150 
    for i in df['days_since_last_call']
    ]

df['days_since_last_cc_call_weight'] = [
    5 if i <=60 else 25 if i<=180 else 45 if i<=363 else 75
    for i in df['days_since_last_cc_call']
    ]

df['ttm_calls_weight'] = [
    -100 if (i > 24) else 0
    for i in df['ttm_calls']
    ]

df['ttm_cc_calls_weight'] = [
    50 if (i == 1) else 0 if i >=2 else 100
    for i in df['ttm_cc_calls']
    ]

df['closed_lost_past_6_18_months_weight'] = [
    45 if i==1 else 0
    for i in df['closed_lost_past_6_18_months']
    ]

df['marketing_engagement_past_6_months_weight'] = [
    15 if i>=1 and i<=3 else 30 if i>=4 and i<=6 else 45 if i >=7 else 0
    for i in df['marketing_engagement_past_6_months']
    ]

df['demo_no_show_past_3_months_weight'] = [
    45 if i==1 else 0
    for i in df['demo_no_show_past_3_months']
    ]

df['demo_completed_past_6_18_months_weight'] = [
    30 if i==1 else 0
    for i in df['demo_completed_past_6_18_months']
    ]



# Calculate Account Score
df['account_priority_score'] = (
    df['owns_standards_weight'] 
            + df['accred_affiliated_weight'] 
            # + df['current_open_opportunity_weight'] 
            + df['account_ftes_weight']
            + df['owns_standards_weight']
            + df['days_since_last_call_weight'] 
            + df['days_since_last_cc_call_weight'] 
            + df['ttm_calls_weight'] 
            + df['ttm_cc_calls_weight'] 
            + df['closed_lost_past_6_18_months_weight']
            + df['marketing_engagement_past_6_months_weight']
            + df['demo_no_show_past_3_months_weight']
            + df['demo_completed_past_6_18_months_weight']
)
df['account_priority_score'] = df['account_priority_score'].round(1)

# Assign contact wegiht
df['contact_closed_lost_past_6_18_months_weight'] = [ 45 if i ==1 else 0 for i in df['contact_closed_lost_past_6_18_months']]
df['contact_marketing_engagement_past_6_months_weight'] = [ 30*i for i in df['contact_marketing_engagement_past_6_months']]
df['contact_demo_no_show_past_3_months_weight'] = [ 45 if i ==1 else 0 for i in df['contact_demo_no_show_past_3_months']]

df['contact_demo_completed_past_6_18_months_weight'] = [ 30 if i ==1 else 0 for i in df['contact_demo_completed_past_6_18_months']]
df['ttm_cc_calls_contact_weight'] = [ 15 if i >=1 else 0 for i in df['ttm_cc_calls_contact']]
df['contact_ttm_calls_with_sequence_weight'] = [ 5 if i >=1 else 0 for i in df['contact_ttm_calls_with_sequence']]

df['contact_is_primary_buyer_weight'] = [100 if i ==1 else 0 for i in df['Contact is Primary Buyer']]
df['contact_is_secondary_buyer_weight'] = [50 if i ==1 else 0 for i in df['Contact is Secondary Buyer']]
df['contact_is_primary_master_admin_weight'] = [10 if i ==1 else 0 for i in df['is_primary_master_admin']]


# Calculate Contact Score
df['contact_priority_score'] = (
    df['contact_closed_lost_past_6_18_months_weight']
        + df['contact_marketing_engagement_past_6_months_weight']
        + df['contact_demo_no_show_past_3_months_weight']
        + df['contact_demo_completed_past_6_18_months_weight']
        + df['ttm_cc_calls_contact_weight'] 
        + df['contact_ttm_calls_with_sequence_weight']
        + df['contact_is_primary_buyer_weight']
        + df['contact_is_secondary_buyer_weight']
        + df['contact_is_primary_master_admin_weight']
)

df['contact_priority_score'] = df['contact_priority_score'].round(1)

# Normalize Account Scores
scaler = MinMaxScaler()
df['account_score_normalized'] = scaler.fit_transform(df[['account_priority_score']])
df['account_priority_score_bucket'] = pd.cut(df['account_score_normalized'], bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0], labels=['0-0.2', '0.2-0.4', '0.4-0.6', '0.6-0.8', '0.8-1'], include_lowest=True)

# Normalize Contact Scores
scaler = MinMaxScaler()
df['contact_score_normalized'] = scaler.fit_transform(df[['contact_priority_score']])
df['contact_priority_score_bucket'] = pd.cut(df['contact_score_normalized'], bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0], labels=['0-0.2', '0.2-0.4', '0.4-0.6', '0.6-0.8', '0.8-1'],include_lowest=True)


# Recommend Product
def recommend_product_row(row):
    # Check the condition for returning full rankings
    if row['Account Has Primary Buyer'] == 0 and row['Contact is Primary Buyer'] == 0:
        # Return the full ranking based on account_type and account_ftes
        return recommend_product_non_buyer(row['account_type'], row['account_ftes'])
    else:
    # Pass individual row values to the function
        return recommend_product(
            account_type=row['account_type'],
            account_ftes=row['account_ftes'],
            owns=row[['owns_policy', 'owns_fto', 'owns_time', 'owns_engage', 
                    'owns_ia', 'owns_action', 'owns_vitals', 'owns_vetted']].to_dict(),
            primary_buyers=row[['primary_buyer_policy', 'primary_buyer_ready', 'primary_buyer_time',
                                'primary_buyer_engage', 'primary_buyer_ia', 'primary_buyer_action',
                                'primary_buyer_vitals', 'primary_buyer_vetted']].to_dict()
        )

def recommend_product(account_type, account_ftes, owns, primary_buyers):
    # Define the corrected ranking table based on the numerical ranks in the graph
    product_ranking = {
        "Prospect": {
            "<40": ["PowerPolicy", "PowerFTO", "PowerTime", "PowerEngage", "PowerIA", "PowerAction", "Vetted", "PowerVitals"],
            "41-200": ["PowerPolicy", "PowerTime", "PowerFTO", "PowerEngage", "PowerIA", "PowerAction", "Vetted", "PowerVitals"],
            ">200": ["PowerPolicy", "PowerTime", "Vetted", "PowerFTO", "PowerEngage", "PowerIA", "PowerAction", "PowerVitals"]
        },
        "Customer": {
            "<40": ["PowerPolicy", "PowerTime", "PowerIA", "PowerAction", "PowerFTO", "PowerEngage",  "Vetted", "PowerVitals"],
            "41-200": ["PowerPolicy", "PowerIA", "PowerAction", "PowerTime", "PowerFTO",  "Vetted", "PowerEngage", "PowerVitals"],
            ">200": ["PowerIA", "PowerAction", "PowerFTO", "PowerPolicy", "Vetted", "PowerEngage", "PowerTime", "PowerVitals" ]
        }
    }

    # Define product-to-column mappings for owns and primary buyers
    product_columns = {
        "PowerPolicy": ("owns_policy", "primary_buyer_policy"),
        "PowerFTO": ("owns_fto", "primary_buyer_ready"),
        "PowerTime": ("owns_time", "primary_buyer_time"),
        "PowerEngage": ("owns_engage", "primary_buyer_engage"),
        "PowerIA": ("owns_ia", "primary_buyer_ia"),
        "PowerAction": ("owns_action", "primary_buyer_action"),
        "PowerVitals": ("owns_vitals", "primary_buyer_vitals"),
        "Vetted": ("owns_vetted", "primary_buyer_vetted")
    }

    # Determine the FTE bucket
    if account_ftes < 40:
        fte_bucket = "<40"
    elif 41 <= account_ftes <= 200:
        fte_bucket = "41-200"
    else:
        fte_bucket = ">200"

    # Get the product rankings for the given account type and FTE bucket
    rankings = product_ranking[account_type][fte_bucket]

    # Initialize a list to store recommended products
    recommended_products = []

    # Iterate through the rankings to find the first recommended product
    for product in rankings:
        owns_column, buyer_column = product_columns[product]
        if int(float(owns[owns_column])) == 0 and int(float(primary_buyers[buyer_column])) == 1:
            recommended_products.append(product)

    # Return the list of recommended products
    return recommended_products

def recommend_product_non_buyer(account_type, account_ftes):
    # Define the corrected ranking table based on the numerical ranks in the graph
    product_ranking = {
        "Prospect": {
            "<40": ["PowerPolicy", "PowerFTO", "PowerTime", "PowerEngage", "PowerIA", "PowerAction", "Vetted", "PowerVitals"],
            "41-200": ["PowerPolicy", "PowerTime", "PowerFTO", "PowerEngage", "PowerIA", "PowerAction", "Vetted", "PowerVitals"],
            ">200": ["PowerPolicy", "PowerTime", "Vetted", "PowerFTO", "PowerEngage", "PowerIA", "PowerAction", "PowerVitals"]
        },
        "Customer": {
            "<40": ["PowerPolicy", "PowerTime", "PowerIA", "PowerAction", "PowerFTO", "PowerEngage",  "Vetted", "PowerVitals"],
            "41-200": ["PowerPolicy", "PowerIA", "PowerAction", "PowerTime", "PowerFTO",  "Vetted", "PowerEngage", "PowerVitals"],
            ">200": ["PowerIA", "PowerAction", "PowerFTO", "PowerPolicy", "Vetted", "PowerEngage", "PowerTime", "PowerVitals" ]
        }
    }
    
    # Determine the FTE bucket
    if account_ftes < 40:
        fte_bucket = "<40"
    elif 41 <= account_ftes <= 200:
        fte_bucket = "41-200"
    else:
        fte_bucket = ">200"

    # Get the product rankings for the given account type and FTE bucket
    rankings = product_ranking[account_type][fte_bucket]

    # Return the list of recommended products
    return rankings

df['recommend_products_list'] = df.apply(recommend_product_row, axis =1)
df['First Recommend Product'] = [ i[0] if len(i)>=1 else None for i in df['recommend_products_list']]
df['Second Recommend Product'] = [ i[1] if len(i)>=2 else None for i in df['recommend_products_list']]

# Use matt's title to recommend product
## Step1 Clean job title
def clean_title(title_str):
    # Lowercase
    title_str = title_str.lower().strip()
    # Remove extraneous punctuation (except maybe / if needed)
    title_str = re.sub(r'[^a-z0-9\s]+', '', title_str)
    return title_str

df['contact_title'] = df['contact_title'].apply(clean_title)
df_non_empty = df[(df['contact_title'].str.strip() != '') & (df['contact_title'].str.strip() != 'na') & (df['contact_title'].str.strip() != '-') ]

## Step2 Abbreviation Match + Fuzzy Matching
# Function to manually assign standard titles while avoiding false positives
def map_product(title):
    matched_products = []  # List to store all matching products
    for product, patterns in product_mapping.items():
        for pattern in patterns:
            if re.search(pattern, title, re.IGNORECASE):
                matched_products.append(product)
                break  # Avoid duplicate matches within the same product
    return matched_products if matched_products else np.nan

    return None  # Return None if no match is found

# First due with abbreviation 
# Define a dictionary where each standard title has multiple possible abbreviations
product_mapping = {
    'PowerEngage': [r'community outreach', r'community affair', r'community engage', 
                     r'pio\b(?!.*champion)', r'(communications|comm)\s+(man|dir|cen|manager)', r'911'],
    'PowerLine': [r'well', r'support', r'resil'],
    'PowerTime': [r'(administrative|admin)\s+(com|capt|lieu|lt|serg|sgt)', r'pay'],
    'PowerReady': [r'train', r'academy'],
    'PowerPolicy': [r'policy', r'accred', r'administrative commander'],
    'PowerStandards': [r'policy', r'accred'],
    'PowerAction': [r'standard', r'field', r'internal'],
    'PowerIA': [r'internal', r'standard'],
    'PowerVitals': [r'standard',r'internal', r'wellness'],
    'Vetted': [r'recruit', r'background',r'(administrative|admin)\s+(lieu|lt|serg|sgt)', r'train', r'academy']
}
# Apply only to acccount neither primary nor Secondary buyer.                                 
mask_ = (df['Account Has Primary Buyer'] == 0) & (df['Account Has Secondary Buyer'] == 0)                
df_non_empty.loc[mask_, 'Title Recommend List'] = df_non_empty.loc[mask_, 'contact_title'].apply(map_product)

df = df.merge(df_non_empty[['contact_id', 'Title Recommend List']], how = 'left', on='contact_id')

# Only apply matt's logic and standard title logic on account is nethier a primary buyer nor secondary buyer
mask_1 = (df['Account Has Primary Buyer'] == 0) & (df['Account Has Secondary Buyer'] == 0) & (df['Title Recommend List'].notnull())
mask_2 = df[df['Title Recommend List'].notnull()]['Title Recommend List'].apply(lambda x: len(x)>1)
df.loc[mask_1 , 'First Recommend Product'] = [ i[0] if len(i)>=1 else None for i in df[mask_1]['Title Recommend List']]
df.loc[mask_1 & mask_2 , 'Second Recommend Product'] = [ i[1] if len(i)>=2 else None for i in df[mask_1 & mask_2]['Title Recommend List']]

# # Keep only data with exclude=0
# mask = (df['exclude'] == 0) & (df['exclude_nonadmin'] == 0)

# # Apply the mask: keep the rows that satisfy the condition, set others to NaN, except contact_id
# df.loc[~mask, df.columns.difference(['contact_id'])] = None

# # Set those null data with account has buyer and at least one buyer to False (to match salesforce format and use the diff script correctly)
# df.loc[~mask, 'Account Has Primary Buyer'] = False
# df.loc[~mask, 'Contact is Primary Buyer'] = False
# df.loc[~mask, 'Account Has Secondary Buyer'] = False
# df.loc[~mask, 'Contact is Secondary Buyer'] = False

# df_outbound = df[['contact_id', 'account_score_normalized', 'account_priority_score_bucket', 'contact_score_normalized',  'contact_priority_score_bucket', 'First Recommend Product', 'Second Recommend Product', 
#                            'recommend_products_list', 'Account Has Primary Buyer', 'Contact is Primary Buyer', 'Account Has Secondary Buyer', 'Contact is Secondary Buyer']]

# # Fix the format

# # 1) Replace "Null" (None) with blanks
# df_outbound['First Recommend Product'] = df_outbound['First Recommend Product'].fillna('')
# df_outbound['Second Recommend Product'] = df_outbound['Second Recommend Product'].fillna('')

# # 2) Remove brackets in products list
# df_outbound['recommend_products_list'] = df_outbound['recommend_products_list'].apply(
#     lambda x: ', '.join(x) if isinstance(x, list) else x
# )

# # 3) Format score to 4 decimal places
# df_outbound['account_score_normalized'] = df_outbound['account_score_normalized'].round(3)
# df_outbound['contact_score_normalized'] = df_outbound['contact_score_normalized'].round(3)

# # 4) convert False to 0, True to 1
# # df_outbound['Contact is Primary Buyer'] = [1 if i==True else 0 for i in df_outbound['Contact is Primary Buyer']]

# #5) Create priority_contact, 1 if >0
# df_outbound['priority_contact'] = [1 if i >0 else 0 for i in df_outbound['contact_score_normalized']]

# # Rename the columns
# column_renames = {
#     'account_score_normalized': 'call_priority_score',
#     'account_priority_score_bucket': 'call_priority_score_bucket',
#     'contact_score_normalized': 'contact_priority_score',
#     'First Recommend Product': 'recommend_product_1',
#     'Second Recommend Product': 'recommend_product_2',
#     'recommend_products_list': 'recommend_product_list',
#     'Account Has Primary Buyer': 'account_has_primary_buyer',
#     'Contact is Primary Buyer': 'contact_is_primary_buyer',
#     'Account Has Secondary Buyer': 'account_has_secondary_buyer',
#     'Contact is Secondary Buyer': 'contact_is_secondary_buyer'

# }

df_output = df[["account_id", "account_name", "contact_title", "industry", "account_type", "contact_id",
            "email", "parent_id", "state", "account_owner", "created_by_admin_sync", "unique_contact", 
            "is_primary_master_admin", "lead_contact_status", "exclude_nonadmin", "exclude", "exclude_dup_account", 
            "eligible_to_call", "Contact is Primary Buyer", "Account Has Primary Buyer", "Contact is Secondary Buyer", 
            "Account Has Secondary Buyer", "primary_buyer_policyrecall", "primary_buyer_policy", 
            "primary_buyer_recall", "primary_buyer_readytimeengage", "primary_buyer_ready", "primary_buyer_time", 
            "primary_buyer_engage", "primary_buyer_vetted", "primary_buyer_pss", "primary_buyer_action", "primary_buyer_vitals", 
            "primary_buyer_ia", "secondary_buyer_policyrecall", "secondary_buyer_policy", "secondary_buyer_recall", 
            "secondary_buyer_readytimeengage", "secondary_buyer_ready", "secondary_buyer_time", "secondary_buyer_engage", 
            "secondary_buyer_vetted", "secondary_buyer_pss", "secondary_buyer_action", "secondary_buyer_vitals", "secondary_buyer_ia",
            "account_ftes", "state_penetration", "owns_standards", "owns_attract", "owns_benefits", "owns_eforms", "owns_governmentjobs", 
            "owns_hr", "owns_insight", "owns_learn", "owns_onboard", "owns_perform", "owns_engage", "owns_fto", "owns_line", 
            "owns_policy", "owns_professionalstandards", "owns_recall", "owns_time", "owns_payroll", "owns_schedule", 
            "owns_timeandattendance", "owns_vetted", "owns_action", "owns_vitals", "owns_ia", "accred_affiliated", 
            "previous_opportunity_ttm", "current_open_opportunity", "contact_open_opportunity", "days_since_last_demo_completed_con", 
            "num_products_owned", "days_since_last_call", "days_since_last_cc_call", "ttm_calls", "ttm_cc_calls", 
            "days_since_last_call_contact", "days_since_last_cc_call_contact", "ttm_calls_contact", "ttm_cc_calls_contact", 
            "closed_lost_past_6_18_months", "marketing_engagement_past_6_months", "demo_no_show_past_3_months", 
            "demo_completed_past_6_18_months", "contact_closed_lost_past_6_18_months", "contact_marketing_engagement_past_6_months",
            "contact_demo_no_show_past_3_months", "contact_demo_completed_past_6_18_months", "contact_ttm_calls_with_sequence", 
            "refresh_ts", "account_ftes_weight", "owns_standards_weight", "accred_affiliated_weight", "previous_opportunity_ttm_weight", 
            "state_penetration_weight", "num_products_owned_weight", "days_since_last_call_weight", "days_since_last_cc_call_weight", 
            "ttm_calls_weight", "ttm_cc_calls_weight", "closed_lost_past_6_18_months_weight", "marketing_engagement_past_6_months_weight", 
            "demo_no_show_past_3_months_weight",
            "demo_completed_past_6_18_months_weight", "account_priority_score", "contact_closed_lost_past_6_18_months_weight", 
            "contact_marketing_engagement_past_6_months_weight", "contact_demo_no_show_past_3_months_weight", 
            "contact_demo_completed_past_6_18_months_weight", "ttm_cc_calls_contact_weight", "contact_ttm_calls_with_sequence_weight", 
            "contact_is_primary_buyer_weight", "contact_is_secondary_buyer_weight", "contact_is_primary_master_admin_weight", 
            "contact_priority_score", "account_score_normalized", "account_priority_score_bucket", "contact_score_normalized", 
            "contact_priority_score_bucket", "Title Recommend List", "recommend_products_list", 
            "First Recommend Product", "Second Recommend Product"]]

print(df_output.shape)
df_output.to_excel("Full_Outbound_List.xlsx", index=False)

print("Outbound_List_For_Sales has been created successfully")