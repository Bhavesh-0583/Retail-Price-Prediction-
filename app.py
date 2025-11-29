import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

# --- Configuration ---
st.set_page_config(
    page_title="Retail Price Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Global Variable for Data File ID ---
# This ID allows the app to access the uploaded file in the Canvas environment
uploaded_csv_id = "retail_product_dataset.csv" 

# --- Data Loading and Mock Model Training (Cached Resource) ---

@st.cache_resource
def load_and_train_model(file_path):
    """
    Loads the dataset, handles missing values/encoding/imputation, and trains a Linear Regression model.
    The model and preprocessing objects are cached for optimal performance.
    """
    try:
        # Load the uploaded CSV data
        df = pd.read_csv(file_path)
    except Exception as e:
        st.error(f"Error loading data: {e}. Please ensure 'retail_product_dataset.csv' is correctly formatted.")
        return None, None, None, None

    # Clean column names (remove leading/trailing spaces)
    df.columns = df.columns.str.strip()

    # Define features and target
    numerical_features = ['Rating', 'Discount']
    categorical_features = ['Category', 'Stock']
    
    # Drop rows where the target ('Price') is missing for training
    df_clean = df.dropna(subset=['Price']).copy()
    
    X = df_clean.drop('Price', axis=1)
    y = df_clean['Price']

    # --- Step 1: Handle Missing Values for Training ---
    # Impute numerical features with the mean of the training data
    for col in numerical_features:
        mean_val = X[col].mean()
        X[col] = X[col].fillna(mean_val)
    
    # Impute categorical features with 'Missing'
    for col in categorical_features:
        X[col] = X[col].fillna('Missing')

    # Step 2: Split data (for good practice and ensuring the preprocessor is trained robustly)
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    # Step 3: Create the ColumnTransformer (Pre-processor)
    # Apply OneHotEncoder to categorical features. Numerical features are passed through.
    ct = ColumnTransformer([
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ], remainder='passthrough')
    
    # Fit the transformer on the training features (X_train)
    X_train_processed = ct.fit_transform(X_train)
    
    # Determine the final feature names after transformation
    feature_names = ct.named_transformers_['onehot'].get_feature_names_out(categorical_features).tolist()
    feature_names.extend(numerical_features)
    
    # Step 4: Train the Linear Regression model
    model = LinearRegression()
    model.fit(X_train_processed, y_train)

    # Return the trained artifacts needed for prediction
    return model, ct, feature_names, y # Returning y here is just for UI metrics

# --- Load Model and Artifacts ---
model, preprocessor, feature_names, y_train_data = load_and_train_model(uploaded_csv_id)


# --- Prediction Function ---

def predict_price(model, preprocessor, input_data):
    """
    Transforms user input into the model's feature vector and makes a prediction.
    """
    
    # 1. Create a DataFrame from the input
    input_df = pd.DataFrame([input_data])
    
    # 2. Select only the features the model expects, and handle potential NAs for robustness
    input_features = input_df[['Category', 'Stock', 'Rating', 'Discount']].copy()
    
    # Explicitly handle potential NaNs in categorical columns (though the UI prevents this)
    input_features['Category'] = input_features['Category'].fillna('Missing')
    input_features['Stock'] = input_features['Stock'].fillna('Missing')
        
    # 3. Apply the fitted ColumnTransformer
    try:
        # Transform the input features using the fitted preprocessor
        transformed_input = preprocessor.transform(input_features)
        
        # 4. Make prediction
        prediction = model.predict(transformed_input)
        
        # Ensure prediction is non-negative
        return max(0, prediction[0])
    except Exception as e:
        st.error(f"Prediction error during transformation: {e}")
        return None


# --- Streamlit UI ---

st.title("🛍️ Retail Product Price Prediction")
st.markdown("A simple model to predict product price based on key features.")

if model is None:
    st.warning("Model training failed. Please check the `retail_product_dataset.csv` file and its columns.")
else:
    # --- Prepare UI Options ---
    try:
        # Load data to dynamically populate select box options
        all_data = pd.read_csv(uploaded_csv_id)
        all_data.columns = all_data.columns.str.strip()
        
        # Filter out NaN/null values before showing unique options to the user
        category_options = all_data['Category'].dropna().unique().tolist()
        stock_options = all_data['Stock'].dropna().unique().tolist()
        
    except Exception as e:
        st.error(f"Could not load UI options from CSV: {e}. Using default options.")
        category_options = ["Electronics", "Apparel", "Home Goods", "Office"]
        stock_options = ["In Stock", "Out of Stock"]


    col1, col2 = st.columns([1, 2])

    with col1:
        st.header("Product Features")
        st.markdown("Adjust the features below to get a price prediction.")
        
        # Input 1: Category
        selected_category = st.selectbox(
            "Category",
            options=category_options,
            index=0
        )

        # Input 2: Rating
        selected_rating = st.slider(
            "Rating (0.0 to 5.0)",
            min_value=0.0,
            max_value=5.0,
            value=4.0,
            step=0.1
        )

        # Input 3: Stock Status
        try:
            default_stock_index = stock_options.index('In Stock') if 'In Stock' in stock_options else 0
        except ValueError:
             default_stock_index = 0 # Fallback
             
        selected_stock = st.radio(
            "Stock Status",
            options=stock_options,
            index=default_stock_index
        )
        
        # Input 4: Discount
        selected_discount = st.number_input(
            "Discount Percentage",
            min_value=0,
            max_value=100,
            value=10
        )
        
        # Compile input data dictionary
        user_input = {
            'Category': selected_category,
            'Rating': selected_rating,
            'Stock': selected_stock,
            'Discount': float(selected_discount)
        }
        
        # Get prediction result
        prediction = predict_price(model, preprocessor, user_input)
        
        if st.button("Predict Price", type="primary"):
            if prediction is not None:
                st.balloons()
            
        # Display prediction metric
        if prediction is not None:
            with col2: # Display prediction in the right column after button click or interaction
                st.subheader("Predicted Retail Price")
                st.metric(
                    label="Estimated Price (USD)",
                    value=f"${prediction:,.2f}"
                )
                st.markdown("""
                <div style='background-color: #e0f7fa; padding: 15px; border-radius: 10px; margin-top: 20px;'>
                    <p style='font-weight: bold; color: #00796b;'>
                    💡 Note on the Model:
                    </p>
                    <p style='font-size: small;'>
                    This prediction is based on a simple Linear Regression model trained on the provided dataset. 
                    Linear Regression provides a foundational model for understanding feature importance.
                    </p>
                </div>
                """, unsafe_allow_html=True)

    with col2:
        st.header("Model Overview")
        st.markdown(f"The model was trained on **{len(y_train_data)}** non-missing data points.")
        st.markdown("The features used are: `Category`, `Rating`, `Stock`, and `Discount`.")
        
        st.subheader("Feature Weights (Coefficients)")
        
        # Display coefficients to give transparency to the model
        coef_df = pd.DataFrame({
            'Feature': feature_names,
            'Coefficient': model.coef_
        }).sort_values(by='Coefficient', ascending=False)
        
        st.dataframe(coef_df, use_container_width=True, hide_index=True)
        
        st.info(f"""
        **Intercept (Base Price):** ${model.intercept_:.2f}
        
        A positive coefficient (e.g., for `Rating` or certain categories) indicates that the feature increases the price, 
        while a negative coefficient (e.g., for `Discount`) decreases it.
        """)

# --- Footer ---
st.sidebar.markdown("---")
st.sidebar.info("Application deployed via Streamlit. The model training step is performed internally and cached upon the first run.")