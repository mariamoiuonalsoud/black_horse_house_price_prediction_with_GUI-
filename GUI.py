from tkinter import *
import joblib
import numpy as np
import pandas as pd
from tkinter import *
from tkinter import messagebox
from PIL import Image, ImageTk
import os

MODEL_FILE = 'house_price_model.pkl'
FEATURES_FILE = 'model_features.pkl'

try:
    # Load the trained Linear Regression model
    reg = joblib.load(MODEL_FILE)
    # Load the list of features (column names) the model was trained on
    model_features = joblib.load(FEATURES_FILE)
    print(f"Model and features loaded successfully from {MODEL_FILE} and {FEATURES_FILE}.")
except FileNotFoundError:
    # Handle the error if the model hasn't been saved yet
    messagebox.showerror(
        "Model Error",
        f"Model files not found! Please run your model training script to create '{MODEL_FILE}' and '{FEATURES_FILE}' before launching the GUI."
    )
    reg = None
    model_features = None
except Exception as e:
    messagebox.showerror("Loading Error", f"An unexpected error occurred while loading the model: {e}")
    reg = None
    model_features = None


root = Tk()
root.title("House Price Predictor")

root.geometry("450x500") 
root.minsize(200,200)
root.maxsize(800,800)

root.iconbitmap("C:\\Users\\maryam\\OneDrive - MTI (Faculty Of Computers & Artificial Intelligent)\\Desktop\\black horse course\\Tasks\\black_horse_house_price_prediction_with_GUI-\\House Logo.ico")
img = Image.open("C:\\Users\\maryam\\OneDrive - MTI (Faculty Of Computers & Artificial Intelligent)\\Desktop\\black horse course\\Tasks\\black_horse_house_price_prediction_with_GUI-\\BG.png")
resizesdIMG = img.resize((450, 500))


photo = ImageTk.PhotoImage(resizesdIMG)

img_label = Label(root, image=photo)

img_label.place(x=0, y=0, relwidth=1, relheight=1)




label1 = Label(
    root, 
    text= "🏡 Welcome to House Price Predictor", 
    font=("Times", 16, "bold"),
    foreground="#976c4d",
    bg="#ffeedf"

)

label1.place(relx=0.5, rely=0.11, anchor=CENTER) 


label2 = Label(
    root, 
    text= "Estimate the Market Value Based on Key Features.", 
    font=("Times", 11),
    foreground="#976c4d",
    bg="#ffeedf"
    
)
label2.place(relx=0.5, rely=0.16, anchor=CENTER) 


#housing median age label
housing_label = Label(
    root, 
    text= "Housing Median Age", 
    font=("Times", 12),
    foreground="#7c5030",
    bg="#ffeedf"

)

housing_label.place(relx=0.23, rely=0.22, anchor=CENTER) 
#housing median age entry
housing_entry = Entry(
    root, 
    width=60, 
    font=("Times", 9), 
    borderwidth=2,
    bg="#976c4d",
    foreground="#ffeedf"
)
housing_entry.place(relx=0.5, rely=0.27, anchor=CENTER) 




#total rooms label
rooms_label = Label(
    root,
    text="Total Rooms",
    font=("Times",12),
    foreground="#7c5030",
    bg="#ffeedf"
)
rooms_label.place(relx=0.17, rely=0.32, anchor=CENTER)
#total rooms entry
rooms_entry = Entry(
    root, 
    width=26, 
    font=("Times", 9), 
    borderwidth=2,
    bg="#976c4d",
    foreground="#ffeedf"
)
rooms_entry.place(relx=0.27, rely=0.37, anchor=CENTER) 




#total bedrooms label
bedrooms_label = Label(
    root,
    text="Total Bedrooms",
    font=("Times",12),
    foreground="#7c5030",
    bg="#ffeedf"
)
bedrooms_label.place(relx=0.62, rely=0.32, anchor=CENTER)
#total bedrooms entry
bedrooms_entry = Entry(
    root, 
    width=28, 
    font=("Times", 9), 
    borderwidth=2,
    bg="#976c4d",
    foreground="#ffeedf"
)
bedrooms_entry.place(relx=0.71, rely=0.37, anchor=CENTER) 


#population label
population_label = Label(
    root,
    text="Population",
    font=("Times",12),
    foreground="#7c5030",
    bg="#ffeedf"
)
population_label.place(relx=0.16, rely=0.42, anchor=CENTER)
#population entry
population_entry = Entry(
    root, 
    width=26, 
    font=("Times", 9), 
    borderwidth=2,
    bg="#976c4d",
    foreground="#ffeedf"
)
population_entry.place(relx=0.27, rely=0.47, anchor=CENTER) 


#households label
households_label = Label(
    root,
    text="Households",
    font=("Times",12),
    foreground="#7c5030",
    bg="#ffeedf"
)
households_label.place(relx=0.59, rely=0.42, anchor=CENTER)
#households entry
households_entry = Entry(
    root, 
    width=28, 
    font=("Times", 9), 
    borderwidth=2,
    bg="#976c4d",
    foreground="#ffeedf"
)
households_entry.place(relx=0.71, rely=0.47, anchor=CENTER) 


#median label
median_label = Label(
    root, 
    text= "Median Income (in $10,000s)", 
    font=("Times", 12),
    foreground="#7c5030",
    bg="#ffeedf"

)

median_label.place(relx=0.29, rely=0.52, anchor=CENTER) 
#median entry
median_entry = Entry(
    root, 
    width=60, 
    font=("Times", 9), 
    borderwidth=2,
    bg="#976c4d",
    foreground="#ffeedf"
)
median_entry.place(relx=0.5, rely=0.57, anchor=CENTER) 

#ocean label
ocean_label = Label(
    root, 
    text= "Ocean Proximity", 
    font=("Times", 12),
    foreground="#7c5030",
    bg="#ffeedf"

)

ocean_label.place(relx=0.2, rely=0.62, anchor=CENTER) 
ocean2_label = Label(
    root, 
    text= "(e.g., INLAND, <1H OCEAN, NEAR BAY, NEAR OCEAN, ISLAND)", 
    font=("Times", 9),
    foreground="#7c5030",
    bg="#ffeedf"

)

ocean2_label.place(relx=0.5, rely=0.66, anchor=CENTER) 
#ocean entry
ocean_entry = Entry(
    root, 
    width=60, 
    font=("Times", 9), 
    borderwidth=2,
    bg="#976c4d",
    foreground="#ffeedf"
)
ocean_entry.place(relx=0.5, rely=0.71, anchor=CENTER) 



#predict label
predict_label = Label(
    root, 
    text= "", 
    font=("Times", 11, "bold"),
    foreground="#5D2904",
    bg="#ffeedf"

)

predict_label.place(relx=0.5, rely=0.78, anchor=CENTER) 

def predict_pricing():
    """
    Retrieves user input, transforms it to match the model's training data 
    pipeline (log transformations, feature engineering, one-hot encoding), 
    and displays the predicted house price.
    """
    if not reg:
        messagebox.showerror("Error", "Prediction model is not initialized.")
        return
    
    # --- DEFAULT VALUES FOR LONGITUDE AND LATITUDE ---
    # Since these fields are removed from the UI, we use the average 
    # values from the California housing dataset as a neutral default.
    longitude = -119.56
    latitude = 35.63

    try:
        # Get and convert all user inputs (7 fields now)
        housing_age = float(housing_entry.get())
        rooms = float(rooms_entry.get())
        bedrooms = float(bedrooms_entry.get())
        population = float(population_entry.get())
        households = float(households_entry.get())
        median_income = float(median_entry.get())
        # Clean and standardize ocean proximity input for matching
        ocean_proximity = ocean_entry.get().strip().upper() 

    except ValueError:
        messagebox.showerror("Input Error", "Please ensure all fields are filled with valid numerical values (except Ocean Proximity).")
        return
    
    # 1. Create a raw Pandas DataFrame from user input
    raw_input = {
        'longitude': longitude,  # Using default value
        'latitude': latitude,    # Using default value
        'housing_median_age': housing_age,
        'total_rooms': rooms,
        'total_bedrooms': bedrooms,
        'population': population,
        'households': households,
        'median_income': median_income,
        # The categorical feature needs to be a list for the DataFrame structure
        'ocean_proximity': [ocean_proximity]
    }
    input_df = pd.DataFrame(raw_input)


    # 2. Replicate Preprocessing and Feature Engineering from Training Script
    
    # Log Transformations: Apply log(x + 1)
    input_df['total_rooms'] = np.log(input_df['total_rooms'] + 1)
    input_df['total_bedrooms'] = np.log(input_df['total_bedrooms'] + 1)
    input_df['population'] = np.log(input_df['population'] + 1)
    input_df['households'] = np.log(input_df['households'] + 1)

    # Feature Engineering: bedroom_ratio and household_rooms
    input_df['bedroom_ratio'] = input_df['total_bedrooms'] / input_df['total_rooms']
    input_df['household_rooms'] = input_df['total_rooms'] / input_df['households']

    # One-Hot Encoding: Convert categorical feature
    # We explicitly list the categories used in training to ensure alignment
    categories = ['<1H OCEAN', 'INLAND', 'ISLAND', 'NEAR BAY', 'NEAR OCEAN']
    input_df = pd.get_dummies(input_df, columns=['ocean_proximity'])

    # 3. Align Columns with the Trained Model (CRITICAL STEP)
    # This step ensures the final input array has the exact same columns 
    # and order as the x_train used during fitting.

    # 3a. Add missing columns (one-hot columns not present in this input) as 0
    final_input_data = {}
    for feature in model_features:
        if feature in input_df.columns:
            final_input_data[feature] = input_df[feature].iloc[0] # Get the single value
        else:
            # If a one-hot column is missing (e.g., if input was 'INLAND', set '<1H OCEAN' to 0)
            final_input_data[feature] = 0

    # 3b. Create the final DataFrame in the correct order
    final_input = pd.DataFrame([final_input_data], columns=model_features)
    
    # 4. Make Prediction
    try:
        # Prediction is performed on the fully processed and aligned DataFrame
        prediction = reg.predict(final_input)[0]
        
        # Display the prediction, formatted as currency
        result_message = f"The estimated median house value is:\n${prediction:,.2f}"
        #messagebox.showinfo("Prediction Result", result_message)
        predict_label.config(text=f"The estimated median house value is:\n${prediction:,.2f}")
        
    except Exception as e:
        messagebox.showerror("Prediction Error", f"An error occurred during prediction: {e}")




prediction_button= Button(
    root, 
    text="Get Prediction", 
    command=predict_pricing, 
    bg="#7A3503", 
    foreground="#ffeedf", 
    font=("times", 11, "bold"), 
    borderwidth=2,
    relief=RIDGE,
    padx=10,
    pady=5
)
prediction_button.place(relx=0.5, rely=0.87, anchor=CENTER)
root.mainloop()
