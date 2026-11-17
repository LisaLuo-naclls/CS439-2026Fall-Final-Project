import pandas as pd

def preprocess_data(input):
    # load raw data
    df = pd.read_csv(input)

    # remove rows with '1/1/1900' that are not inspected and keep inspections since July 27, 2010
    df['INSPECTION DATE'] = pd.to_datetime(df['INSPECTION DATE'], errors='coerce')
    all_inspections = df[df['INSPECTION DATE'] >= '2010-07-27'].copy()
    
    # save all valid inspections
    all_inspections.to_csv('all_inspections.csv', index=False)

    # getting and saving only the most recent inspections
    recent_inspections = all_inspections.sort_values('INSPECTION DATE').groupby('CAMIS').tail(1)
    recent_inspections.to_csv('recent_inspections.csv', index=False)

if __name__ == "__main__":
    preprocess_data("DOHMH_New_York_City_Restaurant_Inspection_Results_20261116.csv")